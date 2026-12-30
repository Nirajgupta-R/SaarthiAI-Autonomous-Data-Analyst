"""Safe parsing of untrusted uploads: CSV (encoding + delimiter sniffing), XLSX (sheets), PDF (text + tables)."""
import csv
import io
import re

import chardet
import pandas as pd

MAX_BYTES = 15 * 1024 * 1024
ALLOWED = {"csv": "csv", "xlsx": "xlsx", "xls": "xlsx", "pdf": "pdf"}
SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


class IngestError(ValueError):
    pass


def safe_filename(name: str) -> str:
    base = (name or "upload").replace("\\", "/").split("/")[-1]
    return SAFE_NAME.sub("_", base)[:120] or "upload"


def detect_kind(filename: str, data: bytes) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    kind = ALLOWED.get(ext)
    if not kind:
        raise IngestError(f"Unsupported file type '.{ext}'. Upload CSV, XLSX or PDF.")
    if not data:
        raise IngestError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise IngestError(f"File is {len(data) / 1e6:.1f} MB; the limit is 15 MB.")
    # content validation (magic bytes) — never trust the extension alone
    if kind == "pdf" and not data[:5] == b"%PDF-":
        raise IngestError("This file has a .pdf extension but is not a valid PDF.")
    if kind == "xlsx" and not data[:2] == b"PK":
        raise IngestError("This file is not a valid .xlsx workbook (legacy .xls is not supported — save as .xlsx).")
    if kind == "csv" and b"\x00" in data[:4096]:
        raise IngestError("This file looks binary, not a text CSV.")
    return kind


def _clean_headers(df: pd.DataFrame) -> pd.DataFrame:
    cols, seen = [], {}
    for i, c in enumerate(df.columns):
        name = str(c).strip() if str(c).strip() and not str(c).startswith("Unnamed") else f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df.columns = cols
    return df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)


def parse_csv(data: bytes) -> tuple[pd.DataFrame, dict]:
    enc = (chardet.detect(data[:200_000]).get("encoding") or "utf-8")
    try:
        text = data.decode(enc)
    except (UnicodeDecodeError, LookupError):
        enc, text = "latin-1", data.decode("latin-1")
    sample = text[:20_000]
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delim = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=delim, dtype=str, keep_default_na=True, on_bad_lines="skip")
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"Could not parse CSV: {str(e)[:160]}") from e
    if df.shape[1] < 2 or len(df) == 0:
        raise IngestError("CSV must contain a header row and at least one data row with 2+ columns.")
    return _clean_headers(df), {"encoding": enc, "delimiter": {"\t": "tab"}.get(delim, delim)}


def list_sheets(data: bytes) -> list[dict]:
    try:
        xl = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"Could not open workbook: {str(e)[:160]}") from e
    out = []
    for name in xl.sheet_names:
        df = _clean_headers(xl.parse(name, dtype=str))
        out.append({"name": name, "rows": int(len(df)), "columns": list(df.columns)[:40],
                    "preview": df.head(8).fillna("").astype(str).to_dict("records")})
    return out


def parse_sheet(data: bytes, sheet: str) -> pd.DataFrame:
    df = _clean_headers(pd.read_excel(io.BytesIO(data), sheet_name=sheet, dtype=str, engine="openpyxl"))
    if df.shape[1] < 2 or len(df) == 0:
        raise IngestError(f"Sheet '{sheet}' has no tabular data (needs a header row and 2+ columns).")
    return df


def parse_pdf(data: bytes) -> dict:
    import pdfplumber
    pages, tables = [], []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for pno, page in enumerate(pdf.pages[:60], start=1):
                pages.append({"page": pno, "text": (page.extract_text() or "").strip()})
                for t in page.extract_tables() or []:
                    rows = [[(c or "").strip() for c in r] for r in t if r and any((c or "").strip() for c in r)]
                    if len(rows) >= 3 and len(rows[0]) >= 2:
                        width = len(rows[0])
                        consistent = sum(1 for r in rows if len(r) == width) / len(rows)
                        filled = sum(1 for r in rows[1:] for c in r if c) / max(1, (len(rows) - 1) * width)
                        tables.append({"page": pno, "header": rows[0], "rows": rows[1:],
                                       "confidence": round(min(consistent, filled), 2)})
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"Could not read PDF: {str(e)[:160]}") from e
    total_chars = sum(len(p["text"]) for p in pages)
    return {"pages": pages, "tables": tables, "page_count": len(pages), "chars": total_chars,
            "scanned": total_chars < 20 and len(pages) > 0}


def table_to_df(table: dict) -> pd.DataFrame:
    width = len(table["header"])
    rows = [r[:width] + [""] * (width - len(r)) for r in table["rows"]]
    df = pd.DataFrame(rows, columns=table["header"]).replace("", pd.NA)
    return _clean_headers(df)


def chunk_text(pages: list[dict], size: int = 900) -> list[dict]:
    chunks = []
    for p in pages:
        paras = [x.strip() for x in re.split(r"\n\s*\n|\n(?=[A-Z0-9•\-])", p["text"]) if x.strip()]
        buf = ""
        for para in paras:
            if len(buf) + len(para) > size and buf:
                chunks.append({"page": p["page"], "text": buf.strip()})
                buf = ""
            buf += para + "\n"
        if buf.strip():
            chunks.append({"page": p["page"], "text": buf.strip()})
    return chunks
