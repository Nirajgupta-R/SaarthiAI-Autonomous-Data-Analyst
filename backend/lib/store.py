"""Dataset persistence: original bytes + cleaned analytical copy as separate blobs, scoped by user_id, with an in-process cache."""
import gzip
import io
import pickle
import uuid
from collections import OrderedDict

import pandas as pd
from bson import Binary
from fastapi import HTTPException

from lib.db import db
from services import analytics as A

_cache: "OrderedDict[str, pd.DataFrame]" = OrderedDict()


async def put_blob(user_id: str, data: bytes, kind: str) -> str:
    bid = str(uuid.uuid4())
    await db.blobs.insert_one({"id": bid, "user_id": user_id, "kind": kind, "data": Binary(gzip.compress(data))})
    return bid


async def get_blob(user_id: str, bid: str) -> bytes:
    doc = await db.blobs.find_one({"id": bid, "user_id": user_id})
    if not doc:
        raise HTTPException(404, "File not found")
    return gzip.decompress(doc["data"])


def df_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_pickle(buf)  # only ever unpickled from blobs this server wrote itself
    return buf.getvalue()


async def load_clean(user_id: str, ds: dict) -> pd.DataFrame:
    key = f"{user_id}:{ds['id']}:{ds.get('version', 1)}"
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    df = pickle.loads(await get_blob(user_id, ds["clean_blob"]))
    _cache[key] = df
    while len(_cache) > 12:
        _cache.popitem(last=False)
    return df


async def get_dataset(user_id: str, dataset_id: str) -> dict:
    ds = await db.datasets.find_one({"id": dataset_id, "user_id": user_id}, {"_id": 0})
    if not ds:
        raise HTTPException(404, "Dataset not found")
    return ds


async def get_workspace(user_id: str, workspace_id: str) -> dict:
    ws = await db.workspaces.find_one({"id": workspace_id, "user_id": user_id}, {"_id": 0})
    if not ws:
        raise HTTPException(404, "Workspace not found")
    return ws


async def context(user_id: str, dataset_id: str, start=None, end=None, filters=None):
    """(dataset doc, full canonical frame, filtered frame, meta)"""
    ds = await get_dataset(user_id, dataset_id)
    df = await load_clean(user_id, ds)
    mapping = {r: v for r, v in (ds.get("mapping") or {}).items() if v}
    full, meta = A.build_frame(df, mapping)
    return ds, full, A.apply_filters(full, start, end, filters), meta
