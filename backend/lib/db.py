import os
import json
import uuid
import sqlite3
import base64
from pathlib import Path
from datetime import date, datetime
from decimal import Decimal


ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("SAARTHIAI_DB_PATH", ROOT_DIR / "saarthiai.db"))


def _encode(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes__": base64.b64encode(bytes(value)).decode("ascii")}

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Decimal):
        return float(value)

    if hasattr(value, "item"):
        return value.item()

    if hasattr(value, "isoformat"):
        return value.isoformat()

    return str(value)


def _decode(value):
    if isinstance(value, dict):
        if set(value.keys()) == {"__bytes__"}:
            return base64.b64decode(value["__bytes__"])
        return {k: _decode(v) for k, v in value.items()}

    if isinstance(value, list):
        return [_decode(v) for v in value]

    return value


def _matches(document, query):
    for key, expected in (query or {}).items():
        actual = document.get(key)

        if isinstance(expected, dict):
            for operator, value in expected.items():
                if operator == "$in" and actual not in value:
                    return False
                if operator == "$ne" and actual == value:
                    return False
                if operator == "$exists":
                    if (key in document) != bool(value):
                        return False
                if operator not in ("$in", "$ne", "$exists"):
                    return False
        elif actual != expected:
            return False

    return True


def _project(document, projection=None):
    if not projection:
        return document

    included = [k for k, v in projection.items() if v]
    excluded = [k for k, v in projection.items() if not v]

    if included:
        result = {k: document[k] for k in included if k in document}
        if projection.get("_id", 1) and "_id" in document:
            result["_id"] = document["_id"]
        return result

    return {k: v for k, v in document.items() if k not in excluded}


class InsertResult:
    def __init__(self, inserted_id):
        self.inserted_id = inserted_id


class Cursor:
    def __init__(self, collection, query=None, projection=None):
        self.collection = collection
        self.query = query or {}
        self.projection = projection

    async def to_list(self, length=None):
        await self.collection.database.init()

        connection = self.collection.database._connect()
        try:
            rows = connection.execute(
                "SELECT payload FROM documents WHERE collection = ?",
                (self.collection.name,)
            ).fetchall()

            results = []
            for row in rows:
                document = _decode(json.loads(row["payload"]))
                if _matches(document, self.query):
                    results.append(_project(document, self.projection))

            if length is not None:
                results = results[:length]

            return results
        finally:
            connection.close()


class Collection:
    def __init__(self, database, name):
        self.database = database
        self.name = name

    async def insert_one(self, document):
        await self.database.init()

        item = dict(document)
        item.setdefault("_id", str(uuid.uuid4()))

        payload = json.dumps(item, default=_encode, ensure_ascii=False)

        connection = self.database._connect()
        try:
            connection.execute(
                "INSERT INTO documents (collection, doc_id, user_id, payload) "
                "VALUES (?, ?, ?, ?)",
                (
                    self.name,
                    str(item["_id"]),
                    str(item.get("user_id", "")),
                    payload
                )
            )
            connection.commit()
        finally:
            connection.close()

        return InsertResult(item["_id"])

    async def find_one(self, query=None, projection=None):
        results = await Cursor(self, query, projection).to_list(1)
        return results[0] if results else None

    def find(self, query=None, projection=None):
        return Cursor(self, query, projection)


class Database:
    def __init__(self):
        self._initialized = False
        self._collections = {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        if name not in self._collections:
            self._collections[name] = Collection(self, name)

        return self._collections[name]

    def _connect(self):
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(DB_PATH))
        connection.row_factory = sqlite3.Row
        return connection

    async def init(self):
        if self._initialized:
            return

        connection = self._connect()
        try:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    user_id TEXT NOT NULL DEFAULT '',
                    payload TEXT NOT NULL,
                    PRIMARY KEY (collection, doc_id)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_user
                ON documents(collection, user_id)
            """)
            connection.commit()
            self._initialized = True
        finally:
            connection.close()


db = Database()
