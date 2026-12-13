"""Durable, deduplicated per-record journal for one pinned MMLU-Speech run."""
from contextlib import contextmanager, closing
import json
import sqlite3


@contextmanager
def open_progress(path, config):
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=False)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA synchronous = FULL")
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS run_config (singleton INTEGER PRIMARY KEY CHECK(singleton = 1), json TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS records (
                kind TEXT NOT NULL, row_key TEXT NOT NULL, json TEXT NOT NULL,
                PRIMARY KEY (kind, row_key)
            )""")
            meta = db.execute("SELECT json FROM run_config WHERE singleton = 1").fetchone()
            if meta is None:
                db.execute("INSERT INTO run_config VALUES (1, ?)", (encoded,))
            elif meta[0] != encoded:
                raise ValueError("Evaluation settings changed. Choose a different --output file.")
        yield db


def load_records(db, kind):
    rows = db.execute("SELECT row_key, json FROM records WHERE kind = ?", (kind,))
    return {key: json.loads(data) for key, data in rows}


def save_record(db, kind, key, data):
    with db:
        db.execute("INSERT INTO records VALUES (?, ?, ?)",
                   (kind, key, json.dumps(data, ensure_ascii=False, allow_nan=False)))


def check_record(record, **expected_fields):
    if any(record.get(name) != value for name, value in expected_fields.items()):
        raise ValueError("A resumed record does not match the pinned dataset/input")
    return record
