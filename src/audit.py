# src/audit.py
from __future__ import annotations
import json, sqlite3
from pathlib import Path
from datetime import datetime
DB_PATH = Path("data/payroll.db")

def _ensure():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS audit(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT, actor TEXT, event TEXT, detail TEXT
        )""")

def log_event(event: str, detail: dict, actor: str = "system"):
    _ensure()
    with sqlite3.connect(DB_PATH) as c:
        c.execute("INSERT INTO audit(ts,actor,event,detail) VALUES(?,?,?,?)",
                  (datetime.utcnow().isoformat(), actor, event, json.dumps(detail, ensure_ascii=False)))
