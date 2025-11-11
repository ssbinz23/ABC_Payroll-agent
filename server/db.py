import os, sqlite3
from pathlib import Path

DB_PATH = os.getenv("PAYROLL_DB_PATH", "payroll.db")

def init_db():
    Path(DB_PATH).touch(exist_ok=True)
    with sqlite3.connect(DB_PATH) as c:
        cur = c.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS employees_raw (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          name TEXT NOT NULL, phone TEXT NOT NULL,
          hire_date TEXT NOT NULL, employment_type TEXT NOT NULL,
          salary_type TEXT NOT NULL, salary_amount INTEGER NOT NULL,
          birth TEXT, address TEXT, bank_account TEXT, email TEXT,
          status TEXT NOT NULL DEFAULT 'pending',
          created_at TEXT DEFAULT (datetime('now'))
        );
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS employees (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          name TEXT NOT NULL, phone TEXT NOT NULL,
          hire_date TEXT NOT NULL, employment_type TEXT NOT NULL,
          salary_type TEXT NOT NULL, salary_amount INTEGER NOT NULL,
          birth TEXT, address TEXT, bank_account TEXT, email TEXT,
          created_at TEXT DEFAULT (datetime('now')),
          UNIQUE(phone, hire_date)
        );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_raw_phone ON employees_raw(phone);")
        c.commit()

init_db()

def upsert_raw(d: dict) -> int:
    with sqlite3.connect(DB_PATH) as c:
        cur = c.cursor()
        cur.execute("""
          INSERT INTO employees_raw
          (name,phone,hire_date,employment_type,salary_type,salary_amount,birth,address,bank_account,email)
          VALUES (?,?,?,?,?,?,?,?,?,?)
        """, (d["name"], d["phone"], d["hire_date"], d["employment_type"], d["salary_type"], d["salary_amount"],
              d.get("birth"), d.get("address"), d.get("bank_account"), d.get("email")))
        rid = cur.lastrowid
        c.commit()
        return rid

def list_pending():
    with sqlite3.connect(DB_PATH) as c:
        cur = c.cursor()
        cur.execute("""
          SELECT id,name,phone,hire_date,employment_type,salary_type,salary_amount,birth,address,bank_account,email
          FROM employees_raw WHERE status='pending' ORDER BY id DESC
        """)
        return cur.fetchall()

def approve(raw_id:int):
    with sqlite3.connect(DB_PATH) as c:
        cur = c.cursor()
        cur.execute("""
          SELECT name,phone,hire_date,employment_type,salary_type,salary_amount,birth,address,bank_account,email
          FROM employees_raw WHERE id=?
        """, (raw_id,))
        row = cur.fetchone()
        if not row: return False
        cur.execute("""
          INSERT OR REPLACE INTO employees
          (name,phone,hire_date,employment_type,salary_type,salary_amount,birth,address,bank_account,email)
          VALUES (?,?,?,?,?,?,?,?,?,?)
        """, row)
        cur.execute("UPDATE employees_raw SET status='approved' WHERE id=?", (raw_id,))
        c.commit()
        return True

def reject(raw_id:int):
    with sqlite3.connect(DB_PATH) as c:
        cur = c.cursor()
        cur.execute("UPDATE employees_raw SET status='rejected' WHERE id=?", (raw_id,))
        c.commit()
        return True
