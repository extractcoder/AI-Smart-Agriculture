
import sqlite3
from pathlib import Path
DB_PATH = Path(__file__).resolve().parents[1] / "database" / "agriculture.db"

def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    with get_conn() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            module TEXT NOT NULL,
            input_summary TEXT NOT NULL,
            result TEXT NOT NULL
        )""")

def save_record(module, input_summary, result):
    with get_conn() as con:
        con.execute("INSERT INTO prediction_history(module,input_summary,result) VALUES(?,?,?)",
                    (module, input_summary, result))

def load_history(limit=100):
    with get_conn() as con:
        return con.execute("""SELECT created_at,module,input_summary,result
                              FROM prediction_history ORDER BY id DESC LIMIT ?""",
                           (limit,)).fetchall()
