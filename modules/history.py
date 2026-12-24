import json, sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB = Path(__file__).parent.parent / "database" / "history.db"


def _run(sql, args=()):
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS runs(time TEXT, name TEXT, result TEXT)")
        return con.execute(sql, args).fetchall()


def save(name, data):
    _run("INSERT INTO runs VALUES (?,?,?)",
         (datetime.now().isoformat(timespec="seconds"), name, json.dumps(data)))


def recent():
    return _run("SELECT time, name FROM runs ORDER BY rowid DESC LIMIT 20")
