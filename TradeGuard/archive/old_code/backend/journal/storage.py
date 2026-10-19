"""Transactional local objects. One SQLite DB, no exchange credentials."""
import json,sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

class JournalStore:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.lock=RLock()
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS objects(kind TEXT NOT NULL,id TEXT NOT NULL,payload TEXT NOT NULL,PRIMARY KEY(kind,id))')

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        try:
            db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
            with db:yield db
        finally:db.close()

    def get(self,kind,id):
        with self.connect() as db:row=db.execute('SELECT payload FROM objects WHERE kind=? AND id=?',(kind,id)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self,kind):
        with self.connect() as db:rows=db.execute('SELECT payload FROM objects WHERE kind=? ORDER BY rowid',(kind,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    @staticmethod
    def put(db,kind,value):
        data=value.model_dump(mode='json') if hasattr(value,'model_dump') else value
        db.execute('INSERT INTO objects(kind,id,payload) VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET payload=excluded.payload',(kind,data['id'],json.dumps(data,allow_nan=False)))

    def save(self,kind,value):
        with self.lock,self.connect() as db:self.put(db,kind,value)

    def transaction(self,action):
        with self.lock,self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            return action(db)

    @staticmethod
    def read(db,kind,id):
        row=db.execute('SELECT payload FROM objects WHERE kind=? AND id=?',(kind,id)).fetchone()
        if row is None:raise KeyError(id)
        return json.loads(row[0])
