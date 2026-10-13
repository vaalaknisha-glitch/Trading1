"""Transactional batched evidence store. One writer, bounded retention, no book deltas."""
import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path


class EvidenceStore:
    def __init__(self,path,config):
        self.path=Path(path); self.config=config; self.lock=threading.RLock()

    def connect(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        db=sqlite3.connect(self.path,timeout=30)
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS evidence(kind TEXT,symbol TEXT,id TEXT,ts REAL,payload TEXT,PRIMARY KEY(kind,symbol,id))')
        db.execute('CREATE INDEX IF NOT EXISTS evidence_time ON evidence(kind,symbol,ts)')
        return db

    def write(self,records):
        with self.lock, closing(self.connect()) as db, db:
            db.executemany('INSERT INTO evidence VALUES(?,?,?,?,?) ON CONFLICT(kind,symbol,id) DO UPDATE SET ts=excluded.ts,payload=excluded.payload',records)

    @staticmethod
    def record(kind,symbol,identity,stamp,value):
        return (kind,symbol,str(identity),stamp,json.dumps(value,separators=(',',':')))

    def read(self,kind,symbol,limit):
        with self.lock,closing(self.connect()) as db:
            rows=db.execute('SELECT payload FROM evidence WHERE kind=? AND symbol=? ORDER BY ts DESC LIMIT ?',(kind,symbol,limit)).fetchall()
            return [json.loads(r[0]) for r in reversed(rows)]

    def prune(self,now):
        with self.lock,closing(self.connect()) as db, db:
            db.execute("DELETE FROM evidence WHERE kind IN ('trade','liquidation') AND ts<?",(now-self.config.raw_retention_hours*3600,))
            db.execute("DELETE FROM evidence WHERE kind NOT IN ('trade','liquidation','meta') AND ts<?",(now-self.config.aggregate_retention_days*86400,))
            # Global row cap in addition to time retention.
            db.execute("DELETE FROM evidence WHERE rowid IN (SELECT rowid FROM evidence WHERE kind IN ('trade','liquidation') ORDER BY ts DESC LIMIT -1 OFFSET ?)",(self.config.max_raw_rows,))
            db.commit()
            db.execute('PRAGMA wal_checkpoint(PASSIVE)')
