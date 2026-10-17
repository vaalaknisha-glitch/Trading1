import json
import sqlite3
import threading
import time
from .config import HOME

def clean(value):
    import math
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value

def dump(value):return json.dumps(clean(value),ensure_ascii=False,allow_nan=False)

class Store:
    def __init__(self,path=None):
        HOME.mkdir(parents=True,exist_ok=True)
        self.path=path or HOME/'state.sqlite'
        self.db=sqlite3.connect(self.path,check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        if path is None:
            # Scanner state (not live money state): every commit used to fsync, and every ~1000 pages the commit also
            # copied the WAL into the 5.8 GB file, stalling the price loop for 3-38 s. NORMAL keeps WAL crash-safe
            # (a power cut may lose only the last commits) and the copy now runs in a background thread.
            self.db.execute('PRAGMA synchronous=NORMAL');self.db.execute('PRAGMA wal_autocheckpoint=0')
            threading.Thread(target=self.checkpoints,daemon=True,name='wal-checkpoint').start()
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY,v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS samples(symbol TEXT,t REAL,price REAL,atr REAL,features TEXT,outcome INTEGER,PRIMARY KEY(symbol,t));
        CREATE TABLE IF NOT EXISTS decisions(symbol TEXT,t REAL,body TEXT,PRIMARY KEY(symbol,t));
        CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY AUTOINCREMENT,symbol TEXT,opened REAL,closed REAL,body TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,t REAL,kind TEXT,body TEXT);
        ''');self.db.commit()
        # outcome is stored after the large features text: without this index every outcome
        # filter reads the whole table and blocks the price loop for seconds (quote gaps).
        try:
            self.db.execute('CREATE INDEX IF NOT EXISTS samples_outcome ON samples(outcome,symbol,t)')
            self.db.execute('CREATE INDEX IF NOT EXISTS trades_symbol_opened ON trades(symbol,opened)');self.db.commit()
        except sqlite3.OperationalError:pass  # another process holds the write lock: the next start retries
    def checkpoints(self):
        db=sqlite3.connect(self.path,check_same_thread=False)
        while True:
            time.sleep(30)
            try:db.execute('PRAGMA wal_checkpoint(PASSIVE)')
            except sqlite3.Error:pass
    def get(self,k,default=None):
        r=self.db.execute('SELECT v FROM kv WHERE k=?',(k,)).fetchone();return json.loads(r[0]) if r else default
    def set(self,k,v):
        with self.db:self.db.execute('INSERT OR REPLACE INTO kv VALUES (?,?)',(k,dump(v)))
    def event(self,kind,body):
        with self.db:self.db.execute('INSERT INTO events(t,kind,body) VALUES (?,?,?)',(time.time(),kind,dump(body)))
    def sample(self,symbol,t,price,atr,features):
        with self.db:self.db.execute('INSERT OR IGNORE INTO samples VALUES (?,?,?,?,?,NULL)',(symbol,t,price,atr,dump(features)))
    def decision(self,symbol,t,body):
        with self.db:self.db.execute('INSERT OR IGNORE INTO decisions VALUES (?,?,?)',(symbol,t,dump(body)))
    def resolve(self,symbol,minutes):
        import numpy as np
        if not len(minutes):return
        now=minutes[-1,0]+60
        rows=self.db.execute('SELECT t,price,atr FROM samples WHERE symbol=? AND outcome IS NULL AND t+1800<=?',(symbol,now)).fetchall()
        with self.db:
            for t,p,a in rows:
                start=int(np.ceil(t/60)*60);b=minutes[(minutes[:,0]>=start)&(minutes[:,0]<start+1800)]
                if len(b)!=30 or not np.array_equal(b[:,0],np.arange(start,start+1800,60)):continue
                up=np.flatnonzero(b[:,2]>=p+a);down=np.flatnonzero(b[:,3]<=p-a)
                u=int(up[0]) if len(up) else 30;d=int(down[0]) if len(down) else 30
                label=1 if u<d else 0 if d<u else 2 if u==30 else 3
                self.db.execute('UPDATE samples SET outcome=? WHERE symbol=? AND t=?',(label,symbol,t))
    def trades(self):return [json.loads(r[0]) for r in self.db.execute('SELECT body FROM trades ORDER BY id DESC LIMIT 100')]

class SlowCount:
    """A slow aggregate (count over a big table) for status pages. The first call counts in place; later calls
    return the last result while a background thread on its own connection recounts, so the price loop never waits."""
    def __init__(self,store,sql,every=120):
        self.store=store;self.sql=sql;self.every=every;self.rows=None
    def get(self):
        if self.rows is None:
            self.rows=self.store.db.execute(self.sql).fetchone()
            threading.Thread(target=self.refresh,daemon=True,name='slow-count').start()
        return self.rows
    def refresh(self):
        db=sqlite3.connect(self.store.path,check_same_thread=False)
        while True:
            time.sleep(self.every)
            try:self.rows=db.execute(self.sql).fetchone()
            except sqlite3.Error:pass
