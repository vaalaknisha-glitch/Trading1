"""Frozen chronology, disk checkpoints, deterministic pruning and Pareto."""
import json
import sqlite3
import zlib
from pathlib import Path
from statistics import mean, median, pvariance
from .space import digest, genome_hash, canonical

def write_json(path,obj):
    path=Path(path); temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); temp.replace(path)

class Checkpoints:
    def __init__(self,path,fingerprint):
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS identity (fingerprint TEXT PRIMARY KEY)')
        old=self.db.execute('SELECT fingerprint FROM identity').fetchone()
        if old and old[0]!=fingerprint: raise ValueError('Frozen experiment fingerprint mismatch')
        self.db.execute('INSERT OR IGNORE INTO identity VALUES (?)',(fingerprint,))
        self.db.execute('CREATE TABLE IF NOT EXISTS results (hash TEXT, start TEXT, end TEXT, result BLOB, PRIMARY KEY(hash,start,end))')
        self.db.commit()
    def get(self,h,start,end):
        row=self.db.execute('SELECT result FROM results WHERE hash=? AND start=? AND end=?',(h,start.isoformat(),end.isoformat())).fetchone()
        return json.loads(zlib.decompress(row[0])) if row else None
    def put(self,h,start,end,result):
        self.db.execute('INSERT INTO results VALUES (?,?,?,?)',(h,start.isoformat(),end.isoformat(),zlib.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode())))
        self.db.commit()

def screen_ok(result):
    m=result['scenarios']['MAKER_STRESS']
    return m['trades']>=3 and m['net_expectancy_R']>=-.5

def train_ok(result):
    m=result['scenarios']['MAKER_STRESS']; chunks=result['train_thirds']
    # 25/window is the useful-sample floor; 100 over four eligible windows.
    return m['trades']>=25 and m['net_expectancy_R']>0 and sum(x is not None and x>0 for x in chunks)>=2

def family(s):
    m=s.management_policy
    return dict(entry='/'.join(sorted(set(c.indicator or c.left_source for c in s.entry_conditions))),stop=s.initial_stop_policy.kind,
        target='NO_HARD_TARGET' if s.profit_policy.kind=='NO_HARD_TARGET' else 'HARD_TARGET',be=str(m.break_even.enabled),
        trail=m.trailing.kind if m.trailing.enabled else 'NONE',partial=str(bool(m.partials)),time=str(m.max_bars is not None))

def prune(items,limit):
    # Round-robin families prevents one crowded region monopolizing train budget.
    groups={}
    for s,r in items:
        m=r['scenarios']['MAKER_STRESS']; thirds=[x for x in r.get('train_thirds',[]) if x is not None]
        key=(family(s)['entry'],family(s)['stop'],family(s)['trail'])
        rank=(-median(thirds) if thirds else -m['net_expectancy_R'],m['max_drawdown_R'],genome_hash(s))
        groups.setdefault(key,[]).append((rank,s,r))
    for values in groups.values(): values.sort(key=lambda x:x[0])
    result=[]
    while len(result)<limit and any(groups.values()):
        for key in sorted(groups):
            if groups[key]:
                _,s,r=groups[key].pop(0); result.append((s,r))
                if len(result)==limit: break
    return result

def pareto(rows):
    def vector(r): return (r['median_forward'],r['worst_forward'],-r['max_drawdown_R'],r['trades'],r['neighbor_survival'] or 0)
    out=[]
    for a in rows:
        va=vector(a)
        if not any(all(x>=y for x,y in zip(vector(b),va)) and any(x>y for x,y in zip(vector(b),va)) for b in rows if b is not a): out.append(a)
    return sorted(out,key=lambda r:r['hash'])

def aggregate(h,records,neighbor_survival=None):
    ms=[r['forward']['scenarios']['MAKER_STRESS'] for r in records]
    ex=[m['net_expectancy_R'] for m in ms if m['net_expectancy_R'] is not None]
    if len(ex)!=len(ms): return None
    return dict(hash=h,evaluated_windows=len(ms),positive_windows=sum(v>0 for v in ex),median_forward=median(ex),worst_forward=min(ex),
        dispersion=pvariance(ex),trades=sum(m['trades'] for m in ms),max_drawdown_R=max(m['max_drawdown_R'] for m in ms),
        profit_factor=[m['profit_factor_net'] for m in ms],neighbor_survival=neighbor_survival,
        train_expectancies=[r['train']['scenarios']['MAKER_STRESS']['net_expectancy_R'] for r in records],
        forward_expectancies=ex,taker_expectancies=[r['forward']['scenarios']['TAKER_STRESS']['net_expectancy_R'] for r in records],
        windows=[r['window'] for r in records])
