"""Public-data continual forecast learning, isolated from frozen V1 and all trading."""
import asyncio
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
import torch
from ..feeds import BinanceFeed
from ..volume_learning import dataset
from ..night_search import read,write
from .data import ROOT,HOME as BASE,PROTOCOL,targets,transform
from .model import initialize,predict
from .runner import train,model_hash,save_torch

HOME=BASE.parent/'continuous_v1'
MIN_NEW=72 # six hours of newly matured 5m examples, not a trade quota


def connect(path):
    db=sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS minutes(t REAL PRIMARY KEY, value TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS forecasts(t REAL PRIMARY KEY, issued REAL, kind TEXT, model TEXT, prediction TEXT, reference TEXT, outcome TEXT)')
    db.commit(); return db


def pending_indices(times,y,trained_until,now):
    return np.flatnonzero((times>trained_until)&(times+21600<=now)&np.isfinite(y).all(axis=(1,2)))


def forecast_kind(t,issued):
    return 'LIVE' if 0<=issued-t<=20 else 'BACKFILL'


def record(db,t,issued,kind,mh,r,p,fr,fp):
    db.execute('INSERT OR IGNORE INTO forecasts VALUES (?,?,?,?,?,?,NULL)',
        (float(t),float(issued),kind,mh,json.dumps(dict(change=r.tolist(),probability=p.tolist())),
         json.dumps(dict(change=fr.tolist(),probability=fp.tolist()))))
    db.commit()


def resolve(db,times,y,now):
    lookup={float(t):i for i,t in enumerate(times)}
    for (t,) in db.execute('SELECT t FROM forecasts WHERE outcome IS NULL AND t+21600<=?',(now,)).fetchall():
        i=lookup.get(t)
        if i is not None and np.isfinite(y[i]).all():
            db.execute('UPDATE forecasts SET outcome=? WHERE t=?',(json.dumps(y[i].tolist()),t))
    db.commit()


def statistics(db):
    counts=dict(db.execute('SELECT kind,count(*) FROM forecasts GROUP BY kind').fetchall())
    rows=db.execute("SELECT prediction,reference,outcome FROM forecasts WHERE kind='LIVE' AND outcome IS NOT NULL").fetchall()
    brier=reference=None
    if rows:
        p=np.array([json.loads(r[0])['probability'] for r in rows])
        f=np.array([json.loads(r[1])['probability'] for r in rows])
        actual=np.array([json.loads(r[2]) for r in rows])[:,:,0]>0
        brier=((p-actual)**2).mean(0).tolist(); reference=((f-actual)**2).mean(0).tolist()
    last=db.execute('SELECT t,issued,kind,model,prediction FROM forecasts ORDER BY t DESC LIMIT 1').fetchone()
    return dict(live_predictions=counts.get('LIVE',0),backfill_predictions=counts.get('BACKFILL',0),
                matured_live=len(rows),brier_live=brier,reference_brier_live=reference,
                latest=dict(timestamp=last[0],issued_at=last[1],kind=last[2],model=last[3],**json.loads(last[4])) if last else None)


async def fetch(feed,db,last,now):
    end=int(now//60)*60
    while last+60<end:
        raw=await feed.get('/fapi/v1/klines',dict(symbol='ADAUSDT',interval='1m',startTime=int((last+60)*1000),endTime=end*1000-1,limit=1000))
        rows=[[r[0]/1000,*[float(r[j]) for j in (1,2,3,4,5,8,9)]] for r in raw if last<r[0]/1000<end]
        if not rows: raise ValueError('MINUTE_GAP')
        for row in rows:
            if row[0]!=last+60 or not np.isfinite(row).all(): raise ValueError('INVALID_MINUTES')
            db.execute('INSERT OR IGNORE INTO minutes VALUES (?,?)',(row[0],json.dumps(row)));last=row[0]
        db.commit()
        if last+60<end: await asyncio.sleep(.25)
    return last


async def run():
    HOME.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock=(HOME/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    state_path=HOME/'state.json'
    db=connect(HOME/'observations.sqlite')
    source=Path(read(ROOT/'data/ada_bot/evolution/current.json')['folder'])
    with np.load(source/'prepared.npz') as data: base_minutes=data['minutes'].copy()
    boundary=float(base_minutes[-1,0]+60)
    state=read(state_path) if state_path.exists() else dict(version=0,trained_until=boundary,started_at=time.time(),total_new_trained=0)
    expected=read(BASE/'protocol.json')['features']
    model=initialize(len(expected)*2)
    original=torch.load(BASE/'model_2.pt',weights_only=True)['weights']
    model.load_state_dict(torch.load(HOME/state['checkpoint'],weights_only=True)['weights'] if state.get('checkpoint') else original)
    reference=initialize(len(expected)*2);reference.load_state_dict(original)
    with np.load(BASE/'scaler.npz') as scaler: median,scale=scaler['median'],scaler['scale']
    contract=dict(base_model=model_hash(reference),base_boundary=boundary,minimum_new_samples=MIN_NEW,
                  update_epochs=PROTOCOL['update_epochs'],scaler='frozen V1',training='new post-V1 matured rows only',
                  promotion='research weights only; never deploy to PAPER or real orders')
    if (HOME/'contract.json').exists() and read(HOME/'contract.json')!=contract:raise ValueError('CONTINUATION_CONTRACT_CHANGED')
    write(HOME/'contract.json',contract)
    def notify(stage,**extra):
        write(HOME/'status.json',dict(stage=stage,updated_at=time.time(),**state,**statistics(db),**extra))
    notify('PREPARING')
    # Reuse public minute cache read-only when it is available; no change to the old bot.
    cache=ROOT/'data/ada_bot/forward_paper/7feca359a70e/market.sqlite'
    if cache.exists():
        with sqlite3.connect('file:'+cache.as_posix()+'?mode=ro',uri=True) as old:
            for t,raw in old.execute('SELECT timestamp,value FROM minutes WHERE timestamp>=? ORDER BY timestamp',(boundary,)):
                db.execute('INSERT OR IGNORE INTO minutes VALUES (?,?)',(t,raw))
        db.commit()
    last=max(boundary-60,db.execute('SELECT coalesce(max(t),0) FROM minutes').fetchone()[0])
    processed=None
    async with BinanceFeed() as feed:
        while True:
            try:
                now=await feed.server_time()
                last=await fetch(feed,db,last,now)
                closed=int((last+60)//300)*300
                if processed!=closed:
                    extra=np.array([json.loads(r[0]) for r in db.execute('SELECT value FROM minutes ORDER BY t')],dtype=float)
                    minutes=np.vstack([base_minutes,extra]) if len(extra) else base_minutes
                    if not np.all(np.diff(minutes[:,0])==60):raise ValueError('CACHE_GAP')
                    bars,times,raw,names=dataset(minutes)
                    names=[n.replace('f_60m_','f_1h_') for n in names]
                    if names!=expected:raise ValueError('FEATURE_ORDER_CHANGED')
                    x=transform(raw,median,scale)
                    known={r[0] for r in db.execute('SELECT t FROM forecasts')}
                    idx=np.array([i for i,t in enumerate(times) if t>boundary and t not in known],dtype=int)
                    if len(idx):
                        # Training has not read outcomes for these examples yet.
                        r,p=predict(model,x,idx);fr,fp=predict(reference,x,idx)
                        issued=await feed.server_time()
                        mh=model_hash(model)
                        for k,i in enumerate(idx):record(db,times[i],issued,forecast_kind(times[i],issued),mh,r[k],p[k],fr[k],fp[k])
                    y=targets(minutes,times,bars['close'].to_numpy(),raw[:,names.index('f_5m_atr_fraction')]*bars['close'].to_numpy())
                    resolve(db,times,y,now)
                    eligible=pending_indices(times,y,state['trained_until'],now)
                    if len(eligible)>=MIN_NEW and not (HOME/'PAUSE').exists():
                        version=state['version']+1
                        work=HOME/f'update_{version:04d}';work.mkdir(exist_ok=True)
                        plan=dict(indices=eligible.tolist(),cutoff=now,previous_hash=model_hash(model))
                        if (work/'plan.json').exists():
                            plan=read(work/'plan.json');eligible=np.array(plan['indices'])
                            if plan['previous_hash']!=model_hash(model):raise ValueError('UPDATE_PARENT_MISMATCH')
                        else:write(work/'plan.json',plan)
                        assert np.max(times[eligible]+21600)<=plan['cutoff']
                        before=model_hash(model)
                        train(model,x,y,eligible,version,PROTOCOL['update_epochs'],work,
                              lambda progress:notify('TRAINING',progress=progress,new_samples=len(eligible)))
                        checkpoint=f'update_{version:04d}/model_{version}.pt'
                        write(work/'result.json',dict(before=before,after=model_hash(model),rows=len(eligible),
                            first=float(times[eligible[0]]),last=float(times[eligible[-1]]),outcomes_available_by=float(times[eligible[-1]]+21600)))
                        state.update(version=version,checkpoint=checkpoint,trained_until=float(times[eligible[-1]]),
                                     total_new_trained=state['total_new_trained']+len(eligible),last_update_at=time.time())
                        write(state_path,state)
                    processed=closed
                notify('PAUSED' if (HOME/'PAUSE').exists() else 'OBSERVING',
                       model_hash=model_hash(model),last_candle=closed,minimum_new_samples=MIN_NEW)
                # Align polling near the next 5m close without occupying CPU while waiting.
                delay=min(30,max(2,(int(now//300)+1)*300+2-now))
                await asyncio.sleep(delay)
            except Exception as exc:
                # Retry an incomplete update from its committed parent; epoch checkpoints resume it.
                if state_path.exists():state=read(state_path)
                model.load_state_dict(torch.load(HOME/state['checkpoint'],weights_only=True)['weights'] if state.get('checkpoint') else original)
                processed=None
                notify('ERROR',error=type(exc).__name__+': '+str(exc)[:200])
                await asyncio.sleep(30)


if __name__=='__main__':asyncio.run(run())
