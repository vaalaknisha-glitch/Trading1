"""Observe fresh expanded snapshots and log LightGBM forecasts; no order access."""
import argparse
import json
from pathlib import Path
import sqlite3
import time

import httpx
import joblib
import numpy as np

from .extended_dataset import DEFAULT_OUTPUT as DATASET, readonly, utc, write_json
from .lightgbm_forecast import OUTPUT, predict_snapshot, sha_bytes


def load(run):
    if not (run/'report.json').exists():raise ValueError('Complete offline evaluation first')
    selection=json.loads((run/'selection.json').read_text(encoding='utf8'))
    selected={}
    for side in ('LONG','SHORT'):
        keys=[k for k in selection['models'] if k.startswith(side+'_LGBM_')]
        key=min(keys,key=lambda k:(selection['models'][k]['selection']['rmse'],k))
        path=run/f'{key}.joblib'
        if sha_bytes(path.read_bytes())!=selection['models'][key]['sha256']:raise ValueError('Frozen model changed')
        selected[side]=(key,joblib.load(path))
    return selected


def collect(source,log,models,now):
    names=next(iter(models.values()))[1]['names']
    # Capture first live observation where available; never splice later fields.
    rows=source.execute('''SELECT symbol,candle,available,entry_after,price,vector FROM (
        SELECT *,row_number() OVER(PARTITION BY symbol,candle ORDER BY
            CASE source WHEN 'LIVE_CAPTURE' THEN 0 ELSE 1 END,available) AS n
        FROM observations WHERE available>=? AND available<=?) WHERE n=1''',(now-90,now)).fetchall()
    written=0;latest=[]
    for symbol,candle,available,entry,price,blob in rows:
        # Wait for the next fresh snapshot if its modelled entry time has passed.
        if entry<now:continue
        vector=np.frombuffer(blob,dtype='<f4')
        if len(vector)!=len(names):raise ValueError('Expanded vector schema mismatch')
        values=dict(zip(names,vector.tolist()));predictions={}
        for side,(key,bundle) in models.items():
            predictions[side]=dict(model=key,**predict_snapshot(bundle,
                {n:v for n,v in values.items() if n.startswith('f_')},
                {n:v for n,v in values.items() if n.startswith('e_')},available_at=available,now=now))
        body=dict(symbol=symbol,candle_closed_at=candle,available_at=available,
            forecast_for_entry_at=entry,forecast_end_at=entry+3600,reference_close=price,
            recorded_at=now,forecasts=predictions,status='RESEARCH_ONLY_NOT_AN_ORDER')
        before=log.total_changes
        log.execute('INSERT OR IGNORE INTO forecasts VALUES (?,?,?,?)',(symbol,candle,now,json.dumps(body,allow_nan=False)))
        written+=log.total_changes>before
        latest.append(body)
    log.commit()
    return dict(written=written,fresh_forecasts=latest,total_logged=log.execute('SELECT count(*) FROM forecasts').fetchone()[0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUTPUT/'initial')
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args();models=load(args.run)
    schema=json.loads((DATASET/'schema.json').read_text(encoding='utf8'))
    if next(iter(models.values()))[1]['names']!=schema['core_features']+schema['extra_features']:
        raise ValueError('Expanded feature schema changed')
    import msvcrt
    with (args.run/'shadow.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        source=readonly(DATASET/'features.sqlite')
        log=sqlite3.connect(args.run/'shadow.sqlite')
        log.execute('PRAGMA journal_mode=WAL')
        log.execute('CREATE TABLE IF NOT EXISTS forecasts(symbol TEXT,candle REAL,recorded REAL,body TEXT,PRIMARY KEY(symbol,candle))')
        log.commit()
        try:
            with httpx.Client(base_url='http://127.0.0.1:8780',timeout=10,trust_env=False) as client:
                while True:
                    try:
                        response=client.get('/api/status');response.raise_for_status();status=response.json()
                        result=collect(source,log,models,status['now'])
                        write_json(args.run/'shadow.json',dict(state='OBSERVING' if result['fresh_forecasts'] else 'WAITING_FRESH_SNAPSHOT',
                            updated_at_utc=utc(time.time()),selected={s:k for s,(k,b) in models.items()},**result))
                        if result['written']:print(json.dumps(dict(written=result['written'],total=result['total_logged'])),flush=True)
                    except Exception as exc:
                        write_json(args.run/'shadow.json',dict(state='RETRYING',updated_at_utc=utc(time.time()),error=type(exc).__name__+': '+str(exc)[:160]))
                        if not args.follow:raise
                    if not args.follow:break
                    time.sleep(10)
        finally:source.close();log.close()


if __name__=='__main__':main()
