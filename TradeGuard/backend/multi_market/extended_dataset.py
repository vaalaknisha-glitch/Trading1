"""Read-only source import and public local-API capture; isolated research dataset."""
import argparse
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from urllib.parse import quote

import numpy as np
import polars as pl

from .extended_features import (VERSION, EXTRA_NAMES, GROUP_FIELDS, Observation,
                                build, numeric, timestamp)

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_SOURCE=ROOT/'data/multi_market/state.sqlite'
DEFAULT_OUTPUT=ROOT/'data/multi_market/extended_features_v1'


def write_json(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    temp.replace(path)


def readonly(path):
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=10)
    db.execute('PRAGMA query_only=ON')
    return db


def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat() if t is not None else None


class Dataset:
    def __init__(self, source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT):
        self.source=Path(source);self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        if self.source.resolve()==(self.output/'features.sqlite').resolve():
            raise ValueError('Source and destination must differ')
        self.src=readonly(self.source)
        row=self.src.execute('SELECT features FROM samples ORDER BY rowid DESC LIMIT 1').fetchone()
        if not row:raise ValueError('No existing feature schema')
        self.core=list(json.loads(row[0]))
        if not self.core or any(not n.startswith('f_') for n in self.core):raise ValueError('Non-feature core column')
        self.names=self.core+EXTRA_NAMES
        fingerprint=hashlib.sha256((VERSION+json.dumps(self.names)+
            Path(__file__).with_name('extended_features.py').read_text(encoding='utf8')).encode()).hexdigest()
        manifest=dict(version=VERSION,fingerprint=fingerprint,core_features=self.core,
            extra_features=EXTRA_NAMES,feature_count=len(self.names),source=str(self.source.resolve()),
            groups=GROUP_FIELDS,labels='NOT_JOINED: recompute from entry_not_before, never candle close',
            missing='Parquet null; no zero imputation',
            asof='All source data received by available_at; closed candle features reused unchanged',
            row_selection='First LIVE_CAPTURE if present, otherwise first DECISION_LOG; use the selected row actual available_at/entry_not_before, never earlier timing',
            model_state='DATASET_ONLY; active models and trading settings untouched')
        target=self.output/'schema.json'
        if target.exists():
            old=json.loads(target.read_text(encoding='utf8'))
            if old['fingerprint']!=fingerprint or old['source']!=manifest['source']:
                raise ValueError('Frozen dataset schema/source changed; use a new output directory')
            if old!=manifest:write_json(target,manifest)
        else:write_json(target,manifest)
        self.db=sqlite3.connect(self.output/'features.sqlite',timeout=10)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS observations(
                symbol TEXT, candle REAL, available REAL, entry_after REAL, price REAL,
                source TEXT, vector BLOB, quality TEXT, PRIMARY KEY(symbol,candle,source));
            CREATE TABLE IF NOT EXISTS checkpoint(key TEXT PRIMARY KEY,value TEXT);
        ''')
        self.db.commit()
        self.cross={}

    def close(self):self.src.close();self.db.close()

    def get(self,key,default):
        r=self.db.execute('SELECT value FROM checkpoint WHERE key=?',(key,)).fetchone()
        return json.loads(r[0]) if r else default

    def set(self,key,value):
        self.db.execute('INSERT OR REPLACE INTO checkpoint VALUES (?,?)',(key,json.dumps(value)))

    def load_cross(self):
        self.cross={}
        for symbol in ('BTCUSDT','ETHUSDT'):
            rows=self.src.execute('''SELECT d.t,json_extract(d.body,'$.context.observed_at'),s.price,s.features
                FROM decisions d JOIN samples s ON s.symbol=d.symbol AND s.t=d.t WHERE d.symbol=?''',(symbol,))
            observations=[]
            for t,available,price,core in rows:
                try:
                    o=Observation(symbol,t,available,price,json.loads(core),{})
                    o.validate();observations.append(o)
                except (ValueError,TypeError):continue
            observations.sort(key=lambda o:(o.available_at,o.candle_closed_at))
            self.cross[symbol]=([o.available_at for o in observations],observations)

    def asof_cross(self,at):
        result={}
        for symbol,(times,rows) in self.cross.items():
            i=bisect_right(times,at)-1
            if i>=0:result[symbol]=rows[i]
        return result

    def save(self,o,cross=None):
        o.validate()
        snap=build(o,self.asof_cross(o.available_at) if cross is None else cross)
        if set(o.core)!=set(self.core):raise ValueError('Core schema mismatch')
        vector=np.asarray([numeric(o.core[n]) for n in self.core]+list(snap.values.values()),dtype='<f4')
        vector[~np.isfinite(vector)]=np.nan
        before=self.db.total_changes
        self.db.execute('INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?,?,?,?)',
            (o.symbol,o.candle_closed_at,o.available_at,snap.entry_not_before,o.price,o.source,
             vector.tobytes(),json.dumps(snap.quality,allow_nan=False)))
        return self.db.total_changes>before

    def backfill(self,limit=None):
        self.load_cross()
        last=self.get('decision_rowid',0);skips=Counter(self.get('skipped',{}))
        # Project in SQLite: do not copy giant price-by-price flow profiles into Python.
        cursor=self.src.execute('''SELECT d.rowid,d.symbol,d.t,s.price,s.features,
            json_object('observed_at',json_extract(d.body,'$.context.observed_at'),
              'derivatives',json_extract(d.body,'$.context.derivatives'),
              'flow',json_remove(json_extract(d.body,'$.context.flow'),'$.profile'),
              'book',json_extract(d.body,'$.context.book'),
              'patterns',json_extract(d.body,'$.context.patterns'),
              'liquidations',json_extract(d.body,'$.context.liquidations'))
            FROM decisions d LEFT JOIN samples s ON s.symbol=d.symbol AND s.t=d.t
            WHERE d.rowid>? ORDER BY d.rowid LIMIT ?''',(last,limit if limit is not None else -1))
        processed=saved=0
        for rowid,symbol,t,price,core,context in cursor:
            try:
                ctx=json.loads(context)
                if core is None:raise ValueError('Missing core sample')
                o=Observation(symbol,t,ctx.get('observed_at'),price,json.loads(core),ctx)
                saved+=self.save(o)
            except (ValueError,TypeError) as exc:skips[str(exc)[:100]]+=1
            last=rowid;processed+=1
            if processed%500==0:
                self.set('decision_rowid',last);self.set('skipped',dict(skips));self.db.commit()
            if processed%5000==0:print(json.dumps(dict(backfill_processed=processed,saved=saved)),flush=True)
        cursor.close()
        self.set('decision_rowid',last);self.set('skipped',dict(skips));self.db.commit()
        return dict(processed=processed,saved=saved,skipped=dict(skips))

    def export(self):
        rows=self.db.execute('''SELECT symbol,candle,available,entry_after,price,source,vector,quality FROM (
            SELECT *,row_number() OVER(PARTITION BY symbol,candle ORDER BY
                CASE source WHEN 'LIVE_CAPTURE' THEN 0 ELSE 1 END,available,source) AS n
            FROM observations) WHERE n=1 ORDER BY candle,symbol''').fetchall()
        if not rows:return {'rows':0}
        matrix=np.vstack([np.frombuffer(r[6],dtype='<f4') for r in rows])
        columns={name:[r[i] for r in rows] for i,name in enumerate(
            ('symbol','candle_closed_at','available_at','entry_not_before','close','source'))}
        for size,label in ((300,'5m'),(900,'15m'),(3600,'1h')):
            columns[f'closed_{label}_through']=[r[1]//size*size for r in rows]
        columns['quality']=[r[7] for r in rows]
        frame=pl.DataFrame(columns).hstack([pl.Series(n,matrix[:,j],nan_to_null=True) for j,n in enumerate(self.names)])
        temp=self.output/'dataset.tmp.parquet';frame.write_parquet(temp,compression='zstd')
        temp.replace(self.output/'dataset.parquet')
        states={g:Counter() for g in GROUP_FIELDS}
        for r in rows:
            for g,q in json.loads(r[7]).items():states[g][q['state']]+=1
        coverage={n:round(float(np.isfinite(matrix[:,j]).mean())*100,4) for j,n in enumerate(self.names)}
        report=dict(version=VERSION,rows=len(rows),symbols=sorted(set(r[0] for r in rows)),
            range_utc=[utc(rows[0][1]),utc(rows[-1][1])],feature_count=len(self.names),
            core_count=len(self.core),extra_count=len(EXTRA_NAMES),nonmissing_pct=coverage,
            group_states={g:dict(c) for g,c in states.items()},skipped=self.get('skipped',{}),
            raw_observations=self.db.execute('SELECT count(*) FROM observations').fetchone()[0],
            selected_sources=dict(Counter(r[5] for r in rows)),
            dataset_sha256=hashlib.sha256((self.output/'dataset.parquet').read_bytes()).hexdigest(),
            generated_at_utc=utc(time.time()),labels_joined=False,
            limitations=['Observation log coverage only, not reconstructed historical book/liquidations',
                'Gapped cumulative CVD excluded; complete recent delta windows may remain usable',
                'Book sampled snapshots, no wall persistence; partial depth windows excluded',
                'Liquidations sampled; legacy zero without observation readiness remains null',
                'Derivative pattern detectors were not supplied with derivative inputs',
                'No model trained, evaluated or deployed using this dataset'])
        write_json(self.output/'coverage.json',report)
        lines=['# Расширенный набор признаков',f"Строк: {len(rows)}. Признаков: {len(self.names)} ({len(self.core)} + {len(EXTRA_NAMES)}).",
            f"Период UTC: {' → '.join(report['range_utc'])}.",
            'Собраны данные для следующей модели. Активная модель пока использует прежние признаки.',
            'Будущие результаты сюда не добавлены: отсчёт новой цели должен начинаться не раньше entry_not_before.',
            '', '| Группа | Хотя бы один доступный признак, % |', '|---|---:|']
        for group in GROUP_FIELDS:
            indices=[j for j,n in enumerate(self.names) if n.startswith('e_'+group+'_')]
            lines.append(f"| {group} | {np.isfinite(matrix[:,indices]).any(axis=1).mean()*100:.2f} |")
        lines+=['','Подробное покрытие каждого столбца и ограничения: coverage.json.','Схема и значения полей: schema.json.']
        (self.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        return {k:report[k] for k in ('rows','range_utc','feature_count','dataset_sha256')}


def live_observation(payload,received):
    t=payload['t'];core=payload['features'];price=payload['price']
    for interval,frame in (payload.get('frames') or {}).items():
        stamp=timestamp(frame.get('timestamp'))
        if stamp is not None and stamp+int(interval)*60>t:
            raise ValueError('Unclosed timeframe supplied')
    flow=dict(payload.get('flow') or {});profile=flow.pop('profile',[])
    if flow.get('profile_method')=='TRADE_BASED' and flow.get('delta_quality')=='OBSERVED_WINDOW' and profile:
        levels=[(numeric(r.get('price')),numeric(r.get('volume'))) for r in profile]
        levels=[(p,v) for p,v in levels if p is not None and v is not None and p>0 and v>0]
        total=sum(v for p,v in levels);atr=(numeric(core.get('f_5m_atr_fraction')) or 0)*price
        if total and atr>0:
            poc,largest=max(levels,key=lambda r:r[1])
            flow['volume_5m']=total
            flow['profile_summary']=dict(profile_vwap_distance_atr=(price-sum(p*v for p,v in levels)/total)/atr,
                profile_poc_distance_atr=(price-poc)/atr,profile_largest_bin_fraction=largest/total)
    ctx={k:payload.get(k) for k in ('derivatives','book','patterns','liquidations')}
    ctx.update(flow=flow,observed_at=received)
    return Observation(payload['symbol'],t,received,price,core,ctx,'LIVE_CAPTURE')


def capture(dataset,client):
    before=time.monotonic();status=client.get('/api/status');status.raise_for_status();status=status.json()
    # Use service's exchange-synchronized clock and elapsed time; conservative receipt.
    origin=status['now'];references=dataset.asof_cross(origin);saved=0;errors=Counter()
    markets=sorted(status['markets'],key=lambda m:(m['symbol'] not in ('BTCUSDT','ETHUSDT'),m['symbol']))
    for market in markets:
        symbol=market['symbol'];closed=market.get('t')
        if closed is None or not 0<=origin-closed<=90:continue
        existing=dataset.db.execute("SELECT 1 FROM observations WHERE symbol=? AND candle=? AND source='LIVE_CAPTURE'",(symbol,closed)).fetchone()
        if existing:continue
        try:
            response=client.get('/api/market/'+quote(symbol,safe=''));response.raise_for_status()
            o=live_observation(response.json(),origin+time.monotonic()-before)
            o.validate()
            saved+=dataset.save(o,references)
            if symbol in ('BTCUSDT','ETHUSDT'):references[symbol]=o
        except (ValueError,KeyError,TypeError) as exc:errors[type(exc).__name__+': '+str(exc)[:100]]+=1
    dataset.db.commit()
    return dict(saved=saved,errors=dict(errors))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    # OS lock is released on crash, so resumption needs no stale-lock deletion.
    import msvcrt
    with (args.output/'collector.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        dataset=Dataset(args.source,args.output)
        try:
            started=time.monotonic()
            print(json.dumps(dataset.backfill(args.limit)),flush=True)
            print(json.dumps(dataset.export()),flush=True)
            if not args.follow:return
            import httpx
            with httpx.Client(base_url='http://127.0.0.1:8780',timeout=15,trust_env=False) as client:
                last_export=time.monotonic()
                while True:
                    try:
                        result=capture(dataset,client)
                        write_json(args.output/'collector.json',dict(state='COLLECTING',updated_at_utc=utc(time.time()),
                            uptime_seconds=time.monotonic()-started,**result))
                        if time.monotonic()-last_export>300:
                            dataset.backfill();dataset.export();last_export=time.monotonic()
                    except Exception as exc:
                        write_json(args.output/'collector.json',dict(state='RETRYING',updated_at_utc=utc(time.time()),
                            error=type(exc).__name__+': '+str(exc)[:160]))
                    time.sleep(20)
        finally:dataset.close()


if __name__=='__main__':main()
