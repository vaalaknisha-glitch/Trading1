r"""Public Bybit research download, isolated from the running TradeGuard service.

Run: .venv\Scripts\python.exe scripts\download_research_data.py
Default: frozen top 40 current USDT perpetuals, trailing three calendar years.
Each rerun repairs missing candle/OI intervals and appends funding history.
"""
from __future__ import annotations

import argparse
import asyncio
import calendar
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

# Standalone script: import only the existing public REST client/normalizers.
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
os.environ.setdefault('POLARS_MAX_THREADS','2')
import polars as pl
from backend.market.rest import BybitRESTClient

UTC=timezone.utc
HOUR=3_600_000
DEFAULT_OUTPUT=ROOT.parent/'_research/data'


@dataclass(frozen=True)
class Spec:
    name:str
    step:int|None
    interval:str|None
    fields:tuple[str,...]
    limit:int


SPECS=(Spec('klines_1h',HOUR,'60',('open','high','low','close','volume','turnover'),1000),
       Spec('klines_15m',HOUR//4,'15',('open','high','low','close','volume','turnover'),1000),
       Spec('funding',None,None,('funding_rate',),200),
       Spec('oi_1h',HOUR,None,('open_interest','single_open_interest'),200))


def iso(ms):return datetime.fromtimestamp(ms/1000,UTC).isoformat() if ms is not None else None
def ceil_grid(t,step):return ((int(t)+step-1)//step)*step
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    temp.replace(path)


def parse_time(value):
    dt=datetime.fromisoformat(value.replace('Z','+00:00'))
    if dt.tzinfo is None:dt=dt.replace(tzinfo=UTC)
    return int(dt.timestamp()*1000)


def years_before(end,years):
    dt=datetime.fromtimestamp(end/1000,UTC)
    year=dt.year-years;day=min(dt.day,calendar.monthrange(year,dt.month)[1])
    return int(dt.replace(year=year,day=day).timestamp()*1000)


def validate_output(output):
    target=output.resolve();protected=(ROOT/'data/multi_market').resolve()
    if target==ROOT or target==protected or protected in target.parents or target in protected.parents:
        raise ValueError('Output must be separate from TradeGuard and data/multi_market')
    return target


def symbol_name(value):
    if not value or any(c in value for c in '/\\:<>"|?*') or value in ('.','..'):
        raise ValueError('Unsafe symbol filename')
    return value


def number(value,*,optional=False):
    if value in (None,'') and optional:return None
    n=float(value)
    if not math.isfinite(n):raise ValueError('Nonfinite market value')
    return n


def empty(spec):
    return pl.DataFrame(schema={'symbol':pl.String,'timestamp':pl.Int64,**{f:pl.Float64 for f in spec.fields}})


def load(path,spec,symbol):
    if not path.exists():return empty(spec)
    frame=pl.read_parquet(path)
    if set(frame.columns)!=set(empty(spec).columns):raise ValueError('Unexpected Parquet schema: '+path.name)
    if frame.height and (frame['symbol']!=symbol).any():raise ValueError('Symbol mismatch: '+path.name)
    return frame.cast(empty(spec).schema).unique('timestamp',keep='last').sort('timestamp')


def save(path,old,rows,spec):
    incoming=pl.DataFrame(rows,schema=empty(spec).schema) if rows else empty(spec)
    merged=pl.concat([old,incoming]).unique('timestamp',keep='last').sort('timestamp')
    temp=path.with_suffix('.parquet.tmp');merged.write_parquet(temp,compression='zstd');temp.replace(path)
    return merged


def missing_ranges(stamps,start,end,step):
    """Return missing grid intervals [left,right), including interior holes."""
    cursor=ceil_grid(start,step);result=[]
    for t in stamps:
        if t<cursor or t>=end:continue
        if t%step:raise ValueError('Off-grid timestamp')
        if t>cursor:result.append((cursor,t))
        cursor=t+step
    if cursor<end:result.append((cursor,end))
    return result


def uncovered(start,end,covered):
    cursor=start;result=[]
    for left,right in sorted(covered):
        if right<=cursor:continue
        if left>=end:break
        if left>cursor:result.append((cursor,min(left,end)))
        cursor=max(cursor,right)
    if cursor<end:result.append((cursor,end))
    return result


def merge_ranges(ranges):
    result=[]
    for a,b in sorted(ranges):
        if result and a<=result[-1][1]:result[-1][1]=max(b,result[-1][1])
        else:result.append([a,b])
    return result


async def universe(client,output,count,refresh=False):
    path=output/'universe.json'
    if path.exists() and not refresh:
        saved=json.loads(path.read_text(encoding='utf8'))
        if len(saved['instruments'])!=count:raise ValueError('Existing universe size differs; use --refresh-universe explicitly')
        return saved['instruments']
    # Preserve launch/funding metadata omitted by the shared Instrument model.
    instruments={};cursor=None;seen=set()
    while True:
        params=dict(category='linear',settleCoin='USDT',limit=1000)
        if cursor:params['cursor']=cursor
        page=await client.request('/v5/market/instruments-info',params)
        for r in page.get('list',[]):
            if r.get('status')=='Trading' and r.get('contractType')=='LinearPerpetual' and r.get('quoteCoin')=='USDT' and r.get('settleCoin')=='USDT':
                instruments[r['symbol']]=r
        cursor=page.get('nextPageCursor')
        if not cursor:break
        if cursor in seen:raise RuntimeError('Instrument cursor repeated')
        seen.add(cursor)
    tickers=(await client.request('/v5/market/tickers',dict(category='linear')))['list']
    ranked=sorted((r for r in tickers if r['symbol'] in instruments),key=lambda r:(-number(r.get('turnover24h') or 0),r['symbol']))
    if len(ranked)<count:raise ValueError('Too few active USDT perpetuals')
    selected=[]
    for rank,ticker in enumerate(ranked[:count],1):
        r=instruments[ticker['symbol']]
        selected.append(dict(symbol=symbol_name(r['symbol']),rank=rank,turnover_24h_usdt=number(ticker['turnover24h']),
            launch_time=int(r.get('launchTime') or 0),funding_interval_minutes=int(r.get('fundingInterval') or 480)))
    atomic_json(path,dict(selected_at=iso(int(time.time()*1000)),criterion='Current 24h turnover in USDT, not historical liquidity',
        survivorship_bias='Current active contracts only; delisted contracts excluded',instruments=selected))
    return selected


async def page_rows(client,symbol,spec,left,right):
    if spec.interval:
        candles=await client.get_klines(symbol,spec.interval,start=left,end=right-1,limit=spec.limit)
        rows=[dict(symbol=symbol,timestamp=int(c.timestamp.timestamp()*1000),
                   **{f:getattr(c,f) for f in spec.fields}) for c in candles]
    else:
        rows=[];cursor=None;seen=set()
        endpoint='/v5/market/open-interest' if spec.step else '/v5/market/funding/history'
        while True:
            params=dict(category='linear',symbol=symbol,startTime=left,endTime=right-1,limit=spec.limit)
            if spec.step:params['intervalTime']='1h'
            if cursor:params['cursor']=cursor
            page=await client.request(endpoint,params)
            for r in page.get('list',[]):
                if spec.step:
                    rows.append(dict(symbol=symbol,timestamp=int(r['timestamp']),open_interest=number(r['openInterest']),
                        single_open_interest=number(r.get('singleOpenInterest'),optional=True)))
                else:rows.append(dict(symbol=symbol,timestamp=int(r['fundingRateTimestamp']),funding_rate=number(r['fundingRate'])))
            cursor=page.get('nextPageCursor') if spec.step else None
            if not cursor:break
            if cursor in seen:raise RuntimeError('Open interest cursor repeated')
            seen.add(cursor)
    for r in rows:
        if not left<=r['timestamp']<right:raise ValueError('Bybit returned a row outside requested bounds')
        if spec.step and r['timestamp']%spec.step:raise ValueError('Bybit returned an off-grid row')
        for f in spec.fields:number(r[f],optional=f in ('turnover','single_open_interest'))
        if spec.interval:
            if min(r[k] for k in ('open','high','low','close'))<=0 or r['volume']<0 or r['low']>min(r['open'],r['close']) or r['high']<max(r['open'],r['close']):
                raise ValueError('Invalid OHLCV')
        if spec.name=='oi_1h' and r['open_interest']<0:raise ValueError('Negative OI')
    return rows


def bounds(spec,instrument,start,end):
    launch=instrument['launch_time']
    if spec.step:
        # Candle containing the listing event may be a valid partial first bar.
        launch=(launch//spec.step)*spec.step if spec.interval else ceil_grid(launch,spec.step)
        left=ceil_grid(max(start,launch),spec.step)
        right=(end//spec.step)*spec.step if spec.interval else end
        return left,right
    return max(start,launch),end


async def download_one(client,output,instrument,spec,start,end,progress=None):
    symbol=instrument['symbol'];path=output/f'{symbol}_{spec.name}.parquet'
    frame=load(path,spec,symbol)
    # Normalize any pre-existing duplicate/unsorted file, even on a cache-only run.
    frame=save(path,frame,[],spec)
    left,right=bounds(spec,instrument,start,end);requests=0
    state_path=output/'_checkpoints'/f'{symbol}_{spec.name}.json'
    state={}
    if state_path.exists():state=json.loads(state_path.read_text(encoding='utf8'))
    if spec.step:
        ranges=missing_ranges(frame['timestamp'].to_list(),left,right,spec.step)
        for a,b in ranges:
            while a<b:
                stop=min(b,a+spec.limit*spec.step)
                rows=await page_rows(client,symbol,spec,a,stop);requests+=1
                frame=save(path,frame,rows,spec)
                if progress:progress(symbol,spec.name,frame.height)
                a=stop
    else:
        # Checkpoints follow atomic Parquet writes. Hash mismatch re-queries safely.
        covered=state.get('covered',[]) if state.get('sha256')==sha(path) else []
        for a,b in uncovered(left,right,covered):
            upper=b
            while upper>a:
                rows=await page_rows(client,symbol,spec,a,upper);requests+=1
                oldest=min((r['timestamp'] for r in rows),default=a)
                if rows and oldest>=upper:raise RuntimeError('Funding pagination made no progress')
                frame=save(path,frame,rows,spec)
                scanned_left=oldest if len(rows)>=spec.limit else a
                covered=merge_ranges(covered+[[scanned_left,upper]])
                atomic_json(state_path,dict(covered=covered,sha256=sha(path)))
                if progress:progress(symbol,spec.name,frame.height)
                upper=scanned_left
    return report_one(frame,instrument,spec,start,end,requests)


def report_one(frame,instrument,spec,start,end,requests=0):
    left,right=bounds(spec,instrument,start,end)
    selected=frame.filter((pl.col('timestamp')>=start)&(pl.col('timestamp')<right))
    stamps=selected['timestamp'].to_list();eligible=[t for t in stamps if t>=left]
    result=dict(symbol=instrument['symbol'],type=spec.name,requested_start=iso(start),requested_end_exclusive=iso(end),
        actual_start=iso(stamps[0]) if stamps else None,actual_last_timestamp=iso(stamps[-1]) if stamps else None,
        rows=len(stamps),stored_rows=frame.height,pages_requested=requests,launch_time=iso(instrument['launch_time']),
        time_unit='milliseconds since Unix epoch, UTC',errors=[])
    if spec.step:
        missing=missing_ranges(eligible,left,right,spec.step)
        expected=max(0,(right-ceil_grid(start,spec.step)+spec.step-1)//spec.step)
        eligible_expected=max(0,(right-left+spec.step-1)//spec.step)
        missing_count=sum((b-a+spec.step-1)//spec.step for a,b in missing)
        result.update(expected_rows=expected,expected_after_listing=eligible_expected,
            unavailable_before_listing=max(0,expected-eligible_expected),missing_rows=missing_count,gap_count=len(missing),
            largest_gap_hours=max((b-a for a,b in missing),default=0)/HOUR,
            coverage_after_listing_pct=100*len(eligible)/eligible_expected if eligible_expected else None,
            gaps=[dict(start=iso(a),end_exclusive=iso(b),rows=(b-a+spec.step-1)//spec.step) for a,b in missing],
            status='COMPLETE_AVAILABLE_PERIOD' if not missing else 'PARTIAL')
    else:
        # Funding cadence changes over time; current fundingInterval is not history.
        threshold=max(8*HOUR,instrument['funding_interval_minutes']*60_000)
        points=[left]+eligible+[right]
        gaps=[dict(after=iso(a),before=iso(b),hours=(b-a)/HOUR) for a,b in zip(points,points[1:]) if b-a>threshold]
        result.update(missing_rows=None,gap_count=len(gaps),largest_gap_hours=max((r['hours'] for r in gaps),default=0),
            gaps=gaps,status='RETRIEVED_VARIABLE_CADENCE' if stamps else 'UNAVAILABLE',
            gap_semantics='Suspected intervals longer than max(8h,current funding interval); exact missing count unknown',
            funding_semantics='Historical settled funding; not historical predicted/current funding')
    return result


def write_report(output,reports,start,end,state):
    ordered=sorted(reports,key=lambda r:(r['symbol'],r['type']))
    atomic_json(output/'report.json',dict(state=state,generated_at=iso(int(time.time()*1000)),
        requested_start=iso(start),requested_end_exclusive=iso(end),datasets=ordered))
    lines=['# Bybit: исследовательская история',f'Период UTC: {iso(start)} → {iso(end)} (правая граница исключена).',
        'Отбор: текущий оборот за 24 часа. Это не исторический состав рынка.',
        'Пропуски свечей/OI считаются после листинга. Funding: число подозрительных длинных интервалов, точное число недостающих выплат неизвестно.',
        '', '| Монета | Тип | Первый → последний timestamp UTC | Строк | Пропуски | До листинга | Статус |', '|---|---|---|---:|---:|---:|---|']
    for r in ordered:
        gap=str(r['missing_rows']) if r['missing_rows'] is not None else f"? ({r['gap_count']} интервалов > порога)"
        lines.append(f"| {r['symbol']} | {r['type']} | {r['actual_start']} → {r['actual_last_timestamp']} | {r['rows']} | {gap} | {r.get('unavailable_before_listing','—')} | {r['status']} |")
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


async def run(args):
    output=validate_output(args.output);output.mkdir(parents=True,exist_ok=True)
    reports=[];last_progress=[0.];started=time.monotonic()
    def progress(symbol,kind,rows):
        if time.monotonic()-last_progress[0]>=30:
            payload=dict(state='DOWNLOADING',completed=len(reports),total=args.top*4,current_symbol=symbol,current_type=kind,
                current_rows=rows,elapsed_seconds=round(time.monotonic()-started),updated_at=iso(int(time.time()*1000)))
            atomic_json(output/'progress.json',payload);print(json.dumps(payload),flush=True);last_progress[0]=time.monotonic()
    async with BybitRESTClient(rate_limit_interval=args.rate_interval,timeout=30,max_retries=5) as client:
        server=await client.request('/v5/market/time',{})
        now=int(server['timeSecond'])*1000
        end=parse_time(args.end) if args.end else (now//(HOUR//4))*(HOUR//4)
        start=parse_time(args.start) if args.start else years_before(end,args.years)
        if not 0<start<end<=now:raise ValueError('Require 0 < start < end <= exchange server time')
        instruments=await universe(client,output,args.top,args.refresh_universe)
        atomic_json(output/'request.json',dict(start=iso(start),end_exclusive=iso(end),years=args.years,
            rate_limit_interval=args.rate_interval,workers=args.workers,source=client.base_url,
            timestamp='UTC milliseconds; candles use open timestamp, funding/OI use event timestamp'))
        semaphore=asyncio.Semaphore(args.workers)
        async def worker(instrument):
            async with semaphore:
                for spec in SPECS:
                    try:r=await download_one(client,output,instrument,spec,start,end,progress)
                    except Exception as exc:
                        path=output/f"{instrument['symbol']}_{spec.name}.parquet"
                        try:cached=load(path,spec,instrument['symbol'])
                        except Exception:cached=empty(spec)
                        r=report_one(cached,instrument,spec,start,end)
                        r['status']='ERROR';r['errors']=[type(exc).__name__+': '+str(exc)[:300]]
                    reports.append(r);write_report(output,reports,start,end,'RUNNING')
                    print(json.dumps({k:r[k] for k in ('symbol','type','rows','missing_rows','status','errors')}),flush=True)
        await asyncio.gather(*(worker(i) for i in instruments))
    state='COMPLETED_WITH_ERRORS' if any(r['errors'] for r in reports) else 'COMPLETED'
    write_report(output,reports,start,end,state)
    atomic_json(output/'progress.json',dict(state=state,completed=len(reports),total=args.top*4,
        elapsed_seconds=round(time.monotonic()-started),updated_at=iso(int(time.time()*1000))))
    print('\nSYMBOL | TYPE | FIRST UTC -> LAST UTC | ROWS | MISSING / SUSPECTED GAPS')
    for r in sorted(reports,key=lambda r:(r['symbol'],r['type'])):
        gaps=r['missing_rows'] if r['missing_rows'] is not None else f"unknown / {r['gap_count']}"
        print(f"{r['symbol']} | {r['type']} | {r['actual_start']} -> {r['actual_last_timestamp']} | {r['rows']} | {gaps}")
    print(json.dumps(dict(state=state,datasets=len(reports),rows=sum(r['rows'] for r in reports),output=str(output))),flush=True)
    return 1 if state=='COMPLETED_WITH_ERRORS' else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--top',type=int,default=40)
    parser.add_argument('--years',type=int,default=3)
    parser.add_argument('--start',help='UTC ISO date/time, overrides --years')
    parser.add_argument('--end',help='UTC ISO date/time; default latest closed 15m boundary')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--rate-interval',type=float,default=.05,help='Shared existing Bybit limiter, seconds/request')
    parser.add_argument('--refresh-universe',action='store_true',help='Explicitly reselect top turnover contracts')
    args=parser.parse_args()
    if not 1<=args.top<=100 or not 1<=args.years<=10 or not 1<=args.workers<=8 or args.rate_interval<.05:
        parser.error('top 1..100, years 1..10, workers 1..8, rate interval >= .05')
    output=validate_output(args.output);output.mkdir(parents=True,exist_ok=True)
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf8',errors='replace')
    # A Windows byte-range lock is released automatically after interruption.
    import msvcrt
    with (output/'download.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise SystemExit('Another downloader is already using this output folder')
        raise SystemExit(asyncio.run(run(args)))


if __name__=='__main__':main()
