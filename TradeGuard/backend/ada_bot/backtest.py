"""Unchanged Policy/Paper on Binance minute OHLC. Explicit execution approximation."""
import argparse
import asyncio
import hashlib
import html
import json
import math
import time
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path

from .core import Config,Paper,Policy
from .feeds import BinanceFeed
from backend.market.models import Candle

ROOT=Path(__file__).resolve().parents[2]/'data/ada_bot/binance_backtests'

def config():return Config(fee_rate=.0005,policy='ADA_LONG_EXPERIMENT_V1_BINANCE')

def aggregate(rows,minutes):
    result={};n=minutes
    for i in range(0,len(rows)-n+1,n):
        group=rows[i:i+n];ts=group[0][0]//1000
        if ts%(n*60) or any(r[0]!=group[0][0]+j*60000 for j,r in enumerate(group)):raise ValueError('GAPPED_AGGREGATION')
        result[ts+n*60]=Candle(symbol='ADAUSDT',interval=str(n),timestamp=group[0][0],
            open=float(group[0][1]),high=max(float(r[2]) for r in group),low=min(float(r[3]) for r in group),
            close=float(group[-1][4]),volume=sum(float(r[5]) for r in group),turnover=sum(float(r[7]) for r in group))
    return result

class ReplayPaper(Paper):
    def save(self):
        # Offline state already lives in RAM; only completed reports are durable.
        # Avoid serializing/checkpointing it four times per historical minute.
        pass
    def record(self,now,kind,body):
        if kind=='OPEN':body['quality']='OHLC_APPROXIMATION'
        super().record(now,kind,body)

def simulate(rows,start,end,lot,spread_bps=2.):
    if not rows or any(r[0]!=rows[0][0]+i*60000 for i,r in enumerate(rows)):
        raise ValueError('MINUTE_GAP')
    if rows[0][0]//1000>start-250*900 or rows[-1][0]//1000+60<end:raise ValueError('INSUFFICIENT_COVERAGE')
    policy=Policy();cfg=config();paper=ReplayPaper(':memory:',cfg)
    grouped={tf:aggregate(rows,int(tf)) for tf in ('5','15')}
    for tf in grouped:policy.feed(tf,[c for t,c in grouped[tf].items() if t<=start],start)
    if not policy.decision(start).get('ready'):raise ValueError('WARMUP_FAILED')
    paper.state['last_bar']=policy.decision(start)['bar']
    checks=actionable=0;equities=[];last_bid=None
    def tick(ts,mid,decision):
        bid=mid*(1-spread_bps/20000);ask=mid*(1+spread_bps/20000)
        paper.tick(ts,bid,ask,decision,lot)
        return bid
    for row in rows:
        ts=row[0]//1000
        if ts<start or ts>=end:continue
        for tf,mapping in grouped.items():
            if ts in mapping:policy.feed(tf,[mapping[ts]],ts)
        d=policy.decision(ts)
        if ts%300==0:
            checks+=1;actionable+=int(bool(d.get('enter')))
        last_bid=tick(ts,float(row[1]),d)
        # No synthetic quotes are features. Low-first path is a fixed execution assumption.
        p=paper.state['position'];low=float(row[3]);high=float(row[2]);close=float(row[4])
        if p and low*(1-spread_bps/20000)<=p['stop']<float(row[1])*(1-spread_bps/20000):
            tick(ts+10,p['stop']/(1-spread_bps/20000),{'ready':False})
        for offset,price in ((20,low),(40,high),(59,close)):
            last_bid=tick(ts+offset,price,{'ready':False})
        pos=paper.state['position']
        equities.append(paper.state['cash']+((last_bid-pos['entry'])*pos['qty']-last_bid*pos['qty']*cfg.fee_rate if pos else 0))
    trades=[dict(timestamp=t,**json.loads(b)) for t,b in paper.db.execute("SELECT ts,body FROM events WHERE kind='CLOSE' ORDER BY id")]
    pnl=[x['pnl'] for x in trades];profits=sum(x for x in pnl if x>0);losses=-sum(x for x in pnl if x<0)
    high=cfg.capital;drawdown=0
    for value in equities:high=max(high,value);drawdown=max(drawdown,high-value)
    result={'start':datetime.fromtimestamp(start,timezone.utc).isoformat(),'end_exclusive':datetime.fromtimestamp(end,timezone.utc).isoformat(),
        'symbol':'ADAUSDT','exchange':'BINANCE_USDT_M','fidelity':'OHLC_APPROXIMATION',
        'config':asdict(cfg),'config_fingerprint':cfg.fingerprint,'decision_snapshots':checks,'actionable':actionable,
        'trades':len(trades),'wins':sum(x>0 for x in pnl),'losses':sum(x<0 for x in pnl),
        'win_rate':sum(x>0 for x in pnl)/len(pnl) if pnl else None,'closed_pnl_usdt':sum(pnl),
        'profit_factor':profits/losses if losses else None,'max_drawdown_usdt':drawdown,
        'final_equity_estimate':paper.summary(last_bid)['equity_estimate'],'open_position':paper.state['position'],
        'spread_bps_assumed':spread_bps,'lot_limits':lot,'funding':'NOT_INCLUDED',
        'limitations':['Исторические bid/ask и двухсекундные тики отсутствуют; спред задан 2 б.п.',
            'Внутри минуты задан путь open → low → high → close; фактический порядок неизвестен.',
            'Funding не включён. Ограничения объёма/цены получены сейчас, а не на историческую дату.',
            'Незакрытая позиция на границе периода не закрывается принудительно.',
            'Это тест неизменённых правил, а не точная копия онлайн-исполнения и не обучение модели.']}
    paper.db.close()
    return result,trades

async def download(start,end,cache):
    rows=[];cache.mkdir(parents=True,exist_ok=True)
    async with BinanceFeed() as feed:
        lot=await feed.instrument()
        for day in range(start-3*86400,end,86400):
            path=cache/(datetime.fromtimestamp(day,timezone.utc).strftime('%Y-%m-%d')+'.json')
            if path.exists():part=json.loads(path.read_text())
            else:
                part=await feed.get('/fapi/v1/klines',{'symbol':'ADAUSDT','interval':'1m','startTime':day*1000,
                    'endTime':(day+86400)*1000-1,'limit':1500})
                await asyncio.sleep(.15)
            if len(part)!=1440 or any(r[0]!=(day+i*60)*1000 for i,r in enumerate(part)):
                raise ValueError('INCOMPLETE_DAY_'+path.stem)
            if any(not all(math.isfinite(float(r[j])) for j in range(1,6)) for r in part):raise ValueError('INVALID_OHLCV')
            if not path.exists():path.write_text(json.dumps(part,separators=(',',':')))
            rows.extend(part)
            completed=(day-(start-3*86400))//86400+1
            if completed%30==0:print(f'Prepared {completed}/{(end-start)//86400+3} days',flush=True)
    return rows,lot

def render_report(result):
    metrics=[('Начало UTC',result['start']),('Конец UTC (не включён)',result['end_exclusive']),
        ('Начальный капитал','$20'),('Закрыто сделок',result['trades']),('Прибыльных',result['wins']),
        ('Убыточных',result['losses']),('Доля прибыльных',f"{result['win_rate']*100:.2f}%" if result['win_rate'] is not None else '—'),
        ('Результат закрытых, USDT',f"{result['closed_pnl_usdt']:.4f}"),
        ('Итог с оценкой открытой позиции, USDT',f"{result['final_equity_estimate']:.4f}"),
        ('Максимальная просадка, USDT',f"{result['max_drawdown_usdt']:.4f}"),
        ('Позиция на конце периода','Осталась открыта' if result['open_position'] else 'Нет')]
    table='<table>'+''.join('<tr><td>'+html.escape(str(k))+'</td><td>'+html.escape(str(v))+'</td></tr>' for k,v in metrics)+'</table>'
    return '<meta charset="utf-8"><title>Binance — исторический тест</title><style>body{background:#101720;color:#eee;font:16px system-ui;max-width:1000px;margin:30px auto}pre{white-space:pre-wrap}td{padding:8px 20px;border-bottom:1px solid #345}</style><h1>Binance ADAUSDT — тест текущих правил</h1><p>OHLC_APPROXIMATION · комиссии и проскальзывание включены · funding не включён</p>'+table+'<h2>Ограничения</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in result['limitations'])+'</ul><details><summary>Полные параметры и технический отчёт</summary><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre></details>'

async def run(days,end=None,root=ROOT):
    began=time.monotonic();end=end or int(time.time()//86400)*86400;start=end-days*86400
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    import msvcrt
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        rows,lot=await download(start,end,root/'cache')
        result,trades=simulate(rows,start,end,lot)
        result['runtime_seconds']=round(time.monotonic()-began,3)
        result['source_sha256']=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
        result['policy_source_sha256']=hashlib.sha256(Path(__file__).with_name('core.py').read_bytes()).hexdigest()
        folder=root/(f'{days}d_'+datetime.fromtimestamp(end,timezone.utc).strftime('%Y%m%d')+'_'+str(time.time_ns()))
        folder.mkdir();(folder/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        (folder/'trades.json').write_text(json.dumps(trades,ensure_ascii=False,indent=2),encoding='utf-8')
        report=render_report(result)
        (folder/'report.html').write_text(report,encoding='utf-8')
        (root/'latest.html').write_text(report,encoding='utf-8')
        (root/'latest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:result[k] for k in ('start','end_exclusive','trades','wins','losses','closed_pnl_usdt','final_equity_estimate','runtime_seconds')},ensure_ascii=False),flush=True)
        return result
    finally:lock.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--days',type=int,choices=[1,7,30,90,365],default=30)
    p.add_argument('--end',help='Exclusive UTC date YYYY-MM-DD, default today 00:00 UTC')
    a=p.parse_args();end=int(datetime.strptime(a.end,'%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()) if a.end else None
    if end and end>int(time.time()//86400)*86400:p.error('Only complete UTC days are supported')
    asyncio.run(run(a.days,end))
