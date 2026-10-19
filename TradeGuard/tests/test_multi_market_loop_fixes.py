import asyncio
import json
import time
from concurrent.futures import Executor,ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace
import numpy as np
import pytest
from backend.multi_market import feeds as feeds_module
from backend.multi_market import service as module
from backend.multi_market.config import Settings
from backend.multi_market.feeds import Feeds
from backend.multi_market.paper import Paper
from backend.multi_market.service import Service,background_count
from backend.multi_market.store import Store

class StopLoop(Exception):pass
async def end_loop(*args):raise StopLoop()

@pytest.fixture
def store(tmp_path):
    s=Store(tmp_path/'test.sqlite');yield s;s.db.close()

def bare(store,now,markets,quotes):
    s=Service.__new__(Service);s.store=store;s.settings=Settings(entry_probability=.45,exploration_fraction=0)
    s.paper=Paper(store,s.settings);s.experience=None;s.policy=SimpleNamespace(bundle=None,predict=lambda *a:None)
    s.feed=SimpleNamespace(now=lambda:now,quotes=quotes);s.markets=markets;return s

def market(t,**extra):
    return {**dict(symbol='Y',t=t,price=100,atr=1,features={'f_x':1},feature_missing=0,entry_pending=True,
        prediction=dict(long=.46,short=.44,neutral=.1)),**extra}

def test_execution_loop_survives_market_error_and_reports_degraded(store,monkeypatch):
    monkeypatch.setattr(asyncio,'sleep',end_loop);now=100001
    q=dict(bid=100,ask=100,t=now,received=now)
    broken=dict(symbol='X',t=100000,entry_pending=True,prediction=dict(long=.5,short=.4))  # no features: KeyError
    s=bare(store,now,{'X':broken,'Y':market(100000)},{'X':q,'Y':q})
    with pytest.raises(StopLoop):asyncio.run(s.execution())
    assert s.paper.positions['Y']['side']=='LONG'  # the other market is still traded
    assert s.loops['execution']['state']=='DEGRADED' and 'X: KeyError' in s.loops['execution']['last_error']
    assert s.last_execution_tick==now and store.db.execute("SELECT count(*) FROM events WHERE kind='LOOP_ERROR'").fetchone()[0]==1
    broken['entry_pending']=True
    with pytest.raises(StopLoop):asyncio.run(s.execution())  # same error again: no second event
    assert store.db.execute("SELECT count(*) FROM events WHERE kind='LOOP_ERROR'").fetchone()[0]==1
    del s.markets['X']
    with pytest.raises(StopLoop):asyncio.run(s.execution())
    assert s.loops['execution']['state']=='RUNNING' and s.loops['execution']['errors']==2

class Router:
    def __init__(self,error=None):self.enabled=False;self.error=None;self.seen=[];self.fail=error
    def decide(self,features,p,price,now,atr,research=True):
        self.seen.append(p['quality'])
        if self.fail:self.error=self.fail
        return None

@pytest.mark.parametrize('fail',[None,'ValueError: broken model'])
def test_paper_exit_model_decides_after_gap_and_errors_are_counted(store,monkeypatch,fail):
    monkeypatch.setattr(asyncio,'sleep',end_loop);now=100001
    s=bare(store,now,{'Y':market(100000,entry_pending=False)},{'Y':dict(bid=100,ask=100,t=now,received=now)})
    s.exit_policy=SimpleNamespace(bundle=None);s.paper_exit_policy=router=Router(fail)
    assert s.paper.open('Y','LONG',100,100,1,now-600,{})
    s.paper.positions['Y'].update(quality='GAPPED',last_quote=now-1)  # an earlier quote gap stays on the trade record
    with pytest.raises(StopLoop):asyncio.run(s.execution())
    assert router.seen==['OBSERVED_QUOTES'],getattr(s,'loops',None)
    assert s.paper.positions['Y']['quality']=='GAPPED'
    errors=getattr(s,'exit_decide_errors',dict(count=0))
    assert errors['count']==(1 if fail else 0) and (not fail or errors['last_error']==fail and errors['last_symbol']=='Y')

def test_replay_skips_partial_first_minute_before_last_quote(store):
    p=Paper(store,Settings(slippage=0,fee=0));T=60_000_000
    p.positions['X']=dict(symbol='X',side='LONG',entry=100,qty=1,opened=T-3600,stop=100.,initial_stop=96,target=108,best=104,atr=2,
        quality='OBSERVED_QUOTES',last_quote=T+40,unrealized=0)
    # The stop was raised to breakeven at T+40 (price 104); minute T opened at 99.5 before that and touched 99.
    bars=[(T,99.5,104.2,99.,104.),(T+60,104,104.5,103.5,104.1),(T+120,104.1,104.3,103.9,104.2)]
    assert p.replay_gap('X',bars,T+150)=={} and p.positions['X']['last_quote']==T+150
    p.positions['X']['last_quote']=T+40
    assert p.replay_gap('X',bars[:1]+[(T+60,104,104.5,99.5,100)],T+100)['reason']=='STOP'  # a full later minute still fills

def test_pause_counts_only_initial_stop_losses(store):
    p=Paper(store,Settings())
    for stop,pnl in [(98,-2),(98.0000001,-2.1),(100,-.11),(101,1),(98,-.5)]:
        body=dict(pnl=pnl,reason='STOP',stop=stop,initial_stop=98)
        with store.db:store.db.execute('INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',('X',1000,1001,json.dumps(body)))
    assert p.losing_stops_since('X',0)==3  # breakeven (fees) and trailing stops do not count

def test_broken_process_pool_is_rebuilt_once(store,monkeypatch):
    class Broken(Executor):
        def submit(self,*a,**k):raise BrokenProcessPool('worker died')
    monkeypatch.setattr(module,'ProcessPoolExecutor',lambda **k:ThreadPoolExecutor(1))
    monkeypatch.setattr(module,'analyze',lambda symbol,minutes:dict(symbol=symbol,t=1.))
    s=Service.__new__(Service);s.store=store;s.pool=Broken();s.compute_limit=asyncio.Semaphore(1);s.analysis_seconds={}
    async def history(symbol):return np.zeros((0,8))
    s.feed=SimpleNamespace(now=lambda:1000.,history=history);s.markets={'X':dict(symbol='X',state='INITIALIZING')};s.predict=lambda snap:None
    asyncio.run(s.calculate('X'))
    assert s.markets['X'].get('state')!='ERROR' and s.markets['X']['t']==1. and s.pool_rebuilds==1
    assert isinstance(s.pool,ThreadPoolExecutor) and store.db.execute("SELECT count(*) FROM events WHERE kind='ANALYSIS_POOL_REBUILT'").fetchone()[0]==1
    s.pool.shutdown()

def test_liquidations_pruned_on_message(store):
    f=Feeds(store);now=f.now()
    for t in (now-7200,now-4000,now-10):
        f.message(dict(e='forceOrder',o=dict(s='T',S='SELL',T=t*1000,ap='1',z='1')))
    assert [round(e['t']) for e in f.liquidations['T']['events']]==[round(now-10)]

def kline(t):
    return [t*1000,'1','1','1','1','1',t*1000+59999,'1',1,'1','1','0']

def test_forming_minute_is_not_cached_and_missing_minute_is_refetched(store,monkeypatch,tmp_path):
    monkeypatch.setattr(feeds_module,'HOME',tmp_path)
    f=Feeds(store);end=1_000_020*60;f.now=lambda:end+1  # 1 s after the boundary: the last minute may still be forming
    assert len(f.closed_klines([kline(end-60)],end))==0
    f.now=lambda:end+5;assert len(f.closed_klines([kline(end-60)],end))==1
    start=(end-16*86400)//3600*3600;hole=end-600;calls=[]
    async def get(path,**params):
        a,b=params['startTime']//1000,(params['endTime']+1)//1000;calls.append((a,b))
        rows=[kline(t) for t in range(a,b,60)][:params['limit']]
        return rows if (a,b)==(hole,hole+60) else [r for r in rows if r[0]!=hole*1000]
    f.get=get
    data=asyncio.run(f.history('X'))
    assert data[0,0]==start and data[-1,0]==end-60 and (np.diff(data[:,0])==60).all() and calls[-1]==(hole,hole+60)
    async def never(path,**params):
        a,b=params['startTime']//1000,(params['endTime']+1)//1000
        return [r for r in [kline(t) for t in range(a,b,60)][:params['limit']] if r[0]!=hole*1000]
    (tmp_path/'candles'/'X.npy').unlink();f.get=never
    assert asyncio.run(f.history('X'))[0,0]==hole+60  # still missing after one refetch: cut as before

def test_background_count_never_counts_on_caller(tmp_path):
    s=Store(tmp_path/'s.sqlite');s.event('A',{})
    c=background_count(s,'SELECT count(*) FROM events')
    assert c.get() in ((None,None),(1,))
    for _ in range(100):
        if c.get()==(1,):break
        time.sleep(.02)
    assert c.get()==(1,);s.db.close()

def test_classifier_retrain_attempt_recorded_and_throttled(store,monkeypatch,tmp_path):
    import subprocess
    monkeypatch.setattr(asyncio,'sleep',end_loop);monkeypatch.setattr(module,'HOME',tmp_path)
    (tmp_path/'m').write_text('x');monkeypatch.setattr(module,'MODEL',tmp_path/'m');monkeypatch.setattr(module,'ACTION_MODEL',tmp_path/'m')
    launched=[]
    class Proc:
        def __init__(self,args,**k):launched.append(args)
        def poll(self):return 1  # crashed at once
    monkeypatch.setattr(subprocess,'Popen',Proc)
    with store.db:store.db.executemany('INSERT INTO samples VALUES (?,?,1,1,?,1)',[('X',i,'{}') for i in range(1000)])
    s=Service.__new__(Service);s.store=store;s.experience=None;s.paper_exit_policy=SimpleNamespace(enabled=False)
    s.exit_experience=SimpleNamespace(status=lambda:{'usable':0});s.action_process=s.training_process=s.exit_process=None
    s.last_action_attempt=s.last_exit_attempt=time.time()
    with pytest.raises(StopLoop):asyncio.run(s.learning())
    assert len(launched)==1 and store.get('last_training_attempt')['rows']==1000 and store.get('last_training_rows') is None
    with store.db:store.db.executemany('INSERT INTO samples VALUES (?,?,1,1,?,1)',[('Y',i,'{}') for i in range(1000)])
    with pytest.raises(StopLoop):asyncio.run(s.learning())
    assert len(launched)==1 and s.loops['learning']['state']=='RUNNING'  # 1000 new rows, but under 6 h since the attempt

def test_health_check_flags_stuck_or_degraded_scanner(monkeypatch):
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('health_check',Path(__file__).resolve().parents[1]/'scripts'/'health_check.py')
    hc=importlib.util.module_from_spec(spec);spec.loader.exec_module(hc)
    monkeypatch.setattr(hc,'port_open',lambda port:True)
    for st,bad in [(dict(state='RUNNING',now=1000,last_execution_tick=990),False),(dict(state='RUNNING',now=1000,last_execution_tick=900),True),
                   (dict(state='DEGRADED',error='execution: X: KeyError',now=1000,last_execution_tick=999),True)]:
        monkeypatch.setattr(hc,'scanner_status',lambda st=st:st)
        h=hc.check();assert any(p.startswith('сканер') for p in h['problems'])==bad,h
