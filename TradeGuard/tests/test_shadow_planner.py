from datetime import timedelta
from types import SimpleNamespace
import time
import httpx
import pytest
from fastapi import FastAPI
from backend.market.models import Candle
from backend.patterns.engine import PatternEngine
from backend.patterns.config import Phase5Config
from backend.patterns.models import HardGateResult
from backend.structure.models import Zone, Swing, ProfileSummary, StructureEvent, LiquidityLevel
from backend.shadow.recorder import ShadowRecorder, ShadowConfig
from backend.shadow.planner import ShadowPlanner, build_plan
from backend.shadow.simulator import ShadowSimulator
from backend.api.shadow import router
from backend.scoring.scores import opposing_levels, nearest_opposing, directional_geometry
from test_shadow import decision, NOW


@pytest.fixture
def context(tmp_path):
    rec=ShadowRecorder(tmp_path/'shadow.sqlite',ShadowConfig(enabled=True,simulator_enabled=True))
    d=decision(invalidation_level=95)
    s=rec.observe(d,source='SHADOW_WATCHER')
    engine=PatternEngine()
    engine.update(Candle(symbol='BTCUSDT',interval='5',timestamp=NOW-timedelta(minutes=5),
                        open=100,high=101,low=99,close=100,volume=100))
    f=engine.history[-1]
    f=f.model_copy(update={'market':f.market.model_copy(update={'volume_profile':ProfileSummary()})})
    return rec,s,d,f


def market_frame(f, **changes):
    return f.model_copy(update={'market':f.market.model_copy(update={
        'structure':f.market.structure.model_copy(update=changes)})})


def zone(f,low,high,role='SUPPORT',**changes):
    values=dict(id=f'{role}:{low}',lower_bound=low,upper_bound=high,center=(low+high)/2,
        touches=2,first_seen=f.candle.timestamp,last_seen=f.candle.timestamp,role=role,strength=2)
    values.update(changes)
    return Zone(**values)


def run(s,d,f,**kwargs):return build_plan(s,d,f,Phase5Config(**kwargs))


@pytest.mark.parametrize('state',['NO_ENTRY','SKIP','WAIT_FOR_CONFIRMATION','WAIT_FOR_RETEST','WATCH'])
def test_nonactionable(context,state):
    _,s,d,f=context
    assert run(s,d.model_copy(update={'opportunity_state':state}),f) is None


@pytest.mark.parametrize('effect',['SKIP','WAIT','NO_ENTRY'])
def test_gate_never_overridden(context,effect):
    _,s,d,f=context
    blocked=d.model_copy(update={'hard_gates':(HardGateResult(code='POOR_RR_GEOMETRY',effect=effect,reason='blocked'),)})
    assert run(s,blocked,f) is None


def test_explicit_geometry_and_immutability(context):
    _,s,d,f=context
    s=s.model_copy(update={'entry_price':100,'stop':94,'take_profit_levels':(115,)})
    before=(s.model_dump_json(),d.model_dump_json(),f.model_dump_json())
    p=run(s,d,f)
    assert (p.entry_price,p.stop_price,p.tp1,p.rr_tp1)==(100,94,115,2.5)
    assert p.geometry_quality=='VALID' and p.entry_source=='EXPLICIT_ENTRY'
    assert before==(s.model_dump_json(),d.model_dump_json(),f.model_dump_json())
    assert run(s,d,f)==p


@pytest.mark.parametrize('short',[False,True])
def test_retest_protected_and_simulator(context,short):
    rec,s,d,f=context
    direction='BEARISH' if short else 'BULLISH'
    pattern=d.detected_patterns[0].model_copy(update={'direction':direction,'important_levels':(100,)})
    d=d.model_copy(update={'direction':direction,'invalidation_level':None,'detected_patterns':(pattern,)})
    s=s.model_copy(update={'direction':'SHORT' if short else 'LONG','structural_invalidation':None})
    protected=Swing(id='protected',side='HIGH' if short else 'LOW',price=105 if short else 95,
        pivot_timestamp=f.candle.timestamp,confirmation_timestamp=f.candle.timestamp,
        strength=3,pivot_left=3,pivot_right=3)
    f=market_frame(f,**{'protected_high' if short else 'protected_low':protected,
        'resistance_zones' if short else 'support_zones':(zone(f,99,101,'RESISTANCE' if short else 'SUPPORT'),),
        'support_zones' if short else 'resistance_zones':(zone(f,79,80,'SUPPORT') if short else zone(f,120,121,'RESISTANCE'),)})
    p=run(s,d,f)
    assert p.entry_type=='RETEST' and p.entry_price is None
    assert (p.entry_zone_low,p.entry_zone_high)==(99,101)
    assert p.stop_price==(105 if short else 95)
    assert p.invalidation_source.startswith('PROTECTED_')
    assert p.tp1==(80 if short else 120)
    assert p.risk_per_unit==6 and p.reward_to_tp1==19 and p.rr_tp1==19/6
    sim=ShadowSimulator(rec,now=s.created_at-timedelta(seconds=1))
    position=sim.accept(s,now=s.created_at,plan=p)
    assert position.status=='OPEN' and position.actual_virtual_entry==100 and position.risk_per_unit==5
    assert sim.accept(s,now=s.created_at,plan=p) is None
    sim.observe_price(s.symbol,p.tp1,s.created_at+timedelta(seconds=1))
    assert sim.positions()[0].exit_reason=='TP1'


def test_explicit_zone_pending(context):
    rec,s,d,f=context
    s=s.model_copy(update={'entry_zone':(97,98),'take_profit_levels':(110,)})
    p=run(s,d,f)
    assert p.entry_type=='ZONE' and (p.entry_zone_low,p.entry_zone_high)==s.entry_zone
    sim=ShadowSimulator(rec,now=s.created_at-timedelta(seconds=1))
    assert sim.accept(s,now=s.created_at,plan=p).status=='PENDING_ENTRY'
    sim.observe_price(s.symbol,97.5,s.created_at+timedelta(seconds=1))
    assert sim.positions()[0].actual_virtual_entry==97.5


def test_nearest_target_shared_logic_and_wrong_side(context):
    _,s,d,f=context
    f=market_frame(f,resistance_zones=(zone(f,130,131,'RESISTANCE'),zone(f,112,113,'RESISTANCE'),zone(f,90,91,'RESISTANCE')),
        previous_day_high=110,liquidity_levels=(LiquidityLevel(id='high',type='EQH',side='HIGH',price=108,known_since=f.candle.timestamp),))
    assert nearest_opposing(opposing_levels(f.market,1),100,1)[0]==110
    assert directional_geometry(100,95,110,1)==(5,10,2)
    assert run(s,d,f).tp1==108
    assert run(s,d,f).tp1_source=='LIQUIDITY_LEVEL:high'
    f=market_frame(f,resistance_zones=(zone(f,90,91,'RESISTANCE'),),previous_day_high=None,liquidity_levels=())
    p=run(s,d,f)
    assert p.tp1 is None and p.geometry_quality=='INCOMPLETE'


@pytest.mark.parametrize('short',[False,True])
@pytest.mark.parametrize('wrong',['stop','target'])
def test_wrong_direction_geometry(context,short,wrong):
    _,s,d,f=context
    direction='BEARISH' if short else 'BULLISH'
    d=d.model_copy(update={'direction':direction,'detected_patterns':(d.detected_patterns[0].model_copy(update={'direction':direction}),)})
    s=s.model_copy(update={'direction':'SHORT' if short else 'LONG','entry_price':100,
        'stop':(95 if short else 105) if wrong=='stop' else (105 if short else 95),
        'take_profit_levels':((110 if short else 90) if wrong=='target' else (80 if short else 120),)})
    p=run(s,d,f)
    assert p.geometry_quality=='INVALID' and p.rr_tp1 is None


@pytest.mark.parametrize('missing',['stop','target','both'])
def test_missing_no_invented_levels(context,missing):
    rec,s,d,f=context
    s=s.model_copy(update={'structural_invalidation':None if missing!='target' else 95,
        'take_profit_levels':None if missing!='stop' else (110,)})
    p=run(s,d,f)
    assert p.geometry_quality=='INCOMPLETE'
    if missing!='target':assert p.stop_price is None
    if missing!='stop':assert p.tp1 is None
    assert p.rr_tp1 is None
    sim=ShadowSimulator(rec,now=s.created_at-timedelta(seconds=1))
    assert sim.accept(s,now=s.created_at,plan=p) is None


def test_existing_rr_threshold(context):
    _,s,d,f=context
    s=s.model_copy(update={'take_profit_levels':(106,)})
    assert run(s,d,f).reasons==('POOR_RR_GEOMETRY',)
    assert run(s,d,f,min_rr=1).geometry_quality=='VALID'


def test_zone_rr_uses_worst_fill(context):
    _,s,d,f=context
    s=s.model_copy(update={'entry_zone':(96,102),'take_profit_levels':(110,)})
    p=run(s,d,f)
    assert p.risk_per_unit==7 and p.rr_tp1==8/7
    assert p.geometry_quality=='INVALID'  # Midpoint would incorrectly pass.


@pytest.mark.parametrize('entry_state',['NO_ENTRY','POOR','LATE','CHASE'])
def test_no_reference_fallback_for_unactionable_entry(context,entry_state):
    _,s,d,f=context
    s=s.model_copy(update={'entry_state':entry_state})
    d=d.model_copy(update={'entry_state':entry_state})
    assert run(s,d,f) is None


def test_explicit_decision_geometry(context):
    _,s,d,f=context
    d=d.model_copy(update={'geometry':{'price':100,'entry_price':99}})
    f=market_frame(f,previous_day_high=110)
    assert run(s,d,f).entry_price==99
    d=d.model_copy(update={'geometry':{'price':100,'entry_zone_low':97,'entry_zone_high':98}})
    p=run(s,d,f)
    assert p.entry_type=='ZONE' and (p.entry_zone_low,p.entry_zone_high)==(97,98)


@pytest.mark.parametrize('side',[1,-1])
def test_entry_engine_geometry_regression(context,side):
    from backend.scoring.scores import entry_score
    _,_,d,f=context
    market=market_frame(f,previous_day_high=110,previous_day_low=90).market
    frame=SimpleNamespace(candle=SimpleNamespace(close=100),market=market,
        indicators=SimpleNamespace(volatility=SimpleNamespace(atr=5),trend=SimpleNamespace(ema_20=100)),
        flow=SimpleNamespace(book=SimpleNamespace(spread_percent=0)))
    pattern=d.detected_patterns[0].model_copy(update={'invalidation_level':100-side*5,
        'direction':'BULLISH' if side==1 else 'BEARISH'})
    value,state,geometry,_=entry_score(frame,pattern,d.data_quality,Phase5Config())
    assert value==100 and state=='GOOD'
    assert geometry['target']==100+side*10 and geometry['reward_risk']==2 and geometry['risk_atr']==1


@pytest.mark.parametrize('kind',['future_zone','broken_zone','future_swing','unconfirmed_swing','future_frame','unconfirmed_candle'])
def test_no_future_or_unconfirmed_geometry(context,kind):
    _,s,d,f=context
    s=s.model_copy(update={'structural_invalidation':None})
    protected=Swing(id='p',side='LOW',price=95,pivot_timestamp=f.candle.timestamp,
        confirmation_timestamp=NOW+timedelta(days=1) if kind=='future_swing' else f.candle.timestamp,
        strength=3,pivot_left=3,pivot_right=3,confirmed=kind!='unconfirmed_swing')
    if 'zone' in kind:
        f=market_frame(f,resistance_zones=(zone(f,110,111,'RESISTANCE',broken=kind=='broken_zone',
            last_seen=NOW+timedelta(days=1) if kind=='future_zone' else f.candle.timestamp),))
    elif 'swing' in kind:f=market_frame(f,protected_low=protected)
    elif kind=='future_frame':f=f.model_copy(update={'timestamp':NOW+timedelta(days=1)})
    else:f=f.model_copy(update={'candle':f.candle.model_copy(update={'confirmed':False})})
    p=run(s,d,f)
    assert p.geometry_quality=='INCOMPLETE' and p.stop_price is None and p.tp1 is None


def test_breakout_retest_singleton_waits_for_observation(context):
    rec,s,d,f=context
    p=d.detected_patterns[0].model_copy(update={'pattern_type':'BREAKOUT_RETEST','important_levels':(98,)})
    d=d.model_copy(update={'detected_patterns':(p,)})
    f=market_frame(f,last_bos=StructureEvent(id='bos',type='BOS',timestamp=f.candle.timestamp,
        confirmation_timestamp=f.candle.timestamp,direction='BULLISH',level=98),previous_day_high=110)
    plan=run(s,d,f)
    assert plan.entry_type=='BREAKOUT_RETEST' and plan.entry_zone_low==plan.entry_zone_high==98
    assert plan.entry_price is None
    sim=ShadowSimulator(rec,now=s.created_at-timedelta(seconds=1))
    assert sim.accept(s,now=s.created_at,plan=plan).status=='PENDING_ENTRY'


def test_persistence_no_repricing_or_retroactive_snapshot(context):
    rec,s,d,f=context
    f=market_frame(f,previous_day_high=110)
    planner=ShadowPlanner(rec)
    first=planner.observe(s,d,f,Phase5Config())
    assert first==planner.observe(s,d,f,Phase5Config())
    assert first==planner.observe(s,d,market_frame(f,previous_day_high=200),Phase5Config())
    restarted=ShadowPlanner(rec)
    assert restarted.plans()==[first]
    assert restarted.status()['plans_count']==1
    assert run(s,d.model_copy(update={'timestamp':NOW+timedelta(minutes=10)}),f) is None


@pytest.mark.asyncio
async def test_api_read_only(context):
    rec,s,d,f=context
    planner=ShadowPlanner(rec);planner.observe(s,d,market_frame(f,previous_day_high=110),Phase5Config())
    app=FastAPI();app.include_router(router);app.state.service=SimpleNamespace(shadow=rec,shadow_planner=planner)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        assert len((await c.get('/shadow/plans?symbol=btcusdt&geometry_quality=VALID&limit=1')).json())==1
        assert (await c.get('/shadow/plans?geometry_quality=INVALID')).json()==[]
        assert (await c.get('/shadow/plans?symbol=ETHUSDT')).json()==[]
        for query in ['limit=201','limit=0','geometry_quality=READY']:
            assert (await c.get('/shadow/plans?'+query)).status_code==422
        assert (await c.post('/shadow/plans')).status_code==405
        assert (await c.get('/shadow/status')).json()['plans_count']==1


def test_disabled_and_failure_isolated(context,monkeypatch):
    rec,s,d,f=context
    planner=ShadowPlanner(rec)
    rec.config=ShadowConfig()
    assert planner.observe(s,d,f,Phase5Config()) is None
    rec.config=ShadowConfig(enabled=True)
    def broken():raise OSError('disk failure')
    monkeypatch.setattr(rec,'connect',broken)
    assert planner.observe(s,d,f,Phase5Config()) is None
    assert planner.status()=={'planner_status':'ERROR','plans_count':None}


@pytest.mark.asyncio
async def test_runtime_hook_preserves_decision_journal_account(context,tmp_path,monkeypatch):
    from test_decision_api import DecisionRest
    from backend.market.service import MarketService
    from backend.market.storage import ParquetCandleStore
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path/'market'))
    market.shadow.config=ShadowConfig(enabled=True,simulator_enabled=True)
    market.tickers['BTCUSDT']={'last_price':100};market.raw_tickers['BTCUSDT']={'_received_at':time.time()}
    before={p:p.read_bytes() for p in (tmp_path/'market'/'journal').glob('*') if p.is_file()}
    expected=decision(invalidation_level=95,geometry={'price':100,'target':110,'reward_risk':2})
    monkeypatch.setattr('backend.patterns.service.decide',lambda *a,**kw:expected)
    actual=await market.patterns.get('BTCUSDT',source='SHADOW_WATCHER')
    assert actual==expected
    assert len(market.shadow.signals())==len(market.shadow_planner.plans())==1
    assert market.shadow_planner.plans()[0].geometry_quality=='VALID'
    assert len(market.shadow_simulator.positions())==1
    assert all(p.read_bytes()==data for p,data in before.items())
    assert market.tickers=={'BTCUSDT':{'last_price':100}}
    assert set(vars(market.shadow_planner))=={'recorder','failed'}
