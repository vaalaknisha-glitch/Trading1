from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import httpx
import pytest
from fastapi import FastAPI
from backend.shadow.recorder import ShadowRecorder, ShadowConfig
from backend.shadow.simulator import ShadowSimulator, ShadowPosition
from backend.api.shadow import router
from test_shadow import decision

BASE=datetime(2026,9,21,tzinfo=timezone.utc)

@pytest.fixture
def simulator(tmp_path):
    rec=ShadowRecorder(tmp_path/'shadow.sqlite',ShadowConfig(enabled=True,simulator_enabled=True,pending_expiry_bars=3))
    return ShadowSimulator(rec,now=BASE-timedelta(seconds=1))

def signal(simulator, **changes):
    d=decision(symbol=changes.pop('symbol','BTCUSDT'))
    s=simulator.recorder.observe(d,source='SHADOW_WATCHER') or simulator.recorder.signals()[0]
    return s.model_copy(update=dict(created_at=BASE,entry_price=100,structural_invalidation=95,**changes))

def make_signal(simulator, **changes):
    s=signal(simulator)
    return s.model_copy(update=changes)

def first(sim):return sim.positions()[0]

@pytest.mark.parametrize('direction,stop', [('LONG',95),('SHORT',105)])
def test_create_dedup(simulator,direction,stop):
    s=make_signal(simulator,direction=direction,structural_invalidation=stop)
    p=simulator.accept(s,now=BASE)
    assert p.status=='OPEN' and p.actual_virtual_entry==100 and p.risk_per_unit==5
    assert simulator.accept(s,now=BASE+timedelta(seconds=1)) is None
    assert len(simulator.positions())==1

@pytest.mark.parametrize('changes', [dict(structural_invalidation=None),dict(entry_price=None),
    dict(entry_price=0),dict(structural_invalidation=100),dict(structural_invalidation=101),
    dict(entry_price=None,entry_zone=(94,101)),dict(entry_price=None,entry_zone=(102,100)),
    dict(take_profit_levels=(90,))])
def test_missing_or_invalid_geometry(simulator,changes):
    assert simulator.accept(make_signal(simulator,**changes),now=BASE) is None
    assert simulator.positions()==[]
    assert len(simulator.recorder.signals())==1

def test_zone_forward_entry_and_expiry(simulator):
    s=make_signal(simulator,entry_price=None,entry_zone=(99,101),reference_price=103)
    assert simulator.accept(s,now=BASE).status=='PENDING_ENTRY'
    simulator.observe_price(s.symbol,100,BASE-timedelta(seconds=1))
    assert first(simulator).status=='PENDING_ENTRY'
    simulator.observe_price(s.symbol,102,BASE+timedelta(seconds=1))
    assert first(simulator).mfe==0
    simulator.observe_price(s.symbol,100.5,BASE+timedelta(seconds=2))
    p=first(simulator)
    assert p.status=='OPEN' and p.actual_virtual_entry==100.5 and p.mfe==p.mae==0
    assert p.opened_at==BASE+timedelta(seconds=2)

def test_reference_inside_zone(simulator):
    p=simulator.accept(make_signal(simulator,entry_price=None,entry_zone=(99,101),reference_price=100.25),now=BASE)
    assert p.actual_virtual_entry==100.25

def test_expiry_without_price_or_late_fill(simulator):
    simulator.accept(make_signal(simulator,entry_price=None,entry_zone=(99,101),reference_price=105),now=BASE)
    simulator.expire(BASE+timedelta(minutes=15))
    assert first(simulator).status=='EXPIRED'
    simulator.observe_price('BTCUSDT',100,BASE+timedelta(minutes=16))
    assert first(simulator).actual_virtual_entry is None

@pytest.mark.parametrize('direction,stop,tp,price,reason,r',[
    ('LONG',95,110,94,'STOP',-1),('SHORT',105,90,106,'STOP',-1),
    ('LONG',95,110,111,'TP1',2),('SHORT',105,90,89,'TP1',2)])
def test_exits_and_R(simulator,direction,stop,tp,price,reason,r):
    simulator.accept(make_signal(simulator,direction=direction,structural_invalidation=stop,take_profit_levels=(tp,)),now=BASE)
    simulator.observe_price('BTCUSDT',price,BASE+timedelta(seconds=1))
    p=first(simulator)
    assert p.status=='CLOSED' and p.exit_reason==reason and p.pnl_r==r and p.gross_pnl==r*5
    assert p.exit_price==(stop if reason=='STOP' else tp)
    simulator.observe_price('BTCUSDT',1000,BASE+timedelta(seconds=2))
    assert first(simulator)==p

@pytest.mark.parametrize('direction,stop,favorable,adverse',[('LONG',95,108,98),('SHORT',105,92,102)])
def test_no_tp_excursions_forward_only(simulator,direction,stop,favorable,adverse):
    p=simulator.accept(make_signal(simulator,direction=direction,structural_invalidation=stop),now=BASE)
    assert p.tp1 is p.tp2 is p.tp3 is None
    simulator.observe_price('BTCUSDT',1000,BASE-timedelta(seconds=1))
    simulator.observe_price('BTCUSDT',favorable,BASE+timedelta(seconds=1))
    simulator.observe_price('BTCUSDT',adverse,BASE+timedelta(seconds=2))
    p=first(simulator)
    assert p.mfe==1.6 and p.mae==.4 and p.mfe_price==8 and p.mae_price==2
    assert p.pnl_r==-.4 and p.status=='OPEN' and p.price_observations==2
    simulator.observe_price('BTCUSDT',1000,BASE+timedelta(seconds=1))
    assert first(simulator)==p

@pytest.mark.parametrize('direction,stop,tp',[('LONG',95,105),('SHORT',105,95)])
def test_ambiguous_candle_and_no_overlap(simulator,direction,stop,tp):
    simulator.accept(make_signal(simulator,direction=direction,structural_invalidation=stop,take_profit_levels=(tp,)),now=BASE)
    simulator.observe_candle('BTCUSDT',BASE-timedelta(minutes=1),BASE+timedelta(minutes=1),90,110,100)
    assert first(simulator).status=='OPEN'
    simulator.observe_candle('BTCUSDT',BASE,BASE+timedelta(minutes=1),90,110,100)
    p=first(simulator)
    assert p.exit_reason=='STOP_AMBIGUOUS' and p.pnl_r==-1 and p.mfe==0 and p.mae==1 and p.bars_observed==1

def test_candle_does_not_guess_pending_entry(simulator):
    simulator.accept(make_signal(simulator,entry_price=None,entry_zone=(99,101),reference_price=105),now=BASE)
    simulator.observe_candle('BTCUSDT',BASE,BASE+timedelta(minutes=1),90,110,100)
    assert first(simulator).status=='PENDING_ENTRY'

def test_restart_and_no_backfill(simulator):
    s=make_signal(simulator)
    simulator.accept(s,now=BASE)
    simulator.accept(s.model_copy(update={'id':'pending','entry_price':None,'entry_zone':(99,101),'reference_price':105}),now=BASE)
    simulator.accept(s.model_copy(update={'id':'closed','symbol':'ETHUSDT'}),now=BASE)
    simulator.observe_price('ETHUSDT',94,BASE+timedelta(seconds=1))
    restarted=ShadowSimulator(simulator.recorder,now=BASE+timedelta(minutes=1))
    assert {p.status for p in restarted.positions()}=={'OPEN','PENDING_ENTRY','CLOSED'}
    assert all(p.observation_gap for p in restarted.positions() if p.status!='CLOSED')
    restarted.observe_price('BTCUSDT',94,BASE+timedelta(seconds=30))
    assert len(restarted.positions(status='OPEN'))==1
    assert restarted.accept(s.model_copy(update={'id':'old-unseen'}),now=BASE+timedelta(minutes=1)) is None
    restarted.observe_price('BTCUSDT',94,BASE+timedelta(minutes=2))
    assert len(restarted.positions(status='CLOSED'))==2
    restarted.expire(BASE+timedelta(minutes=15))
    again=ShadowSimulator(simulator.recorder,now=BASE+timedelta(minutes=16))
    assert len(again.positions(status='EXPIRED'))==1 and len(again.positions())==3

def test_disabled_and_no_private_fields(simulator):
    s=make_signal(simulator).model_copy(update={'api_key':'secret123','uid':'uid123'})
    off=ShadowSimulator(ShadowRecorder(simulator.recorder.path,ShadowConfig(enabled=True)),now=BASE-timedelta(seconds=1))
    assert off.accept(s,now=BASE) is None and len(off.recorder.signals())==1
    p=simulator.accept(s,now=BASE)
    assert 'secret123' not in p.model_dump_json() and 'uid123' not in p.model_dump_json()
    assert ShadowPosition.model_validate_json(p.model_dump_json())==p

@pytest.mark.asyncio
async def test_api(simulator):
    simulator.accept(make_signal(simulator),now=BASE)
    app=FastAPI();app.include_router(router);app.state.service=SimpleNamespace(shadow=simulator.recorder,shadow_simulator=simulator)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        assert len((await c.get('/shadow/positions?symbol=btcusdt&status=OPEN&limit=1')).json())==1
        assert (await c.get('/shadow/positions?status=CLOSED')).json()==[]
        assert (await c.get('/shadow/positions?status=INVALID')).status_code==422
        assert (await c.get('/shadow/positions?limit=201')).status_code==422
        status=(await c.get('/shadow/status')).json()
        assert status['open_positions']==1 and status['simulator_status']=='ACTIVE'
        assert (await c.post('/shadow/positions')).status_code==405

@pytest.mark.asyncio
async def test_existing_public_stream_separation(tmp_path):
    from test_decision_api import DecisionRest
    from backend.market.service import MarketService
    from backend.market.storage import ParquetCandleStore
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    rec=ShadowRecorder(tmp_path/'shadow/signals.sqlite',ShadowConfig(enabled=True,simulator_enabled=True))
    market.shadow=rec;market.shadow_simulator=ShadowSimulator(rec,now=BASE-timedelta(seconds=1))
    s=make_signal(market.shadow_simulator)
    market.shadow_simulator.accept(s,now=BASE)
    before={p:p.read_bytes() for p in (tmp_path/'journal').glob('*') if p.is_file()}
    await market.on_message({'topic':'tickers.BTCUSDT','type':'snapshot','ts':int((BASE+timedelta(seconds=1)).timestamp()*1000),'data':{'lastPrice':'94'}})
    assert first(market.shadow_simulator).exit_reason=='STOP'
    assert all(p.read_bytes()==v for p,v in before.items())
    # No account/journal/risk/position objects are available to simulator.
    assert set(vars(market.shadow_simulator))=={'recorder','started_at','lock','failed','active_symbols'}
