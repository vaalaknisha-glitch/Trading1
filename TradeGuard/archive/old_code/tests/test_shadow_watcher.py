import asyncio
import time
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from backend.market.service import MarketService
from backend.market.storage import ParquetCandleStore
from backend.market.models import Instrument
from backend.shadow.recorder import ShadowConfig
from backend.bybit_private.observed import ExchangeObserver
from backend.bybit_private.models import AccountPositions, AccountPosition
from test_decision_api import DecisionRest
from test_shadow import decision


@pytest.fixture
def market(tmp_path,monkeypatch):
    m=MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    m.shadow.config=ShadowConfig(enabled=True,simulator_enabled=True,watcher_enabled=True,
        watch=[dict(symbol='ADAUSDT',setup_timeframe='15',entry_timeframe='5')])
    for symbol in ['ADAUSDT','ETCUSDT','INJUSDT']:
        m.instruments.append(Instrument(symbol=symbol))
        m.tickers[symbol]={'last_price':100}
        m.raw_tickers[symbol]={'_received_at':time.time()}
    def actionable(frame,*args,**kwargs):
        d=decision(symbol=frame.candle.symbol,invalidation_level=95,geometry={'price':100,'target':110,'reward_risk':2})
        return d.model_copy(update={'detected_patterns':(d.detected_patterns[0].model_copy(update={'symbol':d.symbol}),)})
    monkeypatch.setattr('backend.patterns.service.decide',actionable)
    return m


@pytest.mark.asyncio
@pytest.mark.parametrize('source',['API','UI','REAL_POSITION_ADVISORY','POSITION_ADVISORY','REPLAY'])
async def test_nonshadow_source_and_cached_watcher(market,source):
    d=await market.patterns.get('ADAUSDT',source=source)
    assert d.opportunity_state=='VALID_SETUP'
    assert market.shadow.signals()==market.shadow_planner.plans()==market.shadow_simulator.positions()==[]
    assert market.shadow.observe(d,source=source) is None
    # Context does not alter scores/results; an API-warmed cache cannot suppress watcher recording.
    watched=await market.patterns.get('ADAUSDT',source='SHADOW_WATCHER')
    assert watched==d
    assert len(market.shadow.signals())==len(market.shadow_planner.plans())==len(market.shadow_simulator.positions())==1
    assert await market.patterns.get('ADAUSDT',source=source)==d
    await market.shadow_watcher.cycle()
    assert len(market.shadow.signals())==1


@pytest.mark.asyncio
@pytest.mark.parametrize('symbol',['ETCUSDT','INJUSDT'])
async def test_real_exchange_advisory_isolation(market,symbol):
    before={p:p.read_bytes() for p in (market.store.root/'journal').glob('*') if p.is_file()}
    observer=ExchangeObserver();now=datetime.now(timezone.utc)
    observer.sync(AccountPositions(environment='TESTNET',status='LIVE',synced_at=now,positions=[
        AccountPosition(symbol=symbol,side='LONG',size=1,avg_entry_price=100,mark_price=102,position_idx=0,synced_at=now)]))
    original=observer.rows.copy()
    result=await observer.snapshot(market)
    assert len(result.positions)==1 and (symbol,'15') in market.patterns.engines
    assert market.shadow.signals()==market.shadow_planner.plans()==market.shadow_simulator.positions()==[]
    await market.shadow_watcher.cycle()
    assert [s.symbol for s in market.shadow.signals()]==['ADAUSDT']
    assert observer.rows==original
    assert all(p.read_bytes()==data for p,data in before.items())
    assert market.tickers[symbol]=={'last_price':100}


@pytest.mark.asyncio
@pytest.mark.parametrize('direction',['BULLISH','BEARISH'])
async def test_background_chain_and_forward_ticks(market,monkeypatch,direction):
    long=direction=='BULLISH'
    def choose(frame,*a,**k):
        d=decision(symbol='ADAUSDT',direction=direction,invalidation_level=95 if long else 105,
            geometry={'price':100,'target':110 if long else 90})
        return d.model_copy(update={'detected_patterns':(d.detected_patterns[0].model_copy(update={'direction':direction}),)})
    monkeypatch.setattr('backend.patterns.service.decide',choose)
    # No UI or Decision endpoint calls: the configured cycle alone creates the chain.
    await market.shadow_watcher.cycle()
    assert market.shadow_watcher.status()['last_decision_symbol']=='ADAUSDT'
    assert [(s.setup_timeframe,s.entry_timeframe) for s in market.shadow.signals()]==[('15','5')]
    p=market.shadow_simulator.positions()[0]
    assert p.direction==('LONG' if long else 'SHORT')
    await market.shadow_watcher.cycle()
    assert len(market.shadow.signals())==1
    # Existing market feed continues independently of browser requests.
    stamp=datetime.now(timezone.utc)+timedelta(seconds=1)
    await market.on_message({'topic':'tickers.ADAUSDT','type':'delta','ts':int(stamp.timestamp()*1000),
        'data':{'symbol':'ADAUSDT','lastPrice':'101' if long else '99'}})
    assert market.shadow_simulator.positions()[0].gross_pnl==1


@pytest.mark.asyncio
async def test_single_task_clean_shutdown_and_browser_independence(market,monkeypatch):
    completed=asyncio.Event()
    original=market.shadow_watcher.cycle
    async def cycle():
        await original();completed.set()
    monkeypatch.setattr(market.shadow_watcher,'cycle',cycle)
    market.watchers['browser']=('INJUSDT','60')
    task=asyncio.create_task(market.shadow_watcher.run())
    await asyncio.wait_for(completed.wait(),15)
    assert market.shadow_watcher.running
    await asyncio.wait_for(market.shadow_watcher.run(),1) # A second loop exits immediately.
    assert market.shadow_watcher.status()['watch'][0]['symbol']=='ADAUSDT'
    assert ('ADAUSDT','5') in market.watchers.values() and ('ADAUSDT','15') in market.watchers.values()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert market.watchers=={'browser':('INJUSDT','60')}
    assert not market.shadow_watcher.running and market.shadow_watcher.state=='STOPPED'


@pytest.mark.asyncio
async def test_error_missing_data_and_recovery(market,monkeypatch):
    original=market.patterns.get
    monkeypatch.setattr(market.patterns,'get',AsyncMock(side_effect=ValueError('No candles')))
    await market.shadow_watcher.cycle()
    assert market.shadow_watcher.state=='ERROR' and market.shadow_watcher.last_success_at is None
    assert market.shadow.signals()==[]
    monkeypatch.setattr(market.patterns,'get',original)
    market.raw_tickers.clear()
    await market.shadow_watcher.cycle()
    assert market.shadow_watcher.last_decision_state=='NO_ENTRY'
    assert market.shadow.signals()==[]


@pytest.mark.asyncio
@pytest.mark.parametrize('flags',[dict(enabled=False,watcher_enabled=True),dict(enabled=True,watcher_enabled=False)])
async def test_disabled(market,flags):
    market.shadow.config=market.shadow.config.model_copy(update=flags)
    await market.shadow_watcher.cycle()
    assert market.shadow_watcher.status()['watcher_status']=='DISABLED'
    assert market.shadow_watcher.last_cycle_at is None and market.shadow.signals()==[]
