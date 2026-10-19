from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
import time
import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from backend.shadow.recorder import ShadowRecorder, ShadowConfig, ShadowSignal
from backend.patterns.models import DecisionSnapshot, PatternResult, EvidenceQuality, MultiTimeframeContext
from backend.api.shadow import router

NOW = datetime.now(timezone.utc)

def decision(**changes):
    quality = EvidenceQuality(state='GOOD', coverage=.9, sources={'order_flow':'LIVE'}, reasons=('new diagnostic',))
    pattern = PatternResult(id='TREND_PULLBACK:event-1', symbol='BTCUSDT', interval='15', timestamp=NOW,
                            pattern_type='TREND_PULLBACK', direction='BULLISH', state='CONFIRMED',
                            confirmed_at=NOW, quality=88, data_quality=quality)
    data = dict(symbol='BTCUSDT', timestamp=NOW, setup_interval='15', entry_interval='5', direction='BULLISH',
                market_score=77, setup_score=88, entry_score=80, entry_state='GOOD', reversal_watch_score=0,
                reversal_confirmation_score=0, reversal_stage='TREND_HEALTHY', opportunity_state='VALID_SETUP',
                detected_patterns=(pattern,), market_regime='PULLBACK', multi_timeframe_context=MultiTimeframeContext(),
                hard_gates=(), evidence_for=('new unknown evidence',), evidence_against=(), waiting_for=(),
                invalidation_level=None, important_levels=(), data_quality=quality, confidence='HIGH',
                classification_confidence=85, groups=(), score_details={}, geometry={'price':100})
    data.update(changes)
    return DecisionSnapshot(**data)

@pytest.fixture
def recorder(tmp_path):
    return ShadowRecorder(tmp_path/'shadow.sqlite', ShadowConfig(enabled=True))

@pytest.mark.parametrize('state', ['SKIP','NO_ENTRY','WATCH','WAIT_FOR_CONFIRMATION','WAIT_FOR_RETEST','WAIT_FOR_BETTER_ENTRY','REVERSAL_WATCH'])
def test_non_actionable(recorder, state):
    assert recorder.observe(decision(opportunity_state=state, setup_score=99, entry_score=40),source='SHADOW_WATCHER') is None
    assert recorder.signals() == []

@pytest.mark.parametrize('direction,expected', [('BULLISH','LONG'),('BEARISH','SHORT')])
@pytest.mark.parametrize('state', ['VALID_SETUP','STRONG_SETUP'])
def test_actionable(recorder, direction, expected, state):
    d=decision(direction=direction, opportunity_state=state)
    d=d.model_copy(update={'detected_patterns':(d.detected_patterns[0].model_copy(update={'direction':direction}),)})
    signal=recorder.observe(d,source='SHADOW_WATCHER')
    assert signal.direction==expected and signal.decision_state==state
    assert len(recorder.signals())==1

def test_dedup_new_setup_opposite_restart(recorder):
    d=decision(); first=recorder.observe(d,source='SHADOW_WATCHER')
    for i in range(10):
        assert recorder.observe(d.model_copy(update={'timestamp':NOW+timedelta(seconds=i), 'entry_score':81+i}),source='SHADOW_WATCHER') is None
    new=d.model_copy(update={'detected_patterns':(d.detected_patterns[0].model_copy(update={'id':'new-confirmed-event'}),)})
    assert recorder.observe(new,source='SHADOW_WATCHER')
    assert recorder.observe(d.model_copy(update={'direction':'BEARISH'}),source='SHADOW_WATCHER')
    restarted=ShadowRecorder(recorder.path, ShadowConfig(enabled=True))
    assert len(restarted.signals())==3  # Construction does not generate/backfill anything.
    assert restarted.observe(d,source='SHADOW_WATCHER') is None
    assert first.id in {s.id for s in restarted.signals()}

def test_null_levels_snapshot_immutable(recorder):
    d=decision(); signal=recorder.observe(d,source='SHADOW_WATCHER')
    for field in ['entry_price','entry_zone','stop','structural_invalidation','take_profit_levels','opposing_level','risk_reward']:
        assert getattr(signal,field) is None
    assert (signal.market_score,signal.setup_score,signal.entry_score)==(77,88,80)
    assert signal.evidence_for==d.evidence_for and signal.quality_reasons==d.data_quality.reasons
    assert signal.reference_price==100
    with pytest.raises(ValidationError):signal.setup_score=1
    assert ShadowSignal.model_validate_json(signal.model_dump_json())==signal

def test_explicit_geometry_not_invented_orders(recorder):
    s=recorder.observe(decision(invalidation_level=95, geometry={'price':100,'target':110,'reward_risk':2}),source='SHADOW_WATCHER')
    assert s.structural_invalidation==95 and s.opposing_level==110 and s.risk_reward==2
    assert s.take_profit_levels is None and s.stop is None and s.entry_price is None

def test_disabled(recorder):
    off=ShadowRecorder(recorder.path,ShadowConfig())
    assert off.observe(decision(),source='SHADOW_WATCHER') is None
    assert off.status()['status']=='DISABLED' and off.status()['signals_today']==0

def test_unknown_metadata_and_no_credentials(recorder):
    d=decision(); d=d.model_copy(update={'api_key':'private-key','account_uid':'private-uid',
        'data_quality':d.data_quality.model_copy(update={'sources':{'future_diagnostic':'NEW_STATE','api_secret':'secret-value','uid':'private-uid'}})})
    s=recorder.observe(d,source='SHADOW_WATCHER'); payload=s.model_dump_json()
    assert ('future_diagnostic','NEW_STATE') in s.quality_sources
    assert 'new unknown evidence' in payload
    assert all(x not in payload for x in ['private-key','private-uid','secret-value','api_key','api_secret'])

@pytest.mark.asyncio
async def test_api_limits_filters_status(recorder):
    recorder.observe(decision(),source='SHADOW_WATCHER');recorder.observe(decision(symbol='ETHUSDT',direction='BEARISH'),source='SHADOW_WATCHER')
    app=FastAPI();app.include_router(router);app.state.service=SimpleNamespace(shadow=recorder)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        assert len((await c.get('/shadow/signals?limit=1')).json())==1
        assert (await c.get('/shadow/signals?symbol=ethusdt&direction=SHORT')).json()[0]['symbol']=='ETHUSDT'
        assert (await c.get('/shadow/signals?symbol=BTCUSDT&direction=SHORT')).json()==[]
        for query in ['limit=201','limit=0','direction=BUY']:
            assert (await c.get('/shadow/signals?'+query)).status_code==422
        status=(await c.get('/shadow/status')).json()
        assert status['status']=='ACTIVE' and status['signals_today']==2
        assert (await c.post('/shadow/signals')).status_code==405

@pytest.mark.asyncio
async def test_live_service_hook_and_separation(tmp_path,monkeypatch):
    from test_decision_api import DecisionRest
    from backend.market.service import MarketService
    from backend.market.storage import ParquetCandleStore
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    market.shadow=ShadowRecorder(tmp_path/'shadow/signals.sqlite',ShadowConfig(enabled=True))
    market.tickers['BTCUSDT']={'last_price':100};market.raw_tickers['BTCUSDT']={'_received_at':time.time()}
    journal=market.journal.store if hasattr(market.journal,'store') else None
    before={p:p.read_bytes() for p in (tmp_path/'journal').glob('*') if p.is_file()}
    expected=decision()
    monkeypatch.setattr('backend.patterns.service.decide',lambda *a,**kw:expected)
    first=await market.patterns.get('BTCUSDT',source='SHADOW_WATCHER')
    assert first.opportunity_state=='VALID_SETUP'
    assert len(market.shadow.signals())==1
    assert await market.patterns.get('BTCUSDT',source='SHADOW_WATCHER')==first
    assert len(market.shadow.signals())==1
    assert all(p.read_bytes()==content for p,content in before.items())
    assert set(market.tickers)=={'BTCUSDT'} and market.tickers['BTCUSDT']=={'last_price':100}
    # Recorder has only path/config/status; no account, journal, risk or position handles.
    assert set(vars(market.shadow))=={'path','config','failed'}

def test_storage_error_isolated(recorder,monkeypatch):
    def broken():raise OSError('disk failure')
    monkeypatch.setattr(recorder,'connect',broken)
    assert recorder.observe(decision(),source='SHADOW_WATCHER') is None
    assert recorder.status()['status']=='ERROR'
