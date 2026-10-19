from datetime import timedelta, datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from backend.bybit_private.models import AccountPosition, AccountPositions
from backend.bybit_private.observed import ExchangeObserver, analyze
from test_patterns import frame as market_frame, BASE, event, with_events


def position(side='LONG', idx=0, mark=102, now=BASE, **changes):
    values = dict(symbol='TESTUSDT', side=side, size=5, avg_entry_price=100,
                  mark_price=mark, position_idx=idx, synced_at=now)
    values.update(changes)
    return AccountPosition(**values)


def sync(observer, *positions, status='LIVE'):
    observer.sync(AccountPositions(environment='TESTNET', status=status,
        synced_at=positions[0].synced_at if positions else BASE, positions=list(positions)))


def observed(p):
    observer = ExchangeObserver()
    sync(observer, p)
    return next(iter(observer.rows.values()))[1]


@pytest.mark.parametrize('side,idx', [('LONG',0),('SHORT',0),('LONG',1),('SHORT',2)])
def test_stable_identity_refresh_and_size_update(side, idx):
    observer = ExchangeObserver()
    p = position(side, idx)
    sync(observer, p)
    sync(observer, p)
    assert len(observer.rows) == 1
    assert observer.rows[f'TESTUSDT:{idx}:{side}'][1].samples == 1
    changed = p.model_copy(update={'size':10,'synced_at':BASE+timedelta(seconds=5)})
    sync(observer, changed)
    current, o = next(iter(observer.rows.values()))
    assert current.size == 10 and o.samples == 2 and o.first_observed_at == BASE
    assert o.source == 'BYBIT_POSITION'


def test_hedge_disappearance_and_one_way_flip():
    observer = ExchangeObserver()
    sync(observer, position('LONG',1), position('SHORT',2))
    assert len(observer.rows) == 2
    sync(observer, position('SHORT',2,now=BASE+timedelta(seconds=5)))
    assert list(observer.rows) == ['TESTUSDT:2:SHORT']
    sync(observer, position('LONG',0))
    sync(observer, position('SHORT',0,now=BASE+timedelta(seconds=10)))
    assert list(observer.rows) == ['TESTUSDT:0:SHORT']
    assert next(iter(observer.rows.values()))[1].first_observed_at == BASE+timedelta(seconds=10)


def test_failure_is_not_close_and_reopen_resets_tracking():
    observer = ExchangeObserver()
    sync(observer, position())
    sync(observer, status='ERROR')
    assert len(observer.rows) == 1 and next(iter(observer.rows.values()))[1].observation_gap
    sync(observer)
    assert not observer.rows
    sync(observer, position(mark=101,now=BASE+timedelta(seconds=10)))
    assert next(iter(observer.rows.values()))[1].mfe_absolute == 1


@pytest.mark.parametrize('side,prices', [('LONG',[110,90,115]),('SHORT',[90,110,85])])
def test_observed_excursions_only_no_history(side, prices):
    observer = ExchangeObserver()
    for i, price in enumerate(prices):
        sync(observer, position(side,mark=price,now=BASE+timedelta(seconds=i*5)))
        o = next(iter(observer.rows.values()))[1]
        if i == 0:
            assert o.highest_mark == o.lowest_mark == price  # No invented entry tick/high/low.
            assert o.mfe_absolute == 10 and o.mae_absolute == 0
    assert o.mfe_absolute == o.mfe_percent == 15
    assert o.mae_absolute == o.mae_percent == 10
    assert o.samples == 3 and o.scope == 'OBSERVED SESSION ONLY'


def test_missing_mark_and_entry_rebase():
    observer = ExchangeObserver()
    sync(observer, position(mark=None))
    o = next(iter(observer.rows.values()))[1]
    assert o.mfe_absolute is None and o.mae_absolute is None and o.samples == 0
    sync(observer, position(mark=110,now=BASE+timedelta(seconds=5)))
    sync(observer, position(mark=108,avg_entry_price=105,now=BASE+timedelta(seconds=10)))
    o = next(iter(observer.rows.values()))[1]
    assert o.mfe_absolute == 3 and o.samples == 1 and o.excursions_since == BASE+timedelta(seconds=10)


@pytest.mark.parametrize('side,mark,stop,expected', [('LONG',104,98,2),('SHORT',96,102,2),
    ('LONG',104,None,None),('SHORT',96,None,None),('LONG',104,101,None),('LONG',104,100,None)])
def test_r_only_with_usable_stop(side, mark, stop, expected):
    p = position(side,mark=mark,stop_loss=stop)
    a, q = analyze(p, observed(p), None, BASE)
    assert a.current_R == expected
    assert a.thesis == a.exit_advisory == 'UNKNOWN'
    assert a.original_thesis == 'UNKNOWN' and q['market_analysis'] == 'UNAVAILABLE'


def test_explicit_structure_invalidation_r(market_frame):
    from backend.structure.models import Swing
    protected = Swing(id='protected', side='LOW',price=98,pivot_timestamp=BASE,
        confirmation_timestamp=BASE,strength=3,pivot_left=3,pivot_right=3,classification='HL')
    f = market_frame.model_copy(update={'market':market_frame.market.model_copy(update={
        'structure':market_frame.market.structure.model_copy(update={'protected_low':protected})})})
    p = position(mark=104)
    a, _ = analyze(p, observed(p), f, f.timestamp)
    assert a.invalidation_level == 98 and a.invalidation_source == 'CONFIRMED_STRUCTURE' and a.current_R == 2


def test_high_rsi_alone_not_exit_and_profitable_intact_early_risk(market_frame):
    f = market_frame.model_copy(update={'indicators':market_frame.indicators.model_copy(update={
        'momentum':market_frame.indicators.momentum.model_copy(update={'rsi':95})})})
    p = position(stop_loss=98)
    a, _ = analyze(p, observed(p), f, f.timestamp)
    assert a.thesis == 'INTACT' and a.early_exit_risk == 'HIGH'
    assert a.exit_advisory != 'EXIT_BASIS' and a.original_thesis == 'UNKNOWN'


def test_opposite_confirmed_structure_uses_phase6(market_frame):
    f = with_events(market_frame,event(market_frame,'CHOCH','BEARISH',age=3),event(market_frame,'BOS','BEARISH',age=1))
    f = f.model_copy(update={'candle':f.candle.model_copy(update={'close':97}),
        'flow':f.flow.model_copy(update={'cvd_change_5m':-10,'bucket':f.flow.bucket.model_copy(update={'delta_percent':-90})})})
    p = position(mark=97,stop_loss=98)
    a, _ = analyze(p, observed(p), f, f.timestamp)
    assert a.exit_advisory == 'EXIT_BASIS' and a.thesis == 'INVALIDATED'
    assert a.opposite_structure_warning and a.early_exit_risk != 'HIGH'


def test_missing_market_sources_explicit_without_hiding_exchange(market_frame):
    f = market_frame.model_copy(update={'flow':market_frame.flow.model_copy(update={
        'data_continuity':'GAPPED','book':market_frame.flow.book.model_copy(update={'valid':False,'data_quality':'UNAVAILABLE'})}),
        'derivatives':market_frame.derivatives.model_copy(update={'liquidations':market_frame.derivatives.liquidations.model_copy(update={'data_quality':'INITIALIZING'})})})
    p = position(stop_loss=98)
    a, q = analyze(p, observed(p), f, f.timestamp)
    assert q['exchange_position'] == 'LIVE' and q['order_flow'] == 'GAPPED'
    assert q['orderbook'] == 'UNAVAILABLE' and q['liquidations'] == 'INITIALIZING'
    assert not any('Continuous Delta/CVD' in r for r in a.reasons)
    assert any('order_flow: GAPPED' in w for w in a.warnings)


def test_stale_position_or_market_never_fresh_advisory(market_frame):
    p = position(stop_loss=98)
    a, q = analyze(p, observed(p), market_frame, market_frame.timestamp, False)
    assert q['exchange_position'] == 'STALE' and a.current_R is None and a.exit_advisory == 'UNKNOWN'
    a, q = analyze(p, observed(p), market_frame, market_frame.timestamp+timedelta(minutes=2))
    assert a.thesis == 'UNKNOWN' and q['market_analysis'] == 'UNAVAILABLE'


@pytest.mark.asyncio
async def test_account_sync_observes_automatically_endpoint_cache_no_leaks_or_local_writes(tmp_path, monkeypatch):
    from backend.api.app import app
    from backend.market.service import MarketService
    from backend.market.storage import ParquetCandleStore
    from test_decision_api import DecisionRest
    from test_bybit_account_data import service, row, WALLET
    calls = []
    def handler(request):
        calls.append(request.url.path)
        assert request.method == 'GET'
        if request.url.path.endswith('query-api'):
            result = {'readOnly':1,'permissions':{'ContractTrade':['Position']}}
        elif request.url.path.endswith('wallet-balance'):
            result = WALLET
        else:
            result = {'list':[dict(row(),apiKey='LEAK_KEY',secret='LEAK_SECRET',uid='LEAK_UID')], 'nextPageCursor':''}
        return httpx.Response(200,json={'retCode':0,'result':result})
    account = service(handler)
    market = MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    async def unavailable(*args):
        return None
    monkeypatch.setattr(account.observer, 'frame', unavailable)
    monkeypatch.setattr(app.state, 'account', account)
    monkeypatch.setattr(app.state, 'service', market, raising=False)
    def local_state():
        return (market.journal.trades(),market.journal.plans(),market.positions.list(),
                market.risk.profile(),market.risk.session())
    before = local_state()
    await account.refresh()
    assert len(account.observer.rows) == 1  # No manual endpoint/action creates observation.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1') as client:
        first = await client.get('/account/positions/observed')
        again = await client.get('/account/positions/observed')
    assert first.status_code == again.status_code == 200 and first.json() == again.json()
    assert len(calls) == 3 and len(first.json()['positions']) == 1
    assert before == local_state()
    assert before[-1].trades_today == 0 and before[-1].pnl_today == 0
    forbidden_keys = {'apikey','apisecret','secret','maskedapikey','uid','accountuid',
                      'accountid','userid','memberid','parentuid','masteruid','subuid'}
    secret_values = [account.config.api_key,account.config.api_secret,'LEAK_KEY','LEAK_SECRET','LEAK_UID']
    def check_no_private_data(value):
        if isinstance(value, dict):
            for key, child in value.items():
                assert ''.join(c for c in key.casefold() if c.isalnum()) not in forbidden_keys
                assert not any(secret in key for secret in secret_values)
                check_no_private_data(child)
        elif isinstance(value, list):
            for child in value:
                check_no_private_data(child)
        elif isinstance(value, str):
            assert not any(secret in value for secret in secret_values)
    check_no_private_data(first.json())


@pytest.mark.asyncio
async def test_market_error_preserves_position_and_stale_snapshot_not_cached():
    observer = ExchangeObserver()
    now = datetime.now(timezone.utc)
    sync(observer, position(now=now))
    result = await observer.snapshot(None)
    assert len(result.positions) == 1 and result.positions[0].advisory.thesis == 'UNKNOWN'
    observer.synced_at = now-timedelta(minutes=1)
    result = await observer.snapshot(None)
    assert result.status == 'STALE' and result.positions[0].data_quality['exchange_position'] == 'STALE'
    assert result.positions[0].advisory.current_R is None
