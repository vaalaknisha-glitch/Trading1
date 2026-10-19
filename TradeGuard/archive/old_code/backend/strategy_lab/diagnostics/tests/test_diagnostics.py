from copy import deepcopy
from datetime import datetime, timedelta, timezone
import math
import socket
import sqlite3
import pytest
from backend.market.models import Candle
from backend.strategy_lab.search_cache import ExperimentEvaluator
from backend.strategy_lab.search_space import generate, SCENARIOS
from backend.strategy_lab.evaluator import trade_costs
from backend.strategy_lab.diagnostics.features import market_features, classify, bucket
from backend.strategy_lab.diagnostics.analysis import annotate, performance, distribution, market_summary, regime_drift

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(scope='module')
def candles():
    out = {}
    for tf, minutes in [('5m', 5), ('15m', 15), ('1h', 60)]:
        out[tf] = []
        for i in range(3600//minutes):
            p = 100+math.sin(i/7)
            out[tf].append(Candle(symbol='ADAUSDT', interval=str(minutes), timestamp=T+timedelta(minutes=i*minutes),
                open=p, high=p+1, low=p-1, close=p, volume=100+i%17))
    return out


def test_point_in_time_prefix_and_future_htf(candles):
    cut = T+timedelta(hours=40)
    prefix = {tf: [c for c in bars if c.timestamp < cut] for tf, bars in candles.items()}
    full = market_features(candles, T, cut)
    assert full == market_features(prefix, T, cut)
    changed = deepcopy(candles)
    c = changed['1h'][30]
    changed['1h'][30] = c.model_copy(update={'high': 201, 'close': 200})
    altered = market_features(changed, T, cut)
    before = (T+timedelta(hours=31)).isoformat()
    assert [r for r in full if r['timestamp'] < before] == [r for r in altered if r['timestamp'] < before]
    after = next(r for r in altered if r['timestamp'] == before)
    original = next(r for r in full if r['timestamp'] == before)
    assert after['ema_20_1h'] != original['ema_20_1h']


@pytest.mark.parametrize('value,expected', [(19.99,'WEAK'), (20,'MEDIUM'), (30,'MEDIUM'), (30.01,'STRONG'), (None,'UNAVAILABLE')])
def test_fixed_buckets(value, expected):
    assert bucket(value,20,30,('WEAK','MEDIUM','STRONG')) == expected
    a = classify(.1, value, 2, 1.5, ['BULLISH']*3)
    assert a == classify(.1, value, 2, 1.5, ['BULLISH']*3)
    assert a['atr_bucket'] == 'NORMAL' and a['bb_bucket'] == 'NORMAL'


def fixture_annotation():
    strategy = generate(1)[0][0].model_copy(update={'stop_loss_percent': 1., 'take_profit_percent': 1.})
    f = dict(timestamp=T.isoformat(), adx=31., atr_percent=.2, bb_width=2.,
             adx_bucket='STRONG', atr_bucket='NORMAL', bb_bucket='NORMAL', trend_alignment='MIXED',
             volume_state='QUIET', major_regime='STRONG/NORMAL', full_regime='STRONG/NORMAL/MIXED')
    candles = [Candle(symbol='ADAUSDT', interval='5', timestamp=T+timedelta(minutes=5*i),
                     open=100, high=100.5 if i==0 else 500, low=99.8 if i==0 else 1,
                     close=100, volume=10) for i in range(3)]
    trade = dict(entry_at=T.isoformat(), exit_at=(T+timedelta(minutes=10)).isoformat(),
        exit_bar_open=(T+timedelta(minutes=5)).isoformat(), exit_reason='TP', entry=100., exit_price=101., risk=1.,
        gross_R=1., direction='LONG', duration_seconds=600.)
    return strategy, f, candles, trade


def test_annotation_preserves_outcome_cost_and_excludes_exit_extrema():
    s,f,c,t = fixture_annotation(); before = deepcopy(t)
    row = annotate([t],s,'TRAIN',[f],c)[0]
    assert t == before
    expected = trade_costs(100,101,1,'LONG',SCENARIOS['C_MAKER_STRESS'])
    assert row['maker_cost_R'] == expected['fees_R']+expected['slippage_R']
    assert row['maker_R'] == expected['net_R'] and row['gross_R'] == 1
    assert row['mfe_R_lower_bound'] == 1
    assert row['mae_R_lower_bound'] == pytest.approx(.2)


def test_outcome_does_not_change_regime():
    s,f,c,t = fixture_annotation()
    changed = t | dict(exit_price=99., gross_R=-1., exit_reason='STOP')
    a,b = (annotate([x],s,'TRAIN',[f],c)[0] for x in (t,changed))
    for key in ('adx_bucket','atr_bucket','bb_bucket','trend_alignment','major_regime'):
        assert a[key] == b[key]
    assert a['maker_R'] != b['maker_R']


@pytest.mark.parametrize('n,status', [(19,'SMALL_SAMPLE'),(20,'SUFFICIENT_SAMPLE')])
def test_sample_markers(n,status):
    s,f,c,t = fixture_annotation(); rows = annotate([t],s,'TRAIN',[f],c)*n
    assert performance(rows)['sample_status'] == status


def test_period_comparison_and_quantiles():
    assert distribution([1,2,3,4])['median'] == 2.5
    assert distribution([None])['median'] is None
    s,f,c,t = fixture_annotation()
    base = annotate([t],s,'TRAIN',[f],c)[0]
    rows = [base]*20+[base | dict(period='VALIDATION', maker_R=-1)]*30
    markets = {'TRAIN': {'frequencies': {}}, 'VALIDATION': {'frequencies': {}}}
    original = {s.id: {'TRAIN': {'signals': 90}, 'VALIDATION': {'signals': 60}}}
    result = regime_drift(markets,rows,original)['candidate_exposure'][s.id]
    assert result['TRAIN']['signals_per_day'] == result['VALIDATION']['signals_per_day'] == 1
    assert result['VALIDATION']['trades_per_day'] == .5
    assert result['VALIDATION']['mix_shift_R'] == pytest.approx(0)
    assert result['VALIDATION']['within_bucket_difference_R'] < 0


def test_no_search_evaluation_or_private_access(candles, monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('Diagnostics cannot invoke strategy evaluation or private state')
    monkeypatch.setattr(ExperimentEvaluator,'evaluate',forbidden)
    monkeypatch.setattr(ExperimentEvaluator,'scenarios',forbidden)
    monkeypatch.setattr(socket,'socket',forbidden)
    monkeypatch.setattr(sqlite3,'connect',forbidden)
    import backend.strategy_lab.search_space as space
    monkeypatch.setattr(space,'generate',forbidden)
    rows = market_features(candles,T+timedelta(hours=20),T+timedelta(hours=21))
    assert len(rows) == 12
    assert market_summary(rows)['observations'] == 12
