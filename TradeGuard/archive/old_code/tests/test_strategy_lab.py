import builtins
import io
import json
import socket
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest
from pydantic import ValidationError
from backend.market.models import Candle
from backend.strategy_lab import StrategyDefinition, Condition, Source, Costs, Evaluator
from backend.strategy_lab.series import SeriesCache
from backend.strategy_lab.evaluator import trade_costs, metrics
from backend.strategy_lab.formatting import pretty

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def bars(prices, interval='5'):
    return [Candle(symbol='ADAUSDT', interval=interval, timestamp=T+timedelta(minutes=int(interval)*i),
                   open=p, high=p, low=p, close=p, volume=10+i) for i, p in enumerate(prices)]


def strategy(direction='LONG', **kwargs):
    return StrategyDefinition(id='test', name='Test', direction=direction,
        entry_timeframe='5m', context_timeframe='15m',
        conditions=[Condition(timeframe='5m', left_source='close', operator='GT', value=0)],
        stop_loss_percent=1, take_profit_percent=2, **kwargs)


def test_roundtrip():
    for path in (Path('backend/strategy_lab/fixtures') / name for name in ('long.json', 'short.json')):
        s = StrategyDefinition.model_validate_json(path.read_text())
        assert StrategyDefinition.model_validate_json(s.model_dump_json()).model_dump_json() == s.model_dump_json()
        assert 'ALL conditions' in pretty(s)


def test_ema_and_shift():
    cache = SeriesCache({'5m': bars([1, 2, 3, 4])})
    c = Condition(indicator='EMA', timeframe='5m', parameters={'period': 2}, operator='GT',
                  right_source=Source(indicator='EMA', timeframe='5m', parameters={'period': 2}, shift=1))
    assert cache.series(c) == (None, 1.5, 2.5, 3.5)
    assert not cache.matches(c, T+timedelta(minutes=10))
    assert cache.matches(c, T+timedelta(minutes=15))
    assert cache.series(c) is cache.series(c.right_source)


def test_rsi_constant_and_warmup():
    cache = SeriesCache({'5m': bars(list(range(1, 18)))})
    c = Condition(indicator='RSI', timeframe='5m', operator='GT', value=55)
    assert cache.series(c)[:14] == (None,)*14
    assert cache.series(c)[14] == 100
    assert cache.matches(c, T+timedelta(minutes=75))


@pytest.mark.parametrize('operator,prices', [('CROSS_UP', [2, 2, 3]), ('CROSS_DOWN', [2, 2, 1])])
def test_cross(operator, prices):
    cache = SeriesCache({'5m': bars(prices)})
    c = Condition(indicator='EMA', parameters={'period': 1}, timeframe='5m', operator=operator, value=2)
    assert not cache.matches(c, T+timedelta(minutes=10))
    assert cache.matches(c, T+timedelta(minutes=15))
    assert not cache.matches(c, T+timedelta(minutes=16))


def test_htf_closed_only_and_price_vs_indicator():
    cache = SeriesCache({'5m': bars([2, 2, 2, 2, 2, 2]), '15m': bars([1, 100], '15')})
    c = Condition(timeframe='5m', left_source='close', operator='GT',
                  right_source=Source(indicator='EMA', timeframe='15m', parameters={'period': 1}))
    assert not cache.matches(c, T+timedelta(minutes=10))
    assert cache.matches(c, T+timedelta(minutes=15))
    assert cache.matches(c, T+timedelta(minutes=25))
    assert not cache.matches(c, T+timedelta(minutes=30))


@pytest.mark.parametrize('direction,high,low,reason,expected', [
    ('LONG', 100, 98, 'STOP', -1), ('SHORT', 102, 100, 'STOP', -1),
    ('LONG', 103, 100, 'TP', 2), ('SHORT', 100, 97, 'TP', 2),
    ('LONG', 103, 98, 'STOP_AMBIGUOUS', -1), ('SHORT', 102, 97, 'STOP_AMBIGUOUS', -1)])
def test_entries_exits(direction, high, low, reason, expected):
    data = bars([100, 100])
    # Signal candle reaches both levels, but cannot exit a not-yet-open position.
    data[0] = data[0].model_copy(update={'high': 110, 'low': 90})
    data[1] = data[1].model_copy(update={'high': high, 'low': low})
    result = Evaluator({'5m': data}).evaluate(strategy(direction), T, T+timedelta(minutes=10))
    trade = result['closed_trades'][0]
    assert trade['entry_at'] == (T+timedelta(minutes=5)).isoformat()
    assert trade['signal_at'] == trade['entry_at']
    assert trade['exit_reason'] == reason
    assert trade['gross_R'] == expected
    assert len(result['closed_trades']) == 1


@pytest.mark.parametrize('direction,exit_price', [('LONG', 102), ('SHORT', 98)])
def test_fees_slippage_geometry(direction, exit_price):
    costs = Costs(taker_fee_bps_per_side=10, slippage_bps_per_side=5)
    result = trade_costs(100, exit_price, 1, direction, costs)
    assert result['slippage_R'] == pytest.approx((100+exit_price)*.0005)
    assert result['fees_R'] == pytest.approx((result['execution_entry']+result['execution_exit'])*.001)
    assert result['net_R'] == pytest.approx(2-result['fees_R']-result['slippage_R'])
    tight = trade_costs(100, exit_price, .5, direction, costs)
    assert tight['fees_R'] == pytest.approx(2*result['fees_R'])
    assert tight['slippage_R'] == pytest.approx(2*result['slippage_R'])


def test_zero_and_maker_costs():
    zero = Costs(taker_fee_bps_per_side=0, slippage_bps_per_side=0)
    assert trade_costs(100, 102, 1, 'LONG', zero)['net_R'] == 2
    maker = Costs(execution_mode='MAKER', maker_fee_bps_per_side=2, slippage_bps_per_side=0)
    assert trade_costs(100, 102, 1, 'LONG', maker)['fees_R'] == pytest.approx(.0404)


@pytest.mark.parametrize('indicator,component', [('EMA', None), ('RSI', None), ('MACD', 'signal'),
    ('ADX', None), ('ATR', None), ('ATR_PERCENT', None), ('BOLLINGER_BANDS', 'upper'),
    ('BOLLINGER_BAND_WIDTH', None), ('DONCHIAN', 'high'), ('VOLUME', None), ('VOLUME_SPIKE', None)])
def test_no_future_indicator_leakage(indicator, component):
    data = bars([100+i%7 for i in range(60)])
    prefix, full = SeriesCache({'5m': data[:40]}), SeriesCache({'5m': data})
    s = Source(indicator=indicator, timeframe='5m', component=component)
    assert prefix.series(s) == full.series(s)[:40]
    assert any(value is not None for value in full.series(s))


def test_determinism_and_isolation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Side effect attempted')
    monkeypatch.setattr(socket, 'socket', forbidden)
    monkeypatch.setattr(sqlite3, 'connect', forbidden)
    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(io, 'open', forbidden)
    s = strategy()
    engine = Evaluator({'5m': bars([100, 103, 100, 103])})
    first = engine.evaluate(s, T, T+timedelta(minutes=20))
    assert first == engine.evaluate(s, T, T+timedelta(minutes=20))
    assert first == Evaluator({'5m': bars([100, 103, 100, 103])}).evaluate(s, T, T+timedelta(minutes=20))
    json.dumps(first, allow_nan=False)


@pytest.mark.parametrize('change', [{'shift': -1}, {'parameters': {'period': 7}}, {'parameters': {'bad': 2}}, {'value': float('nan')}])
def test_invalid_schema(change):
    with pytest.raises(ValidationError):
        Condition(**(dict(indicator='RSI', timeframe='5m', operator='GT', value=55) | change))


def test_missing_bars_and_open_position():
    data = bars([100, 100, 100])
    with pytest.raises(ValueError, match='missing'):
        Evaluator({'5m': [data[0], data[2]]})
    result = Evaluator({'5m': data}).evaluate(strategy(), T, T+timedelta(minutes=15))
    assert result['metrics']['trades'] == 0
    assert len(result['signals']) == 1
    assert result['open_position'] is not None


def test_metrics_net_classification_and_drawdown():
    trades = [dict(net_R=n, gross_R=n+.1, fees_R=.05, slippage_R=.05, duration_seconds=300,
                   exit_reason='TP' if n > 0 else 'STOP') for n in [2, -1, -1, 3]]
    m = metrics(trades)
    assert m['net_total_R'] == 3
    assert m['profit_factor_net'] == 2.5
    assert m['max_drawdown_R'] == 2
    assert m['max_consecutive_losses'] == 2
    assert m['win_rate'] == .5


def test_cross_against_shifted_indicator():
    cache = SeriesCache({'5m': bars([3, 2, 4])})
    c = Condition(indicator='EMA', parameters={'period': 1}, timeframe='5m', operator='CROSS_UP',
        right_source=Source(indicator='EMA', parameters={'period': 1}, timeframe='5m', shift=1))
    assert cache.matches(c, T+timedelta(minutes=15))


def test_stop_gap_and_volume_spike21():
    result = Evaluator({'5m': bars([100, 100, 95])}).evaluate(strategy(), T, T+timedelta(minutes=15))
    assert result['closed_trades'][0]['gross_R'] == -5
    cache = SeriesCache({'1m': bars([100]*22, '1')})
    values = cache.series(Source(indicator='VOLUME_SPIKE', timeframe='1m', parameters={'period': 21}))
    assert values[:20] == (None,)*20
    assert values[20] == 1.5


def test_hour_availability_and_unconfirmed():
    data = bars([100, 200], '60')
    data[1] = data[1].model_copy(update={'confirmed': False})
    cache = SeriesCache({'1h': data})
    source = Source(indicator='EMA', parameters={'period': 1}, timeframe='1h')
    assert cache.value(source, T+timedelta(minutes=59)) is None
    assert cache.value(source, T+timedelta(minutes=60)) == 100
    assert cache.value(source, T+timedelta(minutes=120)) is None
