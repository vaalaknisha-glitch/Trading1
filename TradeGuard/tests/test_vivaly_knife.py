"""Owner 2.11 «Нож» (knife.py): SHORT after a pump candle, paper account N, real on the owner's choice."""
import numpy as np

from backend.vivaly import knife, ladder
from backend.vivaly.bars import COLS, C
from backend.vivaly.config import Settings
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings


def minutes(n, start=1_800_000_000 - 1_800_000_000 % 900):
    t = start + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    for i in range(n):                      # a calm coin: +-0.1 % around 100, the same volume every minute
        base = 100.0 + 0.05 * np.sin(i / 7)
        x[i, [C['open'], C['close']]] = base
        x[i, C['high']], x[i, C['low']] = base * 1.001, base * 0.999
        x[i, C['quote_volume']] = 1000.0
    return t, x


def test_signal_needs_a_big_green_candle_with_volume():
    s = Settings(knife_min_atr_pct=0.0)                         # the calm test coin has ATR ~0.3 %
    t, x = minutes(49 * 15 + 15)
    end = int(t[-1]) + 60
    assert knife.signal(t, x, end, s) is None                  # calm: nothing
    last = slice(len(t) - 15, len(t))
    x[last, C['open']] = np.linspace(100, 103, 15)
    x[last, C['close']] = np.linspace(100.2, 103.2, 15)
    x[last, C['high']] = x[last, C['close']] * 1.001
    x[last, C['low']] = x[last, C['open']] * 0.999
    g = knife.signal(t, x, end, s)
    assert g is None                                           # big body but the usual volume
    x[last, C['quote_volume']] = 5000.0
    g = knife.signal(t, x, end, s)
    assert g and np.isclose(g['high'], 103.2 * 1.001) and g['body'] > 3 and g['vol_x'] >= 3


def test_entry_waits_for_the_pullback_and_the_peak_follows_the_price():
    s = Settings(knife_entry_atr=0.3)
    live = knife.Live(Store(':memory:'), s)
    live.pending['XUSDT'] = dict(t=0, peak=100.0, atr=0.01, body=4.0, vol_x=5.0, until=3600)
    assert live.trigger('XUSDT', 99.8, 99.9, 10) is None        # 0.2 % below the peak: < 0.3 ATR
    assert live.trigger('XUSDT', 101.9, 102.0, 20) is None      # new high: the peak follows, no entry
    assert live.pending['XUSDT']['peak'] == 102.0
    g = live.trigger('XUSDT', 102.0 * (1 - 0.003) - 1e-9, 101.7, 30)
    assert g and g['symbol'] == 'XUSDT' and g['peak'] == 102.0
    assert live.trigger('XUSDT', 90.0, 90.1, 31) is None        # firing once
    assert np.isclose(live.stop_pct(g, 101.0), (102.0 * 1.01 / 101.0 - 1) * 100, atol=1e-4)
    live.pending['YUSDT'] = dict(t=0, peak=100.0, atr=0.01, body=4.0, vol_x=5.0, until=60)
    assert live.trigger('YUSDT', 50.0, 50.1, 61) is None and 'YUSDT' not in live.pending   # waited too long


def test_trailing_stop_of_the_short_only_tightens():
    s = Settings()
    p = dict(side='SHORT', entry=100.0, stop=102.0, stop_pct=2.0, best=100.0, decision=dict(target='scalp15', trail_pct=0.5))
    ladder.setup(p, s)
    assert p['take_pct'] is None and not ladder.has_take(p)
    assert ladder.update(p, 99.7, s, 0) == (None, None)         # 0.3 % in profit: not yet
    p['best'] = 99.4
    reason, level = ladder.update(p, 99.4, s, 0)
    assert reason is None and np.isclose(level, 99.4 * 1.005) and p['rung'] == 3
    p['stop'] = level
    p['best'] = 99.0
    assert ladder.update(p, 99.0, s, 5) == (None, None)         # at most every TRAIL_EVERY_S
    reason, level = ladder.update(p, 99.0, s, 100)
    assert np.isclose(level, 99.0 * 1.005)
    p['stop'] = level
    assert ladder.update(p, 99.5, s, 200) == (None, None)       # the price came back: the stop stays


def test_owner_3_11_knife_trails_0_3_atr_every_3_s():
    s = Settings()
    assert s.knife_trail_atr == 0.3 and s.knife_trail_every_s == 3
    p = dict(side='SHORT', entry=100.0, stop=102.0, stop_pct=2.0, best=99.0,
             decision=dict(target='scalp15', trail_pct=0.5, trail_every_s=s.knife_trail_every_s))
    assert ladder.update(p, 99.0, s, 0)[1] is not None
    p['stop'], p['best'] = 99.0 * 1.005, 98.0
    assert ladder.update(p, 98.0, s, 2) == (None, None)         # 2 s: not yet
    assert np.isclose(ladder.update(p, 98.0, s, 3)[1], 98.0 * 1.005)


def test_paper_account_n_enters_at_market_with_its_own_exit():
    s = Settings()
    assert s.knife_on() and s.knife_account().name == 'N' and s.knife_account().leverage == 10
    paper = Paper(Store(':memory:'), s)
    assert 'N' in paper.accounts
    d = dict(target='scalp15', strategy='knife', market=True, rr=2.0, trail_pct=None, t=0)
    p = paper.open('N', 'XUSDT', 'SHORT', 100.0, 100.01, 1.5, 0, d)
    assert p and not p.get('pending') and p['side'] == 'SHORT' and np.isclose(p['take_pct'], 3.0)
    assert np.isclose(p['stop'], p['entry'] * 1.015)
    q = paper.open('N', 'YUSDT', 'SHORT', 50.0, 50.01, 1.0, 0, d)
    assert q is None                                            # one trade at a time
    closed = paper.tick('XUSDT', p['entry'] * 0.969, p['entry'] * 0.9691, 10)
    assert closed and closed[0]['reason'] == 'TAKE'


def test_real_follows_the_entry_ai_unless_the_owner_picks_the_knife():
    assert RealSettings().strategy == 'scalp'
    assert RealSettings(strategy='knife').strategy == 'knife'


def test_owner_3_11_atr_filter_entry_and_risk_size():
    s = Settings()
    assert s.knife_entry_atr == 0.15 and s.knife_min_atr_pct == 1.0 and s.knife_risk_pct == 2.0
    t, x = minutes(49 * 15 + 15)
    end = int(t[-1]) + 60
    last = slice(len(t) - 15, len(t))
    x[last, C['open']] = np.linspace(100, 103, 15)
    x[last, C['close']] = np.linspace(100.2, 103.2, 15)
    x[last, C['high']] = x[last, C['close']] * 1.001
    x[last, C['low']] = x[last, C['open']] * 0.999
    x[last, C['quote_volume']] = 5000.0
    assert knife.signal(t, x, end, s) is None                  # the calm coin's ATR is ~0.3 %: filtered out
    assert knife.signal(t, x, end, s.model_copy(update=dict(knife_min_atr_pct=0.0)))
    paper = Paper(Store(':memory:'), s)
    d = dict(target='scalp15', strategy='knife', market=True, rr=2.0, trail_pct=None, t=0, risk_pct=2.0)
    p = paper.open('N', 'XUSDT', 'SHORT', 100.0, 100.01, 1.0, 0, d)
    assert np.isclose(p['qty'] * p['entry'], 100 * 2.0 / 1.0) and np.isclose(p['margin'], 200 / 10)   # 2x notional, not 10x
    q = Paper(Store(':memory:'), s).open('N', 'YUSDT', 'SHORT', 100.0, 100.01, 0.1, 0, d)
    assert np.isclose(q['qty'] * q['entry'], 100 * 10)                                                # tiny stop: leverage caps
