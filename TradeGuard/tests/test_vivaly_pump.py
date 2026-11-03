"""Owner 3.11 «Шорт пампа» (pump.py, replaced «Нож»): SHORT after a pump candle, paper account H, real on the owner's choice."""
import numpy as np

from backend.vivaly import ladder, pump
from backend.vivaly.bars import COLS, C
from backend.vivaly.config import Settings
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings


def minutes(n, start=1_800_000_000 - 1_800_000_000 % 900, wave=0.05):
    t = start + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    for i in range(n):                      # a coin around 100, the same volume every minute
        base = 100.0 + wave * np.sin(i / 7)
        x[i, [C['open'], C['close']]] = base
        x[i, C['high']], x[i, C['low']] = base * 1.004, base * 0.996
        x[i, C['quote_volume']] = 1000.0
    return t, x


def pump_candle(x, n, vol):
    last = slice(n - 15, n)
    x[last, C['open']] = np.linspace(100, 103, 15)
    x[last, C['close']] = np.linspace(100.2, 103.2, 15)
    x[last, C['high']] = x[last, C['close']] * 1.001
    x[last, C['low']] = x[last, C['open']] * 0.999
    x[last, C['quote_volume']] = vol


def test_defaults_are_the_checked_variant():
    s = Settings()
    assert (s.pump_body_atr, s.pump_vol_x, s.pump_min_atr_pct, s.pump_entry_atr, s.pump_stop_atr, s.pump_rr,
            s.pump_hold_min, s.pump_wait_min) == (2.0, 2.0, 0.7, 0.4, 1.5, 3.0, 480, 60)
    a = s.pump_account()
    assert s.pump_on() and a.name == 'H' and a.margin == 100 and a.leverage == 10 and a.max_positions == 1


def test_signal_needs_a_big_green_candle_with_volume_on_a_lively_coin():
    s = Settings()
    n = 49 * 15 + 15
    t, x = minutes(n)
    end = int(t[-1]) + 60
    assert pump.signal(t, x, end, s) is None                    # calm: nothing
    pump_candle(x, n, 1000.0)
    assert pump.signal(t, x, end, s) is None                    # big body but the usual volume
    pump_candle(x, n, 2500.0)
    g = pump.signal(t, x, end, s)
    assert g and np.isclose(g['high'], 103.2 * 1.001) and g['vol_x'] >= 2
    assert pump.signal(t, x, end, s.model_copy(update=dict(pump_min_atr_pct=5.0))) is None    # too calm a coin


def test_entry_waits_for_a_closed_minute_below_the_peak():
    s = Settings()
    live = pump.Live(Store(':memory:'), s)
    live.pending['XUSDT'] = dict(t=900, peak=100.0, atr=0.01, body=4.0, vol_x=5.0, until=900 + 3600)
    assert live.minute('XUSDT', 101.0, 99.0, 840, 900) is None and live.pending['XUSDT']['peak'] == 100.0  # signal candle
    live.quote('XUSDT', 102.0)                                   # a live quote lifts the peak
    assert live.pending['XUSDT']['peak'] == 102.0
    assert live.minute('XUSDT', 102.0, 101.7, 900, 960) is None  # 0.3 % below the peak: < 0.4 ATR
    g = live.minute('XUSDT', 102.5, 102.5 * 0.995, 960, 1020)    # the minute's high lifts the peak first, close 0.5 % below
    assert g and g['symbol'] == 'XUSDT' and g['peak'] == 102.5
    assert live.minute('XUSDT', 102.5, 90.0, 1020, 1080) is None  # firing once
    assert np.isclose(live.stop_pct(g, 102.0), (102.5 * 1.015 / 102.0 - 1) * 100, atol=1e-4)
    live.pending['YUSDT'] = dict(t=900, peak=100.0, atr=0.01, body=4.0, vol_x=5.0, until=960)
    assert live.minute('YUSDT', 100.0, 100.0, 900, 960) is None and 'YUSDT' not in live.pending   # waited too long


def test_take_is_three_times_the_stop_and_there_is_no_trailing():
    s = Settings()
    p = dict(side='SHORT', entry=100.0, stop=102.0, stop_pct=2.0, best=100.0,
             decision=dict(target='scalp15', strategy='pump', rr=3.0, market=True))
    ladder.setup(p, s)
    assert np.isclose(p['take_pct'], 6.0) and ladder.has_take(p) and not p['ladder']
    p['best'] = 97.0
    assert ladder.update(p, 97.0, s, 100) == (None, None)        # far in profit: the stop stays


def test_paper_account_h_one_trade_at_market_take_fills_through_the_level():
    s = Settings()
    paper = Paper(Store(':memory:'), s)
    assert 'H' in paper.accounts and 'N' not in paper.accounts
    d = dict(target='scalp15', strategy='pump', market=True, rr=3.0, t=0)
    p = paper.open('H', 'XUSDT', 'SHORT', 100.0, 100.01, 1.5, 0, d)
    assert p and not p.get('pending') and np.isclose(p['take_pct'], 4.5) and np.isclose(p['margin'], 100)
    assert np.isclose(p['stop'], p['entry'] * 1.015)
    assert paper.open('H', 'YUSDT', 'SHORT', 50.0, 50.01, 1.0, 0, d) is None     # one trade at a time
    take = p['entry'] * (1 - 0.045)
    assert not paper.tick('XUSDT', take, take, 10)               # touching the take is not a fill
    closed = paper.tick('XUSDT', take * 0.999, take * 0.999, 20)
    assert closed and closed[0]['reason'] == 'TAKE'


def test_real_follows_the_entry_ai_unless_the_owner_picks_the_pump_short():
    assert RealSettings().strategy == 'scalp'
    assert RealSettings(strategy='pump').strategy == 'pump'
    assert RealSettings(strategy='knife').strategy == 'pump'     # owner 3.11: a saved «Нож» becomes «Шорт пампа»


def test_a_knife_trade_still_open_keeps_trailing():
    s = Settings()
    p = dict(side='SHORT', entry=100.0, stop=102.0, stop_pct=2.0, best=99.0, decision=dict(target='scalp15', trail_pct=0.5))
    ladder.setup(p, s)
    assert p['take_pct'] is None
    assert np.isclose(ladder.update(p, 99.0, s, 0)[1], 99.0 * 1.005)


def test_engine_enters_paper_h_at_the_quote_after_the_minute():
    import asyncio
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = pump.Live(store, s)
    live.pending['XUSDT'] = dict(t=900, peak=102.5, atr=0.01, body=4.0, vol_x=5.0, until=4500, firing=True)
    real = SimpleNamespace(armed=False, limits=RealSettings(strategy='pump'), free_slots=lambda: 1)
    eng = SimpleNamespace(settings=s, paper=paper, pump=live, real=real, errors={},
                          feed=SimpleNamespace(quotes={'XUSDT': dict(bid=102.0, ask=102.01, t=0)}))
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    g = dict(live.pending['XUSDT'], symbol='XUSDT')
    asyncio.run(Engine.enter_pump(eng, g, 1000))
    p = paper.positions['H']['XUSDT']
    assert p['side'] == 'SHORT' and p['decision']['strategy'] == 'pump' and np.isclose(p['take_pct'], 3 * p['stop_pct'])
    assert 'XUSDT' not in live.pending and not eng.errors


def test_one_to_three_entry_ai_is_conserved():
    """Owner 3.11 06:38 PC: «1 к 3» (the entry AI) conserved: no model, no AI entries, real follows only the rule."""
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    s = Settings()
    assert s.scalp_ai is False and s.ai_off() and not Settings(scalp_ai=True).ai_off()
    eng = SimpleNamespace(settings=s, pump=object(), real=SimpleNamespace(limits=RealSettings(strategy='scalp')))
    assert Engine.real_strategy(eng) == 'pump'          # a saved «ИИ входа» does not leave real without entries
    assert Engine.load_model(eng) is None               # the entry AI is not loaded
    assert Engine.train_now(eng)['requested'] is False  # nothing to train
    eng.settings = Settings(scalp_ai=True)
    assert Engine.real_strategy(eng) == 'scalp'


def test_pump_trade_closes_on_time_without_any_model():
    import asyncio
    from types import SimpleNamespace
    from backend.vivaly.engine import Engine
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = pump.Live(store, s)
    live.pending['XUSDT'] = dict(t=900, peak=102.5, atr=0.01, body=4.0, vol_x=5.0, until=4500, firing=True)
    real = SimpleNamespace(armed=False, limits=RealSettings(strategy='pump'), free_slots=lambda: 1, state=dict(positions={}))
    quotes = {'XUSDT': dict(bid=102.0, ask=102.01, t=1000)}
    eng = SimpleNamespace(settings=s, paper=paper, pump=live, real=real, errors={}, model=None, store=store,
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']), rings={})
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    asyncio.run(Engine.enter_pump(eng, dict(live.pending['XUSDT'], symbol='XUSDT'), 1000))
    assert 'XUSDT' in paper.positions['H']
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    quotes['XUSDT']['t'] = 1000 + s.pump_hold_min * 60 + 5
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' not in paper.positions['H']
