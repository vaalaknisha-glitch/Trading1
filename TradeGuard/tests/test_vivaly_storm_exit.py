"""Owner 4.11 ~11:56 PC (card «Да, с проверкой 30 мин»): «Шорт буря» exits on its own rules, paper T and real alike:
stop 3 ATR above the peak (twice the «Шорт пампа» stop), take at the same price as before (1.5 R of the wider stop),
held up to 24 h, and closed once at minute 30 if the trade is in minus."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import pump
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings
from test_vivaly_storm import ring


def test_defaults_are_the_checked_exit():
    s = Settings()
    assert (s.storm_stop_atr, s.storm_rr, s.storm_hold_min, s.storm_check_min) == (3.0, 1.5, 1440, 30)
    # the take sits where the old one was: 1.5 R of a stop twice as wide = 3 R of the old stop
    assert np.isclose(s.storm_stop_atr * s.storm_rr, s.pump_stop_atr * s.pump_rr)


def test_storm_stop_is_three_atr_above_the_peak():
    s = Settings()
    live = pump.Live(Store(':memory:'), s)
    p = dict(peak=102.5, atr=0.01)
    assert np.isclose(live.storm_stop_pct(p, 100.0), (102.5 * 1.03 / 100 - 1) * 100, atol=1e-4)
    assert np.isclose(live.stop_pct(p, 100.0), (102.5 * 1.015 / 100 - 1) * 100, atol=1e-4)    # «Шорт пампа» unchanged


def test_storm_runs_without_the_pump_short():
    s = Settings(pump=False, storm=True)
    assert s.storm_on() and not s.pump_on()
    eng = SimpleNamespace(settings=s, pump=object(), wick=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    rules = Engine.real_rules(eng)
    assert 'storm' in rules and 'pump' not in rules
    assert not Settings(storm=False).storm_on()


def setup(swing=0.012, pump_on=True, strategy='storm'):
    s = Settings(pump=pump_on, storm=True)    # set here: #288 turns both off by default
    store = Store(':memory:')
    paper = Paper(store, s)
    live = pump.Live(store, s)
    t, x = ring(300, swing=swing)
    now = int(t[-1]) + 30
    live.pending['XUSDT'] = dict(t=int(t[-30]), peak=102.5, atr=0.01, body=4.0, vol_x=5.0, until=int(t[-1]) + 3600, firing=True)
    entered, closed = [], []

    async def enter(sym, side, stop_pct, decision):
        entered.append((stop_pct, decision))
        return True

    async def ai_close(sym, reason):
        closed.append(reason)
    real = SimpleNamespace(armed=True, limits=RealSettings(strategy=strategy), free_slots=lambda: 1, enter=enter,
                           error=lambda e: None, state=dict(positions={}), ai_close=ai_close, exit_seen=lambda *a: None)
    quotes = {'XUSDT': dict(bid=102.0, ask=102.01, t=now)}
    eng = SimpleNamespace(settings=s, paper=paper, pump=live, real=real, errors={}, wick=None, model=None, store=store,
                          rings={'XUSDT': SimpleNamespace(peek=lambda: (t, x))},
                          feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']))
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    eng.mark_exit = lambda x: None
    for k in ('spike_close', 'min5_rule', 'market_row'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    g = dict(live.pending['XUSDT'], symbol='XUSDT', minute=int(t[-1]))
    asyncio.run(Engine.enter_pump(eng, g, now))
    eng.closes = []
    eng.store = SimpleNamespace(event=lambda kind, trade: eng.closes.append(trade))
    return eng, paper, entered, closed, quotes, now


def test_paper_t_and_real_open_with_the_same_wide_exit():
    eng, paper, entered, _, _, _ = setup()
    s = eng.settings
    p = paper.positions['T']['XUSDT']
    d = p['decision']
    want = eng.pump.storm_stop_pct(dict(peak=102.5, atr=0.01), p['entry'])
    assert np.isclose(p['stop_pct'], want, atol=1e-3)
    assert (d['rr'], d['hold_min'], d['check_min'], d['max_leverage']) == (s.storm_rr, 1440, 30, s.storm_leverage)
    assert len(entered) == 1
    stop, rd = entered[0]
    assert rd['strategy'] == 'storm' and np.isclose(stop, rd['stop_pct'])
    assert (rd['rr'], rd['hold_min'], rd['check_min']) == (d['rr'], d['hold_min'], d['check_min'])
    h = paper.positions['H']['XUSDT']                      # «Шорт пампа» keeps its own stop
    assert np.isclose(h['stop_pct'], eng.pump.stop_pct(dict(peak=102.5, atr=0.01), h['entry']), atol=1e-3)


def test_storm_opens_with_the_pump_short_off():
    eng, paper, entered, _, _, _ = setup(pump_on=False, strategy='auto')
    assert 'XUSDT' in paper.positions['T'] and 'XUSDT' not in paper.positions.get('H', {})
    assert [d['strategy'] for _, d in entered] == ['storm']


def move(eng, quotes, now, minute, price):
    quotes['XUSDT'].update(bid=price, ask=price + 0.01, t=now + minute * 60)
    asyncio.run(Engine.exits_scalp(eng, quotes['XUSDT']['t']))


def test_losing_trade_closes_at_minute_30_winning_one_holds_to_24_h():
    eng, paper, _, _, quotes, now = setup()
    entry = paper.positions['T']['XUSDT']['entry']
    move(eng, quotes, now, 29, entry * 1.01)              # against us, but not minute 30 yet
    assert 'XUSDT' in paper.positions['T']
    move(eng, quotes, now, 30, entry * 1.01)
    assert 'XUSDT' not in paper.positions['T']
    assert eng.closes[-1]['reason'] == 'CHECK_30'

    eng, paper, _, _, quotes, now = setup()
    entry = paper.positions['T']['XUSDT']['entry']
    move(eng, quotes, now, 30, entry * 0.99)              # in plus at minute 30: kept
    move(eng, quotes, now, 31, entry * 1.01)              # later in minus: no second check
    move(eng, quotes, now, 600, entry * 1.01)             # past the «Шорт пампа» 480 minutes: still held
    assert 'XUSDT' in paper.positions['T']
    move(eng, quotes, now, 1440, entry * 0.995)
    assert 'XUSDT' not in paper.positions['T'] and eng.closes[-1]['reason'] == 'TIME_1440'


def test_real_storm_trade_gets_the_same_check():
    eng, paper, _, closed, quotes, now = setup()
    p = paper.positions['T']['XUSDT']
    eng.real.state['positions']['XUSDT'] = dict(p, entry=p['entry'])
    move(eng, quotes, now, 30, p['entry'] * 1.01)
    assert closed == ['CHECK_30']
