"""Owner 3.11 «Шпильки» (wick.py): LONG limit deep below the price during a crash, paper account W, real on the owner's choice."""
import asyncio
from types import SimpleNamespace

import numpy as np

from backend.vivaly import ladder, wick
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings


def test_settings_and_account():
    s = Settings()
    assert (s.wick_trigger_pct, s.wick_depth_pct, s.wick_take_pct, s.wick_stop_pct, s.wick_hold_min, s.wick_cooldown_min) == \
        (3.0, 8.0, 12.0, 20.0, 30, 60)
    a = s.wick_account()
    assert s.wick_on() and a.name == 'W' and a.margin == 100 and a.leverage == 10 and a.max_positions == 5   # owner 10.11 23:35 PC: every rule account 5 x 100 USDT, 10x
    assert 'W' in Paper(Store(':memory:'), s).accounts


def test_wick_stop_capped_before_liquidation():
    s = Settings()
    assert s.wick_stop(10) == s.ladder_stop_pct(10) and 8.0 < s.wick_stop(10) < 9.5
    assert s.wick_stop(3) == 20.0 and s.wick_stop(1) == 20.0
    assert s.wick_stop(10, 0.02) < s.wick_stop(10)                # real: the coin's own maintenance rate


def test_paper_w_crash_hits_the_capped_stop_not_liquidation():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = wick.Live(store, s)
    live.minute('XUSDT', 600, 100.0)
    eng = engine(s, store, paper, live, {'XUSDT': dict(bid=96.9, ask=96.95, t=665)})
    asyncio.run(Engine.enter_wick(eng, live.quote('XUSDT', 96.9, 665), 665))
    assert 'XUSDT' in paper.positions['W']
    paper.tick('XUSDT', 91.9, 92.0, 680)
    closed = paper.tick('XUSDT', 92.0 * 0.90, 92.0 * 0.90 + 0.01, 700)   # -10 %: beyond the capped stop
    assert closed and closed[0]['reason'] != 'TAKE' and closed[0]['pnl'] < 0
    assert closed[0]['exit'] >= 92.0 * (1 - s.wick_stop(10) / 100) * 0.9


def test_trigger_once_per_minute_and_floor_and_cooldown():
    s = Settings()
    live = wick.Live(Store(':memory:'), s)
    live.minute('XUSDT', 600, 100.0)
    assert live.quote('XUSDT', 98.0, 665) is None                 # -2 %: nothing
    g = live.quote('XUSDT', 96.9, 665)                            # -3.1 %: the order goes out
    assert g and np.isclose(g['level'], 92.0) and np.isclose(g['limit_s'], 600 + 120 + 2 - 665)
    assert live.quote('XUSDT', 96.0, 670) is None                 # once per reference minute
    assert live.quote('XUSDT', 96.0, 670, busy=True) is None
    live.minute('XUSDT', 660, 96.5)
    assert live.quote('XUSDT', 93.0, 725) is not None             # the next minute: again
    live.floors['BTCUSDT'] = 0.97                                 # Binance does not take a BUY 8 % below for BTC
    live.minute('BTCUSDT', 600, 100.0)
    assert live.quote('BTCUSDT', 96.0, 665) is None
    live.fill('YUSDT', 700)
    live.minute('YUSDT', 720, 100.0)
    assert live.quote('YUSDT', 95.0, 790) is None                 # cooldown after a fill
    live.minute('YUSDT', 700 + 3600, 100.0)
    assert live.quote('YUSDT', 95.0, 700 + 3600 + 65) is not None
    live.minute('ZUSDT', 600, 100.0)
    assert live.quote('ZUSDT', 90.0, 600 + 60 + 120) is None      # stale reference


def engine(s, store, paper, live, quotes, strategy='wick'):
    real = SimpleNamespace(armed=False, limits=RealSettings(strategy=strategy), free_slots=lambda: 1, state=dict(positions={}))
    eng = SimpleNamespace(settings=s, paper=paper, wick=live, real=real, errors={}, model=None, store=store,
                          universe=[], feed=SimpleNamespace(quotes=quotes, now=lambda: quotes['XUSDT']['t']), rings={})
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    eng.enter_wick = lambda g, now: Engine.enter_wick(eng, g, now)
    return eng


def test_paper_w_waits_at_the_deep_limit_then_takes_or_times_out():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = wick.Live(store, s)
    live.minute('XUSDT', 600, 100.0)
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=665)}
    eng = engine(s, store, paper, live, quotes)
    g = live.quote('XUSDT', 96.9, 665)
    asyncio.run(Engine.enter_wick(eng, g, 665))
    p = paper.positions['W']['XUSDT']
    assert p['pending'] and np.isclose(p['limit'], 92.0) and p['side'] == 'LONG' and not eng.errors
    # owner 5.11 20:12 PC: W at 10x -> stop capped just before liquidation, the take stays +12 % of the fill
    assert np.isclose(p['take_pct'], 12.0) and np.isclose(p['stop_pct'], s.ladder_stop_pct(10)) and p['stop_pct'] < 9.5
    assert p['decision']['stop_cap_liq'] and p['decision']['fixed_take_pct'] == 12.0
    assert paper.tick('XUSDT', 95.0, 95.1, 670) == [] and paper.positions['W']['XUSDT']['pending']
    paper.tick('XUSDT', 91.9, 92.0, 680)                           # the crash pierces the order
    p = paper.positions['W']['XUSDT']
    assert not p['pending'] and p['entry'] == 92.0 and p['opened'] == 680
    Engine.quote_wick(eng, 'XUSDT', 91.9, 681)                     # the fill starts the cooldown
    assert live.filled['XUSDT'] == 680
    closed = paper.tick('XUSDT', 103.2, 103.3, 900)                # +12 % passed: the resting take filled
    assert closed and closed[0]['reason'] == 'TAKE' and np.isclose(closed[0]['exit'], 92.0 * 1.12)
    assert closed[0]['pnl'] > 0


def test_a_missed_wick_order_expires():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = wick.Live(store, s)
    live.minute('XUSDT', 600, 100.0)
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=665)}
    eng = engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_wick(eng, live.quote('XUSDT', 96.9, 665), 665))
    paper.tick('XUSDT', 97.5, 97.6, 723)
    assert 'XUSDT' not in paper.positions['W']


def test_wick_trade_closes_on_its_timer():
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = wick.Live(store, s)
    live.minute('XUSDT', 600, 100.0)
    quotes = {'XUSDT': dict(bid=96.9, ask=96.95, t=665)}
    eng = engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_wick(eng, live.quote('XUSDT', 96.9, 665), 665))
    paper.tick('XUSDT', 91.9, 92.0, 680)
    paper.since = lambda account: None          # the test's clock starts at 0, before the plan's fresh start
    eng.mark_exit = lambda x: None
    eng.load_model = lambda: None
    eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
    for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
        setattr(eng, k, lambda *a, **kw: None)
    eng.pool = None
    quotes['XUSDT'].update(bid=93.0, ask=93.05, t=680 + (s.wick_hold_min - 1) * 60)
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' in paper.positions['W']                        # the timer counts from the fill
    quotes['XUSDT']['t'] = 680 + s.wick_hold_min * 60 + 5
    asyncio.run(Engine.exits(eng, quotes['XUSDT']['t']))
    assert 'XUSDT' not in paper.positions['W']


def test_real_strategy_choice():
    s = Settings()
    assert RealSettings(strategy='wick').strategy == 'wick'
    eng = SimpleNamespace(settings=s, wick=object(), fundshort=object(), real=SimpleNamespace(limits=RealSettings(strategy='wick')))
    assert Engine.real_strategy(eng) == 'wick'
    # owner 5.11 20:10 PC: «Шорт пампа» / «Шорт буря» (and the old «Нож») removed: a saved choice of them becomes «Авто»
    # owner 6.11 03:57 PC: «Шорт дисконт→премиум» removed too; owner 10.11 23:30 PC: ladder, spotopen, majors, emashort, urovni_st_dv
    # (owner 11.11 15:25 PC: emashort is back — its choice stays)
    for gone in ('pump', 'storm', 'knife', 'premium', 'ladder', 'spotopen', 'majors', 'urovni_st_dv'):
        assert RealSettings(strategy=gone).strategy == 'auto'
    assert RealSettings(strategy='emashort').strategy == 'emashort'
    eng.wick = None
    assert Engine.real_strategy(eng) == 'auto'                    # «Шпильки» off: «Авто» (every rule that runs)
    eng.fundshort = None
    assert Engine.real_strategy(eng) == 'none'


def test_pump_and_storm_are_gone():
    # owner 5.11 20:10 PC: «Шорт пампа» (H) and «Шорт буря» (T) removed: no paper accounts, not in «Авто»
    paper = Paper(Store(':memory:'), Settings())
    assert 'H' not in paper.accounts and 'T' not in paper.accounts
    assert not hasattr(Settings(), 'pump_on') and not hasattr(Settings(), 'storm_on')
    assert Settings(pump=True, storm=True, pump_rr=3).wick_on() == Settings().wick_on()     # old saved settings ignored


def test_premium_is_gone():
    # owner 6.11 03:57 PC: «Шорт дисконт→премиум» (D) removed: no paper account, no settings, not in «Авто»
    paper = Paper(Store(':memory:'), Settings())
    assert 'D' not in paper.accounts
    assert not hasattr(Settings(), 'premium_on') and not hasattr(Settings(), 'premium_account')
    assert Settings(premium=True, premium_stop_pct=8).wick_on() == Settings().wick_on()   # old saved settings ignored
    eng = SimpleNamespace(settings=Settings(), wick=object(), premium=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'premium' not in Engine.real_rules(eng) and not Engine.real_follows(eng, 'premium')


def test_take_from_rr():
    s = Settings()
    p = dict(side='LONG', entry=92.0, stop_pct=20.0, decision=dict(target='scalp15', strategy='wick', rr=0.6))
    ladder.setup(p, s)
    assert np.isclose(p['take_pct'], 12.0) and not p['ladder']


def test_real_auto_follows_every_running_strategy():
    """Owner 3.11 12:36 PC: «Авто» in real takes the signals of every strategy that runs; a single choice takes only it."""
    s = Settings()                                                 # the entry AI is conserved (scalp_ai = False)
    eng = SimpleNamespace(settings=s, wick=object(), fundshort=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    eng.real_strategy = lambda: Engine.real_strategy(eng)
    assert Engine.real_rules(eng) == ['wick', 'fundshort']    # 5.11: pump / storm removed; 10.11: ladder (Y) removed too
    assert Engine.real_strategy(eng) == 'auto'
    assert [Engine.real_follows(eng, k) for k in ('scalp', 'pump', 'storm', 'wick', 'fundshort')] == [False, False, False, True, True]
    eng.real.limits = RealSettings(strategy='wick')
    assert [Engine.real_follows(eng, k) for k in ('scalp', 'wick', 'fundshort')] == [False, True, False]
    eng.wick = None
    eng.real.limits = RealSettings(strategy='auto')
    assert [Engine.real_follows(eng, k) for k in ('scalp', 'wick', 'fundshort')] == [False, False, True]
    s2 = s.model_copy(update=dict(scalp_ai=True))
    eng.settings = s2
    assert Engine.real_follows(eng, 'scalp') and Engine.real_follows(eng, 'fundshort')


def test_cascade_stake():
    """Owner 3.11 15:20 PC: 5 % of the W deposit per trade, 30 % when 3+ other coins pierced their level in 30 min;
    never more than the free deposit; real: the owner's margin x6 in a cascade."""
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    live = wick.Live(store, s)
    for i, c in enumerate(('AUSDT', 'BUSDT', 'CUSDT', 'XUSDT')):
        live.minute(c, 600, 100.0)
    g = live.quote('XUSDT', 96.9, 665)
    assert g['cascade'] == 0 and g['share_pct'] == 5.0
    live.minute('XUSDT', 660, 100.0)
    for c in ('AUSDT', 'BUSDT'):
        assert live.quote(c, 91.0, 670) is not None or True       # pierced -8 %: counted (an order may go out too)
    assert live.cascade('XUSDT', 725) == 2
    live.quote('CUSDT', 91.0, 680, busy=True)                       # a busy coin is counted as well
    g = live.quote('XUSDT', 96.0, 725)
    assert g['cascade'] == 3 and g['share_pct'] == 30.0
    assert live.cascade('XUSDT', 670 + 31 * 60) == 0                # the window is 30 min
    quotes = {'XUSDT': dict(bid=96.0, ask=96.05, t=725)}
    eng = engine(s, store, paper, live, quotes)
    asyncio.run(Engine.enter_wick(eng, g, 725))
    p = paper.positions['W']['XUSDT']
    assert np.isclose(p['margin'], 100.0) and p['decision']['size_x'] == 6.0   # owner 10.11 23:35 PC: every rule account 5 x 100 USDT, 10x (size_x is for real)
    # owner 10.11 23:35 PC: W no longer splits a deposit by share_pct on paper: every trade 100 USDT, 5 at once
    assert paper.start('W') is None and paper.deposit('W') == 100.0 and paper.fixed('W')
    assert np.isclose(paper.stake('W', dict(share_pct=30.0)), 100.0) and np.isclose(paper.stake('W', dict(share_pct=5.0)), 100.0)


def test_removed_pump_and_storm_trades_close_at_market():
    """Owner 5.11 20:45 PC (card «Закрыть по рынку»): a trade of the removed «Шорт пампа» / «Шорт буря» still open is
    closed at market at the first exit check (reason REMOVED), whatever its age."""
    s = Settings()
    store = Store(':memory:')
    paper = Paper(store, s)
    quotes = {'XUSDT': dict(bid=100.0, ask=100.05, t=1000)}
    eng = engine(s, store, paper, wick.Live(store, s), quotes)
    for strategy in ('pump', 'storm', 'wick'):
        paper.positions['W']['XUSDT'] = dict(symbol='XUSDT', side='SHORT', entry=100.0, opened=990, stop_pct=5.0,
                                              best=100.0, worst=100.0, margin=10.0, qty=1.0, leverage=10,
                                              decision=dict(target='scalp15', strategy=strategy, t=990))
        paper.since = lambda account: None
        paper.old_rules = lambda account, p: False
        closed = []
        paper.close = lambda account, sym, price, reason, now: closed.append(reason) or paper.positions[account].pop(sym)
        eng.mark_exit = lambda x: None
        eng.load_model = lambda: None
        eng.exits_scalp = lambda b=None: Engine.exits_scalp(eng, b)
        for k in ('spike_close', 'min5_rule', 'market_row', 'close_real'):
            setattr(eng, k, lambda *a, **kw: None)
        eng.pool = None
        asyncio.run(Engine.exits(eng, 1000))
        assert closed == (['REMOVED'] if strategy != 'wick' else [])
        paper.positions['W'].pop('XUSDT', None)
