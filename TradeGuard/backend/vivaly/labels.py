"""Training targets from the minute path after a decision.

simulate() walks minute highs/lows: exchange stop, break-even move after +1R, end of the labelling horizon.
Inside one minute the stop is checked first (conservative) and break-even becomes active from the next minute.
"""
import numpy as np
from .bars import C


def simulate(high, low, close, start, entry, stop, be_trigger, be_stop, d, horizon):
    """Vectorized over rows. start: index of the minute after which the trade is held; prices are absolute.
    be_trigger NaN = break-even already active or not used. Returns (minutes held, exit price, reason code)
    reason: 0 horizon, 1 stop, 2 break-even stop. Rows whose path runs past the data get minutes = -1."""
    start = np.asarray(start, dtype=np.int64)
    n = len(close)
    steps = np.arange(1, horizon + 1)
    idx = start[:, None] + steps[None, :]
    inside = idx[:, -1] < n
    idx = np.minimum(idx, n - 1)
    hi, lo = high[idx], low[idx]
    d = np.asarray(d, dtype=np.float64)[:, None] * np.ones((1, 1))
    stop, entry = np.asarray(stop, dtype=np.float64)[:, None], np.asarray(entry, dtype=np.float64)[:, None]
    be_trigger, be_stop = np.asarray(be_trigger, dtype=np.float64)[:, None], np.asarray(be_stop, dtype=np.float64)[:, None]
    adverse = np.where(d > 0, lo, -hi)
    favour = np.where(d > 0, hi, -lo)
    hit_stop = adverse <= d * stop
    s = np.where(hit_stop.any(1), hit_stop.argmax(1), horizon)
    with np.errstate(invalid='ignore'):
        trig = favour >= d * be_trigger
    b = np.where(trig.any(1), trig.argmax(1), horizon)
    be_first = b < s
    after = steps[None, :] - 1 > b[:, None]
    hit_be = (adverse <= d * be_stop) & after
    e = np.where(hit_be.any(1), hit_be.argmax(1), horizon)
    minutes = np.full(len(start), horizon, dtype=np.int64)
    price = close[idx[:, -1]].astype(np.float64)
    reason = np.zeros(len(start), dtype=np.int8)
    stop_rows = (~be_first) & (s < horizon)
    minutes[stop_rows] = s[stop_rows] + 1
    price[stop_rows] = stop[stop_rows, 0]
    reason[stop_rows] = 1
    be_rows = be_first & (e < horizon)
    minutes[be_rows] = e[be_rows] + 1
    price[be_rows] = be_stop[be_rows, 0]
    reason[be_rows] = 2
    minutes[~inside & (reason == 0)] = -1
    return minutes, price, reason


def funding_paid(times, rate, start, minutes, d):
    """Funding the position pays (fraction of notional): longs pay a positive rate at 00/08/16 UTC."""
    at_funding = (times % 28800 == 0) & np.isfinite(rate)
    cum = np.concatenate([[0.0], np.cumsum(np.where(at_funding, rate, 0.0))])
    end = np.minimum(start + np.maximum(minutes, 0), len(times) - 1)
    return d * (cum[end + 1] - cum[start + 1])


def entry_labels(times, x, at, grid_pct, settings):
    """Net result (% of notional, after fees, slippage, spread and funding) of LONG and SHORT entries at the close of
    minute `at` for every stop level. Returns dict side -> (len(at) x len(grid)) array, NaN where the path is too short."""
    high, low, close = x[:, C['high']], x[:, C['low']], x[:, C['close']]
    spread = np.nan_to_num(x[:, C['spread_bps']], nan=2.0) / 1e4
    cost = settings.round_trip_cost()
    at = np.asarray(at, dtype=np.int64)
    out, held = {}, {}
    for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
        c0 = close[at]
        entry = c0 * (1 + sign * spread[at] / 2)
        d = np.full(len(at), sign)
        res = np.full((len(at), len(grid_pct)), np.nan)
        mins = np.full((len(at), len(grid_pct)), -1, dtype=np.int64)
        for j, pct in enumerate(grid_pct):
            dist = pct / 100
            stop = entry * (1 - sign * dist)
            trigger = entry * (1 + sign * dist * settings.be_at_r)
            be = entry * (1 + sign * cost)
            m, price, _ = simulate(high, low, close, at, entry, stop, trigger, be, d, settings.label_horizon_min)
            gross = sign * (price / entry - 1)
            net = gross - cost - funding_paid(times, x[:, C['funding_rate']], at, m, sign)
            res[:, j] = np.where(m >= 0, net * 100, np.nan)
            mins[:, j] = m
        out[side], held[side] = res, mins
    return out, held


def exit_rows(times, x, trades, settings, checkpoints=8, rng=None):
    """Rows for the exit AI. trades: arrays (entry index, sign, stop pct). For random moments while the trade is still
    open under the stop/break-even rule, the target is the change of the result if held up to exit_horizon minutes more
    (positive = holding pays). Returns (row minute indices, state matrix, state names, target %)."""
    names = ['pos_unrealized', 'pos_best', 'pos_hours', 'pos_stop_pct', 'pos_to_stop', 'pos_be_on', 'pos_side']
    rng = rng or np.random.default_rng(0)
    high, low, close = x[:, C['high']], x[:, C['low']], x[:, C['close']]
    cost = settings.round_trip_cost()
    i, sign, pct = (np.asarray(v) for v in trades)
    empty = (np.empty(0, np.int64), np.empty((0, len(names)), np.float32), names, np.empty(0))
    if not len(i):
        return empty
    i = i.astype(np.int64)
    entry = close[i]
    dist = pct / 100
    stop0, trig, be = entry * (1 - sign * dist), entry * (1 + sign * dist * settings.be_at_r), entry * (1 + sign * cost)
    m, _, _ = simulate(high, low, close, i, entry, stop0, trig, be, sign, settings.label_horizon_min)
    life = np.where(m == 0, settings.label_horizon_min, m)
    # checkpoints: random minutes inside the trade's life (the trade is still open there)
    k = rng.integers(1, np.maximum(life, 2)[:, None], size=(len(i), checkpoints))
    trade = np.repeat(np.arange(len(i)), checkpoints)
    k = k.ravel()
    keep = (life[trade] >= 3) & (i[trade] + k + settings.exit_horizon_min < len(close))
    trade, k = trade[keep], k[keep]
    pair = np.unique(np.column_stack([trade, k]), axis=0)
    if not len(pair):
        return empty
    trade, k = pair[:, 0], pair[:, 1]
    p = i[trade] + k
    s, e = sign[trade], entry[trade]
    # best price so far: running extreme from entry to p (cumulative per trade via max over the window)
    hmax = np.array([high[a + 1:b + 1].max() for a, b in zip(i[trade], p)])
    lmin = np.array([low[a + 1:b + 1].min() for a, b in zip(i[trade], p)])
    best = np.where(s > 0, hmax / e - 1, 1 - lmin / e)
    be_on = best >= dist[trade] * settings.be_at_r
    stop = np.where(be_on, be[trade], stop0[trade])
    now = s * (close[p] / e - 1)
    _, price, _ = simulate(high, low, close, p, e, stop, np.where(be_on, np.nan, trig[trade]), be[trade], s,
                           settings.exit_horizon_min)
    final = s * (price / e - 1)
    state = np.column_stack([now * 100, best * 100, k / 60, pct[trade], s * (close[p] / stop - 1) * 100, be_on, s])
    return p, state.astype(np.float32), names, (final - now) * 100


def exit_paths(times, x, trades, settings, step=5):
    """Whole test trades for checking the exit AI the way the bot uses it: every `step` minutes from minute `step`
    while the trade is still open under the stop/break-even rule. Returns (row minute indices, state matrix, trade
    number per row, result in % if closed at that row, result in % of the rule exit per trade). Costs are left out:
    a trade pays them once whichever way it ends."""
    names = ['pos_unrealized', 'pos_best', 'pos_hours', 'pos_stop_pct', 'pos_to_stop', 'pos_be_on', 'pos_side']
    high, low, close = x[:, C['high']], x[:, C['low']], x[:, C['close']]
    cost = settings.round_trip_cost()
    i, sign, pct = (np.asarray(v, dtype=np.float64) for v in trades)
    empty = (np.empty(0, np.int64), np.empty((0, len(names)), np.float32), np.empty(0, np.int64), np.empty(0), np.empty(0))
    if not len(i):
        return empty
    i = i.astype(np.int64)
    entry = close[i]
    dist = pct / 100
    stop0, trig, be = entry * (1 - sign * dist), entry * (1 + sign * dist * settings.be_at_r), entry * (1 + sign * cost)
    m, price, _ = simulate(high, low, close, i, entry, stop0, trig, be, sign, settings.label_horizon_min)
    rule = sign * (price / entry - 1) * 100
    rows, states, tid, now = [], [], [], []
    for n in np.flatnonzero(m > 0):
        k = np.arange(step, m[n], step)   # still open after minute k (it ends at minute m)
        if not len(k):
            continue
        a, s, e = i[n], sign[n], entry[n]
        p = a + k
        hmax = np.maximum.accumulate(high[a + 1:p[-1] + 1])[k - 1]
        lmin = np.minimum.accumulate(low[a + 1:p[-1] + 1])[k - 1]
        best = np.where(s > 0, hmax / e - 1, 1 - lmin / e)
        be_on = best >= dist[n] * settings.be_at_r
        stop = np.where(be_on, be[n], stop0[n])
        cur = s * (close[p] / e - 1)
        states.append(np.column_stack([cur * 100, best * 100, k / 60, np.full(len(k), pct[n]),
                                       s * (close[p] / stop - 1) * 100, be_on, np.full(len(k), s)]))
        rows.append(p)
        tid.append(np.full(len(k), n))
        now.append(cur * 100)
    rule = np.where(m > 0, rule, np.nan)
    if not rows:
        return empty[:4] + (rule,)
    return np.concatenate(rows), np.vstack(states).astype(np.float32), np.concatenate(tid), np.concatenate(now), rule
