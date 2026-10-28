"""Training targets from the minute path after a decision.

simulate() walks minute highs/lows: exchange stop, break-even move after +1R, end of the labelling horizon.
Inside one minute the stop is checked first (conservative) and break-even becomes active from the next minute.
A stop fills at its price, or at the minute open when the minute already opens beyond it (gap), like on the exchange.
"""
import numpy as np
from .bars import C

MAX_MISSING = 30     # labels with more unknown minutes than this inside the horizon are dropped


def simulate(high, low, close, start, entry, stop, be_trigger, be_stop, d, horizon, open_=None):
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
    op = open_[idx] if open_ is not None else None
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
    if op is not None:
        o = op[stop_rows, s[stop_rows]]
        dd = d[stop_rows, 0]
        price[stop_rows] = np.where(dd * o < dd * price[stop_rows], o, price[stop_rows])
    reason[stop_rows] = 1
    be_rows = be_first & (e < horizon)
    minutes[be_rows] = e[be_rows] + 1
    price[be_rows] = be_stop[be_rows, 0]
    if op is not None:
        o = op[be_rows, e[be_rows]]
        dd = d[be_rows, 0]
        price[be_rows] = np.where(dd * o < dd * price[be_rows], o, price[be_rows])
    reason[be_rows] = 2
    minutes[~inside & (reason == 0)] = -1
    return minutes, price, reason


def settlements(times, raw_rate):
    """Minutes with a settled funding rate: Binance writes the paid rate at the settlement minute (a full hour; every
    8, 4 or 1 h depending on the coin), a single value between unknown minutes. Runs of minute values (the predicted rate the live feed stored before 26.10)
    are not settlements."""
    rate = np.asarray(raw_rate, dtype=np.float64)
    ok = np.isfinite(rate)
    prev, nxt = np.r_[False, ok[:-1]], np.r_[ok[1:], False]
    return ok & ~prev & ~nxt & (np.asarray(times) % 3600 == 0)


def funding_paid(times, rate, start, minutes, d):
    """Funding the position pays (fraction of notional): longs pay a positive settled rate. rate: raw minute column
    (NaN except at settlements)."""
    at_funding = settlements(times, rate)
    cum = np.concatenate([[0.0], np.cumsum(np.where(at_funding, rate, 0.0))])
    end = np.minimum(start + np.maximum(minutes, 0), len(times) - 1)
    return d * (cum[end + 1] - cum[start + 1])


def entry_labels(times, x, at, grid_pct, settings, raw=None):
    """Net result (% of notional, after fees, slippage, spread and funding) of LONG and SHORT entries at the close of
    minute `at` for every stop level, and the minutes held. Returns (side -> (len(at) x len(grid)) result, side -> minutes),
    NaN / -1 where the path is too short or has more than MAX_MISSING unknown minutes (flat filled candles).
    raw: the minute rows before fill() (funding settlements, missing minutes); x itself when not given."""
    raw = x if raw is None else raw
    high, low, close, open_ = x[:, C['high']], x[:, C['low']], x[:, C['close']], x[:, C['open']]
    gap = np.concatenate([[0], np.cumsum(np.isnan(raw[:, C['close']]))])
    spread = np.nan_to_num(x[:, C['spread_bps']], nan=2.0) / 1e4
    cost = settings.round_trip_cost()
    at = np.asarray(at, dtype=np.int64)
    hz = settings.label_horizon_min
    holes = gap[np.minimum(at + hz + 1, len(close))] - gap[np.minimum(at + 1, len(close))] > MAX_MISSING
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
            m, price, _ = simulate(high, low, close, at, entry, stop, trigger, be, d, hz, open_)
            gross = sign * (price / entry - 1)
            net = gross - cost - funding_paid(times, raw[:, C['funding_rate']], at, m, sign)
            bad = (m < 0) | holes
            res[:, j] = np.where(bad, np.nan, net * 100)
            mins[:, j] = np.where(bad, -1, m)
        out[side], held[side] = res, mins
    return out, held


def fast_labels(times, x, at, grid_pct, settings, raw=None):
    """Fast target (owner 26.10): LONG and SHORT entries at the close of minute `at` for every stop level, with a take
    order at +fast_take_pct net (entry +- take + round-trip cost) and a market close after fast_horizon_min minutes.
    Stop and take in the same minute count as the stop (conservative); a stop fills at its price or at the minute open
    beyond it. Returns (side -> (len(at) x len(grid)) net %, side -> minutes held) like entry_labels; funding left out
    (minutes-long holds). NaN / -1 where the path is too short or has unknown minutes."""
    raw = x if raw is None else raw
    high, low, close, open_ = x[:, C['high']], x[:, C['low']], x[:, C['close']], x[:, C['open']]
    gap = np.concatenate([[0], np.cumsum(np.isnan(raw[:, C['close']]))])
    spread = np.nan_to_num(x[:, C['spread_bps']], nan=2.0) / 1e4
    cost = settings.round_trip_cost()
    take_net = settings.fast_take_pct / 100
    at = np.asarray(at, dtype=np.int64)
    hz = settings.fast_horizon_min
    n = len(close)
    steps = np.arange(1, hz + 1)
    idx = at[:, None] + steps[None, :]
    inside = idx[:, -1] < n
    idx = np.minimum(idx, n - 1)
    hi, lo, op = high[idx], low[idx], open_[idx]
    holes = gap[np.minimum(at + hz + 1, n)] - gap[np.minimum(at + 1, n)] > 0
    out, held = {}, {}
    rows = np.arange(len(at))
    for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
        entry = close[at] * (1 + sign * spread[at] / 2)
        adverse = sign * np.where(sign > 0, lo, hi)
        favour = sign * np.where(sign > 0, hi, lo)
        take = sign * entry * (1 + sign * (take_net + cost))
        hit_take = favour >= take[:, None]
        k = np.where(hit_take.any(1), hit_take.argmax(1), hz)
        last = close[idx[:, -1]]
        res = np.full((len(at), len(grid_pct)), np.nan)
        mins = np.full((len(at), len(grid_pct)), -1, dtype=np.int64)
        for j, pct in enumerate(grid_pct):
            stop = entry * (1 - sign * pct / 100)
            hit_stop = adverse <= (sign * stop)[:, None]
            s = np.where(hit_stop.any(1), hit_stop.argmax(1), hz)
            stopped = (s <= k) & (s < hz)
            took = (k < s) & (k < hz)
            o = op[rows, np.minimum(s, hz - 1)]
            fill_stop = np.where(sign * o < sign * stop, o, stop)
            net = np.where(stopped, sign * (fill_stop / entry - 1) - cost,
                           np.where(took, take_net, sign * (last / entry - 1) - cost))
            m = np.where(stopped, s + 1, np.where(took, k + 1, hz))
            bad = ~inside | holes
            res[:, j] = np.where(bad, np.nan, net * 100)
            mins[:, j] = np.where(bad, -1, m)
        out[side], held[side] = res, mins
    return out, held


def grid_labels(times, x, at, grid_pct, settings, raw=None):
    """Goal 4 (owner 28.10, only what the entry AI learns): LONG and SHORT entries at the close of minute `at` for every
    stop level; the position is split into settings.grid_parts equal parts with take orders at +1, +2 ... x
    settings.grid_step_pct net. After each take the stop moves one step behind it: the first take -> break-even (net 0),
    the second -> +1 step, and so on. After settings.entry_label_min minutes the rest is closed at market. A stop and a
    new take in the same minute count as the stop (conservative); a stop moved in a minute that closes beyond it counts as
    hit in that minute (the price came back through it after the take). Returns (side -> (len(at) x len(grid)) net % of the whole position,
    side -> minutes until the last part closed) like entry_labels; NaN / -1 where the path is too short or has unknown
    minutes."""
    raw = x if raw is None else raw
    high, low, close, open_ = x[:, C['high']], x[:, C['low']], x[:, C['close']], x[:, C['open']]
    gap = np.concatenate([[0], np.cumsum(np.isnan(raw[:, C['close']]))])
    spread = np.nan_to_num(x[:, C['spread_bps']], nan=2.0) / 1e4
    cost = settings.round_trip_cost()
    parts, step = int(settings.grid_parts), settings.grid_step_pct / 100
    at = np.asarray(at, dtype=np.int64)
    hz = settings.entry_label_min
    n = len(close)
    idx = np.minimum(at[:, None] + np.arange(1, hz + 1)[None, :], n - 1)
    inside = at + hz < n
    holes = gap[np.minimum(at + hz + 1, n)] - gap[np.minimum(at + 1, n)] > 0
    bad = ~inside | holes
    hi, lo, op = high[idx], low[idx], open_[idx]
    last = close[idx[:, -1]]
    out, held = {}, {}
    for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
        entry = close[at] * (1 + sign * spread[at] / 2)
        favour = sign * (np.where(sign > 0, hi, lo) / entry[:, None] - 1) - cost       # best net % of each minute (/100)
        adverse = sign * (np.where(sign > 0, lo, hi) / entry[:, None] - 1)            # worst gross move
        opened = sign * (op / entry[:, None] - 1)
        closed = sign * (close[idx] / entry[:, None] - 1)
        best = np.floor(favour / step + 1e-9).clip(0, parts)                         # takes reachable in the minute
        res = np.full((len(at), len(grid_pct)), np.nan)
        mins = np.full((len(at), len(grid_pct)), -1, dtype=np.int64)
        for j, pct in enumerate(grid_pct):
            k = np.zeros(len(at))                     # takes filled so far
            done = np.zeros(len(at), bool)
            exit_net = np.full(len(at), np.nan)       # net of the parts left when they close
            when = np.full(len(at), hz, dtype=np.int64)
            for m in range(hz):
                stop = np.where(k > 0, (k - 1) * step + cost, -pct / 100)              # stop as gross move
                hit = ~done & (adverse[:, m] <= stop)
                fill = np.where(k > 0, stop, np.minimum(stop, opened[:, m]))           # initial stop: a gap fills worse
                exit_net = np.where(hit, fill - cost, exit_net)
                when = np.where(hit, m + 1, when)
                done |= hit
                new = ~done & (best[:, m] > k)
                k = np.where(new, best[:, m], k)
                full = new & (k >= parts)
                when = np.where(full, m + 1, when)
                done |= full
                moved = new & ~full & (closed[:, m] <= (k - 1) * step + cost)           # the moved stop hit at once
                exit_net = np.where(moved, (k - 1) * step, exit_net)
                when = np.where(moved, m + 1, when)
                done |= moved
            exit_net = np.where(done, exit_net, sign * (last / entry - 1) - cost)
            exit_net = np.where(k >= parts, 0.0, exit_net)
            net = (step * k * (k + 1) / 2 + (parts - k) * exit_net) / parts
            res[:, j] = np.where(bad, np.nan, net * 100)
            mins[:, j] = np.where(bad, -1, when)
        out[side], held[side] = res, mins
    return out, held


def hour_path(x, at, minutes, raw=None):
    """Owner 28.10: how good an entry was within its first `minutes` (shown on the test, not learned): for LONG and
    SHORT entries at the close of minute `at`, the best price reached (% from the entry close, before costs), the worst
    price before that best one (% , <= 0) and the minute it came. Returns side -> (len(at) x 3) float32, NaN where the
    path is too short or has unknown minutes."""
    raw = x if raw is None else raw
    at = np.asarray(at, dtype=np.int64)
    n = len(x)
    out = {side: np.full((len(at), 3), np.nan, np.float32) for side in ('LONG', 'SHORT')}
    if not len(at) or minutes < 1:
        return out
    gap = np.concatenate([[0], np.cumsum(np.isnan(raw[:, C['close']]))])
    idx = at[:, None] + np.arange(1, minutes + 1)[None, :]
    bad = (idx[:, -1] >= n) | (gap[np.minimum(at + minutes + 1, n)] - gap[np.minimum(at + 1, n)] > 0)
    idx = np.minimum(idx, n - 1)
    entry = x[at, C['close']][:, None]
    high, low = x[idx, C['high']] / entry - 1, x[idx, C['low']] / entry - 1
    rows = np.arange(len(at))
    for side, fav, adv in (('LONG', high, low), ('SHORT', -low, -high)):
        k = np.argmax(np.where(np.isfinite(fav), fav, -np.inf), axis=1)
        worst = np.minimum.accumulate(np.where(np.isfinite(adv), adv, np.inf), axis=1)[rows, k]
        o = out[side]
        o[:, 0] = np.where(bad, np.nan, fav[rows, k] * 100)
        o[:, 1] = np.where(bad, np.nan, np.minimum(worst, 0) * 100)
        o[:, 2] = np.where(bad, np.nan, k + 1)
    return out


def exit_rows(times, x, trades, settings, checkpoints=8, rng=None, lam=None):
    """Rows for the exit AI. trades: arrays (entry index, sign, stop pct). For random moments while the trade is still
    open under the stop/break-even rule (trades live up to exit_trade_min, longer than the entry labels, so the AI also
    learns old positions), the target is the change of the result if held up to exit_horizon minutes more, minus the
    time it keeps the slot busy (lam % per hour, the entry recipe's time cost; default hold_cost_pct_per_h;
    positive = holding pays).
    Returns (row minute indices, state matrix, state names, target %)."""
    names = ['pos_unrealized', 'pos_best', 'pos_hours', 'pos_stop_pct', 'pos_to_stop', 'pos_be_on', 'pos_side']
    lam = settings.hold_cost_pct_per_h if lam is None else lam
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
    open_ = x[:, C['open']]
    m, _, _ = simulate(high, low, close, i, entry, stop0, trig, be, sign, settings.exit_trade_min, open_)
    life = np.where(m <= 0, settings.exit_trade_min, m)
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
    more, price, _ = simulate(high, low, close, p, e, stop, np.where(be_on, np.nan, trig[trade]), be[trade], s,
                              settings.exit_horizon_min, open_)
    final = s * (price / e - 1)
    more = np.where(more < 0, settings.exit_horizon_min, more)
    state = np.column_stack([now * 100, best * 100, k / 60, pct[trade], s * (close[p] / stop - 1) * 100, be_on, s])
    return p, state.astype(np.float32), names, (final - now) * 100 - lam * more / 60


def checkpoint_minutes(end, step, fast=0):
    """Minutes after the entry when the exit AI decides, before minute `end`: every minute up to `fast` (exclusive),
    then every `step` minutes (owner 27.10: GRASS hit +2.2 % in its first 5 minutes, before the first 5-minute check)."""
    return np.concatenate([np.arange(1, min(fast, end)), np.arange(max(fast, step), end, step)]).astype(np.int64)


def checkpoint_index(m, step, fast=0):
    """Position of checkpoint minute m (from checkpoint_minutes) among a trade's checkpoints."""
    m = np.asarray(m, np.int64)
    s0 = max(fast, step)
    return np.where(m < fast, m - 1, max(fast - 1, 0) + (m - s0) // step)


def is_checkpoint(m, step, fast=0):
    return m < fast or m % step == 0


def exit_paths(times, x, trades, settings, step=5, fast=0):
    """Whole test trades for checking the exit AI the way the bot uses it: at checkpoint_minutes (every minute up to
    `fast`, then every `step` minutes) while the trade is still open under the stop/break-even rule. Returns (row minute indices, state matrix, trade
    number per row, result in % if closed at that row, result in % of the rule exit per trade, minutes of the rule exit
    per trade). Trades live up to exit_trade_min; ones whose path runs past the data are left out. Costs are left out:
    a trade pays them once whichever way it ends."""
    names = ['pos_unrealized', 'pos_best', 'pos_hours', 'pos_stop_pct', 'pos_to_stop', 'pos_be_on', 'pos_side']
    high, low, close = x[:, C['high']], x[:, C['low']], x[:, C['close']]
    cost = settings.round_trip_cost()
    i, sign, pct = (np.asarray(v, dtype=np.float64) for v in trades)
    empty = (np.empty(0, np.int64), np.empty((0, len(names)), np.float32), np.empty(0, np.int64), np.empty(0), np.empty(0),
             np.empty(0))
    if not len(i):
        return empty
    i = i.astype(np.int64)
    entry = close[i]
    dist = pct / 100
    stop0, trig, be = entry * (1 - sign * dist), entry * (1 + sign * dist * settings.be_at_r), entry * (1 + sign * cost)
    m, price, _ = simulate(high, low, close, i, entry, stop0, trig, be, sign, settings.exit_trade_min, x[:, C['open']])
    rule = sign * (price / entry - 1) * 100
    rows, states, tid, now = [], [], [], []
    for n in np.flatnonzero(m > 0):
        k = checkpoint_minutes(m[n], step, fast)   # still open after minute k (it ends at minute m)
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
        return empty[:4] + (rule, m.astype(np.float64))
    return (np.concatenate(rows), np.vstack(states).astype(np.float32), np.concatenate(tid), np.concatenate(now), rule,
            m.astype(np.float64))


def trade_windows(x, trades, settings):
    """Minute path of each trade after its entry minute, as results relative to the entry close in the trade's
    direction (fractions): favourable extreme, adverse extreme and close of every minute, exit_trade_min minutes.
    NaN past the data. float32 (trades x minutes x 3)."""
    i, sign = (np.asarray(v) for v in trades[:2])
    i = i.astype(np.int64)
    n, horizon = len(x), settings.exit_trade_min
    out = np.full((len(i), horizon, 3), np.nan, np.float32)
    if not len(i):
        return out
    idx = i[:, None] + np.arange(1, horizon + 1)[None, :]
    inside = idx < n
    idx = np.minimum(idx, n - 1)
    entry = x[i, C['close']][:, None]
    s = sign[:, None]
    high, low, close = x[idx, C['high']], x[idx, C['low']], x[idx, C['close']]
    fav = np.where(s > 0, high, low)
    adv = np.where(s > 0, low, high)
    for j, v in enumerate((fav, adv, close)):
        out[:, :, j] = np.where(inside, s * (v / entry - 1), np.nan)
    return out


def trail_sim(win, tid, start, best, stop, trig, cost, trail, only_profit, decide=None, step=5, fast=0, min_trail=0.0):
    """Rest of trades under the stop / break-even rule plus a trailing stop `trail` (fraction of price) behind the best
    price, from minute `start` (the minute already passed) to the end of the window. Vectorized over rows: win
    (trades x minutes x 3) from trade_windows, tid the trade of each row, best / stop the state at `start` (fractions
    relative to the entry), trig the break-even trigger, cost the break-even stop. only_profit: the trailing stop never
    goes below break-even (it starts once it would lock in a profit). trail may be a scalar or per row; np.inf = no
    trailing. decide(rows, minute) -> (close now, new trail) is asked at checkpoint_minutes(step, fast) for the open
    rows (the exit AI: close at the minute's close, or set the trailing distance; the new distance moves the stop at
    once, like the bot). Inside a minute the stop is checked first, like simulate(). A trailing stop moved (at the
    minute's close, like the bot) to or past that close closes the trade at the close, not at the stop level (owner
    27.10, GRASS: such a stop would trigger at once, the exchange refuses it and the bot closes at market). min_trail:
    smallest trailing distance (owner 28.10, Settings.trail_floor; closer ones are widened to it). Returns (result
    fraction, minute of the exit)."""
    rows = len(tid)
    horizon = win.shape[1]
    start = np.asarray(start, np.int64)
    best, stop = np.array(best, np.float64), np.array(stop, np.float64)
    trail = np.fmax(np.array(np.broadcast_to(np.asarray(trail, np.float64), (rows,))), min_trail)
    trig, cost = np.broadcast_to(np.asarray(trig, np.float64), (rows,)), float(cost)
    result, minute = np.full(rows, np.nan), np.full(rows, horizon, np.int64)
    active = start < horizon
    for m in range(int(start.min()) + 1 if rows else 1, horizon + 1):
        live = np.flatnonzero(active & (start < m))
        if not len(live):
            if not active.any():
                break
            continue
        fav, adv, clo = (win[tid[live], m - 1, j].astype(np.float64) for j in range(3))
        hit = adv <= stop[live]
        done = live[hit]
        result[done], minute[done] = stop[done], m
        active[done] = False
        keep = ~hit
        live, fav, clo = live[keep], fav[keep], clo[keep]
        b = np.fmax(best[live], fav)
        best[live] = b
        s = np.where(b >= trig[live], np.maximum(stop[live], cost), stop[live])
        level = b - trail[live]
        if only_profit:
            level = np.where(level >= cost, level, -np.inf)
        stop[live] = np.fmax(s, level)
        end = (m == horizon) | np.isnan(clo)
        if decide is not None and is_checkpoint(m, step, fast):
            ask = ~end
            if ask.any():
                close, new = decide(live[ask], m)       # new NaN: keep the trailing distance
                trail[live[ask]] = np.where(np.isnan(new), trail[live[ask]], np.fmax(new, min_trail))
                end[np.flatnonzero(ask)[close]] = True
                level = b - trail[live]
                if only_profit:
                    level = np.where(level >= cost, level, -np.inf)
                stop[live] = np.fmax(stop[live], level)
        end |= level >= clo           # the trailing stop moved to / past the price: closed at market (not at its level)
        done = live[end]
        result[done], minute[done] = np.nan_to_num(clo[end], nan=0.0), m
        active[done] = False
    return result, minute
