"""Owner 8.11 22:50 PC «Лесенка по стакану» (thread «Динамическое ведение сделки по уровням», rule page
https://claude.ai/artifact/62yTDAXEA14ByQEKHVXRME, charts E:\\VivaBook\\razbory_strategij\\vedenie_sdelki\\kartinki_vhod_stakan\\):
a rule on the per-second deep book alone, no chart levels. Its own paper account C (1 trade x 100 USDT, 10x); real takes
it only when the owner ticks it (RealSettings.strategy 'stakan' or 'some'), not in «Авто».

The book: the recorder of the deep book (deep_book.py, a separate process) sends every per-second row of every coin it
records (37 fixed + 13 movers) to the bot over localhost UDP (port Settings.stakan_port); the bot trades the rows of the
coins of its own list. Rows are summed into bands of 0.1 % of the price (absolute log-price bins, so a band keeps its place
while the price moves): green = bids (buyers' limits), red = asks (sellers' limits), in USDT.

Owner's rule (his words, 8.11 22:50 PC: «цена идёт туда, где стакан пустой, и останавливается у следующей плотности»):
1. A dense band = a band of stakan_k x the typical band of its side (median band of the last 4 minutes) and at least
   stakan_min_usdt, that has stood for stakan_hold_s seconds.
2. SHORT «под стенкой»: the price is right under a dense red band (its lower edge within stakan_near_pct of the mid), the
   market buying stalled (buys - sells of the last 10 s <= 0, or a buy burst of the last minute did not eat the band), and
   below the price down to stakan_empty_pct there is no dense green band (empty side). LONG mirrored (over a green band,
   selling stalled, no dense red band above).
3. «Пустой стакан»: the dense band of our own side the price leaned on (within stakan_lean_pct) melts to under
   stakan_vanish of its biggest size without the price going through it -> enter towards the empty side at once.
4. Stop: just behind the band (its far edge + stakan_buffer_pct), at most stakan_stop_max_pct from the entry, else no trade.
   Later a closer dense band of our side moves the stop behind it (only tighter). The band we lean on eaten to under
   stakan_eaten of its biggest size while the price is within stakan_lean_pct -> close at market (WALL_EATEN).
5. Take = the ladder of dense bands of the other colour: the price goes through band n by stakan_break_pct -> the exit level
   moves to band n; a pullback to it closes at market (TAKE_LADDER). Timer stakan_hold_min.
6. Not against a vertical move (the price moved more than stakan_move_max_pct over 30 minutes towards our entry side is
   skipped), one trade per coin, a pause of stakan_cooldown_s after a signal.

Paper 09-10.11 (razbory_strategij/lesenka_stakan/razbor_schet_C_2026-11-10.md): 518 trades in 30 h, -106 USDT, deposit
100 -> 1. 86 % were «пустой стакан» entries (the owner never asked for them; a 3 x median threshold marks nothing dense in
a flat book, so «empty» held both ways and the entries went straight into the opposite walls), 301 of them a DOT / ONDO
loop (the cooldown check sat after the empty branch), the wall entries died by WALL_EATEN in ~30 s (flickering walls).
Owner 10.11 06:15 PC, five fixes: (a) stakan_empty_entry off, (b) the cooldown after an exit too, for every entry,
(c) a wall = stakan_k (5) x the AVERAGE band and >= stakan_min_usdt (500K), stood stakan_hold_s (900 s = 15 min, owner 10.11: young walls get eaten at once), optionally only
at a round price (stakan_round_only), (d) WALL_EATEN only below stakan_eaten (0.3) for stakan_eaten_s (10 s) running,
(e) checked on the recording first."""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from .deep_book import DTYPE, TOP

TITLE = 'Лесенка по стакану'
ACCOUNT = 'C'
ACCOUNTS = ('C', 'C2', 'C3')            # owner 10.11 19:42: C2 = first approach only, C3 = wall intact >= stakan_intact
STRATEGY = 'stakan'
PORT = 8806                     # localhost UDP: the recorder -> the bot (Settings.stakan_port)
BAND = 0.001                    # 0.1 % of the price
LN = math.log(1 + BAND)
TYP_S = 240                     # the typical band: the median over the last 4 minutes
FLOW_S = 60                     # market buys / sells kept for 60 s
MOVE_S = 1800                   # the vertical-move filter looks 30 minutes back
MAGIC = b'VB1\n'                # message head: magic + symbol + '\n' + the DTYPE row
MELT_S = 3                      # a band counts as melted / eaten after 3 seconds running below the threshold


def key_of(price):
    """The band of a price: floor(ln(price) / ln(1.001)); band k covers [edge(k), edge(k + 1))."""
    return int(math.floor(math.log(price) / LN))


def edge(key):
    return math.exp(key * LN)


# ---------------------------------------------------------------------- the wire
def pack(symbol, row):
    return MAGIC + symbol.encode() + b'\n' + np.asarray(row, DTYPE).tobytes()


def unpack(data):
    """(symbol, row) of a message, None for anything else."""
    if not data.startswith(MAGIC):
        return None
    i = data.find(b'\n', len(MAGIC))
    if i < 0 or len(data) - i - 1 != DTYPE.itemsize:
        return None
    return data[len(MAGIC):i].decode(), np.frombuffer(data[i + 1:], DTYPE)[0]


# ---------------------------------------------------------------------- bands of a row
def bands(row):
    """(bids, asks): {band key: USDT} from the 20 biggest levels of each side within ±15 % (bid_bps <= 0 <= ask_bps)."""
    mid = float(row['mid'])
    out = []
    for bps, usdt in ((row['bid_bps'], row['bid_usdt']), (row['ask_bps'], row['ask_usdt'])):
        d = {}
        for k in range(TOP):
            u = float(usdt[k])
            if not np.isfinite(u) or u <= 0:
                break
            price = mid * (1 + float(bps[k]) / 1e4)
            if price > 0:
                kk = key_of(price)
                d[kk] = d.get(kk, 0.0) + u
        out.append(d)
    return out[0], out[1]


def slow_exit(c, p, row, now, ratio, be_pct, delay=0):
    """Owner 10.11 17:43 PC, for an open trade of a book rule (paper or real): once the trade is at break-even (be_on by
    be_price_pct) and the market flow in our direction over the last 60 s has fallen below `ratio` of its peak since the
    entry (the peak is tracked from the 60th second, so the burst that made the signal does not count) while the price
    is still >= be_pct in our favour -> dict(close='FLOW_SLOW'). The peak lives in the position (fl_peak)."""
    if c is None or not ratio or now - float(p.get('opened') or now) < max(FLOW_S, delay):   # owner 10.11: not in the first flow_exit_delay_s
        return None
    mid = float(row['mid'])
    if not mid > 0:
        return None
    d = 1 if p['side'] == 'LONG' else -1
    roll = float(sum((b if d == 1 else a) for _, b, a in c.flow if np.isfinite(b) and np.isfinite(a)))
    p['fl_peak'] = max(float(p.get('fl_peak') or 0.0), roll)
    p['fl_last'] = roll
    # owner 11.11: the trade's own trigger (be_trigger: a share of the stop for near stops), be_pct when a trade has none
    trig = p.get('be_trigger')
    in_plus = d * (mid - float(trig)) >= 0 if trig else d * (mid / p['entry'] - 1) * 100 >= be_pct
    if p.get('be_on') and p['fl_peak'] > 0 and roll < ratio * p['fl_peak'] and in_plus:
        return dict(close='FLOW_SLOW')
    return None


def trail_stop(c, p, mid, d, own, side_own, thr_own, now, s, hold_s):
    """The stop moves behind the nearest dense band of our side (>= thr_own, stood hold_s, within stakan_empty_pct of the
    price), only tighter than the current stop. Returns dict(stop=level) or None; remembers the band in the position."""
    if thr_own is None:
        return None
    cands = []
    for k, u in own.items():
        if u < thr_own or (c.since.get((side_own, k)) is None) or now - c.since[(side_own, k)] < hold_s:
            continue
        near_edge = edge(k + 1) if d == 1 else edge(k)       # the edge towards the price
        gap = d * (mid - near_edge) / mid * 100
        if 0 <= gap <= s.stakan_empty_pct:
            cands.append((gap, k))
    if not cands:
        return None
    gap, k = min(cands)
    level = edge(k) * (1 - s.stakan_buffer_pct / 100) if d == 1 else edge(k + 1) * (1 + s.stakan_buffer_pct / 100)
    if d * (level - p['stop']) > abs(p['entry']) * 0.0002:
        p['st_lean'], p['st_lean_max'] = k, own.get(k, 0.0)
        p.pop('st_eaten_since', None)
        return dict(stop=level)
    return None


def manage_any(live, sym, p, row, now):
    """Owner 10.11 19:44 PC, the ONE exit of every strategy's open trade (paper or real) on a coin the book feed covers:
    (1) at break-even (be_price_pct, set by paper.py / real.py) the trade closes when the flow in our direction slows
    below book_exit_slow of its peak (FLOW_SLOW); (2) the stop follows the nearest dense band of our side that has stood
    book_exit_hold_s (only tighter). Returns None, dict(close=reason) or dict(stop=level)."""
    s = live.settings
    c = live.coins.get(sym)
    if c is None:
        return None
    mid = float(row['mid'])
    if not mid > 0:
        return None
    slow = slow_exit(c, p, row, now, s.book_exit_slow, s.be_price_pct, s.flow_exit_delay_s)
    if slow:
        return slow
    d = 1 if p['side'] == 'LONG' else -1
    bids, asks = bands(row)
    own = bids if d == 1 else asks
    thr_b, thr_a = live.thresholds(c)
    return trail_stop(c, p, mid, d, own, 'b' if d == 1 else 'a', thr_b if d == 1 else thr_a, now, s, s.book_exit_hold_s)


def typical(d):
    """The average band of one side of a row (0 without levels); owner 10.11: a wall is 5-10 x the average band."""
    return float(np.mean(list(d.values()))) if d else 0.0


def is_round(key):
    """The band holds a round price: 2 significant digits (0.87, 9.0, 2100) or a half step (0.875, 2150)."""
    lo, hi = edge(key), edge(key + 1)
    e = math.floor(math.log10(lo))
    for step in (10.0 ** (e - 1), 5 * 10.0 ** (e - 2)):
        if math.ceil(lo / step - 1e-9) * step < hi:
            return True
    return False


class Coin:
    __slots__ = ('typ_bid', 'typ_ask', 'flow', 'mids', 'since', 'dense_max', 'lean', 'last_t', 'rows', 'last_signal',
                 'melting', 'appr')

    def __init__(self):
        self.typ_bid = deque()      # (t, median bid band) of the last TYP_S seconds
        self.typ_ask = deque()
        self.flow = deque()         # (t, buy, sell) of the last FLOW_S seconds
        self.mids = deque()         # (t, mid) of the last MOVE_S seconds (one in 5 s)
        self.since = {}             # ('b'|'a', key) -> t the band has been dense since
        self.dense_max = {}         # ('b'|'a', key) -> biggest size while dense (for «пустой стакан» / eaten)
        self.lean = {}              # 'b' | 'a' -> the dense band the price leaned on (key)
        self.melting = {}           # 'b' | 'a' -> t since the band leaned on is below stakan_vanish of its biggest size
        self.appr = {}              # ('b'|'a', key) -> signals on this wall since it became dense (owner 10.11: C2 = the first)
        self.last_t = 0.0
        self.rows = 0
        self.last_signal = 0.0


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.coins: dict[str, Coin] = {}
        self.recent = store.get('stakan_recent', []) or []
        self.stats = store.get('stakan_stats', {}) or {}
        self.last_row = 0.0         # when the last row came from the recorder
        self.listening = False
        self.near: dict = {}        # symbol -> the last state (for the page): dense bands beside the price
        self.was_open: dict = {}    # symbol -> had an open trade of this rule at the last row (to start the cooldown)

    # ------------------------------------------------------------------ bookkeeping (as ema_short.Live)
    def save(self):
        self.store.set('stakan_recent', self.recent[-60:])
        self.store.set('stakan_stats', self.stats)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def count(self, key, now):
        day = time.strftime('%Y-%m-%d', time.gmtime(now))
        d = self.stats.setdefault(day, {})
        d[key] = d.get(key, 0) + 1
        for k in sorted(self.stats)[:-14]:
            self.stats.pop(k, None)

    # ------------------------------------------------------------------ the thresholds
    def thresholds(self, c):
        s = self.settings
        tb = float(np.mean([v for _, v in c.typ_bid])) if len(c.typ_bid) >= 30 else None
        ta = float(np.mean([v for _, v in c.typ_ask])) if len(c.typ_ask) >= 30 else None
        thr_b = max(s.stakan_k * tb, s.stakan_min_usdt) if tb else None
        thr_a = max(s.stakan_k * ta, s.stakan_min_usdt) if ta else None
        return thr_b, thr_a

    def dense(self, c, side, d, thr, now):
        """The keys of the dense bands of one side that have stood for stakan_hold_s; updates since / dense_max."""
        out = []
        if thr is None:
            return out
        live = set()
        for k, u in d.items():
            if u >= thr:
                sk = (side, k)
                live.add(sk)
                c.since.setdefault(sk, now)
                c.dense_max[sk] = max(c.dense_max.get(sk, 0.0), u)
                if now - c.since[sk] >= self.settings.stakan_hold_s:
                    out.append(k)
        for sk in [sk for sk in c.since if sk[0] == side and sk not in live]:
            c.since.pop(sk, None)
            c.appr.pop(sk, None)
        return out

    # ------------------------------------------------------------------ one per-second row
    def on_row(self, sym, row, now):
        """Feeds one row of the recorder. Returns a signal dict (side, price, stop, stop_pct, kind, lean) or None."""
        s = self.settings
        c = self.coins.get(sym)
        if c is None:
            c = self.coins[sym] = Coin()
        t, mid = float(row['t']), float(row['mid'])
        if not mid > 0 or t <= c.last_t:
            return None
        c.last_t, c.rows = t, c.rows + 1
        self.last_row = now
        bids, asks = bands(row)
        c.typ_bid.append((t, typical(bids)))
        c.typ_ask.append((t, typical(asks)))
        c.flow.append((t, float(row['buy_usdt']), float(row['sell_usdt'])))
        if not c.mids or t - c.mids[-1][0] >= 5:
            c.mids.append((t, mid))
        for q, span in ((c.typ_bid, TYP_S), (c.typ_ask, TYP_S), (c.flow, FLOW_S), (c.mids, MOVE_S)):
            while q and t - q[0][0] > span:
                q.popleft()
        thr_b, thr_a = self.thresholds(c)
        dense_b = self.dense(c, 'b', bids, thr_b, t)
        dense_a = self.dense(c, 'a', asks, thr_a, t)
        if len(c.dense_max) > 400:                # old bands far from the price are forgotten (memory)
            for sk in [sk for sk in c.dense_max if sk not in c.since and abs(edge(sk[1]) / mid - 1) > 0.05]:
                c.dense_max.pop(sk, None)
        near_a = sorted(k for k in dense_a if 0 <= (edge(k) / mid - 1) <= s.stakan_near_pct / 100)
        near_b = sorted((k for k in dense_b if 0 <= (1 - edge(k + 1) / mid) <= s.stakan_near_pct / 100), reverse=True)
        empty_below = not any(mid * (1 - s.stakan_empty_pct / 100) <= edge(k + 1) <= mid for k in dense_b)
        empty_above = not any(mid <= edge(k) <= mid * (1 + s.stakan_empty_pct / 100) for k in dense_a)
        buy10 = sum(b for tt, b, _ in c.flow if t - tt < 10)
        sell10 = sum(x for tt, _, x in c.flow if t - tt < 10)
        move = (mid / c.mids[0][1] - 1) * 100 if c.mids and t - c.mids[0][0] >= 600 else 0.0
        self.near[sym] = dict(t=t, mid=mid, red=[round(edge(k), 10) for k in near_a[:2]],
                              green=[round(edge(k + 1), 10) for k in near_b[:2]],
                              empty_below=empty_below, empty_above=empty_above, rows=c.rows)
        if len(self.near) > 200:
            self.near.pop(next(iter(self.near)))
        cool = now - c.last_signal < s.stakan_cooldown_s    # after a signal or an exit on this coin: no entry of any kind
        # ---- «пустой стакан»: the band the price leaned on melted away, nothing left behind the price (off by default)
        sig = None
        for side, d, lean_key in (('b', bids, c.lean.get('b')), ('a', asks, c.lean.get('a'))):
            if lean_key is None:
                continue
            sk = (side, lean_key)
            mx = c.dense_max.get(sk, 0.0)
            far = edge(lean_key + 1) if side == 'b' else edge(lean_key)
            dist = abs(mid / far - 1) * 100
            crossed = mid < edge(lean_key) if side == 'b' else mid > edge(lean_key + 1)
            size = d.get(lean_key, 0.0)
            if crossed or dist > s.stakan_lean_pct * 2:
                c.lean.pop(side, None)
                c.melting.pop(side, None)
                continue
            if not (mx > 0 and size < s.stakan_vanish * mx and dist <= s.stakan_lean_pct):
                c.melting.pop(side, None)
                continue
            c.melting.setdefault(side, t)
            if t - c.melting[side] >= MELT_S:       # melted for MELT_S seconds running, not a one-second dip of the top-20
                c.lean.pop(side, None)
                c.melting.pop(side, None)
                if cool or not s.stakan_empty_entry:
                    continue
                if side == 'b' and empty_below:
                    sig = self.signal(sym, c, 'SHORT', mid, lean_key, 'empty', now, asks, dense_a, mx)
                elif side == 'a' and empty_above:
                    sig = self.signal(sym, c, 'LONG', mid, lean_key, 'empty', now, bids, dense_b, mx)
        if near_b:
            c.lean['b'] = near_b[0]
        if near_a:
            c.lean['a'] = near_a[0]
        if sig:
            return sig
        # ---- «под стенкой» / «над зелёной»
        if cool:
            return None
        if s.stakan_round_only:                      # owner 10.11: optionally only walls at a round price
            near_a = [k for k in near_a if is_round(k)]
            near_b = [k for k in near_b if is_round(k)]
        if near_a and empty_below and move <= s.stakan_move_max_pct:
            k = near_a[0]
            held = asks.get(k, 0.0) >= 0.7 * c.dense_max.get(('a', k), 0.0)
            if buy10 - sell10 <= 0 or (buy10 > 0 and held):
                return self.signal(sym, c, 'SHORT', mid, k, 'wall', now, asks, dense_a, asks.get(k, 0.0))
        if near_b and empty_above and -move <= s.stakan_move_max_pct:
            k = near_b[0]
            held = bids.get(k, 0.0) >= 0.7 * c.dense_max.get(('b', k), 0.0)
            if sell10 - buy10 <= 0 or (sell10 > 0 and held):
                return self.signal(sym, c, 'LONG', mid, k, 'wall', now, bids, dense_b, bids.get(k, 0.0))
        return None

    def signal(self, sym, c, side, mid, key, kind, now, own, dense_own, size):
        """The stop behind the band (`key`) of our side; None when it is further than stakan_stop_max_pct."""
        s = self.settings
        if side == 'SHORT':
            stop = edge(key + 1) * (1 + s.stakan_buffer_pct / 100)
            if kind == 'empty':                     # the green band under the price melted: stop behind the nearest red
                above = [k for k in dense_own if edge(k) > mid]
                key = min(above) if above else None
                stop = (edge(key + 1) if above else mid * (1 + s.stakan_stop_max_pct / 100)) * (1 + s.stakan_buffer_pct / 100)
            stop_pct = (stop / mid - 1) * 100
        else:
            stop = edge(key) * (1 - s.stakan_buffer_pct / 100)
            if kind == 'empty':
                below = [k for k in dense_own if edge(k + 1) < mid]
                key = max(below) if below else None
                stop = (edge(key) if below else mid * (1 - s.stakan_stop_max_pct / 100)) * (1 - s.stakan_buffer_pct / 100)
            stop_pct = (1 - stop / mid) * 100
        size = own.get(key, 0.0) if key is not None else 0.0
        c.last_signal = now
        self.count('signal', now)
        if stop_pct > s.stakan_stop_max_pct or stop_pct <= 0:
            self.count('skip_stop', now)
            self.note(sym, f'сигнал {side.lower()} ({kind}), стоп {stop_pct:.2f} % дальше предела — без входа', price=mid)
            return None
        sk = ('a' if side == 'SHORT' else 'b', key)
        n_appr = c.appr[sk] = c.appr.get(sk, 0) + 1 if key is not None else 1
        mx = c.dense_max.get(sk, 0.0)
        intact = round(size / mx, 3) if mx > 0 else 1.0
        return dict(symbol=sym, side=side, price=mid, stop=stop, stop_pct=round(stop_pct, 4), kind=kind,
                    lean=key, lean_size=round(size), t=now,       # lean: the band of our side the stop sits behind (None: none)
                    n_appr=n_appr, intact=intact)                 # owner 10.11 19:42: which approach to this wall, how whole it is

    def closed(self, sym, now):
        """A trade of this rule on `sym` closed (any reason): the cooldown starts again (owner 10.11, the DOT / ONDO loop)."""
        c = self.coins.get(sym)
        if c is not None:
            c.last_signal = now

    # ------------------------------------------------------------------ an open trade: stop behind the wall, ladder of takes
    def manage(self, sym, p, row, now):
        """One row for an open trade (paper or real) of this rule. Returns None, dict(close=reason) or dict(stop=level).
        State lives in the position (st_*), so a restart keeps it."""
        s = self.settings
        c = self.coins.get(sym)
        if c is None:
            return None
        mid = float(row['mid'])
        if not mid > 0:
            return None
        d = 1 if p['side'] == 'LONG' else -1
        slow = slow_exit(c, p, row, now, s.stakan_slow_exit, s.be_price_pct, s.flow_exit_delay_s)     # owner 10.11 17:43 PC
        if slow:
            return slow
        bids, asks = bands(row)
        own, other = (bids, asks) if d == 1 else (asks, bids)
        side_own, side_other = ('b', 'a') if d == 1 else ('a', 'b')
        thr_b, thr_a = self.thresholds(c)
        thr_own, thr_other = (thr_b, thr_a) if d == 1 else (thr_a, thr_b)
        dec = p.get('decision') or {}
        lean = p.get('st_lean', dec.get('lean'))
        # 1. the band we lean on is eaten while the price is still at it -> out
        if lean is not None:
            mx = max(float(p.get('st_lean_max') or 0.0), float(dec.get('lean_size') or 0.0), own.get(lean, 0.0))
            p['st_lean_max'] = mx
            far = edge(lean + 1) if d == -1 else edge(lean)
            dist = abs(mid / far - 1) * 100
            if mx > 0 and own.get(lean, 0.0) < s.stakan_eaten * mx and dist <= s.stakan_lean_pct:
                p.setdefault('st_eaten_since', now)
                if now - p['st_eaten_since'] >= s.stakan_eaten_s:      # owner 10.11: 10 s running, not a flicker
                    return dict(close='WALL_EATEN')
            else:
                p.pop('st_eaten_since', None)
        # 2. a closer dense band of our side (stood stakan_hold_s) -> the stop moves behind it (only tighter)
        out = trail_stop(c, p, mid, d, own, side_own, thr_own, now, s, s.stakan_hold_s)
        # 3. the ladder of takes: dense bands of the other colour, broken by stakan_break_pct -> the exit level
        targets = p.setdefault('st_targets', {})
        if thr_other is not None:
            for k, u in other.items():
                if u < thr_other:
                    continue
                far_edge = edge(k + 1) if d == 1 else edge(k)       # the edge beyond the price
                if d * (far_edge - mid) > 0 and abs(far_edge / mid - 1) * 100 <= 5:
                    targets[str(k)] = max(float(targets.get(str(k), 0.0)), u)
        broken = [int(k) for k in targets
                  if d * (mid - (edge(int(k) + 1) if d == 1 else edge(int(k)))) / mid * 100 >= s.stakan_break_pct]
        if broken:
            k = max(broken) if d == 1 else min(broken)
            take = edge(k + 1) if d == 1 else edge(k)                 # the edge of the band the price passed last: a pullback to it closes
            p['st_take'] = take
        take = p.get('st_take')
        if take is not None and d * (mid - take) <= 0:
            return dict(close='TAKE_LADDER')
        return out

    # ------------------------------------------------------------------ status
    def status(self):
        s = self.settings
        now = time.time()
        near = sorted(self.near.items(), key=lambda kv: -kv[1]['t'])[:12]
        return dict(title=TITLE, account=ACCOUNT, recent=self.recent[-20:], stats=self.stats,
                    coins=len(self.coins), listening=self.listening, port=s.stakan_port,
                    row_age=round(now - self.last_row) if self.last_row else None,
                    live=bool(self.last_row and now - self.last_row < 30),
                    near=[dict(symbol=k, **v) for k, v in near],
                    k=s.stakan_k, min_usdt=s.stakan_min_usdt, hold_s=s.stakan_hold_s, near_pct=s.stakan_near_pct,
                    empty_pct=s.stakan_empty_pct, empty_entry=s.stakan_empty_entry, round_only=s.stakan_round_only,
                    stop_max_pct=s.stakan_stop_max_pct, hold_min=s.stakan_hold_min)
