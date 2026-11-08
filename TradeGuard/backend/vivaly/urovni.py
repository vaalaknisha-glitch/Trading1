"""Owner 6.11 05:52 PC «Уровни v5т» (thread «Проверить торговлю от уровней старшего таймфрейма»): trading from the zones
of the 4h / 1d (and 1h) pivots of the last 60 days; its own paper account V (owner: 100 USDT, 10x, one trade); real
follows it when the owner ticks it (RealSettings.strategy 'urovni' / 'some') or in «Авто».

Check 06.11 (/mnt/project-files/trading/urovni_htf_2026-11-05/otchet.md parts 15-17, scripts skripty_v5/): Binance 1m
candles 11.2024-11.2026, the bot's list of 100 day by day, fees and 5-minute checks, no leverage, unlimited parallel
trades: 4.5 trades a day, +0.62 % a trade; year 1 +0.65, year 2 +0.59; without the 10 best days +0.34; random (shifted)
zones +0.05. With ONE trade at a time (paper V) ~1.2 trades a day, +0.52 % a trade.

Two zone sets, each walked minute by minute by the check's engine (eng.py run(), entry_close=1):
- 'c0'  zones of the 4h (k=6, weight 2) and 1d (k=3, weight 3) pivots, weight >= 6, no clean-approach window, any chop;
        entry = a resting LIMIT 10 % of the zone width inside its near edge, living 6 h (fills only once the price traded
        0.05 % through it);
- 'h1'  zones of the 1h (k=12, weight 1) + 4h + 1d pivots, weight >= 3, 12 h clean approach, at most 3 hours in the
        zone over the week; entry = at MARKET on the first 5-minute close at least 1 ATR beyond the zone's near edge
        within 6 h (the confirmation).
A setup (a fresh one-sided touch, then a pull-back of 0.15 ATR from the extreme on a minute close) is taken only when:
the next zone (the take) exists and lies > 2 % away, the zone is wider than 1.7 %, the price touched the zone at most
once in the 14 days before (hour blocks, without the last 12 h), the entry is not on the wrong side of the zone, and
the volume of the hour of the approach is at least the day's hourly mean (owner rule 2: no quiet creeping into the
level). One trade per coin per 6 h.
Exit (paper and real alike): take = the next zone (resting limit); the 5-minute close beyond the far edge of the zone by
1 ATR (at most 5 % from the entry) -> market; 8 h after the fill: in plus -> break-even (a 5-minute close back at
+0.15 % or less -> market), in minus -> a resting exit order at the entry +0.05 %; the hard exchange stop -8 % (never
beyond the liquidation of the coin at the owner's leverage) so the trade cannot be liquidated."""
from __future__ import annotations

import math
import time

import numpy as np

from .bars import C

TITLE = 'Уровни v5т'
ACCOUNT = 'V'
STRATEGY = 'urovni'
HOUR, MIN = 3600, 60

# the check's engine parameters (skripty_v5, eng.run(..., 0.15, 1.5, 1.0, 0.1, 4.0, 0.25, clean, maxov, 0, 0, 1))
TRAIL, ARM, BRK, MAXW, NEAR = 0.15, 1.5, 1.0, 4.0, 0.25
LOOKBACK_D, TOLM, MINW = 60, 1.0, 0.5
CFG = {
    'c0': dict(tf=(0, 1, 1), wmin=6.0, clean=0, maxov=100, title='4h/1d, лимитка в зоне'),
    'h1': dict(tf=(1, 1, 1), wmin=3.0, clean=720, maxov=3, title='1h/4h/1d, вход по подтверждению'),
}
PIV = ((1, 12, 1.0), (4, 6, 2.0), (24, 3, 3.0))       # (hours a bar, k bars each side, weight) of 1h / 4h / 1d


# ---------------------------------------------------------------------- hourly bars and zones
def hourly(t, x):
    """Minute rows (open times t in s) -> hourly (H, high, low, close) of the hours that have a price."""
    c = x[:, C['close']]
    ok = np.isfinite(c) & np.isfinite(x[:, C['high']]) & np.isfinite(x[:, C['low']])
    if not ok.any():
        return np.empty(0, np.int64), np.empty(0), np.empty(0), np.empty(0)
    t, h, l, c = t[ok], x[ok, C['high']], x[ok, C['low']], c[ok]
    H = (t // HOUR).astype(np.int64)
    u, i = np.unique(H, return_index=True)
    last = np.r_[i[1:] - 1, len(H) - 1]
    return u, np.maximum.reduceat(h, i), np.minimum.reduceat(l, i), c[last]


def merge(old, new):
    """Hourly arrays of the same minutes from two sources (disk, ring): an hour in both takes the higher high, the lower
    low and the close of `new` (the ring's first hour is cut at its start, the disk's last one at the ring's start)."""
    if old is None or not len(old[0]):
        return new
    if not len(new[0]):
        return old
    H = np.r_[old[0], new[0]]
    u, inv = np.unique(H, return_inverse=True)
    hi = np.full(len(u), -np.inf)
    lo = np.full(len(u), np.inf)
    np.maximum.at(hi, inv, np.r_[old[1], new[1]])
    np.minimum.at(lo, inv, np.r_[old[2], new[2]])
    last = len(H) - 1 - np.unique(H[::-1], return_index=True)[1]     # the later entry (new) of each hour
    return u, hi, lo, np.r_[old[3], new[3]][last]


def group(H, h, l, k, upto):
    """k-hour bars (epoch aligned, like the check) closed before hour `upto`: g0 and contiguous high / low with NaN holes."""
    g = H // k
    keep = (g + 1) * k <= upto
    g, h, l = g[keep], h[keep], l[keep]
    if not len(g):
        return 0, np.empty(0), np.empty(0)
    u, i = np.unique(g, return_index=True)
    g0, n = int(u[0]), int(u[-1] - u[0] + 1)
    oh, ol = np.full(n, np.nan), np.full(n, np.nan)
    oh[u - g0] = np.maximum.reduceat(h, i)
    ol[u - g0] = np.minimum.reduceat(l, i)
    return g0, oh, ol


def pivots(h, l, k):
    """The check's pivots (eng.pivots): bars whose high is above (low below) every non-NaN bar of the k on each side.
    Returns (price, bar index, known index = i + k + 1) arrays."""
    n = len(h)
    if n < 2 * k + 1:
        return np.empty(0), np.empty(0, np.int64), np.empty(0, np.int64)
    win = np.lib.stride_tricks.sliding_window_view
    wh, wl = win(h, 2 * k + 1), win(l, 2 * k + 1)
    ch, cl = h[k:n - k], l[k:n - k]
    mask = np.ones(2 * k + 1, bool)
    mask[k] = False
    nh, nl = wh[:, mask], wl[:, mask]
    with np.errstate(invalid='ignore'):
        hi = np.isfinite(ch) & np.all((nh < ch[:, None]) | np.isnan(nh), axis=1)
        lo = np.isfinite(ch) & np.all((nl > cl[:, None]) | np.isnan(nl), axis=1)
    i_hi, i_lo = np.flatnonzero(hi) + k, np.flatnonzero(lo) + k
    price = np.r_[h[i_hi], l[i_lo]]
    bar = np.r_[i_hi, i_lo].astype(np.int64)
    return price, bar, bar + k + 1


def atr_at(H, h, l, c, hour):
    """Mean (high-low)/close of the hours hour-24 .. hour-1 that have a price (the check's ATR); None with < 12 of them."""
    m = (H >= hour - 24) & (H < hour)
    if m.sum() < 12:
        return None
    return float(np.mean((h[m] - l[m]) / c[m]))


def zones(H, h, l, c, hour, cfg):
    """Zones of `hour` (eng.build_zones): pivots of the bars closed before it, born within LOOKBACK_D days, clustered within
    TOLM ATR, at least MINW ATR wide, weight >= cfg['wmin']. Returns (atr, zones sorted by price)."""
    a = atr_at(H, h, l, c, hour)
    if a is None:
        return None, []
    pp, pw = [], []
    for on, (k_h, k, w) in zip(cfg['tf'], PIV):
        if not on:
            continue
        g0, gh, gl = group(H, h, l, k_h, hour)
        price, bar, known = pivots(gh, gl, k)
        pb, pk = (g0 + bar) * k_h, (g0 + known) * k_h
        keep = (pk <= hour) & (pb >= hour - LOOKBACK_D * 24)
        pp.append(price[keep])
        pw.append(np.full(int(keep.sum()), w))
    if not pp:
        return a, []
    pp, pw = np.concatenate(pp), np.concatenate(pw)
    if not len(pp):
        return a, []
    o = np.argsort(pp, kind='stable')
    pp, pw = pp[o], pw[o]
    out, st = [], 0
    for q in range(1, len(pp) + 1):
        if q == len(pp) or pp[q] - pp[st] > TOLM * a * pp[st]:
            lo, hi = float(pp[st]), float(pp[q - 1])
            mid = 0.5 * (lo + hi)
            if hi - lo < MINW * a * mid:
                lo, hi = mid * (1 - 0.5 * MINW * a), mid * (1 + 0.5 * MINW * a)
            w = float(pw[st:q].sum())
            if w >= cfg['wmin']:
                out.append(dict(lo=lo, hi=hi, w=w))
            st = q
    return a, out


# ---------------------------------------------------------------------- the check's minute engine (eng.run, entry_close=1)
class Track:
    """One zone set of one coin: the touch / pull-back state machine of eng.run (times in minutes like the check)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pend = 0
        self.plo = self.phi = self.pw = self.pext = 0.0
        self.pstart = 0
        self.pnov = 0
        self.cool_until = 0
        self.last_lo = self.last_hi = -1.0
        self.last_d = 0

    def step(self, tm, h, l, c, a, zs, h1, l1, allowed=True):
        """The closed minute tm (minutes since epoch) = the LAST row of h / l / c (>= 241 rows); a = the ATR of its hour,
        zs = the zones of its hour; h1 / l1 = the hourly bars of the 168 hours before it. Returns the entry (dict) when the
        pull-back closed at this minute, else None."""
        j = len(c) - 1
        if j < 240 or a is None or not np.isfinite(c[j]) or not np.isfinite(h[j]) or not np.isfinite(l[j]):
            return None
        if self.pend:
            d = self.pend
            trig = self.pext * (1 + d * TRAIL * a)
            newext = (l[j] < self.pext) if d == 1 else (h[j] > self.pext)
            if newext:
                self.pext = float(l[j] if d == 1 else h[j])
                trig = self.pext * (1 + d * TRAIL * a)
            if (d == 1 and c[j] >= trig) or (d == -1 and c[j] <= trig):
                ep = float(c[j])
                tg = None
                if d == 1:
                    for z in zs:
                        if z['lo'] > self.phi and z['lo'] > ep * 1.002:
                            tg = z['lo']
                            break
                else:
                    for z in reversed(zs):
                        if z['hi'] < self.plo and z['hi'] < ep * 0.998:
                            tg = z['hi']
                            break
                out = dict(d=d, ep=ep, zlo=self.plo, zhi=self.phi, w=self.pw, atr=a, tg=tg, wait=tm - self.pstart,
                           nov=self.pnov, t=tm)
                self.pend = 0
                self.cool_until = tm + 60
                self.last_lo, self.last_hi, self.last_d = self.plo, self.phi, d
                return out
            if (d == 1 and c[j] < self.plo * (1 - BRK * a)) or (d == -1 and c[j] > self.phi * (1 + BRK * a)) \
                    or tm - self.pstart > 240:
                self.pend = 0
                self.cool_until = tm + 30
                self.last_lo, self.last_hi, self.last_d = self.plo, self.phi, d
            return None
        if tm < self.cool_until or not allowed:
            return None
        arm = ARM * a
        mx, mn = np.nanmax(h[j - 240:j]), np.nanmin(l[j - 240:j])
        mx30, mn30 = np.nanmax(h[j - 30:j]), np.nanmin(l[j - 30:j])
        cprev = c[j - 1] if np.isfinite(c[j - 1]) else c[j]
        clean, maxov = self.cfg['clean'], self.cfg['maxov']
        best = None
        for z in zs:
            lo0, hi0 = z['lo'], z['hi']
            if (hi0 - lo0) / lo0 > MAXW * a:
                continue
            lo, hi = lo0 * (1 - NEAR * a), hi0 * (1 + NEAR * a)
            cand = 0
            if l[j] <= hi and mn30 > hi and mx >= hi * (1 + arm) and cprev > hi:
                if not (self.last_d == 1 and abs(lo - self.last_lo) < 1e-12 * lo + 0.25 * (hi - lo) and tm < self.cool_until + 240):
                    cand = 1
            if h[j] >= lo and mx30 < lo and mn <= lo * (1 - arm) and cprev < lo:
                if not (self.last_d == -1 and abs(lo - self.last_lo) < 0.25 * (hi - lo) and tm < self.cool_until + 240):
                    cand = -1
            if not cand:
                continue
            if clean:
                seg = slice(max(j - clean, 0), j)
                if (cand == 1 and np.nanmin(l[seg]) <= hi) or (cand == -1 and np.nanmax(h[seg]) >= lo):
                    continue
            with np.errstate(invalid='ignore'):
                nov = int(((l1 <= hi0) & (h1 >= lo0)).sum())
            if nov > maxov:
                continue
            best = (z, cand, nov)
        if best is not None:
            z, d, nov = best
            self.pend = d
            self.plo, self.phi = z['lo'] * (1 - NEAR * a), z['hi'] * (1 + NEAR * a)
            self.pw = z['w']
            self.pext = float(l[j] if d == 1 else h[j])
            self.pstart = tm
            self.pnov = nov
        return None


def touches(h, l, j, lo, hi):
    """The check's touch14 (v3more.touches): hour blocks of the 14 days before row j without the last 12 h whose range
    reaches [lo, hi]; blocks less than 3 h after the previous touching block count as the same touch."""
    s0, s1 = max(0, j - 14 * 1440), j - 720
    n, last = 0, -10 ** 9
    for k in range(s0, s1, 60):
        mn, mx = np.nanmin(l[k:k + 60]) if np.isfinite(l[k:k + 60]).any() else np.inf, \
            np.nanmax(h[k:k + 60]) if np.isfinite(h[k:k + 60]).any() else -np.inf
        if mn <= hi and mx >= lo:
            if k - last > 180:
                n += 1
            last = k
    return n


def approach_volume(v, jt):
    """vr of the check: quote volume of the hour up to the touch row jt over the mean hourly volume of the day before."""
    v = np.nan_to_num(v)
    return float(v[max(0, jt - 60):jt + 1].sum() / (v[max(0, jt - 1440):jt + 1].sum() / 24 + 1e-9))


def limit_price(g):
    """c0: the resting limit 10 % of the zone width inside the near edge (at the entry when the price is already deeper)."""
    d = g['d']
    near = g['zhi'] if d == 1 else g['zlo']
    lim = near - d * 0.1 * (g['zhi'] - g['zlo'])
    if d * (lim - g['ep']) > 0:
        lim = g['ep']
    return lim


def break_price(d, far, atr, entry):
    """The exit level of a 5-minute close: the far edge of the zone + 1 ATR, at most 5 % from the entry."""
    zb = far - d * atr * entry
    return max(zb, entry * 0.95) if d == 1 else min(zb, entry * 1.05)


# ---------------------------------------------------------------------- the live part
class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.hours: dict = {}                     # coin -> hourly (H, h, l, c)
        self.zone: dict = {}                      # coin -> {cfg: (hour, atr, zones)}
        self.tracks: dict = {}                    # (coin, cfg) -> Track
        self.span: dict = {}                      # coin -> first hour with a price (history depth)
        self.loading: set = set()
        self.watch = store.get('urovni_watch', []) or []        # 'h1' setups waiting for the confirmation
        self.taken = store.get('urovni_taken', {}) or {}        # coin -> signal minute of the last trade (6 h rule)
        self.recent = store.get('urovni_recent', []) or []
        self.stats = store.get('urovni_stats', {}) or {}
        self.checked = 0
        self.seen: dict = {}                      # coin -> last minute stepped

    # ------------------------------------------------------------------ journal
    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def save(self):
        self.store.set('urovni_recent', self.recent[-60:])
        self.store.set('urovni_watch', self.watch[-200:])
        now_m = time.time() / 60
        self.store.set('urovni_taken', {k: v for k, v in self.taken.items() if v > now_m - 1440})
        self.store.set('urovni_stats', self.stats)

    def count(self, what, now=None):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.stats)[:-7]:
            del self.stats[k]

    # ------------------------------------------------------------------ history and zones
    def need_disk(self, sym):
        return sym not in self.hours and sym not in self.loading

    def set_disk(self, sym, t, x):
        self.hours[sym] = hourly(t, x)
        H = self.hours[sym][0]
        self.span[sym] = int(H[0]) if len(H) else None
        self.loading.discard(sym)

    def deep_enough(self, sym, hour):
        """The check traded a coin only after LOOKBACK_D days of its history."""
        first = self.span.get(sym)
        return first is not None and first <= hour - LOOKBACK_D * 24

    def hour(self, sym, hour, tt, xx):
        """The coin's hourly bars from the ring on top of the disk ones, then the zones of both sets for `hour`."""
        # the whole ring (21 days): the disk part ends where the ring begins
        new = hourly(tt, xx) if len(tt) else (np.empty(0, np.int64),) + (np.empty(0),) * 3
        H = merge(self.hours.get(sym), new)
        keep = H[0] >= hour - (LOOKBACK_D + 12) * 24
        self.hours[sym] = tuple(a[keep] for a in H)
        Hh, h, l, c = self.hours[sym]
        done = Hh < hour
        out = {}
        for name, cfg in CFG.items():
            a, zs = zones(Hh[done], h[done], l[done], c[done], hour, cfg)
            out[name] = (hour, a, zs)
        self.zone[sym] = out
        return out

    # ------------------------------------------------------------------ every closed minute of a coin of the list
    def minute(self, sym, t, tt, xx, allowed=True):
        """The closed minute t (open time, s) = the last row of the ring tt / xx. Steps both zone sets; returns a list of
        actions: dict(kind='limit' | 'market', ...) for the engine."""
        n = len(tt)
        if n < 800 or tt[-1] != t or t <= self.seen.get(sym, 0):     # a minute is stepped once (a late update: not again)
            return []
        self.seen[sym] = t
        self.checked += 1
        hour = t // HOUR
        old = self.hours.get(sym)
        if old is not None and len(old[0]) and old[0][-1] < tt[0] // HOUR - 1:
            # the coin was out of the list longer than the ring: hours between are missing -> read the disk again
            self.hours.pop(sym, None)
            self.zone.pop(sym, None)
            return []
        if not self.deep_enough(sym, hour):
            return []
        zz = self.zone.get(sym)
        if not zz or next(iter(zz.values()))[0] != hour:
            zz = self.hour(sym, hour, tt, xx)
        h, l, c = xx[:, C['high']], xx[:, C['low']], xx[:, C['close']]
        Hh, h1, l1, _ = self.hours.get(sym, (np.empty(0),) * 4)
        week = (Hh >= hour - 168) & (Hh < hour)
        tm = int(t // MIN)
        acts = []
        win = slice(max(0, n - 1500), n)
        for name, cfg in CFG.items():
            _, a, zs = zz[name]
            tr = self.tracks.get((sym, name))
            if tr is None:
                tr = self.tracks[(sym, name)] = Track(cfg)
            g = tr.step(tm, h[win], l[win], c[win], a, zs, h1[week], l1[week], allowed)
            if g is None:
                continue
            g.update(symbol=sym, cfg=name)
            ok, why = self.passes(g, tt, xx)
            if not ok:
                self.count('skip')
                continue
            self.count('setup')
            if name == 'c0':
                lim = limit_price(g)
                if g['d'] * (g['tg'] / lim - 1) < 0.02:
                    continue
                acts.append(dict(g, kind='limit', limit=lim))
                self.taken[sym] = int(g['t'])     # at once: a setup of the other set in this minute is the same signal
            else:
                self.watch.append(dict(g, until=tm + 360))
                self.note(sym, f'касание зоны 1h: жду подтверждения 6 ч', side='LONG' if g['d'] == 1 else 'SHORT')
        acts += self.confirm(sym, tm, float(c[-1]))
        return acts

    def passes(self, g, tt, xx):
        """The check's filters of a setup (v5т). Fills g with touch14, zw, tk, vr."""
        d, ep = g['d'], g['ep']
        if g['tg'] is None:
            return False, 'нет следующей зоны'
        g['tk'] = d * (g['tg'] / ep - 1) * 100
        g['zw'] = (g['zhi'] / g['zlo'] - 1) * 100
        if g['tk'] <= 2:
            return False, 'тейк ближе 2 %'
        if g['zw'] <= 1.7:
            return False, 'зона уже 1,7 %'
        if (d == 1 and ep < g['zlo']) or (d == -1 and ep > g['zhi']):
            return False, 'вход с неправильной стороны зоны'
        n = len(tt)
        j = n - 1
        h, l = xx[:, C['high']], xx[:, C['low']]
        a = g['atr']
        g['touch14'] = touches(h, l, j, g['zlo'] * (1 - 0.25 * a), g['zhi'] * (1 + 0.25 * a))
        if g['touch14'] > 1:
            return False, 'зону трогали чаще 1 раза за 14 дней'
        jt = int(np.searchsorted(tt, (g['t'] - g['wait']) * MIN))
        g['vr'] = approach_volume(xx[:, C['quote_volume']], min(jt, j))
        if g['vr'] < 1:
            return False, 'тихий подход (объём ниже среднего)'
        if self.taken.get(g['symbol'], -10 ** 9) > g['t'] - 360:
            return False, 'по монете уже была сделка за 6 ч'
        return True, None

    def confirm(self, sym, tm, close):
        """'h1' setups of the coin waiting for the 5-minute close >= 1 ATR beyond the near edge (6 h)."""
        out, keep, changed = [], [], False
        for w in self.watch:
            if w['symbol'] != sym:
                keep.append(w)
                continue
            if tm > w['until'] or not math.isfinite(close):
                changed = changed or tm > w['until']
                if tm <= w['until']:
                    keep.append(w)
                continue
            if tm % 5 != 4:                       # the check's 5-minute closes (minute open times ...4)
                keep.append(w)
                continue
            d = w['d']
            near = w['zhi'] if d == 1 else w['zlo']
            if d * (close - near) >= 1.0 * w['atr'] * w['ep']:
                changed = True
                # one trade per coin per 6 h: a setup taken after this one was set (a 4h/1d limit) wins
                if d * (w['tg'] / close - 1) >= 0.02 and self.taken.get(sym, -10 ** 9) <= w['t']:
                    out.append(dict(w, kind='market', price=close))
                    self.taken[sym] = int(w['t'])
                continue
            keep.append(w)
        if changed:
            self.watch = keep
            self.save()
        return out

    def took(self, sym, signal_t):
        self.taken[sym] = int(signal_t)
        self.save()

    # ------------------------------------------------------------------ page
    def status(self):
        ready = sum(1 for z in self.zone.values() if any(v[2] for v in z.values()))
        return dict(title=TITLE, account=ACCOUNT, coins=len(self.hours), ready=ready,
                    zones={k: sum(len(z[k][2]) for z in self.zone.values() if k in z) for k in CFG},
                    waiting=sum(1 for tr in self.tracks.values() if tr.pend),
                    watch=[dict(symbol=w['symbol'], side='LONG' if w['d'] == 1 else 'SHORT', until=w['until'] * 60)
                           for w in self.watch][-10:],
                    checked=self.checked, recent=self.recent[-20:], today=self.stats.get(time.strftime('%Y-%m-%d'), {}))


# ---------------------------------------------------------------------- «Уровни v5т + стакан» (owner 6.11 16:35 PC)
# The same setups as «Уровни v5т», taken only when the order book / the top traders agree (thread «Проверить зацепку
# стакана на тиках», /mnt/project-files/trading/stakan_tiki_2026-11-06/otchet.md). Check on TICKS (Binance aggTrades,
# the limit placed 1 s after the close of the signal minute, fills only 0.05 % through), 11.2024-11.2026, the bot's list,
# fees, no leverage, unlimited parallel trades:
#   all v5т                                   4.4 a day  +0.40 % a trade   random zones -0.15
#   'book'  book thinned (BOOK_THR)            2.2 a day  +0.66            random -0.09   year 1 +0.72, year 2 +0.58
#   'any'   book thinned OR top traders cut    3.3 a day  +0.56            random -0.08   year 1 +0.69, year 2 +0.39
#   'both'  book thinned AND top traders cut   1.1 a day  +0.88            random -0.12   year 1 +0.87, year 2 +0.88
# The thresholds are the medians of year 1 (11.2024-10.2025); year 2 was the check ahead.
TITLE_ST = 'Уровни v5т + стакан'
ACCOUNT_ST = 'X'
STRATEGY_ST = 'urovni_st'
BOOK_MIN = 5                   # the book now vs BOOK_MIN minutes before the signal minute
BOOK_THR = -0.0311             # log(notional now / then) of the ±1 % book on the side the price has to go to: <= -> thinned
LSR_THR = -0.00242             # top traders' long/short position ratio, now / 60 min before - 1: <= -> they cut longs
MODES = ('any', 'both', 'book')


def book_change(series, signal_min, mins=BOOK_MIN, stale_s=180):
    """series = (t[], notional[]) of the ±1 % side the price has to go to (book_depth.recent), oldest first.
    log(last snapshot before the signal minute / last snapshot before the signal minute - mins), like the check
    (Binance archive bookDepth, snapshots strictly before the signal minute). None without both snapshots."""
    t, v = np.asarray(series[0], float), np.asarray(series[1], float)
    end = signal_min * MIN
    now_i = np.nonzero(t < end)[0]
    old_i = np.nonzero(t < end - mins * MIN)[0]
    if not len(now_i) or not len(old_i):
        return None
    a, b = now_i[-1], old_i[-1]
    if end - t[a] > stale_s or (end - mins * MIN) - t[b] > stale_s or a == b or v[a] <= 0 or v[b] <= 0:
        return None
    return float(math.log(v[a] / v[b]))


def lsr_change(rows, touch_min, back=12):
    """rows = Binance /futures/data/topLongShortPositionRatio (period 5m): the ratio known at the touch minute (a 5-minute
    row counts from its timestamp + 5 min, like the check's archive «metrics» create_time + 5) / the ratio `back` rows
    (60 min) before - 1. None when fewer rows."""
    pts = sorted((int(r['timestamp']) // 60000, float(r['longShortRatio'])) for r in rows or []
                 if r.get('timestamp') is not None and r.get('longShortRatio') not in (None, ''))
    v = [x for m, x in pts if m + 5 <= touch_min]
    if len(v) <= back or v[-1 - back] <= 0:
        return None
    return v[-1] / v[-1 - back] - 1


def book_pass(boch, lsr, mode):
    """The owner's choice of the filter: 'any' (either), 'both', 'book' (the book alone). Missing data = not passed."""
    bk = boch is not None and boch <= BOOK_THR
    ls = lsr is not None and lsr <= LSR_THR
    return (bk and ls) if mode == 'both' else bk if mode == 'book' else (bk or ls)


class BookFilter:
    """Journal of «Уровни v5т + стакан» (paper account X): every setup of «Уровни v5т» with its book / top-trader numbers
    and whether it passed."""

    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.recent = store.get('urovni_st_recent', []) or []
        self.stats = store.get('urovni_st_stats', {}) or {}

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def count(self, what, now=None):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.stats)[:-7]:
            del self.stats[k]

    def save(self):
        self.store.set('urovni_st_recent', self.recent[-60:])
        self.store.set('urovni_st_stats', self.stats)

    def status(self):
        return dict(title=TITLE_ST, account=ACCOUNT_ST, mode=self.settings.urovni_st_mode, book_thr=BOOK_THR,
                    lsr_thr=LSR_THR, book_min=BOOK_MIN, recent=self.recent[-20:],
                    today=self.stats.get(time.strftime('%Y-%m-%d'), {}))


# ---------------------------------------------------------------------- «V+» / «X+»: + RSI divergence (owner 8.11 00:23 PC)
# Thread «Проверить дивергенцию RSI как фильтр уровней» (/mnt/project-files/trading/rsi_div_urovni_2026-11-08/otchet.md):
# the setups of «Уровни v5т» (V) and «Уровни v5т + стакан» (X) taken only when RSI 14 of the 15-minute candles showed a
# divergence on any of the last DIV_K closed candles before the signal minute (code of the indicators thread, sig_rsidiv:
# long = the candle's low below the lowest low of the DIV_W candles before it while RSI is above its lowest of those
# candles and below 45; short mirrored, RSI above 55). Ticks, 11.2024-11.2026, the bot's list, fees, no leverage,
# unlimited parallel trades (the check's verdict: WEAK, permutation p ~0.1 a year; a paper test, not proven):
#   V  + divergence  2.4 a day  +0.59 % a trade (year 1 +0.69, year 2 +0.47, 07-11.2026 +0.57)   V without it +0.17
#   X ('any') + div  1.8 a day  +0.79 % (+0.99 / +0.53)                                          X without it +0.28
#   X ('book') + div 1.2 a day  +1.07 % (+1.17 / +0.92)                                          X without it +0.16
DIV_TF, DIV_W, DIV_K, DIV_N = 15, 40, 6, 14
TITLE_DV, ACCOUNT_DV, STRATEGY_DV = 'Уровни v5т + дивергенция (V+)', 'U', 'urovni_dv'
TITLE_STDV, ACCOUNT_STDV, STRATEGY_STDV = 'Уровни v5т + стакан + дивергенция (X+)', 'Q', 'urovni_st_dv'
# owner 8.11 15:11 PC «Шорт от уровня после роста» (RostFilter below): the short setups of V after a 7-day rise, paper J
TITLE_SR, ACCOUNT_SR, STRATEGY_SR = 'Шорт от уровня после роста', 'J', 'urovni_sr'
# owner 8.11 15:11 PC «V широкие зоны» (WideFilter below): the setups of V only when the zone is wider than 2.67 % of the
# entry price; paper P, the same entry and exits
TITLE_WZ, ACCOUNT_WZ, STRATEGY_WZ = 'Уровни v5т, широкие зоны (V широкие)', 'P', 'urovni_wz'
STRATEGIES = (STRATEGY, STRATEGY_ST, STRATEGY_DV, STRATEGY_STDV, STRATEGY_WZ, STRATEGY_SR)   # one entry and the same exits (urovni_exit)


def _wilder(x, n):
    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    a = float(np.nanmean(x[1:n + 1]))
    out[n] = a
    for i in range(n + 1, len(x)):
        a = (a * (n - 1) + x[i]) / n
        out[i] = a
    return out


def rsi(c, n=DIV_N):
    """RSI with Wilder's smoothing, like the check (indikatory skripty/ind.py rsi)."""
    d = np.diff(c, prepend=np.nan)
    up, dn = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    au, ad = _wilder(up, n), _wilder(dn, n)
    with np.errstate(divide='ignore', invalid='ignore'):
        return 100 - 100 / (1 + au / ad)


def bars15(tt, xx, upto_min, tf=DIV_TF):
    """Epoch-aligned tf-minute candles (high, low, close) closed by the end of minute upto_min (minutes since epoch),
    from the minute rows tt (open times, s) / xx; a candle without a price takes the close before it (h = l = c), like
    the check's forward-filled minutes. Returns (h, l, c) oldest first."""
    m = (np.asarray(tt, np.int64) // MIN)
    c = xx[:, C['close']].astype(float)
    ok = np.isfinite(c) & (m <= upto_min)
    if not ok.any():
        return np.empty(0), np.empty(0), np.empty(0)
    m, c = m[ok], c[ok]
    h = np.where(np.isfinite(xx[ok, C['high']]), xx[ok, C['high']], c).astype(float)
    l = np.where(np.isfinite(xx[ok, C['low']]), xx[ok, C['low']], c).astype(float)
    b = m // tf
    last = (upto_min + 1) // tf                  # candles with id < last are closed
    keep = b < last
    if not keep.any():
        return np.empty(0), np.empty(0), np.empty(0)
    b, h, l, c = b[keep], h[keep], l[keep], c[keep]
    u, i = np.unique(b, return_index=True)
    hi, lo = np.maximum.reduceat(h, i), np.minimum.reduceat(l, i)
    cl = c[np.r_[i[1:] - 1, len(c) - 1]]
    n = int(u[-1] - u[0] + 1)
    H, L, Cc = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    H[u - u[0]], L[u - u[0]], Cc[u - u[0]] = hi, lo, cl
    Cc = pd_ffill(Cc)
    H = np.where(np.isfinite(H), H, Cc)
    L = np.where(np.isfinite(L), L, Cc)
    return H, L, Cc


def pd_ffill(x):
    idx = np.where(np.isfinite(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    return x[idx]


def divergence(h, l, c, d, w=DIV_W, k=DIV_K):
    """True when the RSI divergence of side d (1 long / -1 short) is on any of the last k candles (the newest = closed
    last); None with too few candles. Also returns the RSI of the last candle."""
    n = len(c)
    if n < w + DIV_N + k + 1:
        return None, None
    r = rsi(c)
    hit = False
    for j in range(n - k, n):
        pl, ph = np.min(l[j - w:j]), np.max(h[j - w:j])
        rw = r[j - w:j]
        if not np.isfinite(r[j]) or not np.isfinite(rw).all():
            continue
        if d == 1 and l[j] < pl and r[j] > rw.min() and r[j] < 45:
            hit = True
        if d == -1 and h[j] > ph and r[j] < rw.max() and r[j] > 55:
            hit = True
    return hit, (float(r[-1]) if np.isfinite(r[-1]) else None)


def div_at(tt, xx, signal_min, d):
    """The divergence flag of a setup: the 15-minute candles closed by the end of the signal minute (the ring)."""
    h, l, c = bars15(tt, xx, int(signal_min))
    return divergence(h, l, c, d)


class DivFilter:
    """Journal of «V+» (paper U) or «X+» (paper Q): every setup of the base strategy with its divergence flag."""

    def __init__(self, store, settings, key):
        self.store, self.settings, self.key = store, settings, key
        self.title, self.account = (TITLE_DV, ACCOUNT_DV) if key == STRATEGY_DV else (TITLE_STDV, ACCOUNT_STDV)
        self.recent = store.get(f'{key}_recent', []) or []
        self.stats = store.get(f'{key}_stats', {}) or {}

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def count(self, what, now=None):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.stats)[:-7]:
            del self.stats[k]

    def save(self):
        self.store.set(f'{self.key}_recent', self.recent[-60:])
        self.store.set(f'{self.key}_stats', self.stats)

    def status(self):
        out = dict(title=self.title, account=self.account, tf=DIV_TF, w=DIV_W, k=DIV_K, recent=self.recent[-20:],
                   today=self.stats.get(time.strftime('%Y-%m-%d'), {}))
        if self.key == STRATEGY_STDV:
            out['mode'] = self.settings.urovni_st_mode
        return out


# ---------------------------------------------------------------------- «V широкие зоны» (owner 8.11 15:11 PC)
# Thread «Перепроверить Уровни v5т в новом формате» (/mnt/project-files/trading/urovni_v5t_2026-11-08/otchet.md) and the tick
# recheck of this rule (/mnt/project-files/trading/urovni_wz_2026-11-08/otchet.md): of the 11 features tried on year 1 the
# zone width held best: setups of V with the zone wider than WZ_MIN_PCT (the median of year 1) % of the entry price
# (zone high - zone low) / planned entry (the limit, or the market price of the confirmation). Ticks, V exits, no leverage:
# 2.2 a day +0.73 % a trade (year 1 +0.88, year 2 +0.55, without the 10 best days +0.24); the same rule on random zones +0.02.
WZ_MIN_PCT = 2.67


def zone_width_entry(g):
    """The zone width of a setup in % of its planned entry, like the check: the limit price for 'limit', else the signal
    (confirmation) price."""
    ep = float(g['limit']) if g.get('kind') == 'limit' and g.get('limit') else float(g['ep'])
    return (float(g['zhi']) - float(g['zlo'])) / ep * 100


class WideFilter(DivFilter):
    """Journal of «V широкие зоны» (paper P): every setup of V with its zone width and whether it passed."""

    def __init__(self, store, settings, key=STRATEGY_WZ):
        self.store, self.settings, self.key = store, settings, key
        self.title, self.account = TITLE_WZ, ACCOUNT_WZ
        self.recent = store.get(f'{key}_recent', []) or []
        self.stats = store.get(f'{key}_stats', {}) or {}

    def status(self):
        return dict(title=self.title, account=self.account, min_pct=self.settings.urovni_wz_min_pct,
                    recent=self.recent[-20:], today=self.stats.get(time.strftime('%Y-%m-%d'), {}))


# ---------------------------------------------------------------------- «Шорт от уровня после роста» (owner 8.11 15:11 PC)
# Thread «Найти стратегию под шорт» 07.11 (short_ot_urovnya_2026-11-07/otchet.md), tick recheck 08.11
# (short_ot_urovnya_tiki_2026-11-08/otchet.md): the SHORT setups of «Уровни v5т» (both sets) taken only when the coin
# rose more than 26.4 % over 7 days and the zone is wider than 2.94 % (year-1 quartiles of the check). The rise is the
# close of the minute the trade is placed (the signal minute of a 'c0' limit, the confirmation minute of an 'h1'
# setup) against the close 7 days (10080 minutes) before, from the coin's minute ring (21 days). Ticks 11.2024-11.2026,
# the bot's list, fees, no leverage, V exits, unlimited parallel trades: 0.67 a day, +1.05 % a trade (year 1 +0.95,
# year 2 +1.17, without the 10 best days +0.31); random (shifted) zones, the same filter and exits: -0.16 %.
RISE_MIN = 7 * 1440


def rise_7d(tt, xx, upto_s):
    """% change of the close of the last minute at or before upto_s (open time, s) against the close of the first minute at
    or after upto_s - 7 days; None when the ring does not reach 7 days back (within 1 hour) or a price is missing."""
    tt = np.asarray(tt, np.int64)
    if not len(tt):
        return None
    c = xx[:, C['close']]
    j = int(np.searchsorted(tt, upto_s, side='right')) - 1
    i = int(np.searchsorted(tt, upto_s - RISE_MIN * MIN))
    if j < 0 or i >= len(tt) or i >= j or tt[i] - (upto_s - RISE_MIN * MIN) > HOUR:
        return None
    a, b = float(c[i]), float(c[j])
    if not (math.isfinite(a) and math.isfinite(b) and a > 0):
        return None
    return (b / a - 1) * 100


def rost_pass(g, rise, settings):
    """(ok, why): the setup g of V is a short, its zone wider than urovni_sr_zone_pct and the 7-day rise above
    urovni_sr_rise_pct."""
    if g.get('d') != -1:
        return False, 'не шорт'
    zw = g.get('zw')
    if zw is None:
        zw = (g['zhi'] / g['zlo'] - 1) * 100
    if not zw > settings.urovni_sr_zone_pct:
        return False, f'зона {zw:.2f} % не шире {settings.urovni_sr_zone_pct:g} %'
    if rise is None:
        return False, 'нет 7 дней истории'
    if not rise > settings.urovni_sr_rise_pct:
        return False, f'рост за 7 дн {rise:+.1f} % не больше {settings.urovni_sr_rise_pct:g} %'
    return True, None


class RostFilter(DivFilter):
    """Journal of «Шорт от уровня после роста» (paper J): every short setup of V with its 7-day rise."""

    def __init__(self, store, settings, key=STRATEGY_SR):
        self.store, self.settings, self.key = store, settings, key
        self.title, self.account = TITLE_SR, ACCOUNT_SR
        self.recent = store.get(f'{key}_recent', []) or []
        self.stats = store.get(f'{key}_stats', {}) or {}

    def status(self):
        return dict(title=self.title, account=self.account, rise_pct=self.settings.urovni_sr_rise_pct,
                    zone_pct=self.settings.urovni_sr_zone_pct, recent=self.recent[-20:],
                    today=self.stats.get(time.strftime('%Y-%m-%d'), {}))
