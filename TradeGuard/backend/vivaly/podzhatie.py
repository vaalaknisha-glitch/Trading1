"""Owner 25.11.2026 ~18:30 PC (thread «Найти идеальные быстрые сделки», card «Бумажные боты 1+2»): «Поджатие» — the
ProScalping video method (step 42 v1, liquid crypto, 24 h window) on PAPER only, account PZ. Real never takes it (it is not
in config.REAL_ACTIVE and not in engine.real_rules). Spec: Claude Doc «Спецификация: два бумажных бота».

Research (E:\\VivaBook\\research\\idealnye_2026\\g39\\kod\\g42_podzhatie.py, version v1, 2026, minute bars): coins with a
median turnover >= 48M USDT a day, crypto only: +0.41 % a trade after 0.10 % fees, 0.73 trades a day; the opposite side at
the same moments -0.72 %; without the 10 best days -1.21 % (so no stable plus: the paper shows whether it holds forward).

Signal at the close of a 15-minute bar i (window = the W = 96 bars i-W .. i-1, range rng = window high - low):
 1 impulse before the window: move of the closes C[i-W-1] / C[i-2W-1] >= IMP (3 %) and >= IMPX (1.5) x rng -> side = its side
 2 level = window high (long) / low (short); touches: >= 2 different hours whose bar extreme lies within 0.1 rng of it
 3 squeeze: the pullback of the last third of the window <= 0.8 x the pullback of the first third
 4 trigger: bar i closes beyond the level in the impulse's direction
 5 one signal per coin in 12 h; the coin trades at least 14 days (the spec; the research v1 had no such rule)
Entry at market right after the close. Stop = the last third's pullback extreme -/+ 0.1 rng (at least 0.3 % from the entry).
+1R -> stop to the entry; +3R -> half closed (limit); +6R -> the rest (limit take); 24 h -> at market.
Leverage (the spec, Claude's own rule): 10x, lowered so that the stop always lies before the liquidation."""
from __future__ import annotations

import time

import numpy as np

ACCOUNT = 'PZ'
STRATEGY = 'podzhatie'
TITLE = 'Поджатие (ProScalping)'
VERSION = 'v1'
Q15 = 900
HOUR = 3600
W = 96                  # 24 h of 15-minute bars
IMP = 3.0               # % impulse before the window
IMPX = 1.5              # impulse >= 1.5 window ranges
TOUCH_K = 0.1           # touch = extreme within 0.1 rng of the level
TOUCHES = 2
SQUEEZE = 0.8
STOP_K = 0.1
STOP_MIN = 0.003        # 0.3 % of the price
COOLDOWN = 12 * HOUR
LISTING_DAYS = 14
HOLD_MIN = 1440
BE_R, HALF_R, TAKE_R = 1.0, 3.0, 6.0
KEEP15 = 300            # 15-minute bars kept (2W + 2 needed)
DAYS1H = 31             # hourly history: 30 days of turnover and the coin's age
MARGIN = 100.0
LEVERAGE = 10
POSITIONS = 10


def kl(rows, end):
    """Binance klines -> array (open time s, o, h, l, c, quote volume) of the bars closed by `end` (s)."""
    r = [[float(x[0]) / 1000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7]), float(x[6]) / 1000]
         for x in rows or []]
    r = np.array([x for x in r if x[6] < end], float).reshape(-1, 7)
    return r[:, :6]


def merge(old, new, keep):
    """Rows (t, o, h, l, c, q): old + new, the newest copy of a bar wins, sorted, the last `keep`."""
    if old is None or not len(old):
        r = new
    elif not len(new):
        r = old
    else:
        r = np.vstack([old, new])
    if not len(r):
        return np.zeros((0, 6))
    _, i = np.unique(r[:, 0][::-1], return_index=True)
    r = r[::-1][i]
    return r[np.argsort(r[:, 0])][-keep:]


def signal(T, H, L, C, i):
    """The research check of bar i (arrays of 15-minute bars, consecutive). Returns dict(side, level, stop, ...) or None."""
    if i < 2 * W + 1 or i >= len(C):
        return None
    hw, lw = H[i - W:i], L[i - W:i]
    hi, lo = float(hw.max()), float(lw.min())
    rng = hi - lo
    if rng <= 0:
        return None
    a, b = float(C[i - 2 * W - 1]), float(C[i - W - 1])
    if a <= 0:
        return None
    imp = (b / a - 1) * 100
    if abs(imp) < IMP or abs(b - a) < IMPX * rng:
        return None
    s = 1 if imp > 0 else -1
    if not ((C[i] > hi) if s > 0 else (C[i] < lo)):
        return None
    near = (hw >= hi - TOUCH_K * rng) if s > 0 else (lw <= lo + TOUCH_K * rng)
    touches = len(set((np.flatnonzero(near) // 4).tolist()))
    if touches < TOUCHES:
        return None
    th = W // 3
    if s > 0:
        pb1, pb3 = hi - float(lw[:th].min()), hi - float(lw[-th:].min())
        stop = float(lw[-th:].min()) - STOP_K * rng
    else:
        pb1, pb3 = float(hw[:th].max()) - lo, float(hw[-th:].max()) - lo
        stop = float(hw[-th:].max()) + STOP_K * rng
    if pb1 <= 0 or pb3 > SQUEEZE * pb1:
        return None
    return dict(side=s, level=hi if s > 0 else lo, stop=stop, close=float(C[i]), rng=rng, rng_pct=round(rng / C[i] * 100, 3),
                imp=round(imp, 3), impx=round(abs(b - a) / rng, 2), touches=touches, sq=round(pb3 / pb1, 3), t=int(T[i]))


def stop_from(sig, entry):
    """The research stop for the real entry price (at least 0.3 % away, on the right side). None if on the wrong side."""
    s, st = sig['side'], float(sig['stop'])
    if abs(entry - st) / entry < STOP_MIN:
        st = entry - s * STOP_MIN * entry
    if (s > 0 and st >= entry) or (s < 0 and st <= entry):
        return None
    return st


def leverage_for(stop_pct, round_trip, maintenance, top=LEVERAGE):
    """The largest leverage <= top whose liquidation lies beyond the stop (and its costs). 1 when none does."""
    for lev in range(int(top), 1, -1):
        if stop_pct / 100 + round_trip < 1.0 / lev - maintenance:
            return lev
    return 1


def manage(p, h, l):
    """One closed minute (high h, low l) of an open PZ trade: [('half', price)] at +3R, [('be', entry)] at +1R. The stop,
    the take (+6R) and the 24 h timer are the paper's own."""
    d = (p.get('decision') or {})
    st = p.setdefault('pz', dict(half=False, be=False))
    e, R = float(d.get('entry_v') or p['entry']), float(d.get('r_v') or 0)
    if R <= 0:
        return []
    s = 1 if p['side'] == 'LONG' else -1
    fav = (h - e) if s > 0 else (e - l)
    out = []
    if not st['half'] and fav >= HALF_R * R:
        st['half'] = True
        out.append(('half', e + s * HALF_R * R))
    if not st['be'] and fav >= BE_R * R:
        st['be'] = True
        out.append(('be', p['entry']))
    return out


class Coin:
    __slots__ = ('rows', 'h1', 'last', 'last_sig', 'h1_t')

    def __init__(self):
        self.rows = np.zeros((0, 6))
        self.h1 = np.zeros((0, 6))
        self.last = None        # open time of the last 15-minute bar checked
        self.last_sig = None    # open time of the bar of the last signal (12 h cooldown)
        self.h1_t = 0.0         # when the hourly history was fetched


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.coins: dict[str, Coin] = {}
        self.loading: set = set()
        self.running: set = set()
        self.failed: dict = {}
        self.recent = store.get('podz_recent', []) or []
        self.stats = store.get('podz_stats', {}) or {}
        self.cool = store.get('podz_cool', {}) or {}        # coin -> bar time of the last signal (survives a restart)
        self.why: dict = {}                                  # coin -> what the last check saw (for the page)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-80:]

    def count(self, what, now=None):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.stats)[:-14]:
            del self.stats[k]

    def save(self):
        self.store.set('podz_recent', self.recent[-80:])
        self.store.set('podz_stats', self.stats)
        self.store.set('podz_cool', self.cool)

    def need_history(self, sym, now):
        return sym not in self.coins and sym not in self.loading and now - self.failed.get(sym, 0) > 1800

    def turnover(self, sym):
        """Median daily quote turnover of the last 30 complete days (USDT), from the hourly bars."""
        c = self.coins.get(sym)
        if c is None or len(c.h1) < 24 * 20:
            return None
        T, Q = c.h1[:, 0].astype(np.int64), c.h1[:, 5]
        days = T // 86400
        u = np.unique(days)[:-1][-30:]
        return float(np.median([Q[days == d].sum() for d in u])) if len(u) else None

    def age_ok(self, sym, now):
        """The coin trades at least LISTING_DAYS days: its hourly history (31 days asked) starts that long ago."""
        c = self.coins.get(sym)
        return c is not None and len(c.h1) > 0 and now - float(c.h1[0, 0]) >= LISTING_DAYS * 86400

    def check(self, sym, now, min_turnover):
        """The last closed 15-minute bar of the coin: (signal or None, why)."""
        c = self.coins[sym]
        r = c.rows
        if len(r) < 2 * W + 2:
            return None, 'мало истории 15м'
        T = r[:, 0].astype(np.int64)
        i = len(r) - 1
        if c.last is not None and int(T[i]) <= c.last:
            return None, 'эта свеча уже проверена'
        c.last = int(T[i])
        if np.any(np.diff(T[i - 2 * W - 1:]) != Q15):
            return None, 'пропуск в свечах 15м'
        to = self.turnover(sym)
        if to is None:
            return None, 'мало истории для оборота'
        if to < min_turnover:
            return None, f'оборот {to / 1e6:.0f} млн в день, нужно от {min_turnover / 1e6:.0f} млн'
        if not self.age_ok(sym, now):
            return None, f'монета торгуется меньше {LISTING_DAYS} дней'
        g = signal(T, r[:, 2], r[:, 3], r[:, 4], i)
        if g is None:
            return None, ''
        last = self.cool.get(sym)
        if last is not None and g['t'] - last < COOLDOWN:
            return None, 'сигнал был меньше 12 ч назад'
        self.cool[sym] = g['t']
        return g, ''

    def status(self):
        s = self.settings
        return dict(title=TITLE, version=VERSION, account=ACCOUNT, coins=len(self.coins), loading=len(self.loading),
                    recent=self.recent[-40:], stats=self.stats, min_turnover=s.podz_min_turnover_usdt, window_h=W // 4,
                    imp=IMP, impx=IMPX, touches=TOUCHES, squeeze=SQUEEZE, hold_min=HOLD_MIN, be_r=BE_R, half_r=HALF_R,
                    take_r=TAKE_R)
