"""Owner 19.11.2026 03:13 PC (thread «Добавить треугольник v35 в пульт»): the triangle program «Фигуры» v35 / p72 as it is
now, on the panel. Paper account TR: the program's limit, stop, first target (half + break-even), take and 72 h timer.
Real: the same limit entry and the take only; NO stop of the strategy (the owner sets his stop by hand), only the
emergency stop just before this coin's liquidation, no timer, no half.

What decides is the strategy core CORE (treug_p72.py, the research code verbatim). This module keeps per coin:
- hourly bars of the last year (Binance 1h klines, the same candles as the research 5m -> 1h),
- levels and zones of the hour, recomputed every 6 hours (00 / 06 / 12 / 18 UTC; the research run every 6 hours too),
- the program's memory: figures already traded (tdone) and the last order kept for 24 h (fix 64),
- the order of the running hour: a resting limit for the next 12 five-minute bars; before each bar the fix-57 check
  (a sharp move into the level, or 3x the 15-minute volume): no limit in such a bar, and a touch of the limit inside it
  ends the order for this hour (like the research loop).
A coin with an open TR trade gets no new order (one trade per coin, like the research «busy»)."""
from __future__ import annotations

import time
import numpy as np

from . import treug_p72 as CORE

ACCOUNT = 'TR'
STRATEGY = 'treug'
TITLE = 'Треугольник v35 / p72'
HOUR = 3600
KLINES_LIMIT = 1500
# the research coins (the program was checked only on them, 2021-2026); the panel shows the split
RESEARCH = ('ADAUSDT', 'AVAXUSDT', 'BCHUSDT', 'DOGEUSDT', 'DOTUSDT', 'LINKUSDT', 'LTCUSDT', 'SOLUSDT', 'SUIUSDT', 'XRPUSDT')


def five(tt, xx, ch, cl, cq, end):
    """5-minute bars (high, low, quote volume) of the minutes before `end` (s, a 5-minute boundary), oldest first, at most
    300 bars; NaN minutes are skipped (a bar without any minute is NaN)."""
    lo = end - 300 * 300
    m = (tt >= lo) & (tt < end)
    t, x = tt[m], xx[m]
    k = ((t - lo) // 300).astype(np.int64)
    h = np.full(300, np.nan); l = np.full(300, np.nan); q = np.zeros(300)
    for i, kk in enumerate(k):
        hv, lv, qv = x[i, ch], x[i, cl], x[i, cq]
        if np.isfinite(hv):
            h[kk] = hv if not np.isfinite(h[kk]) else max(h[kk], hv)
        if np.isfinite(lv):
            l[kk] = lv if not np.isfinite(l[kk]) else min(l[kk], lv)
        if np.isfinite(qv):
            q[kk] += qv
    return h, l, q


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.hours: dict = {}          # coin -> dict(T, O, H, L, C, Q) numpy arrays, closed hours only
        self.ctx: dict = {}            # coin -> (hour open time, LV, Z)
        self.loading: set = set()
        self.failed: dict = {}         # coin -> time of a failed history load (retry after 30 min)
        mem = store.get('treug_mem', {}) or {}
        self.mem = {s: dict(tdone={tuple(k) for k in v.get('tdone', [])},
                            **({'tfk': (v['tfk'][0], v['tfk'][1])} if v.get('tfk') else {})) for s, v in mem.items()}
        self.orders: dict = store.get('treug_orders', {}) or {}     # coin -> the order of the running hour
        self.recent = store.get('treug_recent', []) or []
        self.stats = store.get('treug_stats', {}) or {}

    # ------------------------------------------------------------------ journal
    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-80:]

    def count(self, what, now=None):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.stats)[:-7]:
            del self.stats[k]

    def save(self):
        old = time.time() - 60 * 86400              # a figure starts at most ~10 days before its trade
        self.store.set('treug_mem', {s: dict(tdone=sorted([list(k) for k in m.get('tdone', ()) if k[1] > old]),
                                             tfk=[m['tfk'][0], m['tfk'][1]] if m.get('tfk') else None)
                                     for s, m in self.mem.items()})
        self.store.set('treug_orders', self.orders)
        self.store.set('treug_recent', self.recent[-80:])
        self.store.set('treug_stats', self.stats)

    def status(self):
        return dict(title=TITLE, version=CORE.VERSION, fixes=list(CORE.FIXES), coins=len(self.hours),
                    loading=len(self.loading), orders=list(self.orders.values()), recent=self.recent[-40:],
                    stats=self.stats, research=list(RESEARCH))

    # ------------------------------------------------------------------ history
    def need_history(self, sym, now):
        return sym not in self.hours and sym not in self.loading and now - self.failed.get(sym, 0) > 1800

    @staticmethod
    def rows_to(rows):
        """Binance 1h klines -> (T, O, H, L, C, Q) of the closed hours (quote volume)."""
        r = np.array([[float(x[0]) / 1000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7]), float(x[6]) / 1000]
                      for x in rows]) if rows else np.zeros((0, 7))
        return r

    def put(self, sym, rows, now):
        """Merge klines rows into the coin's hours (only hours closed by `now`), keep the last CORE.YEAR_H + 48."""
        r = self.rows_to(rows)
        if len(r):
            r = r[r[:, 6] < now]
        old = self.hours.get(sym)
        if old is not None and len(old['T']):
            prev = np.column_stack([old['T'], old['O'], old['H'], old['L'], old['C'], old['Q'], old['T'] + HOUR - 0.001])
            r = np.vstack([prev, r]) if len(r) else prev
        if not len(r):
            self.hours[sym] = dict(T=np.zeros(0, np.int64), O=np.zeros(0), H=np.zeros(0), L=np.zeros(0), C=np.zeros(0), Q=np.zeros(0))
            return
        _, i = np.unique(r[:, 0][::-1], return_index=True)        # the newest copy of an hour wins
        r = r[::-1][i]
        r = r[np.argsort(r[:, 0])][-(CORE.YEAR_H + 48):]
        self.hours[sym] = dict(T=r[:, 0].astype(np.int64), O=r[:, 1], H=r[:, 2], L=r[:, 3], C=r[:, 4], Q=r[:, 5])

    def turnover(self, sym):
        """Median daily quote turnover of the last 30 complete days (USDT)."""
        h = self.hours.get(sym)
        if h is None or len(h['T']) < 24 * 30:
            return None
        T, Q = h['T'][-24 * 31:], h['Q'][-24 * 31:]
        days = T // 86400
        u = np.unique(days)[:-1][-30:]
        return float(np.median([Q[days == d].sum() for d in u])) if len(u) else None

    # ------------------------------------------------------------------ the hour
    def hour(self, sym, hour_t, busy):
        """The close of the hour whose open time is hour_t: the order for the next hour (or None) and why.
        busy: the coin already has a TR trade (the research «busy»: no order, the program's memory does not move)."""
        h = self.hours.get(sym)
        if h is None or not len(h['T']) or int(h['T'][-1]) != hour_t:
            return None, 'нет свечи часа'
        if len(h['T']) < CORE.MIN_HOURS:
            return None, 'мало истории'
        if busy:
            return None, 'сделка по монете открыта'
        T, O, H, L, C = h['T'], h['O'], h['H'], h['L'], h['C']
        n = len(T) - 1
        ad = CORE.daily_ad(T, H, L, C)
        a = float(ad[n])
        if not a > 0:
            return None, 'нет дневного хода'
        cx = self.ctx.get(sym)
        if cx is None or (hour_t // HOUR) % 6 == 0 or hour_t - cx[0] >= 6 * HOUR:
            LV, Z = CORE.context(T, O, H, L, C, n, a)
            self.ctx[sym] = cx = (hour_t, LV, Z)
        _, LV, Z = cx
        st = self.mem.setdefault(sym, dict(tdone=set()))
        o = CORE.plan(T, H, L, C, n, a, LV, Z, st)
        if o is None:
            return None, 'нет треугольника'
        lv = CORE.levels_of(o, LV, Z, a)
        o = dict(o, **lv, a=a, symbol=sym, hour_t=int(hour_t), start=int(hour_t + HOUR), end=int(hour_t + 2 * HOUR),
                 key=list(o['key']), side='LONG' if o['s'] == 1 else 'SHORT', state='new')
        return o, 'лимитка'

    def filled(self, sym, key):
        """A TR trade of this order opened: the figure counts as traded (research: tdone on the touch)."""
        self.mem.setdefault(sym, dict(tdone=set()))['tdone'].add(tuple(key))

    def dead(self, sym, key):
        """Fix 57: the limit was touched inside a sharp move -> no trade from it this hour, the figure may come again."""
        self.mem.setdefault(sym, dict(tdone=set()))['tdone'].discard(tuple(key))
