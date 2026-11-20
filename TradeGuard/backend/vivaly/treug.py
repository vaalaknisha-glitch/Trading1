"""Owner 20.11.2026 04:07 PC (thread «Заменить треугольник v35 на v61 в боте»): «Треугольник v61: возврат к дальнему уровню»
on the panel. It replaces «Треугольник v35 / p72» (paper TR, removed with its core treug_p72.py).

Paper account T6 (owner: up to 10 trades x 100 USDT x 10x, a fresh account): the limit ON the far level U, stop -9 % of the
price, take = the g66 take, break-even after the first zone level closed beyond, then the stop 0.1 AD behind the previous
broken level, time exit after 3 days. Real (owner 20.11: «в реальной торговле вообще стоп не ставь»): the same limit on U and
the take only, no stop of the strategy (only the emergency stop just before this coin's liquidation), no timer, no trailing.

What decides is the core CORE (treug_v61.py, the research code). This module keeps per coin:
- hourly bars of the last year (Binance 1h klines), levels and zones recomputed every 6 hours (00 / 06 / 12 / 18 UTC),
- the g66 memory (figures filled: tdone, the last order kept 24 h: tfk) and the g66 order of the running hour,
- the shadow g66 trade (the coin is «busy» for g66 while it runs, like the research run),
- the v61 watches (one per g66 fill): touch -> bounce -> limit on U -> fill / drop.
The 5-minute and 15-minute bars come from Binance klines (not from the minute stream), so a missing minute cannot change them."""
from __future__ import annotations

import time
import numpy as np

from . import treug_v61 as CORE

ACCOUNT = 'T6'
STRATEGY = 'treug'
TITLE = 'Треугольник v61: возврат к дальнему уровню'
HOUR = 3600
FIVE = 300
Q15 = CORE.Q15
KLINES_LIMIT = 1500
MARGIN = 100.0          # owner 20.11: 100 USDT a trade
LEVERAGE = 10
POSITIONS = 10          # owner 20.11: up to 10 trades at once


def kl(rows, end):
    """Binance klines -> arrays (open time s, open, high, low, close, quote volume) of the bars closed by `end` (s)."""
    r = [[float(x[0]) / 1000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7]), float(x[6]) / 1000]
         for x in rows or []]
    r = np.array([x for x in r if x[6] < end], float).reshape(-1, 7)
    return r[:, 0].astype(np.int64), r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5]


def watch_load(d):
    w = CORE.Watch.__new__(CORE.Watch)
    w.__dict__.update(d)
    return w


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.hours: dict = {}          # coin -> dict(T, O, H, L, C, Q) numpy arrays, closed hours only
        self.ctx: dict = {}            # coin -> (hour open time, LV, Z)
        self.loading: set = set()
        self.failed: dict = {}         # coin -> time of a failed history load (retry after 30 min)
        mem = store.get('treug61_mem', {}) or {}
        self.mem = {s: dict(tdone={tuple(k) for k in v.get('tdone', [])},
                            **({'tfk': (v['tfk'][0], v['tfk'][1])} if v.get('tfk') else {})) for s, v in mem.items()}
        self.orders: dict = store.get('treug61_orders', {}) or {}      # coin -> the g66 order of the running hour
        self.orders_seen: dict = {}                                    # coin -> key of the last g66 figure noted in the journal
        self.shadow: dict = store.get('treug61_shadow', {}) or {}      # coin -> the shadow g66 trade
        self.watches: dict = {s: [watch_load(d) for d in v] for s, v in (store.get('treug61_watches', {}) or {}).items()}
        self.done5: dict = store.get('treug61_done5', {}) or {}        # coin -> the last 5-minute boundary handled
        self.recent = store.get('treug61_recent', []) or []
        self.stats = store.get('treug61_stats', {}) or {}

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
        old = time.time() - 60 * 86400
        self.store.set('treug61_mem', {s: dict(tdone=sorted([list(k) for k in m.get('tdone', ()) if k[1] > old]),
                                               tfk=[m['tfk'][0], m['tfk'][1]] if m.get('tfk') else None)
                                       for s, m in self.mem.items()})
        self.store.set('treug61_orders', self.orders)
        self.store.set('treug61_shadow', self.shadow)
        self.store.set('treug61_watches', {s: [dict(w.__dict__) for w in v] for s, v in self.watches.items() if v})
        self.store.set('treug61_done5', self.done5)
        self.store.set('treug61_recent', self.recent[-80:])
        self.store.set('treug61_stats', self.stats)

    def status(self):
        ws = [dict(symbol=s, side='LONG' if w.rec['sd'] == 1 else 'SHORT', phase=w.phase, U=w.U, entry=w.rec['en'],
                   take=w.rec['tk'], t=w.rec['t'], apex=round(w.ta_raw), until=round(w.until()), line=w.rec['ln'],
                   lv=w.lv) for s, v in self.watches.items() for w in v if w.phase in ('touch', 'bounce', 'limit')]
        return dict(title=TITLE, version=CORE.VERSION, fixes=list(CORE.G66), coins=len(self.hours), loading=len(self.loading),
                    orders=list(self.orders.values()), watches=ws, busy=sorted(self.shadow), recent=self.recent[-40:],
                    stats=self.stats, stop_pct=CORE.STOP_PCT)

    def active(self, sym):
        """The coin needs its 5-minute step (a g66 order, a shadow trade or a v61 watch)."""
        return sym in self.orders or sym in self.shadow or bool(self.watches.get(sym))

    # ------------------------------------------------------------------ history
    def need_history(self, sym, now):
        return sym not in self.hours and sym not in self.loading and now - self.failed.get(sym, 0) > 1800

    def put(self, sym, rows, now):
        """Merge 1h klines rows into the coin's hours (only hours closed by `now`), keep the last CORE.YEAR_H + 48."""
        T, O, H, L, C, Q = kl(rows, now)
        r = np.column_stack([T, O, H, L, C, Q]) if len(T) else np.zeros((0, 6))
        old = self.hours.get(sym)
        if old is not None and len(old['T']):
            prev = np.column_stack([old['T'], old['O'], old['H'], old['L'], old['C'], old['Q']])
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

    # ------------------------------------------------------------------ g66: the hour
    def hour(self, sym, hour_t, busy):
        """The close of the hour whose open time is hour_t: the g66 order for the next hour (or None) and why."""
        h = self.hours.get(sym)
        if h is None or not len(h['T']) or int(h['T'][-1]) != hour_t:
            return None, 'нет свечи часа'
        if len(h['T']) < CORE.MIN_HOURS:
            return None, 'мало истории'
        if busy:
            return None, 'треугольник g66 по монете ещё «в сделке»'
        T, O, H, L, C = h['T'], h['O'], h['H'], h['L'], h['C']
        n = len(T) - 1
        a = float(CORE.daily_ad(T, H, L, C)[n])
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
        o = dict(o, a=a, symbol=sym, hour_t=int(hour_t), start=int(hour_t + HOUR), end=int(hour_t + 2 * HOUR),
                 key=list(o['key']), side='LONG' if o['s'] == 1 else 'SHORT',
                 LV=[float(x) for x in LV], Z=[[float(z[0]), float(z[1]), int(z[2])] for z in Z])
        return o, 'лимитка g66'

    def shade(self, sym, sh, t, h, l):
        """One 5-minute bar of the shadow g66 trade. A stop / take ends it after its bar (research busy = that bar); the
        72 h time exit keeps the coin busy up to the open of bar 864 (research busy = jj + 864)."""
        if sh.get('timed'):
            if t >= sh['t0'] + CORE.HOLD * 12 * FIVE:
                self.shadow.pop(sym, None)
        elif CORE.shadow_step(sh, h, l):
            if sh['q'] >= CORE.HOLD * 12:
                sh['timed'] = True
            else:
                self.shadow.pop(sym, None)

    def five(self, sym, t, h, l, q5):
        """The 5-minute bar that opened at t closed (h, l; q5 = quote volumes of the 300 bars up to it, oldest first; the last
        is this bar). Steps the shadow g66 trade and the g66 order. Returns a new v61 watch (or None)."""
        sh = self.shadow.get(sym)
        if sh is not None and t >= sh['t0']:
            self.shade(sym, sh, t, h, l)
        o = self.orders.get(sym)
        if o is None or t < o['start']:
            return None
        if t >= o['end']:
            self.orders.pop(sym, None)
            return None
        sd, lim = o['s'], o['lim']
        if not ((sd == 1 and l <= lim) or (sd == -1 and h >= lim)):
            if t + FIVE >= o['end']:
                self.orders.pop(sym, None)
            return None
        self.orders.pop(sym, None)
        st = self.mem.setdefault(sym, dict(tdone=set()))
        st['tdone'].add(tuple(o['key']))
        if len(q5['q']) >= 292 and CORE.fast(q5['h'], q5['l'], q5['q'], len(q5['q']) - 1, lim, sd, o['a']):
            st['tdone'].discard(tuple(o['key']))
            self.note(sym, 'g66: касание в резком движении, сигнала нет (правка 57)', side=o['side'], price=lim)
            return None
        rec, sh = CORE.signal(o, o['LV'], o['Z'], o['a'], o['hour_t'], t)
        self.shadow[sym] = sh
        self.shade(sym, sh, t, h, l)
        w = CORE.Watch(rec)
        self.count('g66', t)
        if w.phase == 'drop':
            self.note(sym, 'g66 исполнилась, но дальнего уровня нет: без сделки', side=o['side'], price=lim)
            return None
        self.watches.setdefault(sym, []).append(w)
        self.note(sym, 'сигнал: ждём касания дальнего уровня', side=o['side'], price=w.U, take=rec['tk'])
        return w
