"""«Возврат после съедания стены» (owner 10.11 14:32 PC): the second rule on the per-second deep book alone (the rows of
deep_book.py over localhost UDP, the same feed as «Лесенка по стакану»).

The event (stakan_sobytiya_2026-11-10/otchet.md, 7 days of recordings, 50 coins): a WALL — a 0.1 % band of limit orders
>= fade_k x the average band of its side over 4 minutes and >= fade_min_usdt, within fade_near_pct of the price, that
has stood >= fade_hold_s — is EATEN: its size falls below fade_drop of its biggest size for fade_confirm_s running while
the market flow into it over the last 10 s is >= fade_flow x the wall and the price reached the band. After that the
price came BACK through 15 minutes in 76 % of 50 events (−0.38 % against the break; a pulled wall gave nothing).
Only walls that stood <= fade_max_stood_min (an old wall is real support: after its break the price went on, 9 of 46
replay trades -0.20 % vs +0.32 % for younger walls). Trade: against the break at market — a red (ask) wall eaten -> SHORT, a green (bid) wall eaten -> LONG; stop fade_stop_pct
(never beyond the liquidation), no take, timer fade_hold_min; a pause per coin after a signal and after an exit.
Paper account R: fade_positions trades x fade_deposit USDT each, fade_leverage, the margin fixed (no reinvest, owner:
«каждый раз один и тот же депозит 100 USDT»). Real only when ticked (fade_in_auto False)."""
import time
from collections import deque

import numpy as np

from .stakan import bands, edge, typical, slow_exit, TYP_S, FLOW_S

TITLE = 'Возврат после съедания стены'
ACCOUNT = 'R'
STRATEGY = 'stakan_fade'


class Coin:
    __slots__ = ('typ_bid', 'typ_ask', 'flow', 'mids', 'walls', 'last_t', 'rows', 'last_signal')

    def __init__(self):
        self.typ_bid = deque()      # (t, average bid band) of the last TYP_S seconds
        self.typ_ask = deque()
        self.flow = deque()         # (t, buy, sell) of the last FLOW_S seconds
        self.mids = deque()         # (t, mid) of the last 10 s (did the price reach the band?)
        self.walls = {}             # ('b'|'a', key) -> dict(first, max, last, below)
        self.last_t = 0.0
        self.rows = 0
        self.last_signal = 0.0


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.coins: dict[str, Coin] = {}
        self.recent = store.get('fade_recent', []) or []
        self.stats = store.get('fade_stats', {}) or {}
        self.last_row = 0.0
        self.walls_now: dict = {}   # symbol -> the tracked walls beside the price (for the page)
        self.was_open: dict = {}    # symbol -> had an open trade of this rule at the last row (to start the pause)

    # ------------------------------------------------------------------ bookkeeping (as stakan.Live)
    def save(self):
        self.store.set('fade_recent', self.recent[-60:])
        self.store.set('fade_stats', self.stats)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def count(self, key, now):
        day = time.strftime('%Y-%m-%d', time.gmtime(now))
        d = self.stats.setdefault(day, {})
        d[key] = d.get(key, 0) + 1
        for k in sorted(self.stats)[:-14]:
            self.stats.pop(k, None)

    def closed(self, sym, now):
        """A trade of this rule on `sym` closed (any reason): the pause starts again."""
        c = self.coins.get(sym)
        if c is not None:
            c.last_signal = now

    def thresholds(self, c):
        s = self.settings
        tb = float(np.mean([v for _, v in c.typ_bid])) if len(c.typ_bid) >= 30 else None
        ta = float(np.mean([v for _, v in c.typ_ask])) if len(c.typ_ask) >= 30 else None
        return (max(s.fade_k * tb, s.fade_min_usdt) if tb else None, max(s.fade_k * ta, s.fade_min_usdt) if ta else None)

    # ------------------------------------------------------------------ one per-second row
    def on_row(self, sym, row, now):
        """Feeds one row of the recorder. Returns a signal dict (side, price, stop_pct, wall, ...) or None."""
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
        buy = float(row['buy_usdt']) if np.isfinite(row['buy_usdt']) else 0.0
        sell = float(row['sell_usdt']) if np.isfinite(row['sell_usdt']) else 0.0
        c.flow.append((t, buy, sell))
        c.mids.append((t, mid))
        for q, span in ((c.typ_bid, TYP_S), (c.typ_ask, TYP_S), (c.flow, FLOW_S), (c.mids, 10)):
            while q and t - q[0][0] > span:
                q.popleft()
        thr_b, thr_a = self.thresholds(c)
        kmid_lo, kmid_hi = mid * (1 - s.fade_near_pct / 100), mid * (1 + s.fade_near_pct / 100)
        sig = None
        for side, d, thr in (('b', bids, thr_b), ('a', asks, thr_a)):
            if thr is None:
                continue
            # the walls of this side beside the price: new ones start, living ones grow their max
            for key, u in d.items():
                if u < thr or not (kmid_lo <= edge(key) <= kmid_hi or kmid_lo <= edge(key + 1) <= kmid_hi):
                    continue
                w = c.walls.get((side, key))
                if w is None:
                    c.walls[(side, key)] = dict(first=t, max=u, last=t, below=None)
                else:
                    w['max'] = max(w['max'], u)
                    w['last'] = t
                    w['below'] = None
            # the tracked walls of this side that shrank
            for (sd, key), w in list(c.walls.items()):
                if sd != side:
                    continue
                u = d.get(key, 0.0)
                if u >= s.fade_drop * w['max']:
                    if u < thr and t - w['last'] > 120:         # not dense for 2 minutes: forgotten
                        c.walls.pop((sd, key), None)
                    continue
                if w['below'] is None:
                    w['below'] = t
                    continue
                if t - w['below'] < s.fade_confirm_s:
                    continue
                stood = w['below'] - w['first']
                c.walls.pop((sd, key), None)
                if stood < s.fade_hold_s:
                    continue
                lo, hi = edge(key), edge(key + 1)
                since = w['below'] - 10
                vol = sum((b if sd == 'a' else x) for tt, b, x in c.flow if tt > since)
                reached = any((m >= lo) if sd == 'a' else (m <= hi) for tt, m in c.mids if tt > since)
                ratio = vol / w['max'] if w['max'] > 0 else 0.0
                self.count('wall_gone', now)
                if ratio < s.fade_flow or not reached:           # pulled / mixed: no edge (185 pulled walls = random)
                    continue
                self.count('eaten', now)
                if s.fade_max_stood_min and stood > 60 * s.fade_max_stood_min:   # owner 10.11 15:27 PC: an old wall is real support
                    self.count('old', now)
                    self.note(sym, f"стену {'ask' if sd == 'a' else 'bid'} {w['max'] / 1e6:.2f} млн съели, но она стояла "
                                   f"{stood / 60:.0f} мин (> {s.fade_max_stood_min}): без входа", price=mid)
                    continue
                if sig is None:
                    sig = self.signal(sym, c, 'SHORT' if sd == 'a' else 'LONG', mid, key, w['max'], stood, ratio, now)
        self.walls_now[sym] = dict(t=t, mid=mid, rows=c.rows,
                                   red=[round(edge(k), 10) for (sd, k) in c.walls if sd == 'a'][:3],
                                   green=[round(edge(k + 1), 10) for (sd, k) in c.walls if sd == 'b'][:3])
        if len(self.walls_now) > 200:
            self.walls_now.pop(next(iter(self.walls_now)))
        return sig

    def signal(self, sym, c, side, mid, key, size, stood, ratio, now):
        s = self.settings
        if now - c.last_signal < s.fade_cooldown_s:
            self.count('cool', now)
            return None
        c.last_signal = now
        self.count('signal', now)
        return dict(symbol=sym, side=side, price=mid, stop_pct=float(s.fade_stop_pct), wall=key,
                    wall_price=round(edge(key) if side == 'SHORT' else edge(key + 1), 10), wall_size=round(size),
                    stood_s=round(stood), flow_ratio=round(ratio, 2), t=now)

    def manage(self, sym, p, row, now):
        """One row for an open trade of this rule (paper R or real): owner 10.11 17:43 PC — after break-even
        (be_price_pct, paper/real do the jump) the flow in our direction slowed below fade_slow_exit of its peak ->
        dict(close='FLOW_SLOW'); otherwise the stop and the timer alone."""
        return slow_exit(self.coins.get(sym), p, row, now, self.settings.fade_slow_exit, self.settings.be_price_pct, self.settings.flow_exit_delay_s)

    # ------------------------------------------------------------------ status
    def status(self):
        s = self.settings
        now = time.time()
        return dict(title=TITLE, account=ACCOUNT, recent=self.recent[-20:], stats=self.stats, coins=len(self.coins),
                    row_age=round(now - self.last_row) if self.last_row else None,
                    live=bool(self.last_row and now - self.last_row < 30),
                    k=s.fade_k, min_usdt=s.fade_min_usdt, hold_s=s.fade_hold_s, near_pct=s.fade_near_pct,
                    drop=s.fade_drop, flow=s.fade_flow, stop_pct=s.fade_stop_pct, hold_min=s.fade_hold_min, max_stood_min=s.fade_max_stood_min,
                    positions=s.fade_positions, deposit=s.fade_deposit, leverage=s.fade_leverage)
