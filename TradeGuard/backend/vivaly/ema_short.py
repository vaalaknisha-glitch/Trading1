"""Owner 7.11 17:41 PC «Шорт над EMA100 4ч»: a SHORT rule beside the others, its own paper account E (10 trades x 100 USDT,
10x); real takes it only when the owner ticks it (RealSettings.strategy 'emashort' or 'some'), not in «Авто».

Check 07.11 (/mnt/project-files/trading/vozvrat_ema4h_2026-11-07/otchet.md, thread «Проверить возврат к EMA 4 ч без
стопа»): Binance USDT-M 5m and 1m candles 11.2024-10.2026, every coin incl. delisted ones, fees. The «live» EMA 100 of the
4h closes (the last closed 4h EMA moved by the current price, as the chart shows it). A 5-minute close >= ema_dev_pct
(3 %) above it, the first such close since the price last touched the EMA (a 5-minute low at or below it), and the last
hour's turnover at most ema_vol_ratio_max (1.35) x the coin's average hourly turnover of the last 14 days -> SHORT at
market, stop +9 %, take -5 % (a resting limit), no timer. 1m check, 1x: all coins ~15 a day, +0.47 % a trade in year 1
(random entry on the same coins -0.16 %), +0.45 % in year 2 (-0.26 %); the bot's list of 100 alone ~11 a day, +0.18 % /
+0.31 % (random -0.14 % / -0.30 %); ~1/3 of the trades hit the stop.

State per coin: the closed 4h EMA (from Binance 4h klines once, then from the minutes), the 5-minute bar being built and
`armed` (True after a touch, False after a signal). The minutes come from the bot's ring (engine.on_minute)."""
from __future__ import annotations

import math
import time

import numpy as np

TITLE = 'Шорт над EMA100 4ч'
ACCOUNT = 'E'
STRATEGY = 'emashort'
BAR = 300                   # 5-minute bars (s)
TF = 14400                  # 4h (s)
VOL_WINDOW = 14 * 86400     # the average hourly turnover: the last 14 days (s)


def ema_closed(closes, n):
    """The EMA n of the closed bars, started at the first close (as the check): value after bar k closed."""
    a = 2 / (n + 1)
    out = np.empty(len(closes))
    e = None
    for k, c in enumerate(closes):
        e = c if e is None else e + a * (c - e)
        out[k] = e
    return out


def vol_ratio(t, x, now_t, qcol):
    """Turnover of the last hour (60 minutes up to minute now_t) / the average hourly turnover of the last 14 days (as
    the check: valid minutes only). None without enough minutes."""
    hi = np.searchsorted(t, now_t, side='right')
    lo14 = np.searchsorted(t, now_t - VOL_WINDOW + 60, side='left')
    lo1 = np.searchsorted(t, now_t - 3600 + 60, side='left')
    q14 = x[lo14:hi, qcol]
    ok = np.isfinite(q14)
    if ok.sum() < 60:
        return None
    avg_h = float(q14[ok].sum()) / ok.sum() * 60
    q1 = x[lo1:hi, qcol]
    last = float(np.nansum(q1))
    return last / avg_h if avg_h > 0 else None


class Coin:
    __slots__ = ('ema', 'bar4', 'nbars', 'armed', 'last5', 'lo5', 'c5')

    def __init__(self):
        self.ema = None         # closed 4h EMA after the 4h bar starting at bar4
        self.bar4 = None        # start (s) of the last closed 4h bar included in ema
        self.nbars = 0          # closed 4h bars behind ema
        self.armed = True       # a touch since the last signal (the check starts armed)
        self.last5 = None       # start of the last 5-minute bar processed
        self.lo5 = math.inf     # the 5-minute bar being built: lowest low
        self.c5 = None          # and the last close


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.coins: dict[str, Coin] = {}
        self.loading: set = set()
        self.failed: dict = {}  # symbol -> time of a failed history load (retry later)
        self.recent = store.get('emashort_recent', []) or []
        self.stats = store.get('emashort_stats', {}) or {}
        self.near: dict = {}    # symbol -> % above the live EMA (for the page)

    # ------------------------------------------------------------------ bookkeeping
    def save(self):
        self.store.set('emashort_recent', self.recent[-60:])
        self.store.set('emashort_stats', self.stats)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def count(self, key, now):
        day = time.strftime('%Y-%m-%d', time.gmtime(now))
        d = self.stats.setdefault(day, {})
        d[key] = d.get(key, 0) + 1
        for k in sorted(self.stats)[:-14]:
            self.stats.pop(k, None)

    def need_history(self, sym, now):
        return sym not in self.coins and sym not in self.loading and now - self.failed.get(sym, 0) > 900

    # ------------------------------------------------------------------ history
    def load(self, sym, klines, t, x, close_col, low_col):
        """klines: Binance 4h klines [[open ms, o, h, l, c, ...], ...] (only closed ones are used); t, x: the coin's minutes
        (the ring). Builds the closed EMA up to the last 4h bar before the ring's last minute and replays the ring's
        5-minute bars after the klines to know whether the current excursion has already given its signal."""
        n = self.settings.ema_n
        last_min = int(t[-1]) if len(t) else None
        k4 = [(int(r[0]) // 1000, float(r[4]), float(r[3])) for r in klines]
        if last_min is not None:
            k4 = [r for r in k4 if r[0] + TF <= last_min + 60]       # closed by the ring's last minute
        cs = Coin()
        if not k4:
            self.coins[sym] = cs
            return cs
        st = np.array([r[0] for r in k4])
        e = ema_closed([r[1] for r in k4], n)
        # a coarse 4h replay of the excursion state before the ring: a 4h low at or below the EMA of the bars before it is a
        # touch, a 4h close >= ema_dev_pct above the live EMA after it is the signal (the ring then replays 5-minute bars)
        ring0 = int(t[0]) if len(t) else st[-1] + TF
        armed, a = True, 2 / (n + 1)
        for k in range(1, len(k4)):
            if st[k] + TF > ring0:
                break
            prev = e[k - 1]
            if k4[k][2] <= prev:
                armed = True
            if armed and k > n and (k4[k][1] / (prev + a * (k4[k][1] - prev)) - 1) * 100 >= self.settings.ema_dev_pct:
                armed = False
        # the ring's 5-minute bars from the first closed 4h bar inside it: the state as the live loop would have it
        j = int(np.searchsorted(st + TF, ring0, side='left'))      # first 4h bar closing inside the ring
        j = max(0, min(j, len(k4)))
        if j == 0:
            cs.ema, cs.bar4, cs.nbars = None, None, 0
        else:
            cs.ema, cs.bar4, cs.nbars = float(e[j - 1]), int(st[j - 1]), j
        cs.armed = armed
        start = (cs.bar4 + TF) if cs.bar4 is not None else (int(t[0]) // TF) * TF
        later = {int(s_): (float(c_), k) for k, (s_, c_, _) in enumerate(k4)}
        self.coins[sym] = cs
        i0 = int(np.searchsorted(t, start, side='left'))
        for i in range(i0, len(t)):
            self.step(sym, int(t[i]), float(x[i, low_col]), float(x[i, close_col]), replay=True,
                      kline=later)
        return cs

    # ------------------------------------------------------------------ live
    def step(self, sym, tm, low, close, replay=False, kline=None):
        """One closed minute (start tm, s). At a 5-minute close: the touch / signal check against the live EMA, and at a
        4h close the EMA takes that bar's close. Returns the signal dict or None (replay never returns one)."""
        cs = self.coins.get(sym)
        if cs is None:
            return None
        b5 = tm // BAR * BAR
        if cs.last5 is not None and b5 <= cs.last5:
            return None                                       # this 5-minute bar is done (a backfilled minute)
        if math.isfinite(low):
            cs.lo5 = min(cs.lo5, low)
        if math.isfinite(close):
            cs.c5 = close
        if (tm + 60) % BAR:
            return None
        lo, c = cs.lo5, cs.c5
        cs.last5, cs.lo5, cs.c5 = b5, math.inf, None
        if c is None:
            return None
        n, a = self.settings.ema_n, 2 / (self.settings.ema_n + 1)
        out = None
        if cs.ema is not None:
            live = cs.ema + a * (c - cs.ema)
            dev = (c / live - 1) * 100
            if math.isfinite(lo) and lo <= live:
                cs.armed = True
            elif cs.armed and cs.nbars > n and dev >= self.settings.ema_dev_pct:
                cs.armed = False
                if not replay:
                    out = dict(symbol=sym, t=b5, close=c, ema=live, dev=round(dev, 3))
            if not replay:
                self.near[sym] = round(dev, 2)
        if (b5 + BAR) % TF == 0:                              # the 4h bar closed with this 5-minute bar
            if kline is not None and (b5 + BAR - TF) in kline:
                c4 = kline[b5 + BAR - TF][0]                  # replay: the kline's own close
            else:
                c4 = c
            cs.ema = c4 if cs.ema is None else cs.ema + a * (c4 - cs.ema)
            cs.bar4 = b5 + BAR - TF
            cs.nbars += 1
        return out

    def status(self):
        s = self.settings
        near = sorted(self.near.items(), key=lambda kv: -kv[1])[:10]
        return dict(title=TITLE, account=ACCOUNT, recent=self.recent[-20:], stats=self.stats,
                    coins=len(self.coins), loading=len(self.loading),
                    near=[dict(symbol=k, dev=v) for k, v in near],
                    ema_n=s.ema_n, dev_pct=s.ema_dev_pct, vol_ratio_max=s.ema_vol_ratio_max,
                    stop_pct=s.ema_stop_pct, take_pct=s.ema_take_pct)
