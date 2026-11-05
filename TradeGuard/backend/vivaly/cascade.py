"""Owner 4.11 00:43 PC «Каскадный лонг»: a LONG rule beside the others, its own paper account L; real follows it when the
owner picks it (RealSettings.strategy = 'cascade') or in «Авто».

Year check 11.2025-10.2026 (/mnt/project-files/trading/burya_long_2026-11-03/otchet.md): a coin that turns stormy (ATR(14)
of its 1-minute candles crosses 1.234 % of the price) right after falling >= 9.56 % in an hour bounces: Binance ticks with
an entry 1-30 s after the minute +2.9..3.0 % of the price per trade after costs (= the 1-minute candles), 74 % in plus;
923 coins with the delisted ones alike. The plus sits in crash cascades: a lone dump +0.2 % (nothing), a dump with at least
one other such dump in the 30 minutes before +5.2 % per trade, 10 of 13 months (+2.9 % without the 4 best days).
Paper L (100 USDT, 10 trades of 10 %, 60 min): owner 4.11 00:54 PC chose 10x with stop -8.5 % (paper and real):
100 -> 681 USDT over the year, drawdown -83 % (5x with stop -18 % would give 100 -> 1354, -35 %).

- Every closed minute of a coin of the list (engine.on_minute): the storm START = ATR(14) of its 1-minute candles (Wilder,
  atr1m_pct below) >= cascade_atr1m_pct % at this minute and below it at the minute before; counted once per
  cascade_cooldown_min per coin.
- Dump: the close of the minute is >= cascade_drop_pct % below the close 60 minutes earlier. Every dump is remembered.
- Cascade: at least cascade_n OTHER coins dumped in the cascade_window_min minutes before this minute -> LONG at market
  right away. A lone dump is only noted.
- Owner 4.11 01:23 PC: inside a cascade a smaller fall (from cascade_small_drop_pct %, below cascade_drop_pct) at the storm
  start enters as well (small=True). It does not count as a dump for other coins. Year ticks: 805 trades, +2.7 % per trade.
- Exit: stop cascade_stop_pct % (on the exchange), timer cascade_hold_min from the entry; no take, no trailing, no AI.
Everything comes from minutes the bot already keeps (engine.Ring); no training, no model."""
from __future__ import annotations

import time

import numpy as np

from .bars import C

TITLE = 'Каскадный лонг'
ACCOUNT = 'L'
MINUTE = 60


def close_at(t, x, when):
    """Close of the minute that opened at `when` (None when unknown)."""
    i = int(np.searchsorted(t, when))
    if i >= len(t) or t[i] != when:
        return None
    c = float(x[i, C['close']])
    return c if np.isfinite(c) and c > 0 else None


def atr1m_pct(t, x, end, count=300):
    """ATR(14) of the 1-minute candles up to the minute that opened at `end` (that minute
    included), Wilder smoothing like the year check (pandas ewm alpha 1/14, adjust=False, over the last `count` minutes),
    % of that minute's close. A missing minute counts as a flat one at the last close (as in the check). None when the
    minute is unknown. (Owner 5.11 20:10 PC: moved here from pump.py, which was removed with «Шорт пампа» / «Шорт буря».)"""
    i1 = int(np.searchsorted(t, end, side='right'))
    if i1 == 0 or t[i1 - 1] != end:
        return None
    m = x[max(0, i1 - count):i1]
    h, l, c = m[:, C['high']].astype(float), m[:, C['low']].astype(float), m[:, C['close']].astype(float)
    ok = np.isfinite(c)
    if not ok[-1]:
        return None
    c = c.copy()
    for k in range(len(c)):                        # forward fill the closes; a missing minute = flat at the last close
        if not np.isfinite(c[k]):
            c[k] = c[k - 1] if k else np.nan
    h = np.where(np.isfinite(h) & ok, h, c)
    l = np.where(np.isfinite(l) & ok, l, c)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    atr = None
    for v in tr:
        if not np.isfinite(v):
            continue
        atr = v if atr is None else atr + (v - atr) / 14
    if atr is None or not c[-1] > 0:
        return None
    return float(atr / c[-1] * 100)

class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.started: dict[str, int] = {}                  # coin -> open time of its last counted storm start
        self.dumps: list[tuple[int, str]] = []             # (minute, coin) of every dump at a storm start
        self.recent = store.get('cascade_recent', []) or []
        self.checked = 0

    def save(self):
        self.store.set('cascade_recent', self.recent[-60:])

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def others(self, sym, t):
        """How many OTHER coins dumped in the cascade_window_min minutes before the minute t (t itself not counted)."""
        since = t - self.settings.cascade_window_min * MINUTE
        self.dumps = [d for d in self.dumps if d[0] >= t - 3 * 3600]
        return len({s for m, s in self.dumps if s != sym and since <= m < t})

    def minute(self, sym, t, tt, xx):
        """A closed minute (open time t) of a coin; tt, xx = its minutes (engine.Ring.peek). Returns the entry
        dict(symbol, t, drop_pct, atr1m_pct, cascade) or None."""
        s = self.settings
        self.checked += 1
        a = atr1m_pct(tt, xx, t)
        if a is None or a < s.cascade_atr1m_pct:
            return None
        before = atr1m_pct(tt, xx, t - MINUTE)
        if before is not None and before >= s.cascade_atr1m_pct:
            return None                                    # not the start: the coin was stormy already
        last = self.started.get(sym)
        if last is not None and t - last < s.cascade_cooldown_min * MINUTE:
            return None
        c, c60 = close_at(tt, xx, t), close_at(tt, xx, t - 3600)
        if c is None or c60 is None:
            return None
        self.started[sym] = t
        drop = (c / c60 - 1) * 100
        big = drop <= -s.cascade_drop_pct
        if not big and not (s.cascade_small_drop_pct and drop <= -s.cascade_small_drop_pct):
            return None
        n = self.others(sym, t)
        if big:
            self.dumps.append((t, sym))
        g = dict(symbol=sym, t=int(t), drop_pct=round(drop, 2), atr1m_pct=round(a, 3), cascade=n, small=not big)
        if n < s.cascade_n:
            if big:
                self.note(sym, 'одиночный обвал, без входа', drop_pct=g['drop_pct'])
                self.save()
            return None
        return g

    def done(self, sym, why, **kw):
        self.note(sym, why, **kw)
        self.save()

    def status(self):
        s = self.settings
        now = time.time()
        return dict(title=TITLE, account=ACCOUNT, checked=self.checked, recent=self.recent[-20:],
                    dumps_now=len({x for m, x in self.dumps if m >= now - s.cascade_window_min * MINUTE - MINUTE}))
