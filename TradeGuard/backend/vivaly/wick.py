"""Owner 3.11 «Шпильки» (wick catching): a LONG rule beside the entry AI, its own paper account W; real follows it when
the owner picks it (RealSettings.strategy = 'wick').

Year check 11.2025-10.2026 (thread «Разгон $200 до $1000: новые идеи», /mnt/project-files/trading/razgon_200_1000_2026-11-03/
zacepka_shpilki.md): a resting limit BUY 8 % below the close of the last minute, filled when a crash (liquidation cascade)
pierces it, take +8..12 %, timer 30..60 min. Binance ticks: +1.29 % of the price per trade, both halves of the year
positive; all 413 coins of the list (dead ones too) +0.85 %; 36 of 36 neighbour settings positive in both halves.

- Reference: the close of the last closed minute of the coin (engine.on_minute).
- Trigger: a live bid wick_trigger_pct % below the reference -> a limit BUY at wick_depth_pct % below the reference goes
  out (maker, post-only) and lives until the end of the current minute. Placing the order only after the first drop is
  what lets a small deposit cover many coins (Binance reserves margin for every resting order); on ticks a 2 s delay
  still catches 75 % of the trades, +0.93 % each.
- One order per coin per minute; no new order while the coin has a trade of W (open or waiting) and for
  wick_cooldown_min after a fill.
- Coins whose Binance PERCENT_PRICE floor does not allow the order (BTC, ETH, SOL... floor 0.95-0.97) are skipped.
- Exit: take wick_take_pct % as a resting limit (ladder.setup with decision['rr'] = take / stop), emergency stop
  wick_stop_pct % on the exchange, timer wick_hold_min (engine.exits_scalp). No exit AI, no trailing, no break-even.
Everything comes from quotes and minutes the bot already has; no training, no model."""
from __future__ import annotations

import time

import numpy as np

TITLE = 'Шпильки'
ACCOUNT = 'W'


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.ref: dict[str, tuple[int, float]] = {}       # coin -> (open time of the last closed minute, its close)
        self.fired: dict[str, int] = {}                   # coin -> the reference minute an order went out for
        self.filled: dict[str, float] = store.get('wick_filled', {}) or {}    # coin -> time of the last fill (cooldown)
        self.recent = store.get('wick_recent', []) or []
        self.floors: dict[str, float] = {}                # coin -> Binance PERCENT_PRICE multiplierDown (feed.candidates)
        self.hits: dict[str, float] = {}                  # coin -> last time its bid pierced its level (cascade count)

    def save(self):
        self.store.set('wick_recent', self.recent[-60:])
        self.store.set('wick_filled', {k: v for k, v in self.filled.items() if v > time.time() - 86400})

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def minute(self, sym, t, close):
        """A closed minute (open time t) of a coin: its close is the new reference."""
        if close is not None and np.isfinite(close) and close > 0:
            self.ref[sym] = (int(t), float(close))

    def level(self, ref):
        return ref * (1 - self.settings.wick_depth_pct / 100)

    def quote(self, sym, bid, now, busy=False):
        """A live bid of a coin of the list: a drop of wick_trigger_pct % below the reference -> the order to place
        (dict(symbol, ref, level, t, limit_s)), else None."""
        r = self.ref.get(sym)
        if r is None or not bid > 0:
            return None
        t, ref = r
        if now - (t + 60) > 90:                          # the reference is stale (the stream lagged): no order
            return None
        if bid <= self.level(ref) * 0.999:               # owner 3.11: the coin pierced its level (counted for the cascade)
            self.hits[sym] = now
        if busy or bid > ref * (1 - self.settings.wick_trigger_pct / 100) or self.fired.get(sym) == t:
            return None
        if sym in self.filled and now < self.filled[sym] + self.settings.wick_cooldown_min * 60:
            return None
        self.fired[sym] = t
        level = self.level(ref)
        floor = self.floors.get(sym)
        if floor is not None and level < bid * floor * 1.001:
            self.note(sym, 'биржа не даёт поставить так далеко', floor=floor)
            return None
        # the order lives until the end of the minute after the reference (+2 s), at least 5 s
        n = self.cascade(sym, now)
        s = self.settings
        return dict(symbol=sym, ref=ref, level=level, t=t, trigger_bid=bid, limit_s=max(5.0, t + 120 + 2 - now),
                    cascade=n, share_pct=s.wick_cascade_share_pct if n >= s.wick_cascade_n else s.wick_share_pct)

    def cascade(self, sym, now):
        """Owner 3.11: how many OTHER coins pierced their level in the last wick_cascade_min minutes."""
        since = now - self.settings.wick_cascade_min * 60
        for k in [k for k, v in self.hits.items() if v < since - 3600]:
            del self.hits[k]
        return sum(1 for k, v in self.hits.items() if k != sym and since <= v <= now)

    def fill(self, sym, when):
        self.filled[sym] = float(when)
        self.save()

    def done(self, sym, why):
        self.note(sym, why)
        self.save()

    def status(self):
        s = self.settings
        now = time.time()
        return dict(title=TITLE, account=ACCOUNT, coins=len(self.ref), trigger_pct=s.wick_trigger_pct,
                    depth_pct=s.wick_depth_pct, recent=self.recent[-20:],
                    cascade_now=sum(1 for v in self.hits.values() if v >= now - s.wick_cascade_min * 60))
