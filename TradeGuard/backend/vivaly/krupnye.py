"""Owner 5.11 16:08 PC «Шпильки на крупных монетах»: the «Шпильки» idea on a fixed list of 10 large coins, its own paper
account M; real follows it when the owner picks it (RealSettings.strategy = 'majors') or «Авто».

Research 5.11 (thread «Проверить «Шпильки на крупных монетах»», /mnt/project-files/trading/shpilki_krupnye_2026-11-05/
otchet.md): Binance aggTrades 01.2021-10.2026, 10 coins (BTC ETH SOL BNB XRP DOGE ADA LINK LTC AVAX), each minute a limit
BUY -4 % below the close of the last minute living one minute, take +4 %, exit after 60 min, no stop, the current
PERCENT_PRICE applied, fees and funding: +1.90 % of the price per trade (1x), all 12 half-years positive; 2025-26 only
~3 trades a month. Recheck 05.11 on minutes 11.2023-10.2026 (mark price for PERCENT_PRICE): +1.87 % a trade, 5.4 a month;
with the 10x emergency stop -8.8 %: +1.33 % a trade at 1x, and one trade of the whole deposit at 10x ruins the account
(a quarter of the trades dip 10 % within the hour). See Settings.majors_*.

- Coins: Settings.majors_coins, a fixed list (most are not in the bot's list of 100; the feed watches them anyway).
- Reference: the close of the last closed minute of the coin (engine.on_minute), as «Шпильки».
- Trigger: a live bid majors_trigger_pct % below the reference -> a limit BUY majors_depth_pct % below the reference
  (maker, post-only) goes out and lives until the end of the minute after the reference (+2 s), at least 5 s. Placing it
  only after the first drop lets one slot cover ten coins (Binance reserves margin for every resting order).
- PERCENT_PRICE: an order below the coin's floor (multiplierDown x price) is refused by Binance -> skipped.
- One order per coin per reference minute; none while the coin has a trade of M (open or waiting) and for
  majors_cooldown_min after a fill.
- Exit: take majors_take_pct % of the fill as a resting limit (ladder.setup, decision['fixed_take_pct']), at market
  majors_hold_min after the fill (engine.exits_scalp), no stop of the rule: only the emergency stop just before the
  liquidation (Settings.majors_stop_pct; real with the coin's own maintenance rate and the owner's leverage).
Everything comes from quotes and minutes the bot already has; no model."""
from __future__ import annotations

import time

import numpy as np

TITLE = 'Шпильки на крупных монетах'
ACCOUNT = 'M'
STRATEGY = 'majors'


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.ref: dict[str, tuple[int, float]] = {}       # coin -> (open time of the last closed minute, its close)
        self.fired: dict[str, int] = {}                   # coin -> the reference minute an order went out for
        self.filled: dict[str, float] = store.get('majors_filled', {}) or {}   # coin -> time of the last fill (cooldown)
        self.recent = store.get('majors_recent', []) or []
        self.stats = store.get('majors_stats', {}) or {}  # day -> counts (placed, floor)
        self.floors: dict[str, float] = {}                # coin -> Binance PERCENT_PRICE multiplierDown (feed.candidates)
        self.quiet: dict[str, float] = {}                 # note key -> last time (no spam in «recent»)

    def coins(self):
        return list(self.settings.majors_coins)

    def save(self):
        self.store.set('majors_recent', self.recent[-60:])
        self.store.set('majors_filled', {k: v for k, v in self.filled.items() if v > time.time() - 86400})

    def count(self, what, now=None):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.stats)[:-7]:
            del self.stats[k]
        self.store.set('majors_stats', self.stats)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def note_once(self, key, sym, what, every=3600, **kw):
        now = time.time()
        if now - self.quiet.get(key, 0) >= every:
            self.quiet[key] = now
            self.note(sym, what, **kw)

    def minute(self, sym, t, close):
        """A closed minute (open time t) of a coin of the list: its close is the new reference."""
        if sym in self.settings.majors_coins and close is not None and np.isfinite(close) and close > 0:
            self.ref[sym] = (int(t), float(close))

    def level(self, ref):
        return ref * (1 - self.settings.majors_depth_pct / 100)

    def quote(self, sym, bid, now, busy=False):
        """A live bid of a coin of the list: a drop of majors_trigger_pct % below the reference -> the order to place
        (dict(symbol, ref, level, t, limit_s, trigger_bid)), else None."""
        if sym not in self.settings.majors_coins:
            return None
        r = self.ref.get(sym)
        if r is None or not bid > 0:
            return None
        t, ref = r
        if now - (t + 60) > 90:                          # the reference is stale (the stream lagged): no order
            return None
        if busy or bid > ref * (1 - self.settings.majors_trigger_pct / 100) or self.fired.get(sym) == t:
            return None
        if sym in self.filled and now < self.filled[sym] + self.settings.majors_cooldown_min * 60:
            return None
        self.fired[sym] = t
        level = self.level(ref)
        floor = self.floors.get(sym)
        if floor is not None and level < bid * floor * 1.001:
            self.count('floor', now)
            self.note_once('floor:' + sym, sym, 'биржа не даёт поставить так далеко (PERCENT_PRICE)', every=600, floor=floor)
            return None
        return dict(symbol=sym, ref=ref, level=level, t=t, trigger_bid=bid, limit_s=max(5.0, t + 120 + 2 - now))

    def fill(self, sym, when):
        self.filled[sym] = float(when)
        self.save()

    def done(self, sym, why):
        self.note(sym, why)
        self.save()

    def status(self, quotes=None):
        """For the page: the rule's numbers, the last events and (quotes: the feed's) how many of its coins have a live
        price now."""
        s = self.settings
        now = time.time()
        live = sum(1 for c in s.majors_coins if (q := (quotes or {}).get(c)) and now - q.get('t', 0) <= 30) if quotes is not None else None
        return dict(title=TITLE, account=ACCOUNT, coins=list(s.majors_coins), watched=len(self.ref), live=live,
                    trigger_pct=s.majors_trigger_pct, depth_pct=s.majors_depth_pct, take_pct=s.majors_take_pct,
                    hold_min=s.majors_hold_min, floors={c: self.floors.get(c) for c in s.majors_coins},
                    recent=self.recent[-20:], today=self.stats.get(time.strftime('%Y-%m-%d'), {}))
