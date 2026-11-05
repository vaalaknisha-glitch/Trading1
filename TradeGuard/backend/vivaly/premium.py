"""Owner 5.11 «Шорт дисконт→премиум»: a SHORT rule beside the others, its own paper account D (100 USDT, 10x, one trade
at a time); real follows it when the owner picks it (RealSettings.strategy = 'premium') or in «Авто».

Check 05.11 (/mnt/project-files/trading/diskont_premium_2026-11-05/otchet.md): 918 Binance USDT-M coins incl. delisted,
hours 01.2020-10.2026, funding of every trade, minutes for all 751 trades 2024-10.2026, ticks for the stops. Commission
0.2 % a round trip, funding paid by the short (-0.59 % a trade on average) and 1x: +1.13 % a trade without a stop, with
the +8 % stop on minutes 2024-10.2026 +0.93 % a trade, ~1 trade a day, 6 of 6 half-years positive. Weak on the bot's own
100 coins (+0.51 %, -0.47 % without the 5 best days): the plus sits mostly on other coins, so the rule watches every USDT
perpetual with a 24 h turnover from premium_min_turnover_usdt. Without the stop the worst trades were -220 % (squeezes):
the stop is mandatory.

Rule (an.py of the check, the same numbers):
- Every hour, a few seconds after the hour closed: Binance 1-hour premium index candles (/fapi/v1/premiumIndexKlines).
- Signal: the mean close of the 24 hours BEFORE the closed hour <= premium_prev_mean_pct % (a day of discount) and the
  close of the closed hour >= premium_flip_pct % (premium now), the coin's 24 h quote turnover >= premium_min_turnover_usdt.
- Entry: SHORT at market right away (the open of the next hour in the check). One signal per coin per
  premium_cooldown_h hours (counted on every signal, also one paper could not take, as in the check).
- Exit: stop premium_stop_pct % above the entry (on the exchange), timer premium_hold_min (12 h) from the entry; no take,
  no trailing, no exit AI (engine.exits_scalp).
Several signals in the same hour: by 24 h turnover, largest first (paper D has one slot; not tested, just the most liquid).
Everything comes from Binance REST once an hour; no training, no model."""
from __future__ import annotations

import asyncio
import time

import numpy as np

TITLE = 'Шорт дисконт→премиум'
ACCOUNT = 'D'
HOUR = 3600
CONCURRENCY = 8                 # premium requests at once (each weight 1)


def signal(rows, hour, settings):
    """rows: REST premium index 1h klines ([open time ms, open, high, low, close, ...], oldest first); hour: open time (s)
    of the closed hour to check. Returns dict(prev_mean_pct, premium_pct) when it is a signal, else None. All 24 hours
    before must be there (like pandas rolling(24).mean in the check)."""
    s = settings
    by_t = {}
    for r in rows or []:
        try:
            by_t[int(r[0]) // 1000] = float(r[4])
        except (TypeError, ValueError, IndexError):
            continue
    p = by_t.get(hour)
    prev = [by_t.get(hour - k * HOUR) for k in range(1, 25)]
    if p is None or any(v is None for v in prev):
        return None
    prev = np.array(prev, float)
    if not (np.isfinite(p) and np.isfinite(prev).all()):
        return None
    m = float(prev.mean())
    if m * 100 <= s.premium_prev_mean_pct and p * 100 >= s.premium_flip_pct:
        return dict(prev_mean_pct=round(m * 100, 4), premium_pct=round(p * 100, 4))
    return None


def pick(tickers, listed, settings):
    """USDT perpetuals trading now (listed) with a 24 h quote turnover from the minimum -> {coin: turnover}."""
    out = {}
    for r in tickers or []:
        s = r.get('symbol')
        try:
            q = float(r.get('quoteVolume') or 0)
        except (TypeError, ValueError):
            continue
        if s in listed and q >= settings.premium_min_turnover_usdt:
            out[s] = q
    return out


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.last: dict[str, int] = store.get('premium_last', {}) or {}      # coin -> hour of its last signal (cooldown)
        self.recent = store.get('premium_recent', []) or []
        self.scanned = store.get('premium_scanned') or None
        self.running = False

    def save(self):
        self.store.set('premium_last', {k: v for k, v in self.last.items() if v > time.time() - 3 * 86400})
        self.store.set('premium_recent', self.recent[-60:])
        self.store.set('premium_scanned', self.scanned)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def cooled(self, sym, hour):
        last = self.last.get(sym)
        return last is None or hour - last >= self.settings.premium_cooldown_h * HOUR

    async def scan(self, feed, boundary):
        """At an hour boundary: every coin with the turnover, its premium candles, the signals (largest turnover first).
        Returns a list of dict(symbol, hour, prev_mean_pct, premium_pct, turnover)."""
        if boundary % HOUR or self.running:
            return []
        self.running = True
        try:
            hour = boundary - HOUR
            listed = await feed.candidates()
            tickers = await feed.get('/fapi/v1/ticker/24hr', weight=40)
            coins = pick(tickers, listed, self.settings)
            todo = [c for c in coins if self.cooled(c, hour)]
            sem = asyncio.Semaphore(CONCURRENCY)
            failed = 0

            async def one(sym):
                nonlocal failed
                async with sem:
                    try:
                        rows = await feed.get('/fapi/v1/premiumIndexKlines', weight=1, symbol=sym, interval='1h', limit=27)
                    except Exception:
                        failed += 1
                        return None
                g = signal(rows, hour, self.settings)
                return dict(g, symbol=sym, hour=hour, turnover=coins[sym]) if g else None

            got = [g for g in await asyncio.gather(*(one(c) for c in todo)) if g]
            got.sort(key=lambda g: -g['turnover'])
            for g in got:
                self.last[g['symbol']] = hour
                self.note(g['symbol'], 'сигнал', prev_mean_pct=g['prev_mean_pct'], premium_pct=g['premium_pct'])
            self.scanned = dict(t=boundary, coins=len(coins), checked=len(todo), signals=len(got), failed=failed,
                                seconds=round(time.time() - boundary, 1))
            self.save()
            return got
        finally:
            self.running = False

    def done(self, sym, why, **kw):
        self.note(sym, why, **kw)
        self.save()

    def status(self):
        s = self.settings
        return dict(title=TITLE, account=ACCOUNT, scanned=self.scanned, recent=self.recent[-20:],
                    prev_mean_pct=s.premium_prev_mean_pct, flip_pct=s.premium_flip_pct,
                    min_turnover_usdt=s.premium_min_turnover_usdt)
