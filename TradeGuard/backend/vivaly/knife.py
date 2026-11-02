"""Owner 2.11 «Нож» (catching the knife after a pump): a SHORT rule beside the entry AI, its own paper account N; real
follows it when the owner picks it (RealSettings.strategy = 'knife'). Year check 11.2025-10.2026 on 1-minute bars
(/mnt/project-files/trading/nozhi_2026-11-02/otchet.md, part 2): 15-minute candle, body >= 3 ATR, volume x3, trailing
entry 0.3 ATR(15m) below the peak, stop peak + 1 ATR(15m), take 2R, 4 h: ~15 signals a day, +0.37 % of the price per
trade after costs (May-Oct, not used for the choice: +0.47 %), 10 of 12 months positive.

- Owner 3.11: entry 0.15 ATR, only coins with ATR(15m) >= knife_min_atr_pct, size by risk knife_risk_pct (paper and real).
- Signal, at the close of every 15-minute candle (UTC grid): green candle, body (close - open) / open >= knife_body_atr x
  ATR(14) of the 15-minute candles before it, quote volume >= knife_vol_x x the mean of the 48 candles before it.
- Waiting: up to knife_wait_min minutes. The peak starts at the candle's high and follows the price up (closed minutes and
  live quotes). No entry while the price makes new highs.
- Entry: SHORT at market as soon as the bid falls knife_entry_atr x ATR below the peak.
- Stop: peak + knife_stop_atr x ATR (from the fill, as stop_pct); a stop under knife_min_stop_pct or above
  scalp_skip_stop_pct -> no trade. Take knife_rr x the stop (ladder.setup with decision['rr']); timer knife_hold_min
  (engine.exits_scalp). Nothing else: no exit AI, no break-even, no minute-5 rule.
Everything comes from minutes the bot already keeps (engine.Ring); no training, no model."""
from __future__ import annotations

import time

import numpy as np

from .bars import C

TITLE = 'Нож'
ACCOUNT = 'N'
TF = 900          # 15-minute candles


def candles(t, x, end, count):
    """The last `count` 15-minute candles closed at `end` (UTC grid) from one coin's minutes: (open, high, low, close,
    quote volume) arrays, oldest first; None when minutes are missing."""
    start = end - count * TF
    i0 = np.searchsorted(t, start)
    i1 = np.searchsorted(t, end)
    if i1 - i0 != count * 15 or t[i0] != start:
        return None
    m = x[i0:i1]
    o, h, l, c, v = m[:, C['open']], m[:, C['high']], m[:, C['low']], m[:, C['close']], m[:, C['quote_volume']]
    if not (np.isfinite(o[::15]).all() and np.isfinite(c[14::15]).all()):
        return None
    h = np.where(np.isfinite(h), h, -np.inf).reshape(count, 15).max(1)
    l = np.where(np.isfinite(l), l, np.inf).reshape(count, 15).min(1)
    return o[::15], h, l, c[14::15], np.nan_to_num(v).reshape(count, 15).sum(1)


def signal(t, x, end, settings):
    """Is the 15-minute candle closed at `end` a knife signal? Returns dict(high, atr, body, vol_x) or None."""
    s = settings
    need = max(48, 15) + 1
    k = candles(t, x, end, need)
    if k is None:
        return None
    o, h, l, c, v = k
    pc = np.r_[c[0], c[:-1]]
    tr = (np.maximum(h, pc) - np.minimum(l, pc)) / c
    atr = float(tr[-15:-1].mean())                # ATR(14) of the candles before the signal candle
    vm = float(v[-49:-1].mean())
    body = (c[-1] - o[-1]) / o[-1]
    if not (atr > 0 and vm > 0 and np.isfinite(body)):
        return None
    if atr * 100 < s.knife_min_atr_pct:          # owner 3.11: calm coins give ~0
        return None
    if body >= s.knife_body_atr * atr and v[-1] >= s.knife_vol_x * vm:
        return dict(high=float(h[-1]), atr=atr, body=round(float(body) * 100, 3), vol_x=round(float(v[-1] / vm), 2),
                    close=float(c[-1]))
    return None


class Live:
    """Waiting signals (kv 'knife_pending', a restart keeps them) and the last scans for the panel."""

    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.pending = store.get('knife_pending', {}) or {}
        for p in self.pending.values():       # a restart in the middle of an entry: the signal waits again
            p.pop('firing', None)
        self.recent = store.get('knife_recent', []) or []
        self.scanned = None

    def save(self):
        self.store.set('knife_pending', self.pending)
        self.store.set('knife_recent', self.recent[-60:])

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def scan(self, rings, coins, boundary):
        """At a 15-minute boundary: new signals start waiting (one per coin; a coin already waiting keeps its peak). A coin
        is checked once per candle (self.done), so the second call a minute later only looks at the late ones."""
        if boundary % TF:
            return []
        if getattr(self, 'slot', None) != boundary:
            self.slot, self.checked = boundary, set()
        new = []
        for sym in coins:
            if sym in self.pending or sym in self.checked:
                continue
            if rings[sym].last is None or rings[sym].last < boundary - 60:
                continue
            self.checked.add(sym)
            t, x = rings[sym].peek()
            try:
                g = signal(t, x, boundary, self.settings)
            except (IndexError, ValueError):
                g = None
            if g:
                self.pending[sym] = dict(t=boundary, peak=g['high'], atr=g['atr'], body=g['body'], vol_x=g['vol_x'],
                                         until=boundary + self.settings.knife_wait_min * 60)
                self.note(sym, 'signal', body=g['body'], vol_x=g['vol_x'], atr_pct=round(g['atr'] * 100, 3))
                new.append(sym)
        if new or not self.scanned or self.scanned.get('t') != boundary:
            self.scanned = dict(t=boundary, coins=len(self.checked), signals=len(new) + (self.scanned or {}).get('signals', 0)
                                if (self.scanned or {}).get('t') == boundary else len(new))
        else:
            self.scanned['coins'] = len(self.checked)
        self.save()
        return new

    def minute(self, sym, high, now):
        """A closed minute of a waiting coin: the peak follows it; the wait ends after knife_wait_min."""
        p = self.pending.get(sym)
        if not p:
            return
        if np.isfinite(high) and high > p['peak']:
            p['peak'] = float(high)
        if now >= p['until']:
            self.pending.pop(sym, None)
            self.note(sym, 'expired')
            self.save()

    def trigger(self, sym, bid, ask, now):
        """A live quote of a waiting coin: the peak follows the ask; the bid knife_entry_atr x ATR below the peak ->
        the entry (returns the waiting signal, removed from the list), else None."""
        p = self.pending.get(sym)
        if not p or p.get('firing'):
            return None
        if now >= p['until']:
            self.pending.pop(sym, None)
            self.note(sym, 'expired')
            return None
        if ask > p['peak']:
            p['peak'] = float(ask)
            return None
        if bid <= p['peak'] * (1 - self.settings.knife_entry_atr * p['atr']):
            p['firing'] = True
            return dict(p, symbol=sym)
        return None

    def done(self, sym, why):
        self.pending.pop(sym, None)
        self.note(sym, why)
        self.save()

    def stop_pct(self, p, entry):
        """Stop of the short: knife_stop_atr x ATR above the peak, % of the fill price."""
        stop = p['peak'] * (1 + self.settings.knife_stop_atr * p['atr'])
        return round((stop / entry - 1) * 100, 4)

    def status(self):
        s = self.settings
        return dict(title=TITLE, account=ACCOUNT, scanned=self.scanned,
                    pending=[dict(symbol=k, t=v['t'], peak=v['peak'], atr_pct=round(v['atr'] * 100, 3), body=v['body'],
                                  vol_x=v['vol_x'], until=v['until'],
                                  trigger=v['peak'] * (1 - s.knife_entry_atr * v['atr'])) for k, v in self.pending.items()],
                    recent=self.recent[-20:])
