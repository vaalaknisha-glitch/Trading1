"""Owner 3.11 «Шорт пампа» (replaces «Нож», which was removed): a SHORT rule beside the entry AI, its own paper account H;
real follows it when the owner picks it (RealSettings.strategy = 'pump'). Year check 11.2025-10.2026 on Binance ticks
(/mnt/project-files/trading/nozhi_2026-11-03/poisk_30_v_den.md): ~30 signals a day, +0.125 % of the price per trade
after costs, both halves of the year positive, 10 of 12 months; the plus rests on rare big drops (38 % of trades win).

- Signal, at the close of every 15-minute candle (UTC grid): green candle, body (close - open) / open >= pump_body_atr x
  ATR(14) of the 15-minute candles before it, quote volume >= pump_vol_x x the mean of the 48 candles before it, ATR(14)
  >= pump_min_atr_pct % of the price.
- Waiting: up to pump_wait_min minutes. The peak starts at the candle's high and follows the price up (closed minutes and
  live quotes).
- Entry: SHORT at market right after a closed minute whose close is pump_entry_atr x ATR below the peak (peak including
  that minute's high).
- Stop: peak + pump_stop_atr x ATR (from the fill, as stop_pct); a stop under pump_min_stop_pct or above
  scalp_skip_stop_pct -> no trade. Take pump_rr x the stop as a resting limit order (ladder.setup with decision['rr']);
  timer pump_hold_min (engine.exits_scalp). Nothing else: no exit AI, no trailing, no break-even, no minute-5 rule.
Everything comes from minutes the bot already keeps (engine.Ring); no training, no model."""
from __future__ import annotations

import time

import numpy as np

from .bars import C

TITLE = 'Шорт пампа'
ACCOUNT = 'H'
STORM_TITLE = 'Шорт буря'    # owner 3.11 21:41 PC: the same signal, only stormy coins (atr1m_pct), paper account T
STORM_ACCOUNT = 'T'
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
    """Is the 15-minute candle closed at `end` a pump signal? Returns dict(high, atr, body, vol_x, close) or None."""
    s = settings
    need = 48 + 1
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
    if atr * 100 < s.pump_min_atr_pct:
        return None
    if body >= s.pump_body_atr * atr and v[-1] >= s.pump_vol_x * vm:
        return dict(high=float(h[-1]), atr=atr, body=round(float(body) * 100, 3), vol_x=round(float(v[-1] / vm), 2),
                    close=float(c[-1]))
    return None


def atr1m_pct(t, x, end, count=300):
    """«Шорт буря» (owner 3.11 21:41 PC): ATR(14) of the 1-minute candles up to the minute that opened at `end` (that minute
    included), Wilder smoothing like the year check (pandas ewm alpha 1/14, adjust=False, over the last `count` minutes),
    % of that minute's close. A missing minute counts as a flat one at the last close (as in the check). None when the
    minute is unknown."""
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
    """Waiting signals (kv 'pump_pending', a restart keeps them) and the last scans for the panel."""

    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.pending = store.get('pump_pending', {}) or {}
        for p in self.pending.values():       # a restart in the middle of an entry: the signal waits again
            p.pop('firing', None)
        self.recent = store.get('pump_recent', []) or []
        self.scanned = None

    def save(self):
        self.store.set('pump_pending', self.pending)
        self.store.set('pump_recent', self.recent[-60:])

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def scan(self, rings, coins, boundary):
        """At a 15-minute boundary: new signals start waiting (one per coin; a coin already waiting keeps its peak). A coin
        is checked once per candle (self.checked), so the second call a minute later only looks at the late ones."""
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
                                         until=boundary + self.settings.pump_wait_min * 60)
                self.note(sym, 'signal', body=g['body'], vol_x=g['vol_x'], atr_pct=round(g['atr'] * 100, 3))
                new.append(sym)
        if new or not self.scanned or self.scanned.get('t') != boundary:
            self.scanned = dict(t=boundary, coins=len(self.checked), signals=len(new) + (self.scanned or {}).get('signals', 0)
                                if (self.scanned or {}).get('t') == boundary else len(new))
        else:
            self.scanned['coins'] = len(self.checked)
        self.save()
        return new

    def minute(self, sym, high, close, t, now):
        """A closed minute (open time t) of a waiting coin: the peak follows its high; its close pump_entry_atr x ATR
        below the peak -> the entry (returns the waiting signal), else None. Minutes of the signal candle itself are
        skipped. The wait ends after pump_wait_min."""
        p = self.pending.get(sym)
        if not p or p.get('firing') or t < p['t']:
            return None
        if np.isfinite(high) and high > p['peak']:
            p['peak'] = float(high)
        if np.isfinite(close) and close <= p['peak'] * (1 - self.settings.pump_entry_atr * p['atr']):
            p['firing'] = True
            return dict(p, symbol=sym, minute=t)
        if now >= p['until'] or t + 60 >= p['until']:
            self.pending.pop(sym, None)
            self.note(sym, 'expired')
            self.save()
        return None

    def quote(self, sym, ask):
        """A live quote of a waiting coin: the peak follows the ask (the entry itself waits for a closed minute)."""
        p = self.pending.get(sym)
        if p and not p.get('firing') and ask > p['peak']:
            p['peak'] = float(ask)

    def done(self, sym, why):
        self.pending.pop(sym, None)
        self.note(sym, why)
        self.save()

    def stop_pct(self, p, entry, atr_x=None):
        """Stop of the short: pump_stop_atr (or atr_x) x ATR above the peak, % of the fill price."""
        stop = p['peak'] * (1 + (self.settings.pump_stop_atr if atr_x is None else atr_x) * p['atr'])
        return round((stop / entry - 1) * 100, 4)

    def storm_stop_pct(self, p, entry):
        """Owner 4.11: the stop of a «Шорт буря» trade, storm_stop_atr x ATR above the peak."""
        return self.stop_pct(p, entry, self.settings.storm_stop_atr)

    def status(self):
        s = self.settings
        return dict(title=TITLE, account=ACCOUNT, scanned=self.scanned,
                    pending=[dict(symbol=k, t=v['t'], peak=v['peak'], atr_pct=round(v['atr'] * 100, 3), body=v['body'],
                                  vol_x=v['vol_x'], until=v['until'],
                                  trigger=v['peak'] * (1 - s.pump_entry_atr * v['atr'])) for k, v in self.pending.items()],
                    recent=self.recent[-20:])
