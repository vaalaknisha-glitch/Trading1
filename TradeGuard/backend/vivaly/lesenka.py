"""Owner 5.11 «Лесенка Шпилек»: the «Шпильки + фильтр» trigger with three resting LONG limits at once (a ladder), its own
paper account Y; real follows it when the owner picks it (RealSettings.strategy = 'ladder') or «Авто».

Research 5.11 (thread «Проверить «Лесенку Шпилек»», /mnt/project-files/trading/lesenka_shpilek_2026-11-05/otchet.md):
Binance ticks of futures and spot 11.2023-10.2026, the bot's list of coins (687 incl. delisted), 0.2 % round trip, 1x.
Rungs -6/-8/-10 % with the spot filter of #293 on every rung, exit at market after 60 min, no take, no stop: +6.34 % of the
price per trade, ~35 trades a month (the last year ~20), all six half-years positive (+3.8..+11.5). Without the spot filter
the ladder fails (11.2024-10.2025 about 0). 30 % of the trades went 10 % and more against us within the hour.

- Reference: the close of the last closed minute of the coin (engine.on_minute), as «Шпильки».
- Coins: the bot's list, only coins with a Binance spot pair; a coin up ladder_skip_rise_pct % or more over the 24 h before
  the reference minute (its close against the close 1440 minutes earlier) is skipped.
- Trigger: a live bid ladder_trigger_pct % below the reference -> the rungs (ladder_levels % below the reference, limit BUY,
  post-only) go out at once and live until the end of the minute after the reference (+2 s), at least 5 s.
- Spot filter (#293) per rung: the rung -L % is not placed, and a resting one is withdrawn, once spot fell
  L - ladder_spot_gap_pct % below its own close of the reference minute.
- One ladder per coin per reference minute; none while the coin has a trade of Y (open or waiting) and for
  ladder_cooldown_min after a fill.
- On Binance (one-way mode) the rungs of a coin are one position, so paper Y books them alike: one trade per coin, every
  filled rung adds its share (the trade's margin / number of rungs) at its price, the entry is the average.
- Exit: at market ladder_hold_min after the first fill (engine.exits_scalp), no take, no stop of the rule; only the emergency
  stop right before the liquidation (Settings.ladder_stop_pct), at 1x ladder_stop_max_pct (in effect none).
Everything comes from quotes, minutes and spot trades the bot already has; no model."""
from __future__ import annotations

import time

import numpy as np

from .config import liquidation_distance

TITLE = 'Лесенка Шпилек'
ACCOUNT = 'Y'
STRATEGY = 'ladder'


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.ref: dict[str, tuple[int, float]] = {}       # coin -> (open time of the last closed minute, its close)
        self.fired: dict[str, int] = {}                   # coin -> the reference minute a ladder went out for
        self.filled: dict[str, float] = store.get('ladder_filled', {}) or {}   # coin -> time of the last fill (cooldown)
        self.recent = store.get('ladder_recent', []) or []
        self.stats = store.get('ladder_stats', {}) or {}  # day -> counts (placed rungs, withdrawn, skipped)
        self.floors: dict[str, float] = {}                # coin -> Binance PERCENT_PRICE multiplierDown (feed.candidates)
        self.spot = None                                  # spot.Spot (engine)
        self.rise = None                                  # callback(coin, t) -> % change over the 24 h before minute t, or None
        self.quiet: dict[str, float] = {}

    # ------------------------------------------------------------------ book-keeping
    def save(self):
        self.store.set('ladder_recent', self.recent[-60:])
        self.store.set('ladder_filled', {k: v for k, v in self.filled.items() if v > time.time() - 86400})

    def count(self, what, now=None, n=1):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + n
        for k in sorted(self.stats)[:-7]:
            del self.stats[k]
        self.store.set('ladder_stats', self.stats)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def note_once(self, key, sym, what, every=3600, **kw):
        now = time.time()
        if now - self.quiet.get(key, 0) >= every:
            self.quiet[key] = now
            self.note(sym, what, **kw)

    # ------------------------------------------------------------------ rule
    def levels(self):
        return sorted(float(x) for x in self.settings.ladder_levels)

    def spot_limit(self, pct):
        """Spot drop (%) at which the rung -pct % is not placed / withdrawn (8 - 2 = 6 %)."""
        return float(pct) - self.settings.ladder_spot_gap_pct

    def spot_drop(self, sym, t):
        return self.spot.drop(sym, t) if self.spot is not None else None

    def minute(self, sym, t, close):
        if close is not None and np.isfinite(close) and close > 0:
            self.ref[sym] = (int(t), float(close))

    def quote(self, sym, bid, now, busy=False):
        """A live bid of a coin of the list: a drop of ladder_trigger_pct % below the reference -> the ladder to place
        (dict(symbol, ref, t, trigger_bid, rungs=[dict(pct, level)], limit_s, rise_pct, spot_pct)), else None."""
        r = self.ref.get(sym)
        if r is None or not bid > 0:
            return None
        t, ref = r
        s = self.settings
        if now - (t + 60) > 90:                          # the reference is stale (the stream lagged)
            return None
        if busy or bid > ref * (1 - s.ladder_trigger_pct / 100) or self.fired.get(sym) == t:
            return None
        if sym in self.filled and now < self.filled[sym] + s.ladder_cooldown_min * 60:
            return None
        self.fired[sym] = t
        if self.spot is None:
            self.note_once('nospotfeed', sym, 'нет потока спота — лесенка не ставится', every=600)
            return None
        if not self.spot.has(sym):
            self.note_once('nospot:' + sym, sym, 'нет спота на Binance — пропуск', every=86400)
            return None
        if not self.spot.live():
            self.note_once('spotdown', sym, 'нет потока цен спота — лесенка не ставится', every=600)
            return None
        d = self.spot.drop(sym, t)
        if d is None:
            self.note_once('spotref:' + sym, sym, 'нет цены спота — пропуск', every=600)
            return None
        rise = self.rise(sym, t) if self.rise is not None else None
        if s.ladder_skip_rise_pct and rise is not None and rise >= s.ladder_skip_rise_pct:
            self.count('skipped_rise', now)
            self.note(sym, f'монета выросла за сутки на {rise:.1f} % — пропуск', rise_pct=round(rise, 2))
            return None
        floor = self.floors.get(sym)
        rungs, vetoed, far = [], [], []
        for pct in self.levels():
            level = ref * (1 - pct / 100)
            if d >= self.spot_limit(pct):
                vetoed.append(pct)
            elif floor is not None and level < bid * floor * 1.001:
                far.append(pct)
            else:
                rungs.append(dict(pct=pct, level=level))
        if vetoed:
            self.count('skipped', now, len(vetoed))
        if not rungs:
            self.note(sym, f'спот упал так же (−{d:.1f} %) — лесенка не ставится' if vetoed else 'биржа не даёт поставить так далеко',
                      spot_pct=round(-d, 2))
            return None
        return dict(symbol=sym, ref=ref, t=t, trigger_bid=bid, rungs=rungs, vetoed=vetoed, far=far,
                    limit_s=max(5.0, t + 120 + 2 - now), rise_pct=None if rise is None else round(rise, 3), spot_pct=round(-d, 3))

    def veto(self, sym, t, pcts):
        """Spot filter on resting rungs: the rungs (of pcts) whose spot limit is reached now, with the spot drop."""
        d = self.spot_drop(sym, t)
        if d is None:
            return [], None
        return [p for p in pcts if d >= self.spot_limit(p)], d

    def fill(self, sym, when):
        self.filled[sym] = float(when)
        self.save()

    def done(self, sym, why):
        self.note(sym, why)
        self.save()

    def status(self):
        s = self.settings
        return dict(title=TITLE, account=ACCOUNT, coins=len(self.ref), trigger_pct=s.ladder_trigger_pct,
                    levels=self.levels(), spot_gap_pct=s.ladder_spot_gap_pct, recent=self.recent[-20:],
                    spot=self.spot.status() if self.spot is not None else None,
                    today=self.stats.get(time.strftime('%Y-%m-%d'), {}))


# ---------------------------------------------------------------------- paper account Y
def paper_open(paper, sym, bid, ask, now, g, decision):
    """The rungs of a coin as one waiting trade of paper Y: every rung its share of the trade's margin, its level, its
    expiry. Returns the position or None (paper.can_open says why)."""
    s, a = paper.settings, paper.accounts[ACCOUNT]
    stop_pct = s.ladder_stop_pct(a.leverage)
    if paper.can_open(ACCOUNT, sym, stop_pct, now) or not 0 < bid <= ask:
        return None
    margin = paper.margin(ACCOUNT)
    if margin < 1.0:
        return None
    share = margin / max(1, len(s.ladder_levels))      # rungs vetoed or too far keep their share unused
    rungs = [dict(pct=r['pct'], level=r['level'], margin=round(share, 6), state='wait') for r in g['rungs']]
    first = rungs[0]['level']
    p = dict(account=ACCOUNT, symbol=sym, side='LONG', entry=first, qty=0.0, margin=0.0, leverage=a.leverage, opened=now,
             placed=now, pending=True, limit=first, expires=now + g['limit_s'], stop_pct=stop_pct,
             stop=first * (1 - stop_pct / 100), initial_stop=first * (1 - stop_pct / 100), be_trigger=first * 1e6,
             be_stop=first, be_on=False, liquidation=None, best=first, worst=first, entry_fee=0.0, fee_in=s.maker_fee,
             funding=0.0, last_quote=now, decision=decision, unrealized=0.0, fair_entry=first, rungs=rungs)
    paper.positions[ACCOUNT][sym] = p
    paper.save()
    paper.store.event('LIMIT_PLACED', p)
    return p


def _book_fill(paper, p, rung, now):
    s = paper.settings
    lev = p['leverage']
    q = rung['margin'] * lev / rung['level']
    qty = p['qty'] + q
    entry = (p['entry'] * p['qty'] + rung['level'] * q) / qty if p['qty'] else rung['level']
    first = p.get('pending')
    rung.update(state='filled', t=now, qty=q)
    p.update(qty=qty, entry=entry, margin=round(p['margin'] + rung['margin'], 6), entry_fee=entry * qty * s.maker_fee,
             stop=entry * (1 - p['stop_pct'] / 100), initial_stop=entry * (1 - p['stop_pct'] / 100),
             liquidation=entry * (1 - liquidation_distance(lev, s.maintenance_margin)) if lev > 1 else None,
             fair_entry=entry, be_stop=entry * (1 + s.round_trip_cost()))
    if first:
        p.update(pending=False, opened=now, best=rung['level'], worst=rung['level'])
    else:
        p['worst'] = min(p['worst'], rung['level'])
    p['unrealized'] = -entry * qty * s.maker_fee
    paper.store.event('OPEN' if first else 'LADDER_RUNG', dict(p) if first else dict(account=ACCOUNT, symbol=p['symbol'], t=now,
                                                                                     pct=rung['pct'], level=rung['level'], entry=entry))


def paper_rungs(paper, account, sym, p, bid, ask, now):
    """Every quote of a coin with a ladder trade: waiting rungs fill once the price trades at or past them (the ask comes
    down to the level or the bid goes below it), else they lapse at the expiry. No rung filled and none waiting: the
    trade is gone (LIMIT_MISS)."""
    changed = False
    early = now < p['placed'] + paper.settings.paper_limit_delay_s     # owner 6.11: the rungs are not at Binance yet (as real)
    for r in p['rungs']:
        if r['state'] != 'wait':
            continue
        if early:
            continue
        if bid < r['level'] or ask <= r['level']:
            _book_fill(paper, p, r, now)
            changed = True
        elif now >= p['expires']:
            r['state'] = 'miss'
            changed = True
    if p.get('pending') and not any(r['state'] == 'wait' for r in p['rungs']):
        paper.positions[account].pop(sym)
        paper.store.event('LIMIT_MISS', dict(account=account, symbol=sym, side='LONG', limit=p['limit'], placed=p['placed'],
                                             bid=bid, ask=ask, decision=p.get('decision'),
                                             rungs=[(r['pct'], r['state']) for r in p['rungs']]))
        changed = True
    if changed:
        paper.save()


def paper_withdraw(paper, sym, pcts, now, **info):
    """Spot filter: the waiting rungs pcts of the coin's Y trade are withdrawn; nothing filled and nothing left: the trade
    is gone (LIMIT_WITHDRAWN). Returns the withdrawn rungs."""
    p = paper.positions.get(ACCOUNT, {}).get(sym)
    if not p or not p.get('rungs'):
        return []
    out = [r for r in p['rungs'] if r['state'] == 'wait' and r['pct'] in pcts]
    for r in out:
        r['state'] = 'withdrawn'
    if not out:
        return []
    if p.get('pending') and not any(r['state'] == 'wait' for r in p['rungs']):
        paper.positions[ACCOUNT].pop(sym)
        paper.store.event('LIMIT_WITHDRAWN', dict(account=ACCOUNT, symbol=sym, side='LONG', limit=p['limit'], placed=p['placed'],
                                                  t=now, reason='SPOT_FILTER', decision=p.get('decision'), **info))
    else:
        paper.store.event('LADDER_RUNG_WITHDRAWN', dict(account=ACCOUNT, symbol=sym, t=now, pcts=[r['pct'] for r in out], **info))
    paper.save()
    return out
