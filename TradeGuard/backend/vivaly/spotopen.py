"""Owner 5.11 «Шорт при открытии спота»: a SHORT rule beside the others, its own paper account Z (100 USDT, 10x, one trade
at a time); real follows it when the owner picks it (RealSettings.strategy = 'spotopen') or in «Авто».

Check 05.11 (/mnt/project-files/trading/spot_listing_short_2026-11-05/otchet.md): Binance archive incl. delisted coins,
53 events 11.2023-10.2026 where the USDT-M perpetual traded 7+ days before Binance opened the USDT SPOT pair. Spot open =
the first spot minute candle (every one was announced 0.5-8 h before). SHORT the perpetual 5 min after the spot open, exit
60 min later; Binance ticks, 0.2 % costs a round trip, 1x: +4.7 % of the price a trade (median +3.8), 81 % winners,
~1.5 trades a month (~2 since 2025), every half-year positive. Control (the same coins at the same hour 2-7 days before):
-0.1 %. Entry at +1 / +5 / +15 min all positive, at +60 min nothing is left. Risk: squeezes - in 19 % of the trades the
price went 10 %+ against the short within the hour, once +61 % (SAPIEN 06.11.2025): the check advised 1x-1.5x; the +15 %
stop barely changes the mean and cuts the tail. With leverage the stop is capped just before liquidation
(Settings.spotopen_stop: 10x ~8.8 %; on the minutes of the check that stop hits 12 of 53 trades and the mean falls to
~+2.5 %, at 10x every hit costs ~90 % of the margin).

How the bot sees the event (no announcement parsing): once a minute the Binance spot price list (/api/v3/ticker/price,
weight 4). A USDT pair that was not there before and belongs to a perpetual of the bot's exchange list -> its status
(/api/v3/exchangeInfo?symbol=, weight 20) and, once TRADING, its first 1-minute candle (startTime 0) = the spot open.
Perpetual listed >= spotopen_min_perp_days before the spot open and the open no older than spotopen_late_min -> it waits
until open + spotopen_delay_min and enters (engine.enter_spotopen). A pair that was trading before (a pause, a restart)
has an old first candle and is skipped. The first run only remembers today's pairs. No training, no model."""
from __future__ import annotations

import time

import httpx

from .spot import REST

TITLE = 'Шорт при открытии спота'
ACCOUNT = 'Z'
STRATEGY = 'spotopen'
NEW_PER_MIN = 10                   # new spot pairs looked at per minute (the rest the next minute)
PERPS_TTL_S = 3600                 # the perpetual list (listing days) is refreshed every hour


def fut_for(perps):
    """Spot USDT pair -> the futures coin (PEPEUSDT -> 1000PEPEUSDT, LUNAUSDT -> LUNA2USDT, XUSDT -> XUSDT)."""
    out = {}
    for f in perps:
        out.setdefault(f, f)
    for f in perps:
        for p in ('1000000', '1000', '1M'):
            if f.startswith(p) and len(f) > len(p) + 4:
                out.setdefault(f[len(p):], f)
    if 'LUNA2USDT' in perps:
        out.setdefault('LUNAUSDT', 'LUNA2USDT')
    return out


class SpotRest:
    """Binance SPOT REST (public): one client, kept open."""
    def __init__(self):
        self.client = None

    async def get(self, path, **params):
        if self.client is None:
            self.client = httpx.AsyncClient(base_url=REST, timeout=15, trust_env=False)
        r = await self.client.get(path, params=params or None)
        r.raise_for_status()
        return r.json()


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.known: set[str] = set(store.get('spotopen_known', []) or [])      # spot USDT pairs already seen trading
        self.pending: dict[str, dict] = store.get('spotopen_pending', {}) or {}  # futures coin -> dict(spot, open_t, perp_days)
        self.recent = store.get('spotopen_recent', []) or []
        self.scanned = store.get('spotopen_scanned') or None
        self.perps: dict[str, int] = {}
        self.perps_t = 0.0
        self.running = False
        self.rest = SpotRest()

    def save(self):
        self.store.set('spotopen_known', sorted(self.known))
        self.store.set('spotopen_pending', self.pending)
        self.store.set('spotopen_recent', self.recent[-60:])
        self.store.set('spotopen_scanned', self.scanned)

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    async def minute(self, now, perps_get, spot_get=None):
        """Once a minute. perps_get() -> {futures coin: listing day number} (Feed.candidates); spot_get(path, **params)
        -> Binance spot REST json. Returns the entries due now: dict(symbol, spot, open_t, perp_days)."""
        if self.running:
            return []
        self.running = True
        spot_get = spot_get or self.rest.get
        s = self.settings
        try:
            if not self.perps or now - self.perps_t > PERPS_TTL_S:
                got = await perps_get()
                if got:
                    self.perps, self.perps_t = dict(got), now
            prices = await spot_get('/api/v3/ticker/price')
            usdt = {r['symbol'] for r in prices or [] if str(r.get('symbol', '')).endswith('USDT')}
            if not usdt:
                return []
            if not self.known:                       # first run: today's pairs are not new
                self.known = usdt
                self.scanned = dict(t=now, pairs=len(usdt), new=0, pending=0, first=True)
                self.save()
                return []
            back = fut_for(self.perps)
            new = sorted(usdt - self.known)
            failed = 0
            for pair in new[:NEW_PER_MIN]:
                fut = back.get(pair)
                if not fut:                          # no perpetual: not this rule's event
                    self.known.add(pair)
                    continue
                try:
                    info = await spot_get('/api/v3/exchangeInfo', symbol=pair)
                    row = (info.get('symbols') or [{}])[0]
                    if row.get('status') != 'TRADING':
                        continue                     # announced, not open yet: asked again next minute
                    k = await spot_get('/api/v3/klines', symbol=pair, interval='1m', startTime=0, limit=1)
                except Exception:
                    failed += 1
                    continue
                self.known.add(pair)
                open_t = int(k[0][0]) // 1000 if k else int(now)
                perp_days = open_t // 86400 - int(self.perps.get(fut, open_t // 86400))
                if perp_days < s.spotopen_min_perp_days:
                    self.note(fut, f'спот открылся, но фьючерсу только {perp_days} дн.', spot=pair, open_t=open_t)
                elif now - open_t > s.spotopen_late_min * 60:
                    if now - open_t < 86400:
                        self.note(fut, f'спот открылся {round((now - open_t) / 60)} мин назад — поздно', spot=pair, open_t=open_t)
                else:
                    self.pending[fut] = dict(spot=pair, open_t=open_t, perp_days=perp_days)
                    self.note(fut, 'открылся спот — шорт через ' + str(s.spotopen_delay_min) + ' мин', spot=pair,
                              open_t=open_t, perp_days=perp_days)
            due = []
            for fut, g in list(self.pending.items()):
                if now < g['open_t'] + s.spotopen_delay_min * 60:
                    continue
                self.pending.pop(fut)
                if now - g['open_t'] > s.spotopen_late_min * 60:
                    self.note(fut, 'поздно для входа', spot=g['spot'], open_t=g['open_t'])
                elif fut not in self.perps:
                    self.note(fut, 'фьючерс не торгуется', spot=g['spot'], open_t=g['open_t'])
                else:
                    due.append(dict(g, symbol=fut))
            self.scanned = dict(t=now, pairs=len(usdt), new=len(new), pending=len(self.pending), failed=failed)
            self.save()
            return due
        finally:
            self.running = False

    def done(self, sym, why, **kw):
        self.note(sym, why, **kw)
        self.save()

    def status(self):
        s = self.settings
        return dict(title=TITLE, account=ACCOUNT, scanned=self.scanned, recent=self.recent[-20:],
                    pending=[dict(g, symbol=k) for k, g in self.pending.items()],
                    delay_min=s.spotopen_delay_min, hold_min=s.spotopen_hold_min)
