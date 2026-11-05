"""Owner 5.11 20:08 PC «Шорт после фандинга»: a SHORT rule beside the others, its own paper account G (100 USDT, 10x, one
trade at a time); real follows it when the owner picks it (RealSettings.strategy = 'fundshort') or in «Авто».

Check 05.11 (/mnt/project-files/trading/fanding_short_2026-11-05/otchet.md, fanding_zaderzhka_2026-11-05/otchet.md):
Binance funding of every USDT-M perpetual incl. delisted ones and aggTrades ticks around each settlement. A coin of the
bot's list with a funding rate <= -1 % (shorts pay longs): SHORT right after the settlement (fill = the first taker sell
after the moment), exit at market 5 min later, 0.2 % costs, 1x. 04-10.2026: ~46 trades a month, +1.52 % a trade with
the order at Binance 0.15 s after the settlement, +1.44 % at 0.2 s, +0.89 % at 0.3 s, ~+0.5 % at 0.5 s; every month
positive at 0.15 s; worst trade -43 % (a squeeze; the emergency stop just before liquidation cuts it at 10x).

Timing (measured on the owner's PC 05.11): REST round trip to Binance ~0.26 s, one way ~0.13 s, steady also at the
settlement minute; the markPrice stream shows the new funding only 1.2-2 s after the settlement (too late). So the bot
reads the predicted rate (markPrice stream, field r) funding_decide_s before the settlement and sends the order by a
timer on the Binance clock: it leaves at settlement + funding_arrive_s - one way, so it arrives ~0.1 s AFTER the
settlement (before it we would pay the funding). Live.sync() measures the clock offset and the one-way time from a few
/fapi/v1/time round trips (the fastest one) right before every settlement (the PC clock drifts ~0.1 s an hour).
One coin per settlement (the most negative rate): paper G has one slot and real sends one timed order at a time."""
from __future__ import annotations

import time

TITLE = 'Шорт после фандинга'
ACCOUNT = 'G'
STRATEGY = 'fundshort'
SYNC_SAMPLES = 5
SYNC_BEFORE_S = 20          # the clock is measured x s before the settlement


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.recent = store.get('fundshort_recent', []) or []
        self.offset = None          # Binance time - PC time, s
        self.one_way = None         # s
        self.rtt = None             # s, the fastest round trip of the last sync
        self.synced = None          # PC time of the last sync
        self.next_t = None          # the settlement the loop waits for (Binance s)
        self.watch: list = []       # coins of the list with the rate at or below the threshold now (for the page)

    def save(self):
        self.store.set('fundshort_recent', self.recent[-60:])

    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-60:]

    def done(self, sym, why, **kw):
        self.note(sym, why, **kw)
        self.save()

    # ------------------------------------------------------------------ clock
    async def sync(self, server_ms, clock=time.time):
        """server_ms() -> Binance serverTime (ms). Keeps the fastest of SYNC_SAMPLES round trips: offset from its
        midpoint, one way = half of it (the order never arrives before settlement + funding_arrive_s - error of that)."""
        best = None
        for _ in range(SYNC_SAMPLES):
            t0 = clock()
            srv = (await server_ms()) / 1000
            t1 = clock()
            if best is None or t1 - t0 < best[0]:
                best = (t1 - t0, srv - (t0 + t1) / 2)
        self.rtt, self.offset = best
        self.one_way = best[0] / 2
        self.synced = clock()
        return self.offset

    def local(self, server_t):
        """The PC time of a Binance time (s)."""
        return server_t - (self.offset or 0.0)

    def server_now(self, clock=time.time):
        return clock() + (self.offset or 0.0)

    # ------------------------------------------------------------------ settlement
    @staticmethod
    def next_settlement(marks, universe, now):
        """The nearest settlement (Binance s) after now among the coins of the list with a live markPrice."""
        ts = [m['T'] for s, m in marks.items() if s in universe and m.get('T') and m['T'] > now]
        return min(ts) if ts else None

    def candidates(self, marks, universe, settle_t, now, fresh_s=10):
        """Coins of the list settling at settle_t with a predicted rate <= funding_rate_max (fresh markPrice), most
        negative first."""
        out = [dict(symbol=s, rate=m['r'], mark=m.get('p')) for s, m in marks.items()
               if s in universe and m.get('T') == settle_t and m.get('r') is not None
               and m['r'] <= self.settings.funding_rate_max and now - m.get('t', 0) <= fresh_s]
        return sorted(out, key=lambda g: g['rate'])

    def look(self, marks, universe, now):
        """For the page: coins of the list whose predicted rate is at or below the threshold now."""
        self.watch = sorted(({'symbol': s, 'rate': m['r'], 'T': m.get('T')} for s, m in marks.items()
                             if s in universe and m.get('r') is not None and m['r'] <= self.settings.funding_rate_max
                             and now - m.get('t', 0) <= 60), key=lambda g: g['rate'])[:10]
        return self.watch

    def send_at(self, settle_t):
        """PC time to send the order so that it reaches Binance funding_arrive_s after the settlement."""
        return self.local(settle_t + self.settings.funding_arrive_s - (self.one_way or 0.0))

    def status(self):
        s = self.settings
        return dict(title=TITLE, account=ACCOUNT, recent=self.recent[-20:], watch=self.watch, next_t=self.next_t,
                    clock=dict(offset_ms=round(self.offset * 1000) if self.offset is not None else None,
                               one_way_ms=round(self.one_way * 1000) if self.one_way is not None else None,
                               synced=round(self.synced) if self.synced else None),
                    rate_max=s.funding_rate_max, arrive_s=s.funding_arrive_s, hold_min=s.funding_hold_min)
