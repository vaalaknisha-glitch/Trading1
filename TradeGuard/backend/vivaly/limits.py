"""Owner 1.11 plan stage 1c: what limit entries cost us. Every limit entry (paper account or REAL) is followed from the
moment it was placed as if it had entered at market (ask of a long, bid of a short, with slippage). When the limit is not
filled within Settings.scalp_limit_entry_s it is a miss; the shadow goes on for scalp_miss_follow_min minutes from the
placing: «a good miss» reached the take that market entry would have had before its stop (ladder.setup), «a bad miss»
hit the stop or ran out of time. Numbers per source in the store (kv 'limit_stats'), shown on the panel: placed, filled,
missed, good / bad misses and what the good ones would have made (% of the price after costs). With many good misses
the owner switches scalp_limit_entry off (market entries again)."""
from __future__ import annotations

from . import ladder


class Misses:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.stats = store.get('limit_stats', {}) or {}
        self.shadows = store.get('limit_shadows', {}) or {}      # key -> shadow

    def save(self):
        self.store.set('limit_stats', self.stats)
        self.store.set('limit_shadows', self.shadows)

    def count(self, source, field, value=1):
        row = self.stats.setdefault(source, dict(placed=0, filled=0, missed=0, good=0, bad=0, good_pct=0.0))
        row[field] = round(row.get(field, 0) + value, 4)

    def placed(self, key, source, symbol, side, bid, ask, stop_pct, now):
        s = self.settings
        d = 1 if side == 'LONG' else -1
        entry = (ask if d == 1 else bid) * (1 + d * s.slippage)
        p = ladder.setup(dict(side=side, entry=entry, stop_pct=stop_pct, stop=entry * (1 - d * stop_pct / 100)), s)
        self.shadows[key] = dict(source=source, symbol=symbol, side=side, entry=entry, stop=p['stop'],
                                 take=p['entry'] * (1 + d * p['take_pct'] / 100) if p.get('take_pct') else None,
                                 until=now + s.scalp_miss_follow_min * 60, missed=False, result=None)
        self.count(source, 'placed')
        self.save()

    def filled(self, key):
        sh = self.shadows.pop(key, None)
        if sh:
            self.count(sh['source'], 'filled')
            self.save()

    def missed(self, key):
        sh = self.shadows.get(key)
        if not sh:
            return
        sh['missed'] = True
        self.count(sh['source'], 'missed')
        if sh['result'] is not None:          # decided while the order was still waiting
            self.book(key, sh)
        self.save()

    def book(self, key, sh):
        self.shadows.pop(key, None)
        if sh['result'] == 'good':
            self.count(sh['source'], 'good')
            d = 1 if sh['side'] == 'LONG' else -1
            s = self.settings
            self.count(sh['source'], 'good_pct', round((d * (sh['take'] / sh['entry'] - 1) - s.taker_fee - s.maker_fee) * 100, 4))
        else:
            self.count(sh['source'], 'bad')

    def quote(self, symbol, bid, ask, now):
        changed = False
        for key, sh in list(self.shadows.items()):
            if sh['symbol'] != symbol and now < sh['until']:
                continue
            if sh['result'] is None:
                d = 1 if sh['side'] == 'LONG' else -1
                price = bid if d == 1 else ask
                if sh['symbol'] == symbol and sh['take'] is not None and d * (price - sh['take']) > 0:
                    sh['result'] = 'good'
                elif sh['symbol'] == symbol and d * (price - sh['stop']) <= 0 or now >= sh['until']:
                    sh['result'] = 'bad'
                else:
                    continue
                changed = True
            if sh['missed']:
                self.book(key, sh)
                changed = True
            elif now >= sh['until'] + 3600:   # never told filled or missed (e.g. a restart): dropped
                self.shadows.pop(key, None)
                changed = True
        if changed:
            self.save()

    def status(self):
        return self.stats
