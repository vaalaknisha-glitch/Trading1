"""Event-time trade buckets and the existing shared order-book implementation."""
from collections import OrderedDict
from datetime import datetime, timezone

from backend.orderflow.models import FlowConfig
from backend.orderflow.orderbook import OrderBook
from backend.orderflow.trades import normalize_trades

WINDOWS = (.1, .25, .5, 1., 2.)


class RecorderBook(OrderBook):
    def __init__(self, symbol):
        super().__init__(symbol, FlowConfig(book_depth=50, book_windows=WINDOWS, book_stale_seconds=5))

    def _walls(self):
        # Wall classifications are not recorded; reuse the shared book/depth maths.
        pass

    def apply(self, message):
        d = message['data']
        if message['type'] != 'snapshot' and d.get('u') != 1 and self.valid:
            # Bybit does NOT document consecutive u/seq. Check predecessor only if supplied.
            if d.get('pu') is not None and int(d['pu']) != self.update_id:
                self.reset('Predecessor update gap')
                return False
        return super().apply(message)

    def row(self, now_ms):
        snap = self.snapshot(datetime.fromtimestamp(now_ms / 1000, timezone.utc))
        if not snap.valid:
            return None
        row = dict(symbol=self.symbol, timestamp=now_ms // 1000 * 1000,
                   exchange_timestamp=int(self.timestamp.timestamp() * 1000),
                   update_id=self.update_id, sequence=self.sequence,
                   best_bid=snap.best_bid, best_ask=snap.best_ask, spread_bp=snap.spread_percent * 100)
        for w in snap.windows:
            suffix = str(w.percent).replace('.', '_')
            row.update({f'bid_usdt_{suffix}': w.bid_depth if w.complete else None,
                        f'ask_usdt_{suffix}': w.ask_depth if w.complete else None,
                        f'imbalance_{suffix}': w.imbalance if w.complete else None,
                        f'observed_bid_usdt_{suffix}': w.bid_depth,
                        f'observed_ask_usdt_{suffix}': w.ask_depth,
                        f'quality_{suffix}': 'COMPLETE' if w.complete else 'PARTIAL'})
        return row


class TradeSeconds:
    def __init__(self, watermarks=None):
        self.buckets = {}
        self.seen = OrderedDict()
        self.watermarks = dict(watermarks or {})
        self.late = []

    def add(self, message):
        for t in normalize_trades(message):
            identity = (t.symbol, t.trade_id)
            if identity in self.seen:
                continue
            self.seen[identity] = True
            if len(self.seen) > 100000:
                self.seen.popitem(last=False)
            ms = int(t.timestamp.timestamp() * 1000)
            second = ms // 1000 * 1000
            if second <= self.watermarks.get(t.symbol, -1):
                self.late.append((t.symbol, second))
                continue
            key = (t.symbol, second)
            b = self.buckets.setdefault(key, dict(symbol=t.symbol, timestamp=second,
                buy_volume=0., sell_volume=0., buy_usdt=0., sell_usdt=0., buy_count=0, sell_count=0,
                large_buy_usdt=0., large_sell_usdt=0., largest_trade_usdt=0.,
                open=t.price, high=t.price, low=t.price, last=t.price,
                _first=(ms, t.trade_id), _last=(ms, t.trade_id)))
            side = 'buy' if t.taker_side == 'BUY' else 'sell'
            b[side + '_volume'] += t.size
            b[side + '_usdt'] += t.notional
            b[side + '_count'] += 1
            if t.notional >= 25000:
                b['large_' + side + '_usdt'] += t.notional
            b['largest_trade_usdt'] = max(b['largest_trade_usdt'], t.notional)
            b['high'], b['low'] = max(b['high'], t.price), min(b['low'], t.price)
            if (ms, t.trade_id) < b['_first']:
                b['_first'], b['open'] = (ms, t.trade_id), t.price
            if (ms, t.trade_id) >= b['_last']:
                b['_last'], b['last'] = (ms, t.trade_id), t.price

    def drain(self, before_ms):
        rows = []
        for key in sorted(self.buckets):
            if key[1] + 1000 > before_ms:
                continue
            b = self.buckets.pop(key)
            b.pop('_first'); b.pop('_last')
            b['vwap'] = (b['buy_usdt'] + b['sell_usdt']) / (b['buy_volume'] + b['sell_volume'])
            self.watermarks[key[0]] = max(key[1], self.watermarks.get(key[0], -1))
            rows.append(b)
        return rows
