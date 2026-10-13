"""Incremental minute aggregation, safe replay and bounded deduplication."""
from collections import OrderedDict, deque
from datetime import datetime, timezone
from .models import FlowBucket


def minute(timestamp):
    return int(timestamp.timestamp()) // 60 * 60


def finish(bucket):
    bucket.total_volume = bucket.buy_volume + bucket.sell_volume
    bucket.delta = bucket.buy_volume - bucket.sell_volume
    bucket.notional_delta = bucket.buy_notional - bucket.sell_notional
    bucket.trade_count = bucket.buy_trade_count + bucket.sell_trade_count
    bucket.delta_percent = 100*bucket.delta/bucket.total_volume if bucket.total_volume else None
    return bucket


class TradeAggregator:
    def __init__(self, symbol, config):
        self.symbol, self.config = symbol, config
        self.buckets = {}
        self.seconds = {}
        self.latest_key = 0
        self.trades = deque(maxlen=config.memory_trades)
        self.seen = OrderedDict()
        self.floor = float('-inf')
        self.duplicates = self.rejected = 0
        self.observed_since = None
        self.last_trade = None
        self.gaps = 0
        self.gap_records = []
        self.coverage_start = None
        self.dirty = set()

    def add(self, trades):
        accepted = []
        for trade in trades:
            if trade.symbol != self.symbol:
                raise ValueError('Mixed trade symbols')
            if trade.trade_id in self.seen:
                self.duplicates += 1
                continue
            stamp = trade.timestamp.timestamp()
            if stamp <= self.floor:
                self.rejected += 1
                continue
            self.seen[trade.trade_id] = stamp
            while len(self.seen) > self.config.memory_trades:
                _, old = self.seen.popitem(last=False)
                self.floor = max(self.floor, old)
            key = minute(trade.timestamp)
            if key < self.latest_key-self.config.memory_minutes*60:
                self.rejected += 1
                continue
            self.latest_key=max(self.latest_key,key)
            bucket = self.buckets.setdefault(key, FlowBucket(timestamp=datetime.fromtimestamp(key, timezone.utc)))
            second=int(trade.timestamp.timestamp())
            short=self.seconds.setdefault(second,FlowBucket(timestamp=datetime.fromtimestamp(second,timezone.utc)))
            prefix = 'buy' if trade.taker_side == 'BUY' else 'sell'
            setattr(bucket, prefix+'_volume', getattr(bucket, prefix+'_volume')+trade.size)
            setattr(bucket, prefix+'_notional', getattr(bucket, prefix+'_notional')+trade.notional)
            setattr(bucket, prefix+'_trade_count', getattr(bucket, prefix+'_trade_count')+1)
            finish(bucket)
            for field in ('volume','notional','trade_count'):
                name=prefix+'_'+field
                amount=trade.size if field=='volume' else trade.notional if field=='notional' else 1
                setattr(short,name,getattr(short,name)+amount)
            finish(short)
            self.dirty.add(key)
            self.trades.append(trade)
            accepted.append(trade)
            self.observed_since = min(self.observed_since, trade.timestamp) if self.observed_since else trade.timestamp
            self.last_trade = max(self.last_trade, trade.timestamp) if self.last_trade else trade.timestamp
        if self.buckets:
            cutoff = self.latest_key-self.config.memory_minutes*60
            for k in list(self.buckets):
                if k < cutoff: self.buckets.pop(k); self.dirty.discard(k)
            for k in list(self.seconds):
                if k<self.latest_key-self.config.memory_seconds:self.seconds.pop(k)
        return accepted

    def series(self, interval, now, limit=500):
        from .cvd import series
        return series(self.buckets, interval, now, limit, self.coverage_start)

    def window(self, seconds, now):
        if seconds not in (1,5,60,300,900,3600,14400): raise ValueError('Unsupported trade window')
        end=int(now.timestamp())//seconds*seconds
        out=FlowBucket(timestamp=datetime.fromtimestamp(end,timezone.utc))
        source=self.seconds if seconds<60 else self.buckets
        for key,b in source.items():
            if end<=key<end+seconds:
                for f in ('buy_volume','sell_volume','buy_notional','sell_notional','buy_trade_count','sell_trade_count'):
                    setattr(out,f,getattr(out,f)+getattr(b,f))
        out.complete=self.coverage_start is not None and self.coverage_start.timestamp()<=end
        return finish(out)
