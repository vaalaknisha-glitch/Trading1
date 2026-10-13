"""CVD is UTC-session cumulative observed delta; gaps are never synthetic trades."""
from datetime import datetime, timezone, timedelta
from .models import FlowBucket, Divergence
from .delta import finish


def series(buckets, interval, now, limit, coverage_start=None):
    seconds = int(interval)*60
    if seconds not in (60, 300, 900, 3600, 14400): raise ValueError('Unsupported flow interval')
    result = {}; day = None; cumulative = 0.; rolling = 0.
    for key, b in sorted(buckets.items()):
        if key > now.timestamp(): continue
        date = b.timestamp.date()
        if date != day: day = date; cumulative = 0.
        cumulative += b.delta; rolling += b.delta
        grouped = key//seconds*seconds
        out = result.setdefault(grouped, FlowBucket(timestamp=datetime.fromtimestamp(grouped, timezone.utc)))
        for field in ('buy_volume','sell_volume','buy_notional','sell_notional','buy_trade_count','sell_trade_count'):
            setattr(out, field, getattr(out, field)+getattr(b, field))
        out.cvd = cumulative; out.rolling_cvd = rolling
        out.confirmed = grouped+seconds <= now.timestamp()
        out.complete = coverage_start is not None and grouped >= coverage_start.timestamp()
        finish(out)
    return list(result.values())[-limit:]


def change(buckets, now, minutes, coverage_start):
    start = now-timedelta(minutes=minutes)
    # Whole UTC minute window; no claim of tick-exact rolling horizons.
    end_key = int(now.timestamp())//60*60
    start_key = end_key-minutes*60
    if coverage_start is None or coverage_start.timestamp() > start_key: return None
    return sum(b.delta for k,b in buckets.items() if start_key <= k < end_key)


def divergence(swings, buckets, now, coverage_start, interval='1'):
    if coverage_start is None: return None
    points = series(buckets, '1', now, 10080, coverage_start)
    values = {int(p.timestamp.timestamp()): p.cvd for p in points}
    found = []
    for side in ('HIGH','LOW'):
        eligible = [s for s in swings if s.side == side and s.confirmation_timestamp <= now and s.pivot_timestamp >= coverage_start]
        for a,b in zip(eligible,eligible[1:]):
            if a.pivot_timestamp.date() != b.pivot_timestamp.date(): continue
            ka=int(a.pivot_timestamp.timestamp())+int(interval)*60-60
            kb=int(b.pivot_timestamp.timestamp())+int(interval)*60-60
            def at_close(key):
                eligible=[k for k in values if k<=key and k//86400==key//86400]
                return values[max(eligible)] if eligible else None
            va,vb=at_close(ka),at_close(kb)
            if va is None or vb is None: continue
            match=(side=='LOW' and b.price<a.price and vb>va) or (side=='HIGH' and b.price>a.price and vb<va)
            if match:
                found.append(Divergence(direction='BULLISH' if side=='LOW' else 'BEARISH',timestamp=b.confirmation_timestamp,
                    price_pivots=(a.price,b.price),pivot_timestamps=(a.pivot_timestamp,b.pivot_timestamp),cvd_pivots=(va,vb),strength=abs(vb-va)))
    return max(found,key=lambda d:d.timestamp) if found else None
