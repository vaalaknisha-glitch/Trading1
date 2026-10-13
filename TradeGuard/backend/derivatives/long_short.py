from .open_interest import horizon


def positioning(rows, as_of=None):
    rows=sorted((r for r in rows if as_of is None or r.timestamp<=as_of),key=lambda r:r.timestamp)
    if not rows: return dict(long_ratio=None,short_ratio=None,long_short_ratio=None,positioning_state='UNDEFINED',ratio_changes={})
    r=rows[-1]; short=r.secondary
    return dict(long_ratio=r.value,short_ratio=short,long_short_ratio=r.value/short if short else None,
        positioning_state='LONG_HEAVY' if r.value>.55 else 'SHORT_HEAVY' if r.value<.45 else 'BALANCED',
        ratio_changes={name:horizon(rows,minutes,False) for name,minutes in [('5m',5),('15m',15),('1h',60)]})
