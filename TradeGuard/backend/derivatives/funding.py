from .open_interest import statistics


def funding(rows, current=None, window=100, as_of=None):
    rows=sorted((r for r in rows if as_of is None or r.timestamp<=as_of),key=lambda r:r.timestamp)
    if as_of is not None: current=None
    values=[r.value for r in rows]
    result=statistics(values,window)
    if current is not None:
        result=statistics(values+[current],window)
    if result.value is None: return result
    value=result.value; z=result.zscore
    extreme=abs(value)>=.001 or (z is not None and abs(z)>=3)
    result.state='EXTREME_NEGATIVE' if extreme and value<0 else 'EXTREME_POSITIVE' if extreme and value>0 else 'NEGATIVE' if value<-.00001 else 'POSITIVE' if value>.00001 else 'NEUTRAL'
    return result
