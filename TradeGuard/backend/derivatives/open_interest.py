from statistics import mean, pstdev
from .models import Statistics


def statistics(values, window=100):
    values=list(values)[-window:]
    if not values: return Statistics()
    current=values[-1]; previous=values[-2] if len(values)>1 else None
    result=Statistics(value=current,previous=previous,change=current-previous if previous is not None else None,
        change_percent=100*(current/previous-1) if previous else None,samples=len(values))
    if len(values)>=20:
        avg=mean(values); std=pstdev(values)
        result.mean=avg; result.std=std; result.zscore=(current-avg)/std if std else None
        result.percentile=100*(sum(x<current for x in values)+.5*sum(x==current for x in values))/len(values)
    return result


def horizon(rows, minutes, percent=True):
    if not rows: return None
    latest=rows[-1]; target=latest.timestamp.timestamp()-minutes*60
    # Exact horizon only: do not report a 4h sample difference as a 5m change.
    old=next((r for r in reversed(rows) if r.timestamp.timestamp()==target),None)
    if old is None: return None
    return 100*(latest.value/old.value-1) if percent and old.value else None if percent else latest.value-old.value


def open_interest(rows, window=100, as_of=None):
    rows=sorted((r for r in rows if as_of is None or r.timestamp<=as_of),key=lambda r:r.timestamp)
    result=statistics([r.value for r in rows],window)
    if result.change_percent is not None:
        result.state='RISING' if result.change_percent>.05 else 'FALLING' if result.change_percent<-.05 else 'FLAT'
    result.intensity='EXTREME' if result.zscore is not None and abs(result.zscore)>=3 else 'ELEVATED' if result.zscore is not None and abs(result.zscore)>=2 else 'NORMAL'
    result.change_5m=horizon(rows,5); result.change_15m=horizon(rows,15); result.change_1h=horizon(rows,60)
    result.change_4h=horizon(rows,240)
    changes=[100*(b.value/a.value-1) for a,b in zip(rows,rows[1:]) if a.value>0][-window:]
    if len(changes)>=20 and result.change_percent is not None:
        deviation=pstdev(changes)
        z=(changes[-1]-mean(changes))/deviation if deviation else 0
        if z>=3: result.state='EXTREME_INCREASE'
        elif z<=-3: result.state='EXTREME_DECREASE'
    if len(rows)>=3:
        dt1=(rows[-1].timestamp-rows[-2].timestamp).total_seconds()/60
        dt0=(rows[-2].timestamp-rows[-3].timestamp).total_seconds()/60
        if dt0>0 and dt1>0: result.acceleration=((rows[-1].value-rows[-2].value)/dt1-(rows[-2].value-rows[-3].value)/dt0)/dt1
    return result
