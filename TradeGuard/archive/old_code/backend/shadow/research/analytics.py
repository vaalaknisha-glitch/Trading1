"""Descriptive R-only statistics. No account equity, ranking or tuning."""
from collections import Counter, defaultdict
from statistics import mean, median


def metrics(positions):
    rows = sorted((p for p in positions if p['status']=='CLOSED' and p['pnl_r'] is not None), key=lambda p:(p['closed_at'],p['id']))
    values = [p['pnl_r'] for p in rows]; wins = [v for v in values if v>0]; losses = [v for v in values if v<0]
    max_loss = max_win = loss = win = 0
    for value in values:
        loss = loss+1 if value<0 else 0; win = win+1 if value>0 else 0
        max_loss = max(max_loss,loss); max_win = max(max_win,win)
    mfe = [p['mfe'] for p in rows]; mae = [p['mae'] for p in rows]
    return dict(trades=len(rows),wins=len(wins),losses=len(losses),breakeven=len(values)-len(wins)-len(losses),
        ambiguous_stop_count=sum(p['exit_reason']=='STOP_AMBIGUOUS' for p in rows),
        win_rate=100*len(wins)/len(values) if values else None,total_R=sum(values),
        average_R=mean(values) if values else None,median_R=median(values) if values else None,
        expectancy_R=mean(values) if values else None,
        profit_factor_R=sum(wins)/abs(sum(losses)) if losses else None,
        average_MFE_R=mean(mfe) if mfe else None,median_MFE_R=median(mfe) if mfe else None,
        average_MAE_R=mean(mae) if mae else None,median_MAE_R=median(mae) if mae else None,
        max_consecutive_losses=max_loss,max_consecutive_wins=max_win)


def band(value):
    return 'UNAVAILABLE' if value is None else '<70' if value<70 else '70–79.99' if value<80 else '80–89.99' if value<90 else '90+'


def analytics(positions, signals):
    lookup = {s['id']:s for s in signals}; buckets = defaultdict(lambda:defaultdict(list))
    closed = [p for p in positions if p['status']=='CLOSED' and p['pnl_r'] is not None]
    for p in closed:
        s = lookup[p['signal_id']]
        tags = dict(direction=p['direction'],utc_entry_hour=p['opened_at'][11:13],setup_score=band(s['setup_score']),
            entry_score=band(s['entry_score']),regime=s['market_regime'],pattern=s['pattern_type'])
        for group, key in tags.items(): buckets[group][key].append(p)
    segments = {group:{key:dict(count=len(rows),average_R=metrics(rows)['average_R'],expectancy_R=metrics(rows)['expectancy_R'],
        win_rate=metrics(rows)['win_rate']) for key,rows in sorted(groups.items())} for group,groups in sorted(buckets.items())}
    for group, keys in [('direction',['LONG','SHORT']),('utc_entry_hour',[f'{n:02}' for n in range(24)])]:
        segments.setdefault(group,{})
        for key in keys: segments[group].setdefault(key,dict(count=0,average_R=None,expectancy_R=None,win_rate=None))
    losing = [p for p in closed if p['pnl_r']<0]; winning = [p['mae'] for p in closed if p['pnl_r']>0]
    distribution = Counter('<0.25R' if x<.25 else '0.25–0.5R' if x<.5 else '0.5–1R' if x<1 else '>=1R' for x in winning)
    return dict(performance=metrics(positions),segments=segments,
        excursions=dict(losing_trades=len(losing),losers_reached_MFE_R={str(t):sum(p['mfe']>=t for p in losing) for t in (.25,.5,1.)},
            winning_MAE_R=dict(count=len(winning),minimum=min(winning) if winning else None,median=median(winning) if winning else None,
                maximum=max(winning) if winning else None,distribution=dict(distribution))))
