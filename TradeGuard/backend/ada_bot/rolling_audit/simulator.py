"""V2 execution: opening gaps precede discretionary exits, explicit low-first path.

Frozen V1 remains unchanged for reproducibility of ADA/HBAR experiments.
"""
import numpy as np
from ..evolution.space import SPACE, rule_mask


def evaluate(data, names, genome, first, last, details=False, *, force_flat=False):
    times, x, close = data['times'], data['x'], data['closes']
    entry = rule_mask(x, names, genome['entry'], times)
    leave = rule_mask(x, names, genome['exit'], times)
    columns = {name: j for j, name in enumerate(names)}
    atr = x[:, columns['f_5m_atr_fraction']]*close
    support = close-x[:, columns['f_5m_confirmed_low_distance_atr']]*atr
    ema = close-x[:, columns['f_5m_ema20_distance_atr']]*atr
    start = times[first]
    # Final snapshot at the very end has no following minute and is not tradable.
    end = times[last] if last < len(times) else data['minutes'][-1, 0]+60
    minutes = data['minutes']
    lo, hi = np.searchsorted(minutes[:, 0], [start, end])
    costs = SPACE['costs']; fee = costs['fee_each']
    buy_factor = (1+costs['spread']/2)*(1+costs['slip_each'])
    sell_factor = (1-costs['spread']/2)*(1-costs['slip_each'])
    cash = peak_equity = drawdown = 0.
    position = None; records = []; signals = invalid = 0; next_allowed = start
    cursor = first; equity_path = []

    def observe_equity(value, at):
        nonlocal peak_equity, drawdown
        peak_equity = max(peak_equity, value)
        drawdown = max(drawdown, peak_equity-value)
        if details: equity_path.append((float(at), float(value)))

    for j in range(int(lo), int(hi)):
        now, opened, high, low, closed = minutes[j, :5]
        while cursor+1 < last and times[cursor+1] <= now:
            cursor += 1
        new_bar = times[cursor] == now
        if position is None:
            if not new_bar or not entry[cursor] or now < next_allowed:
                continue
            signals += 1
            a = atr[cursor]
            if not np.isfinite(a) or a <= 0:
                invalid += 1; continue
            price = opened*buy_factor
            if genome['stop_kind'] == 'ATR': stop = price-genome['stop_atr']*a
            elif genome['stop_kind'] == 'PERCENT': stop = price*(1-genome['stop_percent']/100)
            elif genome['stop_kind'] == 'STRUCTURE': stop = support[cursor]-.2*a
            else: stop = min(support[cursor]-.2*a, price-genome['stop_atr']*a)
            if not np.isfinite(stop) or not 0 < stop < price:
                invalid += 1; continue
            risk = price-stop
            kind = genome['target_kind']; v = genome['target_value']
            distance = risk*v if kind == 'R' else a*v if kind == 'ATR' else price*v/100
            target = None if kind == 'NONE' else price+distance
            position = dict(entry=price, opened=float(now), stop=stop, risk=risk, peak=opened,
                            target=target, mfe=0., mae=0., signal=cursor)
            cash -= fee
            observe_equity(cash, now)
        p = position; reason = None
        if new_bar and now > p['opened']:
            new_stop = p['stop']
            if p['peak']-p['entry'] >= p['risk']*genome['activation_r']:
                if genome['trail_kind'] == 'ATR': new_stop = max(new_stop, p['peak']-genome['trail_atr']*atr[cursor])
                elif genome['trail_kind'] == 'EMA20' and np.isfinite(ema[cursor]): new_stop = max(new_stop, ema[cursor]-.2*atr[cursor])
                elif genome['trail_kind'] == 'STRUCTURE' and np.isfinite(support[cursor]): new_stop = max(new_stop, support[cursor]-.2*atr[cursor])
            be = genome['breakeven_r']
            if be is not None and p['peak']-p['entry'] >= p['risk']*be:
                new_stop = max(new_stop, p['entry']*(1+fee)/(sell_factor*(1-fee)))
            # Known preceding close caps a stop modification; never use this minute's close.
            p['stop'] = max(p['stop'], min(new_stop, minutes[j-1, 4]))
            if leave[cursor]: reason = 'RULE_EXIT'
        if genome['max_minutes'] is not None and now-p['opened'] >= genome['max_minutes']*60:
            reason = reason or 'TIME'
        target = p['target']
        if opened <= p['stop']:
            fill, reason = opened, 'STOP_GAP'
        elif target is not None and opened >= target:
            # Active target was executable at open, before the later low or new rule exit.
            # No favorable gap price improvement is assumed.
            fill, reason = target, 'TARGET_GAP'
        elif reason:
            fill = opened
        elif low <= p['stop']:
            fill, reason = p['stop'], ('STOP_AMBIGUOUS' if target is not None and high >= target else 'STOP')
        elif target is not None and high >= target:
            fill, reason = target, 'TARGET'
        else:
            p['peak'] = max(p['peak'], high)
            p['mfe'] = max(p['mfe'], high/p['entry']-1)
            p['mae'] = max(p['mae'], 1-low/p['entry'])
            worst_ratio = low*sell_factor/p['entry']
            opening_ratio = opened*sell_factor/p['entry']
            observe_equity(cash+opening_ratio-1-fee*opening_ratio, now)
            observe_equity(cash+worst_ratio-1-fee*worst_ratio, now+20)
            favorable_ratio = high*sell_factor/p['entry']
            observe_equity(cash+favorable_ratio-1-fee*favorable_ratio, now+40)
            ratio = closed*sell_factor/p['entry']
            observe_equity(cash+ratio-1-fee*ratio, now+59)
            continue
        # For target exits the low's order is unknown: include the bar's adverse excursion conservatively.
        adverse = min(opened, low) if reason == 'TARGET' else fill
        intrabar = reason in ('STOP', 'STOP_AMBIGUOUS', 'TARGET')
        filled_at = now+(40 if reason == 'TARGET' else 20) if intrabar else now
        if intrabar:
            opening_ratio = opened*sell_factor/p['entry']
            observe_equity(cash+opening_ratio-1-fee*opening_ratio, now)
        adverse_ratio = adverse*sell_factor/p['entry']
        observe_equity(cash+adverse_ratio-1-fee*adverse_ratio, now+20 if intrabar else now)
        ratio = fill*sell_factor/p['entry']
        net = ratio-1-fee*(1+ratio)
        cash += ratio-1-fee*ratio
        observe_equity(cash, filled_at)
        records.append(dict(entry_time=p['opened'], exit_time=float(filled_at), entry=float(p['entry']),
            exit=float(fill*sell_factor), net_return=float(net), net_r=float(net/(p['risk']/p['entry'])),
            duration_hours=float((filled_at-p['opened'])/3600), reason=reason,
            mfe=float(max(p['mfe'], fill/p['entry']-1)), mae=float(max(p['mae'], 1-adverse/p['entry']))))
        position = None
        next_allowed = filled_at+max(60, genome['cooldown_minutes']*60)
    if position and force_flat:
        p = position; raw = minutes[hi-1, 4]
        ratio = raw*sell_factor/p['entry']; net = ratio-1-fee*(1+ratio)
        cash += ratio-1-fee*ratio
        observe_equity(cash, end)
        records.append(dict(entry_time=p['opened'], exit_time=float(end), entry=float(p['entry']),
            exit=float(raw*sell_factor), net_return=float(net), net_r=float(net/(p['risk']/p['entry'])),
            duration_hours=float((end-p['opened'])/3600), reason='WINDOW_END',
            mfe=float(p['mfe']), mae=float(p['mae'])))
        position = None
    closed_values = np.array([r['net_return'] for r in records])
    ending = cash
    open_record = None
    if position:
        ratio = minutes[hi-1, 4]*sell_factor/position['entry']
        ending += ratio-1-fee*ratio
        open_record = dict(entry_time=position['opened'], entry=float(position['entry']),
            duration_hours=float((end-position['opened'])/3600),
            marked_net_return=float(ratio-1-fee*(1+ratio)), reason='OPEN_AT_BOUNDARY')
    durations = [r['duration_hours'] for r in records]+([open_record['duration_hours']] if open_record else [])
    losses = -closed_values[closed_values < 0].sum()
    monthly = {}
    from datetime import datetime, timezone
    for r in records:
        key = datetime.fromtimestamp(r['exit_time'], timezone.utc).strftime('%Y-%m')
        monthly[key] = monthly.get(key, 0.)+r['net_return']*100
    result = dict(closed_trades=len(records), wins=int((closed_values > 0).sum()),
        win_rate=float((closed_values > 0).mean()) if records else None,
        closed_net_pct=float(closed_values.sum()*100), marked_net_pct=float(ending*100),
        net_bps_per_closed_trade=float(ending*10000/len(records)) if records else None,
        profit_factor=float(closed_values[closed_values > 0].sum()/losses) if losses else None,
        mark_drawdown_pct=float(drawdown*100), mean_hold_hours=float(np.mean(durations)) if durations else None,
        median_hold_hours=float(np.median(durations)) if durations else None,
        max_hold_hours=float(max(durations)) if durations else None,
        open_position=open_record, signals=signals, invalid_entries=invalid,
        monthly_closed_net_pct=monthly, execution_version='V2_OPEN_GAPS_LOW_FIRST', boundary_flat=force_flat)
    if details: result['equity_path'] = equity_path
    return (result, records) if details else result
