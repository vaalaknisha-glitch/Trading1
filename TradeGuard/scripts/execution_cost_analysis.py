"""8E-B: deterministic post-processing of frozen trades; no replay or live writes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from scripts.core_validation import ROOT, P1, verify_baseline, assert_run_baseline

FEES=(0,4,8,12,16,20)
SLIPPAGE=(0,2,4,6,10,15)
REPRESENTATIVE=((0,0),(4,2),(8,4),(12,6),(20,15))
OUT=Path('data/shadow_research/execution_costs')


def cost(trade, fee_bps, slippage_bps):
    """Round-trip total bps split equally per leg. Fixed original R denominator.

    Fees use each slippage-adjusted fill's notional for normalized quantity 1.
    Entry/exit adjustments are analytical costs, NOT new fills, stops or paths.
    """
    if not all(math.isfinite(x) and x>=0 for x in (fee_bps,slippage_bps)) or slippage_bps>=20000:
        raise ValueError('Nonnegative finite costs and positive adjusted prices required')
    entry,exit,risk=trade['actual_virtual_entry'],trade['exit_price'],trade['risk_per_unit']
    if not all(math.isfinite(x) and x>0 for x in (entry,exit,risk)):raise ValueError('Invalid frozen geometry')
    if trade['direction'] not in ('LONG','SHORT'):raise ValueError('Invalid direction')
    side=1 if trade['direction']=='LONG' else -1
    slip=slippage_bps/20000;fee=fee_bps/20000
    adjusted_entry=entry*(1+side*slip);adjusted_exit=exit*(1-side*slip)
    slip_cost=slip*(entry+exit)
    entry_fee=fee*adjusted_entry;exit_fee=fee*adjusted_exit
    fee_cost=entry_fee+exit_fee;total=fee_cost+slip_cost
    return dict(fee_bps=fee_bps,slippage_bps=slippage_bps,
        adjusted_entry=adjusted_entry,adjusted_exit=adjusted_exit,
        entry_notional_1_unit=adjusted_entry,exit_notional_1_unit=adjusted_exit,
        entry_fee_1_unit=entry_fee,exit_fee_1_unit=exit_fee,
        fee_cost_price_units=fee_cost,slippage_cost_price_units=slip_cost,total_cost_price_units=total,
        fee_cost_R=fee_cost/risk,slippage_cost_R=slip_cost/risk,total_cost_R=total/risk,
        net_R=trade['pnl_r']-total/risk)


def scenario(trades,fee_bps,slippage_bps):
    results=[cost(t,fee_bps,slippage_bps) for t in trades]
    values=[r['net_R'] for r in results];positive=sum(v for v in values if v>0);negative=-sum(v for v in values if v<0)
    return dict(fee_bps=fee_bps,slippage_bps=slippage_bps,trades=len(values),net_total_R=sum(values),
        net_expectancy_R=mean(values) if values else None,net_profit_factor=positive/negative if negative else None,
        net_win_rate=100*sum(v>0 for v in values)/len(values) if values else None,
        gross_winners_to_net_negative=sum(t['pnl_r']>0 and r['net_R']<0 for t,r in zip(trades,results)))


def quantile(values,q):
    values=sorted(values)
    if not values:return None
    x=(len(values)-1)*q;i=int(x);j=min(i+1,len(values)-1)
    return values[i]+(values[j]-values[i])*(x-i)


def distribution(values):return dict(count=len(values),p25=quantile(values,.25),median=quantile(values,.5),p75=quantile(values,.75))


def break_even(trades,fee_fraction):
    if not 0<=fee_fraction<=1:raise ValueError('Invalid allocation')
    gross=mean(t['pnl_r'] for t in trades)
    if gross<=0:return dict(round_trip_bps=0,average_cost_R=0,reason='No positive gross expectancy')
    low=0.;high=100.
    while scenario(trades,high*fee_fraction,high*(1-fee_fraction))['net_expectancy_R']>0:
        high*=2
        if high>=20000:raise ValueError('No root in positive-price domain')
    for _ in range(70):
        middle=(low+high)/2
        if scenario(trades,middle*fee_fraction,middle*(1-fee_fraction))['net_expectancy_R']>0:low=middle
        else:high=middle
    aggregate=(low+high)/2;f=aggregate*fee_fraction;s=aggregate*(1-fee_fraction)
    return dict(round_trip_bps=aggregate,fee_bps=f,slippage_bps=s,
        average_cost_R=mean(cost(t,f,s)['total_cost_R'] for t in trades),net_expectancy_R=scenario(trades,f,s)['net_expectancy_R'])


def load_frozen():
    manifest=verify_baseline()
    p2=list((ROOT/'replay/runs').glob('*/summary.json'))
    if len(p2)!=1:raise ValueError('Ambiguous period #2 run')
    sources={};periods={}
    for label,path,expected in [('period1',P1,106),('period2',p2[0].parent,93)]:
        summary_path=path/'summary.json';positions_path=path/'positions.json'
        summary=json.loads(summary_path.read_text());assert_run_baseline(summary,manifest)
        for p in (summary_path,positions_path):sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        all_rows=json.loads(positions_path.read_text());rows=[t for t in all_rows if t['status']=='CLOSED']
        if len(rows)!=expected:raise ValueError('Frozen trade count mismatch')
        for t in rows:
            if t['profile']!='HISTORICAL_CORE_V1' or t['quantity_mode']!='NORMALIZED_1_UNIT':raise ValueError('Unexpected trade model')
            side=1 if t['direction']=='LONG' else -1
            risk=abs(t['actual_virtual_entry']-t['stop_price'])
            if not math.isclose(risk,t['risk_per_unit'],rel_tol=1e-12,abs_tol=1e-14):raise ValueError('Risk geometry mismatch')
            if not math.isclose(side*(t['exit_price']-t['actual_virtual_entry'])/risk,t['pnl_r'],rel_tol=1e-10,abs_tol=1e-10):raise ValueError('Gross geometry mismatch')
        if not math.isclose(sum(t['pnl_r'] for t in rows),summary['performance']['total_R'],abs_tol=1e-10):raise ValueError('Period gross mismatch')
        periods[label]=rows
    combined=periods['period1']+periods['period2']
    if len(combined)!=199 or not math.isclose(sum(t['pnl_r'] for t in combined),6.925483476424587,abs_tol=1e-10):raise ValueError('Combined gross mismatch; stop analysis')
    periods['combined']=combined
    return manifest,sources,periods


def analyze(periods,fees=FEES,slippages=SLIPPAGE):
    combined=periods['combined']
    matrix={k:[scenario(rows,f,s) for f in fees for s in slippages] for k,rows in periods.items()}
    stops=[100*t['risk_per_unit']/t['actual_virtual_entry'] for t in combined]
    cut=quantile(stops,.25)
    tight=[t for t in combined if 100*t['risk_per_unit']/t['actual_virtual_entry']<=cut]
    remaining=[t for t in combined if 100*t['risk_per_unit']/t['actual_virtual_entry']>cut]
    representative=[]
    for f,s in REPRESENTATIVE:
        representative.append(dict(fee_bps=f,slippage_bps=s,
            periods={k:scenario(rows,f,s) for k,rows in periods.items()},
            direction={k:{side:scenario([t for t in rows if t['direction']==side],f,s) for side in ('LONG','SHORT')} for k,rows in periods.items()},
            cost_R=distribution([cost(t,f,s)['total_cost_R'] for t in combined]),
            tightest_stop_quartile_cost_R=distribution([cost(t,f,s)['total_cost_R'] for t in tight]),
            remaining_stop_cost_R=distribution([cost(t,f,s)['total_cost_R'] for t in remaining])))
    geometry=[]
    for period in ('period1','period2'):
        for t in periods[period]:
            geometry.append(dict(period=period,id=t['id'],direction=t['direction'],exit_reason=t['exit_reason'],
                original_entry=t['actual_virtual_entry'],original_exit=t['exit_price'],original_stop=t['stop_price'],
                original_risk=t['risk_per_unit'],gross_R=t['pnl_r'],original_MFE_R=t['mfe'],original_MAE_R=t['mae'],
                stop_distance_percent=100*t['risk_per_unit']/t['actual_virtual_entry'],
                selected_scenario_costs=[cost(t,f,s) for f,s in REPRESENTATIVE]))
    return dict(profile='HISTORICAL_CORE_V1',label='RESEARCH ONLY — NOT CURRENT LIVE TRADEGUARD',
        model=dict(round_trip_bps='Split equally between entry and exit; fees applied to slippage-adjusted fill notional, normalized quantity 1.',
            formulas='d=+1 LONG/-1 SHORT; E*=E(1+d*S/20000); X*=X(1-d*S/20000); slip=S(E+X)/20000; fee=F(E*+X*)/20000; net_R=gross_R-(fee+slip)/original_risk.',
            denominator='Original stored stop distance, never recomputed after slippage.',
            price_cost_units='Quote-price units per one base unit; no dollar portfolio, capital or position sizing.',
            execution='Analytical adverse execution overlay only; original fills/paths/stops/exits unchanged.',
            fee_scenarios_bps=list(fees),slippage_scenarios_bps=list(slippages)),
        gross={k:scenario(rows,0,0) for k,rows in periods.items()},matrix=matrix,
        break_even={name:break_even(combined,fraction) for name,fraction in [('fee_only',1),('slippage_only',0),('equal_fee_slippage',.5)]},
        stop_distance_percent={k:distribution([100*t['risk_per_unit']/t['actual_virtual_entry'] for t in rows]) for k,rows in periods.items()},
        tight_stop_quartile_cutoff_percent=cut,representative_scenarios=representative,trade_geometry=geometry,
        funding=dict(status='NOT_MODELED',reason='Settlement rates and holding times exist, but stored trade records do not contain exact exchange settlement mark/notional and funding eligibility at boundary timestamps. No candle/current-funding proxy used.'),
        limitations=['Hypothetical round-trip scenarios, not historical account fees or measured fills.',
            'Costs alter only execution PnL/R; original MFE/MAE and stop/TP paths are preserved.',
            'No liquidity/impact calibration, maker rebates, funding cash flows or account sizing.',
            'Break-even depends slightly on fee/slippage allocation because fees use adjusted notionals; common bps across trades, geometry-weighted R.',
            'All 199 trades retained. No filters, optimization, replay or strategy changes.'])


def write_report(report):
    def fmt(x):return '—' if x is None else f'{x:.6f}' if isinstance(x,float) else str(x)
    parts=['# Execution-cost sensitivity — 8E-B',report['label'],
        'Historical Core V1 is not equivalent to the current live TradeGuard strategy.',
        'Baseline: `'+report['baseline_fingerprint']+'`.',
        '## Model',report['model']['formulas'],report['model']['round_trip_bps'],report['model']['denominator'],
        'Costs below are ROUND-TRIP TOTAL basis points, not rates per side and not claimed historical Bybit fees.',
        '## Break-even historical research estimate']
    for name,value in report['break_even'].items():parts.append(name+': '+json.dumps(value))
    for period,rows in report['matrix'].items():
        table=['| Fee bps | Slippage bps | Trades | Net total R | Net expectancy R | Net PF | Net win % | Gross wins → net losses |','|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in rows:table.append('| '+' | '.join(fmt(row[k]) for k in ('fee_bps','slippage_bps','trades','net_total_R','net_expectancy_R','net_profit_factor','net_win_rate','gross_winners_to_net_negative'))+' |')
        parts+=['## '+period,'\n'.join(table)]
    parts+=['## Original stop distances (%)','```json\n'+json.dumps(report['stop_distance_percent'],indent=2)+'\n```']
    for row in report['representative_scenarios']:
        parts+=['## Representative F='+str(row['fee_bps'])+', S='+str(row['slippage_bps']),
            '```json\n'+json.dumps({k:row[k] for k in ('periods','direction','cost_R','tightest_stop_quartile_cost_R','remaining_stop_cost_R')},indent=2)+'\n```']
    parts+=['## Funding',report['funding']['status']+': '+report['funding']['reason'],
        '## Limitations','\n'.join('- '+x for x in report['limitations'])]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'execution_cost_analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (OUT/'execution_cost_analysis.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fees',type=float,nargs='+',default=FEES)
    parser.add_argument('--slippage',type=float,nargs='+',default=SLIPPAGE)
    args=parser.parse_args()
    manifest,sources,periods=load_frozen();report=analyze(periods,args.fees,args.slippage)
    report['baseline_fingerprint']=manifest['baseline_fingerprint'];report['source_sha256']=sources
    for path,digest in sources.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    verify_baseline();report['validation']=dict(source_records_unchanged=True,baseline_unchanged=True,trades=199,
        gross_reproduced=True,replay_runs=0,live_private_journal_access=False)
    write_report(report)
    print(json.dumps({k:report[k] for k in ('gross','break_even','stop_distance_percent')},indent=2))


if __name__=='__main__':main()
