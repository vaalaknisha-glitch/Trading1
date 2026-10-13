"""Fresh search per past-only window, one frozen forward policy, no parameter tuning."""
import argparse
import hashlib
import html
import json
import signal
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from ..night_search import read, write, digest, stamp
from ..evolution import runner as storage
from ..evolution.space import SPACE, thresholds, propose, survivors, objectives
from .audit import HOME, source
from .simulator import evaluate

RUN = HOME/'walk_forward_v1'
PROTOCOL = dict(version='ADA_ROLLING_V1_EXECUTION_V2', search_days=90, forward_days=30,
    evaluated_candidates_per_window=2048, quarters=4, seed_offset_per_window=1000000,
    fresh_population_each_window=True, imported_genomes=False, flat_boundaries=True,
    selection='same >=20 trades and positive marked net in EVERY search quarter; existing Pareto archive/ranking',
    no_policy='zero exposure when no eligible candidate; do not lower criteria',
    costs=SPACE['costs'], threshold_source='only current 90-day SEARCH feature values',
    forward_used_for_selection=False, funding='NOT_INCLUDED')


def windows(start, end):
    day=86400; first=start+PROTOCOL['search_days']*day; result=[]
    while first+PROTOCOL['forward_days']*day <= end:
        result.append(dict(index=len(result), search_start=first-PROTOCOL['search_days']*day,
            search_end=first, forward_start=first, forward_end=first+PROTOCOL['forward_days']*day))
        first+=PROTOCOL['forward_days']*day
    return result


def cut(data, start, end):
    """One preceding snapshot/minute is context only; no future rows returned."""
    mask=(data['times'] >= start-300) & (data['times'] < end)
    minute_mask=(data['minutes'][:,0] >= start-60) & (data['minutes'][:,0] < end)
    result=dict(times=data['times'][mask], x=data['x'][mask], closes=data['closes'][mask], minutes=data['minutes'][minute_mask])
    first=int(np.searchsorted(result['times'],start))
    if not len(result['times']) or result['times'][first] != start or result['minutes'][-1,0]+60 != end:
        raise ValueError('WINDOW_COVERAGE_FAILED')
    return result, first


def status(phase, **kwargs):
    value=dict(phase=phase, **kwargs); write(RUN/'status.json',value)
    body='<meta charset="utf-8"><meta http-equiv="refresh" content="20"><title>ADA — проверка во времени</title><style>body{background:#101720;color:#eee;font:16px system-ui;max-width:1000px;margin:30px auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>ADA — проверка отбора во времени</h1><p>90 дней поиска → 30 дней проверки. Каждый поиск начинается заново.</p><pre>'+html.escape(json.dumps(value,ensure_ascii=False,indent=2))+'</pre>'
    if (RUN/'summary.json').exists(): body+='<h2>Только последующие периоды</h2><pre>'+html.escape(json.dumps(read(RUN/'summary.json'),ensure_ascii=False,indent=2))+'</pre>'
    (RUN/'report.html').write_text(body,encoding='utf-8')
    print(json.dumps(value,ensure_ascii=False),flush=True)


def choose(db):
    state=storage.get_state(db)
    children=[json.loads(r[0]) for r in db.execute('SELECT body FROM candidates WHERE generation=?',(state['generation'],))]
    pool=survivors(state['parents']+children)
    eligible=[item for item in pool if objectives(item)[0] and all(f['marked_net_pct']>0 for f in item['folds'])]
    return max(eligible,key=objectives) if eligible else None


def search_window(folder, w, all_data, names):
    if (folder/'selection.json').exists(): return True
    training, first=cut(all_data,w['search_start'],w['search_end'])
    db=storage.connect(folder)
    try:
        state=storage.get_state(db)
        levels_path=folder/'thresholds.json'
        if levels_path.exists(): levels=read(levels_path)
        else:
            levels=thresholds(training['x'][first:],names,len(training['times'])-first)
            write(levels_path,levels)
        bounds=np.linspace(first,len(training['times']),5,dtype=int)
        while state['evaluated']<PROTOCOL['evaluated_candidates_per_window']:
            if (RUN/'PAUSE').exists(): return False
            index=state['next_index']+w['index']*PROTOCOL['seed_offset_per_window']
            genome=propose(index,levels,state['parents']);state['next_index']+=1
            key=digest(genome)
            if db.execute('SELECT 1 FROM candidates WHERE hash=?',(key,)).fetchone():
                storage.commit(db,state);continue
            folds=[evaluate(training,names,genome,int(a),int(b),force_flat=True) for a,b in zip(bounds[:-1],bounds[1:])]
            storage.commit(db,state,dict(hash=key,genome=genome,folds=folds))
            if state['evaluated']%32==0:
                status('SEARCH',window=w['index']+1, evaluated=state['evaluated'],budget=PROTOCOL['evaluated_candidates_per_window'])
        selection=dict(selected=choose(db), evaluated=state['evaluated'],
            window=w, frozen_utc=stamp(__import__('time').time()), threshold_sha256=digest(levels))
        write(folder/'selection.json',selection)
        return True
    finally: db.close()


def forward_window(folder,w,data,names):
    if (folder/'forward.json').exists(): return
    selection=read(folder/'selection.json')  # Must exist BEFORE forward data is passed to execution.
    selected=selection['selected']
    trades=[];equity=[(w['forward_start'],0.),(w['forward_end'],0.)];metrics=None
    if selected:
        testing,first=cut(data,w['forward_start'],w['forward_end'])
        metrics,trades=evaluate(testing,names,selected['genome'],first,len(testing['times']),True,force_flat=True)
        equity=metrics.pop('equity_path')
    result=dict(phase='FORWARD',window=w,selected_hash=selected['hash'] if selected else None,
        selection_sha256=digest(selection),status='EVALUATED' if selected else 'NO_POLICY',metrics=metrics)
    np.savez(folder/'equity.npz',path=np.array(equity))
    write(folder/'trades.json',trades)
    write(folder/'forward.json',result)


def summarize(root, expected):
    results=[];trades=[];offset=peak=dd=0.;last_end=None
    for folder in sorted(root.glob('window_*')):
        if not (folder/'forward.json').exists(): continue
        r=read(folder/'forward.json');w=r['window']
        if r['phase']!='FORWARD' or last_end is not None and w['forward_start']<last_end:
            raise ValueError('NON_FORWARD_OR_OVERLAP')
        last_end=w['forward_end'];results.append(r)
        part=read(folder/'trades.json')
        if any(t['entry_time']<w['forward_start'] or t['exit_time']>w['forward_end'] for t in part):
            raise ValueError('TRADE_OUTSIDE_FORWARD')
        trades.extend(part)
        with np.load(folder/'equity.npz') as saved: path=saved['path']
        for _,value in path:
            equity=offset+float(value);peak=max(peak,equity);dd=max(dd,peak-equity)
        if len(path): offset+=float(path[-1,1])
    values=np.array([t['net_return'] for t in trades]);losses=-values[values<0].sum()
    if abs(float(values.sum())-offset)>1e-8: raise ValueError('FORWARD_EQUITY_ACCOUNTING')
    return dict(completed_windows=len(results),expected_windows=expected,complete=len(results)==expected,
        active_windows=sum(r['status']=='EVALUATED' for r in results),no_policy_windows=sum(r['status']=='NO_POLICY' for r in results),
        trades=len(trades),wins=int((values>0).sum()),win_rate=float((values>0).mean()) if len(values) else None,
        net_pct_constant_notional=float(values.sum()*100),mark_drawdown_pct=float(dd*100),
        profit_factor=float(values[values>0].sum()/losses) if losses else None,
        mean_hold_hours=float(np.mean([t['duration_hours'] for t in trades])) if trades else None,
        windows=results,limitations=['All figures are forward windows only, no SEARCH returns included.',
        'The historical year informed prior research; this is a retrospective procedure test, not pristine new market data.',
        '2048 candidates/window is a fixed compute budget, not equivalent to the preceding 118677-candidate experiment.',
        'V2 OHLC low-first path, assumed execution costs, no funding or leveraged-account simulation.',
        'Positions forcibly closed at each forward boundary; last incomplete 30-day window is not included.'])


def run():
    folder,data,manifest=source()
    planned=windows(float(data['times'][0]),float(data['minutes'][-1,0]+60))
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    protocol=dict(config=PROTOCOL,space=SPACE,code_sha256=code,shared_code=storage.provenance(),
                  source_sha256=manifest['source_sha256'],source_folder=str(folder),windows=planned)
    if (RUN/'protocol.json').exists() and read(RUN/'protocol.json')!=protocol:
        raise ValueError('FROZEN_PROTOCOL_OR_CODE_CHANGED')
    write(RUN/'protocol.json',protocol)
    with threadpool_limits(limits=1):
        for w in planned:
            directory=RUN/f'window_{w["index"]:02d}';directory.mkdir(exist_ok=True)
            if (directory/'forward.json').exists():continue
            if (RUN/'PAUSE').exists(): status('PAUSED');return
            if not (directory/'selection.json').exists():
                if not search_window(directory,w,data,manifest['features']):status('PAUSED');return
            status('FORWARD',window=w['index']+1)
            forward_window(directory,w,data,manifest['features'])
            write(RUN/'summary.json',summarize(RUN,len(planned)))
        status('COMPLETE',windows=len(planned),note='Параметры после forward не менялись. См. итоговый отчёт.')


def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser();p.add_argument('--pause',action='store_true');p.add_argument('--report',action='store_true');args=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    if args.pause:(RUN/'PAUSE').touch();return
    if args.report:
        import webbrowser
        if (RUN/'report.html').exists():webbrowser.open((RUN/'report.html').as_uri())
        return
    import msvcrt
    with (RUN/'run.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:print('ADA rolling validation already running');return
        if not (HOME/'audit.json').exists():raise ValueError('Run execution audit first')
        (RUN/'PAUSE').unlink(missing_ok=True)
        signal.signal(signal.SIGINT,lambda *_:(RUN/'PAUSE').touch())
        status('STARTING',note='Свежий поиск 90d / forward 30d, без родителей из старого эксперимента.')
        try:run()
        except Exception as error:
            status('ERROR',error=str(error));raise


if __name__=='__main__':main()
