"""Read-only excursion diagnostics of frozen 30-minute opportunity forecasts."""
from . import opportunity_compare as compare
from . import opportunity_prior_year as older
from . import opportunity as target
from . import regularized as reg
from .data import ROOT
from .runner import stamp
from ..night_search import read,write
import hashlib
import csv
from pathlib import Path
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

HOME=target.HOME.parent/'opportunity_paths_v1'
SETTINGS=dict(horizons_minutes=[30,120,360],forecast_horizon_minutes=30,
    ranked_fraction=.1,calibration_quantile=.9,nonoverlap_minutes=30,
    assumed_cost_pct=.14,entry_reference='closed 5m close, not an executed fill',
    ambiguity='both boundaries in same minute: not GOOD; pre-peak/target adverse move includes entire event minute',
    selection='ranked top10 is descriptive; separate fixed calibration-90th-percentile cutoff uses past only',
    training=False,threshold_optimization=False,trading=False)


def subsets(times,prob,calibration_prob):
    cutoff=float(np.quantile(calibration_prob,SETTINGS['calibration_quantile']))
    top=np.zeros(len(times),bool)
    top[np.argsort(-prob,kind='stable')[:int(np.ceil(len(times)*.1))]]=True
    fixed=prob>=cutoff
    def spaced(mask):
        chosen=np.zeros(len(times),bool);next_time=-np.inf
        for i in np.flatnonzero(mask):
            if times[i]>=next_time:chosen[i]=True;next_time=times[i]+1800
        return chosen
    return cutoff,dict(all=np.ones(len(times),bool),ranked_top10=top,calibration_cutoff=fixed,
                       ranked_top10_spaced30=spaced(top),calibration_cutoff_spaced30=spaced(fixed))


def paths(minutes,times,close,atr):
    if not np.all(np.diff(minutes[:,0])==60):raise ValueError('MINUTE_GAP')
    if not np.all(np.isfinite(close)&(close>0)&np.isfinite(atr)&(atr>0)):raise ValueError('REFERENCE_INVALID')
    starts=np.searchsorted(minutes[:,0],times)
    if np.any(starts+360>len(minutes)) or not np.array_equal(minutes[starts,0],times):raise ValueError('INCOMPLETE_HORIZON')
    result={}
    for h in SETTINGS['horizons_minutes']:
        accum={k:[] for k in ('mfe_pct','mae_pct','mfe_atr','mae_atr','terminal_pct','terminal_less_cost_pct',
             'peak_minute','trough_minute','target_minute','adverse_before_peak_atr','adverse_before_target_atr',
             'status','target_after_adverse','ever_target')}
        for start in range(0,len(times),2048):
            end=min(start+2048,len(times));ii=starts[start:end,None]+np.arange(h)
            high=minutes[ii,2];low=minutes[ii,3];c=close[start:end];a=atr[start:end]
            peak=high.argmax(1);trough=low.argmin(1)
            up=high>=c[:,None]+2*a[:,None]+.0014*c[:,None];down=low<=c[:,None]-a[:,None]
            tu=np.where(up.any(1),up.argmax(1),h);td=np.where(down.any(1),down.argmax(1),h)
            good=tu<td;ambiguous=(tu==td)&(tu<h);timeout=(tu==h)&(td==h)
            min_prefix=np.minimum.accumulate(low,axis=1);rows=np.arange(len(c))
            upper=np.maximum(0,high.max(1)-c);lower=np.maximum(0,c-low.min(1))
            terminal=100*(minutes[starts[start:end]+h-1,4]/c-1)
            vals=dict(mfe_pct=100*upper/c,mae_pct=100*lower/c,mfe_atr=upper/a,mae_atr=lower/a,
                terminal_pct=terminal,terminal_less_cost_pct=terminal-SETTINGS['assumed_cost_pct'],
                peak_minute=peak+1,trough_minute=trough+1,target_minute=np.where(tu<h,tu+1,np.nan),
                adverse_before_peak_atr=np.maximum(0,c-min_prefix[rows,peak])/a,
                adverse_before_target_atr=np.where(tu<h,np.maximum(0,c-min_prefix[rows,np.minimum(tu,h-1)])/a,np.nan),
                status=np.where(good,1,np.where(ambiguous,3,np.where(timeout,2,0))),
                target_after_adverse=(td<tu)&(tu<h),ever_target=tu<h)
            for key,value in vals.items():accum[key].append(value)
        result[str(h)]={k:np.concatenate(v) for k,v in accum.items()}
    return result


def describe(values):
    a=values[np.isfinite(values)]
    if not len(a):return dict(count=0,mean=None,p10=None,p25=None,median=None,p75=None,p90=None,p95=None)
    q=np.quantile(a,[.1,.25,.5,.75,.9,.95])
    return dict(count=len(a),mean=float(a.mean()),**dict(zip(['p10','p25','median','p75','p90','p95'],map(float,q))))


def summarize(times,mask,outcomes):
    selected=times[mask];result={}
    for h,values in outcomes.items():
        n=int(mask.sum());status=values['status'][mask]
        rate=lambda condition:float(condition[mask].mean()) if n else None
        result[h]=dict(count=n,utc_days=len(np.unique(selected//86400)),
            consecutive_clusters=int(1+np.sum(np.diff(selected)>300)) if n else 0,
            good_rate=float(np.mean(status==1)) if n else None,
            status_counts={name:int(np.sum(status==code)) for code,name in ((1,'GOOD'),(0,'ADVERSE'),(2,'TIMEOUT'),(3,'AMBIGUOUS'))},
            ever_target_rate=rate(values['ever_target']),target_after_adverse_rate=rate(values['target_after_adverse']),
            terminal_above_assumed_cost_rate=rate(values['terminal_less_cost_pct']>0),
            distributions={k:describe(v[mask]) for k,v in values.items() if k not in ('status','ever_target','target_after_adverse')})
    return result


def load_year(year):
    if year==2025:
        home=older.HOME;meta=read(home/'features.json');chunks=[]
        for record in meta['archives']:
            file=home/'archives'/f"ADAUSDT-1m-{record['month']}.zip";blob=file.read_bytes()
            if hashlib.sha256(blob).hexdigest()!=record['sha256']:raise ValueError('ARCHIVE_CHANGED')
            a=older.decode_archive(blob);chunks.append(a[(a[:,0]>=older.START-3*86400)&(a[:,0]<older.END)])
        minutes=np.concatenate(chunks)
        if hashlib.sha256(minutes.tobytes()).hexdigest()!=meta['source_hash']:raise ValueError('SOURCE_CHANGED')
        with np.load(home/'prepared.npz') as z:times,x,y=z['times'],z['x'],z['y'];status=z['status']
        names=meta['features'];params=read(home/'frozen_calibrator.json')[0];model_path=home/'model_30.joblib'
        forecast_path=home/'final.npz';model_record=read(home/'model_30.json')
    else:
        home=compare.HOME
        times,x,y,names,_,_=compare.cached_inputs()
        folder=Path(read(ROOT/'data/ada_bot/evolution/current.json')['folder'])
        with np.load(folder/'prepared.npz') as z:minutes=z['minutes']
        with np.load(target.HOME/'labels.npz') as z:status=z['status']
        params=read(home/'frozen_calibrators.json')['boosting'][0];model_path=home/'boosting/model_30.joblib'
        forecast_path=home/'boosting/final.npz';model_record=read(home/'boosting/selection_30.json')
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=model_record['sha256']:raise ValueError('MODEL_CHANGED')
    idx=reg.splits(times,y);ii=idx['final']
    with np.load(forecast_path) as z:
        if not np.array_equal(z['times'],times[ii]):raise ValueError('FORECAST_ALIGNMENT')
        p=z['calibrated_probability'][:,0]
    model=joblib.load(model_path)
    cp=model.predict_proba(x[idx['calibration']])[:,1]
    cp=reg.calibrate(cp[:,None],[params])[:,0]
    reference_index=np.searchsorted(minutes[:,0],times[ii])-1
    if not np.array_equal(minutes[reference_index,0]+60,times[ii]):raise ValueError('REFERENCE_TIME')
    close=minutes[reference_index,4];atr=x[ii,names.index('f_5m_atr_fraction')]*close
    return minutes,times[ii],close,atr,p,cp,status[ii],model_path,forecast_path


def run():
    HOME.mkdir(parents=True,exist_ok=True)
    if (HOME/'summary.json').exists():return
    began=time.monotonic()
    plan=dict(settings=SETTINGS,years=[2025,2026],code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              limitation='Retrospective path diagnostics; MFE cannot be captured automatically; no trade simulation or new policy.')
    if (HOME/'plan.json').exists() and read(HOME/'plan.json')!=plan:raise ValueError('PLAN_CHANGED')
    write(HOME/'plan.json',plan);results={}
    for year in plan['years']:
        write(HOME/'status.json',dict(stage='DIAGNOSTICS',year=year,updated_at=time.time()))
        minutes,times,close,atr,p,cp,expected,model_path,forecast_path=load_year(year)
        preserved={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (model_path,forecast_path)}
        cutoff,masks=subsets(times,p,cp)
        write(HOME/f'selection_{year}.json',dict(calibration_cutoff=cutoff,selected_counts={k:int(v.sum()) for k,v in masks.items()},
            ranking='ranked_top10 uses whole final-period forecast distribution; descriptive only',input_hashes=preserved))
        outcomes=paths(minutes,times,close,atr)
        for j,h in enumerate(SETTINGS['horizons_minutes']):
            if not np.array_equal(outcomes[str(h)]['status'],expected[:,j]):raise ValueError('LABEL_PARITY')
        result=dict(range=[stamp(times[0]),stamp(times[-1])],calibration_cutoff=cutoff,
            groups={k:summarize(times,mask,outcomes) for k,mask in masks.items()},label_parity=True)
        results[str(year)]=result;write(HOME/f'summary_{year}.json',result)
        np.savez_compressed(HOME/f'paths_{year}.npz',times=times,reference_close=close,atr=atr,probability=p,
            **{f'selected_{k}':v for k,v in masks.items()},**{f'{k}_{h}':v for h,d in outcomes.items() for k,v in d.items()})
        with (HOME/f'points_{year}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','price','probability','ranked_top10','calibration_cutoff','mfe_30_pct','mae_30_pct','terminal_30_pct','status_30'])
            for i in np.flatnonzero(masks['ranked_top10']|masks['calibration_cutoff']):
                d=outcomes['30'];writer.writerow([stamp(times[i]),close[i],p[i],int(masks['ranked_top10'][i]),int(masks['calibration_cutoff'][i]),d['mfe_pct'][i],d['mae_pct'][i],d['terminal_pct'][i],int(d['status'][i])])
        assert preserved=={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (model_path,forecast_path)}
    summary=dict(plan=plan,years=results,runtime_seconds=time.monotonic()-began,
        limitations=['MFE/MAE are future extrema, not executable returns or a stop recommendation.',
            'Terminal change minus 0.14 percentage points is a rough cost-adjusted price diagnostic, not account PnL.',
            'Top10% ranking is retrospective; calibration cutoff is separately frozen from past predictions.',
            'Spaced30 samples still overlap for 2h/6h; none of the groups guarantees independent observations.',
            'One asset, previously researched years; no new untouched holdout. No live model changes.'])
    report(summary);write(HOME/'summary.json',summary)
    write(HOME/'status.json',dict(stage='COMPLETE',updated_at=time.time(),elapsed_seconds=time.monotonic()-began))


def report(s):
    lines=['# Движение цены после выделенных моделью точек','',
        'Использованы сохранённые 30-минутные прогнозы бустинга. Без обучения, подбора порога или торгового симулятора.',
        'MFE — максимальный рост от цены сигнала, MAE — максимальное снижение. Показаны медианы, кроме конечного изменения (среднее).',
        '', '| Год | Группа | Горизонт | Строки | MFE % | MAE % | Конечное изменение % | Минус 0,14 п.п. | GOOD |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for year,r in s['years'].items():
        for group in ('all','ranked_top10','calibration_cutoff','calibration_cutoff_spaced30'):
            for h,d in r['groups'][group].items():
                if not d['count']:continue
                q=d['distributions']
                lines.append(f"| {year} | {group} | {h} мин | {d['count']} | {q['mfe_pct']['median']:.3f} | {q['mae_pct']['median']:.3f} | {q['terminal_pct']['mean']:+.3f} | {q['terminal_less_cost_pct']['mean']:+.3f} | {d['good_rate']:.2%} |")
    lines+=['','ranked_top10: описательные лучшие 10% прогнозов всего проверочного периода; этот порог не был известен в его начале.',
        'calibration_cutoff: неизменный 90-й процентиль вероятностей предыдущего калибровочного периода. Доля отобранных точек может отличаться от 10%.',
        'spaced30: после первой выбранной точки следующие 30 минут пропускаются. Это проверка зависимости выборки, не торговое правило.',
        'Просадка до вершины/касания включает всю минуту события: внутриминутный порядок неизвестен.',
        'В JSON: распределения в % и ATR, время до экстремумов/цели, касания цели после неблагоприятного движения, тайм-ауты. CSV: конкретные точки.',
        *s['limitations']]
    (HOME/'report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    try:
        with threadpool_limits(limits=6):run()
    except Exception as exc:
        write(HOME/'status.json',dict(stage='ERROR',error=str(exc),updated_at=time.time()));raise
