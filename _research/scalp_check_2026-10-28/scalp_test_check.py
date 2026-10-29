"""Read-only check of the «Скальп 15» 48 h test (owner question 28.10): trades at thresholds, every 1 vs 4 minutes,
prediction spread, effect of the x2/x3 penalties. Writes _research/scalp_check_2026-10-28/result.json. Changes nothing."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'TradeGuard'))
from backend.vivaly.bars import BarStore
from backend.vivaly.config import Settings
from backend.vivaly import scalp, train

OUT = Path(__file__).resolve().parent / 'result.json'
T0 = time.time()
s = Settings()
store = BarStore()
rng = np.random.default_rng(7)
symbols, members = train.coins(store, None, s)
rep = json.loads(scalp.REPORT.read_text(encoding='utf8'))
test_start, complete = rep['test']                  # the same 48 h as training v1
hold = s.scalp_hold_min * 60
eval_end = test_start - hold
log = lambda *a: print(round(time.time() - T0), *a, flush=True)
data = scalp.Data(store, symbols, members, eval_end - 30 * 86400, eval_end, s)
log('train rows', len(data.time))
s1 = Settings(scalp_every_min=1)
test = scalp.Data(store, symbols, members, test_start, complete, s1)
log('test rows (every minute)', len(test.time))
every4 = ((test.time) % 240 == 0)                  # decision_minutes: (t+60) % 240 == 0 and time = t+60
res = dict(test=[test_start, complete], train_rows=int(len(data.time)), test_rows=int(len(test.time)),
           test_rows_every4=int(every4.sum()), versions={})
lab_all = np.concatenate([data.label['LONG'], data.label['SHORT']])
net_all = np.concatenate([data.net['LONG'], data.net['SHORT']])
ok = np.isfinite(lab_all) & np.isfinite(net_all)
res['labels'] = dict(mean_net=round(float(net_all[ok].mean()), 4), mean_label=round(float(lab_all[ok].mean()), 4),
                     share_net_above_05=round(float((net_all[ok] >= 0.5).mean()), 4),
                     share_stopped=round(float(np.mean(np.concatenate([data.held['LONG'], data.held['SHORT']])[ok] < s.scalp_hold_min)), 4))


def check(booster, names, rows_mask, tag):
    rows = np.flatnonzero(rows_mask & np.isfinite(test.stop))
    pred = scalp.predict(booster, names, test.names, test.matrix[rows], test.stop[rows])
    best = pred.max(1)
    side = pred[:, 0] >= pred[:, 1]
    net = np.where(side, test.net['LONG'][rows], test.net['SHORT'][rows])
    held = np.where(side, test.held['LONG'][rows], test.held['SHORT'][rows])
    good = np.isfinite(net)
    q = {str(p): round(float(np.quantile(best, p / 100)), 3) for p in (50, 90, 99, 99.9)}
    out = dict(decisions=int(len(rows)), pred_quantiles=q, pred_max=round(float(best.max()), 3),
               pred_share_above_0=round(float((best >= 0).mean()), 5), corr=round(float(np.corrcoef(best[good], net[good])[0, 1]), 4),
               thresholds={})
    for thr in (0.5, 0.3, 0.1, 0.0, -0.2):
        above = good & (best >= thr)
        taken = scalp.portfolio(test.time[rows][good], test.symbol[rows][good], best[good], held[good], s, thr)
        tn = net[good][taken]
        out['thresholds'][str(thr)] = dict(above=int(above.sum()), above_mean=round(float(net[above].mean()), 4) if above.any() else None,
                                           trades=int(len(tn)), mean=round(float(tn.mean()), 4) if len(tn) else None,
                                           win=round(float((tn > 0).mean()), 3) if len(tn) else None,
                                           deposit_pct=round(float(tn.sum()) * s.scalp_leverage * s.scalp_deposit_share, 2),
                                           stops=int((held[good][taken] < s.scalp_hold_min).sum()))
    log(tag, json.dumps(out['thresholds']['0.5']), json.dumps(out['thresholds']['0.0']))
    return out


t = data.time
for d in (7, 14, 30):
    X, y, names = data.training((t >= eval_end - d * 86400) & (t < eval_end), rng)
    booster = scalp.fit(X, y, names)
    res['versions'][d] = dict(every4=check(booster, names, every4, f'd{d} every4'),
                              every1=check(booster, names, np.ones(len(test.time), bool), f'd{d} every1'))
    if d == 7:                                       # the same model without penalties: label = plain net
        rows = np.flatnonzero(((t >= eval_end - d * 86400) & (t < eval_end)) & np.isfinite(data.stop))
        ys = np.concatenate([data.net[sd][rows][np.isfinite(data.label[sd][rows])] for sd, _ in scalp.SIDES])
        b2 = scalp.fit(X, np.clip(ys, *scalp.LABEL_CLIP), names)
        res['versions']['7_no_penalty'] = dict(every1=check(b2, names, np.ones(len(test.time), bool), 'd7 no penalty'))
    del X, y
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf8')
res['seconds'] = round(time.time() - T0)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf8')
log('done', OUT)
