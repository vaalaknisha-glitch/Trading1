"""Entry target research: median-relative 6 h (current) vs absolute net with horizons 15/30/60/120/360 min.
Walk-forward: test blocks of BLOCK days over the last TEST_DAYS, each model trained on TRAIN_DAYS before the block
(labels end before it). Portfolio like the bot (10 slots, one per coin), each trade held with stop / BE until the
variant's horizon (closed at market at the horizon). Costs: Settings (taker 0.055 %, slippage 0.05 % per side)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly import train as T, labels as L, universe as U
from backend.vivaly.bars import BarStore, fill
from backend.vivaly.config import Settings, STOP_GRID_PCT

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
HORIZONS = (15, 30, 60, 120, 360)
TRAIN_DAYS, TEST_DAYS, BLOCK = 14, 12, 3
THRESH = (0.0, 0.1, 0.2, 0.3, 0.5)
settings = Settings()
store = BarStore(ROOT / 'bars')
hist = {int(k): v for k, v in json.loads((ROOT / 'universe_history.json').read_text())['days'].items()}
end = max(store.last_minute(s) or 0 for s in ('BTCUSDT', 'ETHUSDT')) + 60
end = end - 360 * 60                       # all horizons complete
first_dec = end - (TRAIN_DAYS + TEST_DAYS + 1) * 86400
members = U.members(hist, first_dec // 86400 - 2, end // 86400 + 1)
symbols = sorted(s for s in members if s in set(store.symbols()))
t0 = time.time()
data = T.Dataset(store, symbols, first_dec, end, settings, members=members)
print('dataset', len(data.time), 'rows', len(symbols), 'coins', round(time.time() - t0), 's', flush=True)

# labels for every horizon (same rows as data)
lab, held = {}, {}
for H in HORIZONS:
    s = settings.model_copy(update=dict(label_horizon_min=H))
    lab[H] = {k: np.full((len(data.time), len(STOP_GRID_PCT)), np.nan, np.float32) for k in ('LONG', 'SHORT')}
    held[H] = {k: np.full((len(data.time), len(STOP_GRID_PCT)), -1, np.int32) for k in ('LONG', 'SHORT')}
    for sym, at, off in data.x_parts:
        t, raw = data.load(sym)
        # data.load spans the dataset span: the same minute grid as at
        r, m = L.entry_labels(t, fill(raw), at, STOP_GRID_PCT, s, raw)
        for k in r:
            lab[H][k][off:off + len(at)] = r[k]
            held[H][k][off:off + len(at)] = m[k]
print('labels', round(time.time() - t0), 's', flush=True)
assert np.allclose(np.nan_to_num(lab[360]['LONG']), np.nan_to_num(data.labels['LONG']), atol=1e-3)


def training(mask, rng, H, relative):
    idx = np.flatnonzero(mask)
    use = T.select(data.names, data.matrix[idx], rng)
    cols = T.columns(data.names, use)
    parts, ys = [], []
    for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
        lv = rng.integers(0, len(STOP_GRID_PCT), size=len(idx))
        if relative:
            y = data.target(side, idx, lv, settings.hold_cost_pct_per_h)
        else:
            y = lab[H][side][idx, lv].astype(np.float64)
        ok = np.isfinite(y)
        base = data.matrix[idx[ok]][:, cols]
        parts.append(np.hstack([base, T.entry_extra(use, base, np.full(ok.sum(), sign), np.asarray(STOP_GRID_PCT)[lv[ok]])]))
        ys.append(y[ok])
    return np.vstack(parts), np.clip(np.concatenate(ys), -10, 10), use + T.EXTRA_ENTRY


def evaluate(pred, idx, H, th):
    side, level, value, _ = T.choose(pred, settings)
    take = value >= th
    res = np.where(side == 1, lab[H]['LONG'][idx, level], lab[H]['SHORT'][idx, level])
    hd = np.where(side == 1, held[H]['LONG'][idx, level], held[H]['SHORT'][idx, level]).astype(np.float64)
    out = T.portfolio(data.time[idx], data.symbol[idx], value, take, res, hd, side=side)
    # also: the rows actually picked per day for day-by-day sign
    return out


variants = [('rel360', 360, True)] + [(f'abs{H}', H, False) for H in HORIZONS]
results = {v[0]: {th: [] for th in THRESH} for v in variants}
calib = {v[0]: [] for v in variants}
blocks = [end - TEST_DAYS * 86400 + i * BLOCK * 86400 for i in range(TEST_DAYS // BLOCK)]
for b in blocks:
    test = (data.time >= b) & (data.time < b + BLOCK * 86400)
    idx = np.flatnonzero(test)
    for tag, H, rel in variants:
        rng = np.random.default_rng(1)
        lab_h = 360 if rel else H
        fit = (data.time >= b - TRAIN_DAYS * 86400 - lab_h * 60) & (data.time + lab_h * 60 < b)
        X, y, names = training(fit, rng, H, rel)
        model = T.train_entry(X, y, names)
        pred = T.entry_predict(model, names, data.names, data.matrix[idx])
        for th in THRESH:
            r = evaluate(pred, idx, H, th)
            r['block'] = time.strftime('%m-%d', time.gmtime(b))
            results[tag][th].append(r)
        # calibration of the absolute models: predicted best value vs realised (all rows, no portfolio)
        side, level, value, _ = T.choose(pred, settings)
        res = np.where(side == 1, lab[H]['LONG'][idx, level], lab[H]['SHORT'][idx, level])
        calib[tag].append(np.column_stack([value, res]))
        print(tag, r['block'], {th: (results[tag][th][-1]['trades'], results[tag][th][-1]['mean']) for th in THRESH},
              round(time.time() - t0), 's', flush=True)

summary = {}
for tag in results:
    summary[tag] = {}
    for th, rs in results[tag].items():
        n = sum(r['trades'] for r in rs)
        tot = sum(r['total'] for r in rs)
        summary[tag][th] = dict(trades=n, per_day=round(n / TEST_DAYS, 1), mean=round(tot / n, 4) if n else None,
                                blocks=[(r['block'], r['trades'], r['mean']) for r in rs],
                                win=round(sum((r['win'] or 0) * r['trades'] for r in rs) / n, 3) if n else None,
                                hours=round(sum((r['hours'] or 0) * r['trades'] for r in rs) / n, 2) if n else None,
                                long=sum(r['long'] for r in rs), short=sum(r['short'] for r in rs))
    c = np.vstack(calib[tag])
    c = c[np.isfinite(c).all(1)]
    qs = np.quantile(c[:, 0], [0, .5, .8, .9, .95, .99, 1])
    summary[tag]['calibration'] = [dict(pred_from=round(float(a), 3), n=int(((c[:, 0] >= a) & (c[:, 0] < z)).sum()),
                                        real=round(float(c[(c[:, 0] >= a) & (c[:, 0] < z), 1].mean()), 4))
                                   for a, z in zip(qs[:-1], qs[1:])]
# market baselines per horizon: random side choice? all long / all short at 2 % stop, every row
base = {}
test_all = data.time >= blocks[0]
for H in HORIZONS:
    j = STOP_GRID_PCT.index(2.0)
    base[H] = {s: round(float(np.nanmean(lab[H][s][test_all, j])), 4) for s in ('LONG', 'SHORT')}
summary['baseline_all_rows_2pct'] = base
summary['cost_round_trip_pct'] = settings.round_trip_cost() * 100
OUT.write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps({k: {th: (v[th]['trades'], v[th]['mean']) for th in THRESH} for k, v in summary.items() if k in results}, indent=0))
print('done', round(time.time() - t0), 's')
