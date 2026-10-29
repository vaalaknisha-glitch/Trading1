"""Is there any edge to learn? Fixed stop 2 % (no 16-way choice), absolute net target at 30 / 120 / 360 min.
Walk-forward like horizon_test. Reports rank correlation (IC) of prediction with the real result per side,
portfolio with threshold and top-N per decision time, and simple rules (1 h momentum / reversal)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly import train as T, labels as L, universe as U
from backend.vivaly.bars import BarStore, fill
from backend.vivaly.config import Settings, STOP_GRID_PCT

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
HORIZONS = (360,)
LEVEL = STOP_GRID_PCT.index(2.0)
TRAINS, TEST_DAYS, BLOCK = (14, 90, 180, 360), 182, 14
TRAIN_DAYS = 0
settings = Settings()
store = BarStore(ROOT / 'bars')
hist = {int(k): v for k, v in json.loads((ROOT / 'universe_history.json').read_text())['days'].items()}
end = max(store.last_minute(s) or 0 for s in ('BTCUSDT', 'ETHUSDT')) + 60 - 360 * 60
first_dec = 1759276800 + 22 * 86400   # 2025-10-01 + warm-up
members = U.members(hist, first_dec // 86400 - 2, end // 86400 + 1)
deep = {s for s in store.symbols() if len(list((ROOT / 'bars' / s).glob('2026-05-*.npy'))) >= 25}
symbols = sorted(s for s in members if s in deep)
print('coins', len(symbols), flush=True)
t0 = time.time()
data = T.Dataset(store, symbols, first_dec, end, settings, every_min=30, members=members)
print('dataset', len(data.time), round(time.time() - t0), flush=True)
lab, held = {}, {}
for H in HORIZONS:
    s = settings.model_copy(update=dict(label_horizon_min=H))
    lab[H] = {k: np.full(len(data.time), np.nan, np.float32) for k in ('LONG', 'SHORT')}
    held[H] = {k: np.full(len(data.time), -1, np.int32) for k in ('LONG', 'SHORT')}
    for sym, at, off in data.x_parts:
        t, raw = data.load(sym)
        r, m = L.entry_labels(t, fill(raw), at, (2.0,), s, raw)
        for k in r:
            lab[H][k][off:off + len(at)] = r[k][:, 0]
            held[H][k][off:off + len(at)] = m[k][:, 0]


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50:
        return None
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def topn_mask(times, value, n):
    order = np.lexsort((-value, times))
    out = np.zeros(len(value), bool)
    t_sorted = times[order]
    starts = np.r_[0, np.flatnonzero(np.diff(t_sorted)) + 1]
    for a in starts:
        out[order[a:a + n]] = True
    return out


def trade(idx, side, value, take, H):
    res = np.where(side == 1, lab[H]['LONG'][idx], lab[H]['SHORT'][idx])
    hd = np.where(side == 1, held[H]['LONG'][idx], held[H]['SHORT'][idx]).astype(float)
    return T.portfolio(data.time[idx], data.symbol[idx], value, take, res, hd, side=side)


acc = {}
def add(key, r, block):
    acc.setdefault(key, []).append(dict(block=block, trades=r['trades'], total=r['total'], mean=r['mean'],
                                        long=r['long'], short=r['short']))


ics = {}
blocks = [end - TEST_DAYS * 86400 + i * BLOCK * 86400 for i in range(TEST_DAYS // BLOCK)]
mom = data.matrix[:, data.names.index('m60_ret_1')] if 'm60_ret_1' in data.names else None
for b in blocks:
    bl = time.strftime('%m-%d', time.gmtime(b))
    idx = np.flatnonzero((data.time >= b) & (data.time < b + BLOCK * 86400))
    for H, TD in [(h, d) for h in HORIZONS for d in TRAINS]:
        rng = np.random.default_rng(1)
        fit = np.flatnonzero((data.time >= b - TD * 86400 - H * 60) & (data.time + H * 60 < b))
        if TD > 14 and (fit.size == 0 or data.time[fit].min() > b - TD * 86400 + 20 * 86400):
            continue   # not enough history for this length
        if len(fit) > 600_000:
            fit = np.sort(rng.choice(fit, 600_000, replace=False))
        use = T.select(data.names, data.matrix[fit], rng)
        cols = T.columns(data.names, use)
        preds = {}
        for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
            y = lab[H][side][fit].astype(float)
            ok = np.isfinite(y)
            model = T.train_entry(data.matrix[fit[ok]][:, cols], np.clip(y[ok], -10, 10), use)
            preds[side] = model.predict(data.matrix[idx][:, cols], num_threads=T.threads())
            ics.setdefault(f'h{H}_d{TD}_{side}', []).append(spearman(preds[side], lab[H][side][idx]))
        side = np.where(preds['LONG'] >= preds['SHORT'], 1, -1)
        value = np.maximum(preds['LONG'], preds['SHORT'])
        for th in (0.0, 0.3, 0.5, 1.0):
            add(f'h{H}_d{TD}_th{th}', trade(idx, side, value, value >= th, H), bl)
        for n in (1, 3):
            add(f'h{H}_d{TD}_top{n}', trade(idx, side, value, topn_mask(data.time[idx], value, n), H), bl)
        if mom is not None and TD == TRAINS[0]:
            m = mom[idx]
            for name, sd in (('momentum', np.sign(m)), ('reversal', -np.sign(m))):
                v = np.abs(np.nan_to_num(m))
                add(f'h{H}_{name}_top3', trade(idx, sd, v, topn_mask(data.time[idx], v, 3) & (sd != 0), H), bl)
        print(bl, H, TD, {k: acc[k][-1]['mean'] for k in acc if k.startswith(f'h{H}_d{TD}_')},
              {k: v[-1] for k, v in ics.items() if k.startswith(f'h{H}_d{TD}_')}, round(time.time() - t0), flush=True)

summary = {k: dict(trades=sum(r['trades'] for r in v), per_day=round(sum(r['trades'] for r in v) / TEST_DAYS, 1),
                   mean=round(sum(r['total'] for r in v) / max(1, sum(r['trades'] for r in v)), 4),
                   long=sum(r['long'] for r in v), short=sum(r['short'] for r in v),
                   blocks=[(r['block'], r['trades'], r['mean']) for r in v]) for k, v in acc.items()}
summary['ic'] = ics
OUT.write_text(json.dumps(summary, indent=1))
for k, v in summary.items():
    print(k, v if k == 'ic' else (v['trades'], v['mean'], v['blocks']))
print('done', round(time.time() - t0))
