"""OI variants on the PC data (29.10, research, writes only to its own output folder).
Trains «Скальп 15» entry models like scalp.run (versions 7/14/30 days, rows every 4 min) on the days before a 48 h
test window and trades the test like the bot (every minute), for four OI variants:
  V0 now: archive OI as stamped, oi_chg_5 = 5 rows back (the code in work until this PR)
  V1: archive OI 4 min earlier          V2: oi_chg_5 = change between the last two different values
  V3: V1 + V2
  V4: archive OI / ratios 5 min LATER (the measured fix: the archive stamps rows 5 min early)
  V5: V4 + V2 (the PR)
Usage: python oi_variants.py <TradeGuard dir with the PR code> <bot data dir, e.g. C:/Trading/TradeGuard/data/vivaly> <out dir> <variant> [shift_min]
The features module of <TradeGuard dir> must contain OI_ARCHIVE_SHIFT_MIN / OI_CHG5_DISTINCT (the PR's features.py),
pass the folder of a copy that has it; the bot's own files are only read."""
import calendar, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

ROOT, DATA, OUT, VAR = sys.argv[1:5]
SHIFT = int(sys.argv[5]) if len(sys.argv) > 5 else 4
sys.path.insert(0, ROOT)
# (minutes later, distinct oi_chg_5); the shift argument is ignored since V4/V5
VARIANTS = {'V0': (0, False), 'V1': (-4, False), 'V2': (0, True), 'V3': (-4, True), 'V4': (5, False), 'V5': (5, True)}
WORKERS = 6


def init(shift, distinct):
    from backend.vivaly import features, train
    train._in_pool()
    features.ARCHIVE_LATER_MIN, features.OI_CHG5_DISTINCT = shift, distinct


def main():
    import numpy as np
    from pathlib import Path
    from backend.vivaly import features, scalp, train, universe
    from backend.vivaly.bars import BarStore
    from backend.vivaly.config import Settings
    universe.PATH = Path(DATA) / 'universe_history.json'   # read only
    shift, distinct = VARIANTS[VAR]
    features.ARCHIVE_LATER_MIN, features.OI_CHG5_DISTINCT = shift, distinct
    train.progress = lambda *a, **k: None          # never touch the panel's training progress
    train.threads = lambda: WORKERS
    train._POOL = ProcessPoolExecutor(WORKERS, initializer=init, initargs=(shift, distinct))
    settings = Settings()
    store = BarStore(Path(DATA) / 'bars')
    symbols, members = train.coins(store, None, settings)
    rng = np.random.default_rng(7)
    hold = settings.scalp_hold_min * 60
    day = 86400
    # 48 h tests on the live-recorded days (bot OI snapshots since ~24.10 22:00 UTC)
    tests = [(calendar.timegm((2026, 10, 25, 0, 0, 0)), 2 * day),
             (calendar.timegm((2026, 10, 27, 0, 0, 0)), 2 * day)]
    last = max((store.last_minute(s) or 0) for s in ['BTCUSDT', 'ETHUSDT'])
    tests.append((last - hold - 60 - 2 * day, 2 * day))
    out = dict(variant=VAR, shift=shift, distinct=distinct, tests={})
    first = min(a for a, _ in tests) - hold - max(settings.scalp_days) * day
    t0 = time.time()
    data = scalp.Data(store, symbols, members, first, max(a + n for a, n in tests), settings)
    out['data_s'] = round(time.time() - t0)
    for a, n in tests:
        b = a + n
        tdata = scalp.Data(store, symbols, members, a, b, settings.model_copy(update=dict(scalp_every_min=1)))
        res = {}
        col = tdata.names.index('oi_chg_5') if 'oi_chg_5' in tdata.names else None
        if col is not None:
            v = tdata.matrix[:, col]
            res['oi_chg5_zero_share'] = round(float((v[np.isfinite(v)] == 0).mean()), 3)
        for d in settings.scalp_days:
            t = data.time
            X, y, names = data.training((t >= a - hold - d * day) & (t < a - hold), rng)
            if len(y) < 2000:
                continue
            model = scalp.fit(X, y, names)
            for thr in (-0.2, 0.0):
                r, _ = scalp.entry_check(tdata, model, names, np.ones(len(tdata.time), bool), settings.model_copy(update=dict(scalp_min_pred_pct=thr)))
                res[f'd{d}@{thr}'] = {k: r.get(k) for k in ('trades', 'mean', 'total', 'win', 'deposit_pct', 'top100')}
            imp = dict(zip(model.feature_name(), model.feature_importance('gain')))
            top = sorted(imp, key=imp.get, reverse=True)
            res[f'd{d}_oi_rank'] = top.index('oi_chg_5') + 1 if 'oi_chg_5' in top else None
            print(VAR, time.strftime('%Y-%m-%d %H:%M', time.gmtime(a)), d, res.get(f'd{d}@0.0'), flush=True)
        out['tests'][time.strftime('%Y-%m-%d %H:%M', time.gmtime(a))] = res
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f'{VAR}.json'), 'w') as f:
            json.dump(out, f, indent=1)
    out['total_s'] = round(time.time() - t0)
    with open(os.path.join(OUT, f'{VAR}.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('done', VAR, out['total_s'], 's')


if __name__ == '__main__':
    main()
