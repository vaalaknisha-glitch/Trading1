"""Hourly training of the entry and exit AI with champion / challenger selection.

Every hour: several variants (training window 7 / 14 / 30 days) are trained on decisions that end before the test
window; each one and the current champion trade the last `test_hours` of decisions none of them saw. The variant with
the larger total result after costs becomes the champion. Exit AI: always on (owner 26.10): the new exit AI
against the current one on whole test trades checked every 5 minutes, with its closing threshold; "no exit AI"
(stop and break-even only) is reported for comparison.

Run: python -m backend.vivaly.train   (the service starts it every hour, below normal priority)
     python -m backend.vivaly.train --long   (90 / 180 day variants, once a day when the long history is loaded)
"""
import json
import os
import sys
import time
import numpy as np
from .bars import BarStore, fill, C
from .config import HOME, STOP_GRID_PCT, Settings
from . import features, labels

MODELS = HOME / 'models'
REPORT = HOME / 'training.json'
HISTORY = HOME / 'training_history.jsonl'
LOCK = HOME / 'train.lock'
EXTRA_ENTRY = ['side', 'stop_pct', 'stop_to_atr_5', 'stop_to_atr_60']
VARIANTS = (('d7', 7), ('d14', 14), ('d30', 30))
# Owner 26.10: also long history so the AI sees other market regimes: 60, 90 ... 360 days, each as soon as the
# background download reaches it. Trained once a day and after every new 30 days (python -m backend.vivaly.train
# --long) on decisions every 15 min for the last 30 days and every 60 min before that (memory), kept in
# models/long/<tag> and compared with the others on every hourly test.
LONG_VARIANTS = tuple((f'd{d}', d) for d in range(60, 361, 30))
LONG = MODELS / 'long'
LONG_REPORT = HOME / 'training_long.json'
LONG_ROWS = 400_000          # at most this many decision rows per long variant (x2 sides) to fit in memory
# Exit AI is checked every EXIT_STEP minutes (owner 26.10: checked every minute it closed 193 of 199 paper trades
# after a median 6 minutes); it closes when it expects holding to lose more than a threshold picked on the test.
EXIT_STEP = 5
EXIT_THRESHOLDS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
PARAMS = dict(objective='huber', alpha=1.0, learning_rate=0.05, num_leaves=31, min_data_in_leaf=200,
              feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1)


def threads():
    return max(1, (os.cpu_count() or 2) // 2)


def entry_extra(names, matrix, side, stop_pct):
    a5 = matrix[:, names.index('m5_atr_14')].astype(np.float64)
    a60 = matrix[:, names.index('m60_atr_14')].astype(np.float64)
    with np.errstate(all='ignore'):
        return np.column_stack([side, stop_pct, stop_pct / 100 / a5, stop_pct / 100 / a60]).astype(np.float32)


def candidates(names, matrix):
    """Every (side, stop level) for each market row: 16 rows per market, side-major."""
    n = len(matrix)
    sides = np.repeat([1.0, -1.0], len(STOP_GRID_PCT))
    stops = np.tile(STOP_GRID_PCT, 2)
    base = np.repeat(matrix, len(sides), axis=0)
    extra = entry_extra(names, base, np.tile(sides, n), np.tile(stops, n))
    return np.hstack([base, extra])


class Dataset:
    """Feature rows at decision times for all coins, with labels for every side and stop level."""

    def __init__(self, store, symbols, start, end, settings, every_min=15, sparse_before=None, sparse_min=60,
                 chunk_days=30):
        self.names, self.rows, self.times, self.symbols, self.labels = None, [], [], [], {'LONG': [], 'SHORT': []}
        self.x_parts = []
        warm = settings.history_days * 86400
        ref = self.ref = {}
        self.store, self.span = store, (start - warm, end + settings.label_horizon_min * 60 + 60)
        for tag, sym in (('btc', 'BTCUSDT'), ('eth', 'ETHUSDT')):
            t, x = store.load(sym, start - warm, end + settings.label_horizon_min * 60 + 60)
            ref[tag] = fill(x)[:, C['close']] if len(x) and np.isfinite(x[:, C['close']]).any() else None
        for sym in symbols:
            t, raw = store.load(sym, start - warm, end + settings.label_horizon_min * 60 + 60)
            if not len(t) or np.isfinite(raw[:, C['close']]).sum() < 1440 * 3:
                continue
            step = np.where(t < sparse_before, sparse_min, every_min) if sparse_before else every_min
            at = np.flatnonzero((t >= start) & (t < end) & ((t + 60) % (step * 60) == 0) & np.isfinite(raw[:, C['close']]))
            at = at[at >= 1440]
            if not len(at):
                continue
            if end - start <= 60 * 86400:
                names, m = features.compute(t, raw, at, ref['btc'], ref['eth'])
                lab, _ = labels.entry_labels(t, fill(raw), at, STOP_GRID_PCT, settings)
            else:
                names, m, lab = self.chunked(t, raw, at, settings, chunk_days)
            self.names = names
            self.rows.append(m)
            self.times.append(t[at] + 60)
            self.symbols.extend([sym] * len(at))
            for s in lab:
                self.labels[s].append(lab[s].astype(np.float32))
            self.x_parts.append((sym, at, sum(len(r) for r in self.rows) - len(at)))
        if self.rows:
            self.matrix = np.vstack(self.rows)
            self.time = np.concatenate(self.times)
            self.names, self.matrix = features.cross_section(self.names, self.matrix, self.time)
            self.labels = {s: np.vstack(v) for s, v in self.labels.items()}
        else:
            self.matrix, self.time = np.empty((0, 0), np.float32), np.empty(0)
        self.rows = self.times = None

    def chunked(self, t, raw, at, settings, chunk_days):
        """Long history: features and labels month by month (each with its warm-up before and label horizon after),
        so memory does not grow with the length of the history."""
        warm, after = settings.history_days * 1440, settings.label_horizon_min + 2
        parts, labs, names = [], {'LONG': [], 'SHORT': []}, None
        for seg in np.split(at, np.flatnonzero(np.diff(at // (chunk_days * 1440))) + 1):
            lo, hi = max(0, int(seg[0]) - warm), min(len(t), int(seg[-1]) + after)
            ref = [r[lo:hi] if r is not None else None for r in (self.ref['btc'], self.ref['eth'])]
            names, m = features.compute(t[lo:hi], raw[lo:hi], seg - lo, *ref)
            lab, _ = labels.entry_labels(t[lo:hi], fill(raw[lo:hi]), seg - lo, STOP_GRID_PCT, settings)
            parts.append(m)
            for k in labs:
                labs[k].append(lab[k])
        return names, np.vstack(parts), {k: np.vstack(v) for k, v in labs.items()}

    def load(self, sym):
        t, raw = self.store.load(sym, *self.span)
        return t, raw

    def entry_training(self, mask, rng, limit=None):
        """One random stop level per (row, side): the level is an input, so the model learns all levels."""
        idx = np.flatnonzero(mask)
        if limit and len(idx) > limit:
            idx = np.sort(rng.choice(idx, size=limit, replace=False))
        parts, ys = [], []
        for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
            lv = rng.integers(0, len(STOP_GRID_PCT), size=len(idx))
            y = self.labels[side][idx, lv]
            ok = np.isfinite(y)
            base = self.matrix[idx[ok]]
            stops = np.asarray(STOP_GRID_PCT)[lv[ok]]
            parts.append(np.hstack([base, entry_extra(self.names, base, np.full(ok.sum(), sign), stops)]))
            ys.append(y[ok])
        return np.vstack(parts), np.clip(np.concatenate(ys), -10, 10)


def train_entry(X, y, names, rounds=300):
    import lightgbm as lgb
    ds = lgb.Dataset(X, y, feature_name=[n for n in names], free_raw_data=True)
    return lgb.train({**PARAMS, 'num_threads': threads()}, ds, num_boost_round=rounds)


def choose(pred, settings, stop_ok=None):
    """pred: (markets x 16) predicted net % for side-major (LONG levels, SHORT levels). Best allowed choice per market."""
    p = pred.copy()
    if stop_ok is not None:
        p[:, ~np.tile(stop_ok, 2)] = -np.inf
    best = p.argmax(1)
    value = p[np.arange(len(p)), best]
    side = np.where(best < len(STOP_GRID_PCT), 1, -1)
    level = best % len(STOP_GRID_PCT)
    return side, level, value, value >= settings.min_edge_pct


def evaluate_entry(model, data, mask, settings):
    """Trade the test rows: best side/level per market when the AI expects >= min_edge. Total and count."""
    idx = np.flatnonzero(mask)
    if model is None or not len(idx):
        return dict(total=0.0, trades=0, mean=None)
    X = candidates(data.names, data.matrix[idx])
    pred = model.predict(X, num_threads=threads()).reshape(len(idx), -1)
    side, level, value, take = choose(pred, settings)
    res = np.where(side == 1, data.labels['LONG'][idx, level], data.labels['SHORT'][idx, level])
    take &= np.isfinite(res)
    # one trade per coin at a time is not modelled here; the same coin can repeat every 15 min in the test
    total = float(np.nansum(res[take]))
    return dict(total=round(total, 3), trades=int(take.sum()), mean=round(float(res[take].mean()), 4) if take.any() else None,
                win=round(float((res[take] > 0).mean()), 3) if take.any() else None)


def exit_picks(data, model, mask, settings, rng):
    """Trades for the exit AI: the entries the entry AI likes most (top 30 % of its scores), or random candidates
    when there is no entry AI. Yields (symbol, minute arrays, (entry minute, side, stop %))."""
    for sym, at, offset in data.x_parts:
        sel = np.flatnonzero(mask[offset:offset + len(at)])
        if not len(sel):
            continue
        use = offset + sel
        if model is not None:
            pred = model.predict(candidates(data.names, data.matrix[use]), num_threads=threads()).reshape(len(use), -1)
            side, level, value, _ = choose(pred, settings)
            pick = np.flatnonzero(value >= np.quantile(value, 0.7))
        else:
            side = rng.choice([1, -1], size=len(use))
            level = rng.integers(0, len(STOP_GRID_PCT), size=len(use))
            pick = np.arange(len(use))
        if not len(pick):
            continue
        t, raw = data.load(sym)
        yield sym, t, fill(raw), (at[sel[pick]], side[pick].astype(float), np.asarray(STOP_GRID_PCT)[level[pick]])


def exit_dataset(data, model, mask, settings, rng):
    """Training rows for the exit AI. Returns per coin (symbol, minute rows) plus position states and targets."""
    out_rows, states, targets, names = [], [], [], None
    for sym, t, x, trades in exit_picks(data, model, mask, settings, rng):
        p, st, names, tg = labels.exit_rows(t, x, trades, settings, checkpoints=4, rng=rng)
        if len(p):
            out_rows.append((sym, p))
            states.append(st)
            targets.append(tg)
    return out_rows, states, targets, names


def exit_test(data, model, mask, settings, rng):
    """Whole test trades, checked every EXIT_STEP minutes like the bot does. Returns (rows, states, trade number per
    row, result if closed there per row, rule result per trade), trade numbers running over all coins."""
    rows, states, tids, nows, rules = [], [], [], [], []
    for sym, t, x, trades in exit_picks(data, model, mask, settings, rng):
        p, st, tid, now, rule = labels.exit_paths(t, x, trades, settings, step=EXIT_STEP)
        base = sum(len(r) for r in rules)
        rules.append(rule)
        if len(p):
            rows.append((sym, p))
            states.append(st)
            tids.append(tid + base)
            nows.append(now)
    if not rules:
        return [], [], np.empty(0, np.int64), np.empty(0), np.empty(0)
    return (rows, states, np.concatenate(tids) if tids else np.empty(0, np.int64),
            np.concatenate(nows) if nows else np.empty(0), np.concatenate(rules))


def exit_matrix(data, rows, states):
    names, parts = None, []
    for (sym, p), st in zip(rows, states):
        t, raw = data.load(sym)
        names, m = features.compute(t, raw, p, data.ref['btc'], data.ref['eth'])
        parts.append(np.hstack([m, st]))
    return names, parts


def save(entry, exit_, meta):
    stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    folder = MODELS / stamp
    folder.mkdir(parents=True, exist_ok=True)
    entry.save_model(str(folder / 'entry.txt'))
    if exit_ is not None:
        exit_.save_model(str(folder / 'exit.txt'))
    (folder / 'meta.json').write_text(json.dumps({**meta, 'id': stamp}, ensure_ascii=False, indent=1), encoding='utf8')
    return stamp


def load(model_id):
    import lightgbm as lgb
    folder = MODELS / model_id
    entry = lgb.Booster(model_file=str(folder / 'entry.txt'))
    exit_ = lgb.Booster(model_file=str(folder / 'exit.txt')) if (folder / 'exit.txt').exists() else None
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    return entry, exit_, meta


def champion_id():
    p = MODELS / 'champion.json'
    return json.loads(p.read_text(encoding='utf8')).get('id') if p.exists() else None


def set_champion(model_id, info):
    MODELS.mkdir(parents=True, exist_ok=True)
    p, since = MODELS / 'champion.json', time.time()
    if p.exists():
        old = json.loads(p.read_text(encoding='utf8'))
        since = old.get('since', since) if old.get('id') == model_id else since
        if old.get('id') == model_id:
            info = {**old, **{k: v for k, v in info.items() if k not in ('entry', 'exit')}}
    tmp = MODELS / 'champion.tmp'
    tmp.write_text(json.dumps({**info, 'id': model_id, 'since': since}, ensure_ascii=False), encoding='utf8')
    tmp.replace(MODELS / 'champion.json')


def evaluate_exit(model, parts, test):
    """Sum over the test trades (% of notional, before costs, which every trade pays once anyway) when the trade is
    closed at the first check where the exit AI expects holding to lose more than the threshold, else by the rule.
    The threshold is chosen from EXIT_THRESHOLDS on this test; model None = rule only."""
    _, _, tid, now, rule = test
    ok = np.isfinite(rule)
    base = dict(total=round(float(rule[ok].sum()), 3), trades=int(ok.sum()), closes=0)
    if model is None or not parts:
        return base
    pred = model.predict(np.vstack(parts), num_threads=threads())
    best = None
    for th in EXIT_THRESHOLDS:
        res = rule.copy()
        flag = np.flatnonzero(pred < -th)
        if len(flag):
            first, at = np.unique(tid[flag], return_index=True)   # rows are in time order inside each trade
            res[first] = now[flag[at]]
        else:
            first = []
        r = dict(total=round(float(res[ok].sum()), 3), trades=int(ok.sum()), closes=int(len(first)), threshold=th)
        if best is None or r['total'] > best['total']:
            best = r
    return best


def run(settings=None, store=None, now=None, universe=None):
    settings = settings or Settings()
    store = store or BarStore()
    rng = np.random.default_rng(int(time.time()))
    started = time.time()
    symbols = universe or current_universe(store)
    last = max((store.last_minute(s) or 0) for s in symbols[:5]) if symbols else 0
    end_data = (now or last + 60)
    horizon = settings.label_horizon_min * 60
    test_end = end_data - horizon
    test_start = test_end - settings.test_hours * 3600
    train_end = test_start - horizon
    longest = max(d for _, d in VARIANTS)
    data = Dataset(store, symbols, train_end - longest * 86400, test_end, settings)
    report = dict(started=started, symbols=len(symbols), rows=int(len(data.time)), features=len(data.names or []),
                  test=[test_start, test_end], train_end=train_end, variants={})
    if not len(data.time):
        report['error'] = 'no data'
        return finish(report)
    test = (data.time >= test_start) & (data.time < test_end)
    current = champion_id()
    champ = load(current) if current else None
    report['champion_trained'] = champ[2].get('trained') if champ else None   # shown in the panel next to «текущая модель»
    scores = {}
    if champ:
        names_ok = champ[2].get('names') == data.names + EXTRA_ENTRY
        scores['champion'] = evaluate_entry(champ[0], data, test, settings) if names_ok else dict(total=-np.inf, trades=0,
                                                                                                note='other features')
    models = {}
    for tag, days in VARIANTS:
        mask = (data.time < train_end - 0) & (data.time >= train_end - days * 86400)
        # labels of these rows end before the test window starts
        mask &= data.time + horizon <= test_start
        X, y = data.entry_training(mask, rng)
        if len(y) < 5000:
            report['variants'][tag] = dict(skipped=f'{len(y)} rows')
            continue
        model = train_entry(X, y, data.names + EXTRA_ENTRY)
        models[tag] = model
        scores[tag] = evaluate_entry(model, data, test, settings)
        report['variants'][tag] = dict(rows=int(len(y)), **scores[tag])
    for tag, days in LONG_VARIANTS:
        cand = load_long(tag)
        if cand is None:
            continue
        model, meta = cand
        if meta.get('names') != data.names + EXTRA_ENTRY:
            report['variants'][tag] = dict(skipped='other features')
            continue
        if meta['train_end'] + horizon > test_start:   # never test on what it has seen
            report['variants'][tag] = dict(skipped='saw the test window')
            continue
        models[tag] = model
        scores[tag] = evaluate_entry(model, data, test, settings)
        report['variants'][tag] = dict(rows=meta.get('rows'), trained=meta.get('trained'), **scores[tag])
    report['champion_before'] = current
    report['scores'] = {k: {kk: (None if isinstance(vv, float) and not np.isfinite(vv) else vv) for kk, vv in v.items()} for k, v in scores.items()}
    best = max(scores, key=lambda k: (scores[k]['total'], k == 'champion')) if scores else None
    if best is None:
        report['error'] = 'too little data'
        return finish(report)
    entry_model = champ[0] if best == 'champion' else models[best]
    # exit AI on trades the chosen entry AI would take
    ex_rows, ex_states, ex_targets, st_names = exit_dataset(
        data, entry_model, data.time + horizon + settings.exit_horizon_min * 60 <= test_start, settings, rng)
    ex_test = exit_test(data, entry_model, test, settings, rng)
    exit_model, exit_scores = None, {}
    if ex_rows and ex_test[0]:
        names, parts = exit_matrix(data, ex_rows, ex_states)
        tnames, tparts = exit_matrix(data, ex_test[0], ex_test[1])
        X, y = np.vstack(parts), np.clip(np.concatenate(ex_targets), -10, 10)
        import lightgbm as lgb
        exit_names = names + st_names
        exit_model = lgb.train({**PARAMS, 'num_threads': threads()}, lgb.Dataset(X, y, feature_name=exit_names), 200)
        exit_scores['rule'] = evaluate_exit(None, tparts, ex_test)
        exit_scores['new'] = evaluate_exit(exit_model, tparts, ex_test)
        if champ and champ[1] is not None and champ[2].get('exit_names') == exit_names:
            exit_scores['champion'] = evaluate_exit(champ[1], tparts, ex_test)
        report['exit_scores'] = exit_scores
    # Owner 26.10: the exit AI always works and retrains; "no exit AI" is only reported, never chosen.
    ai = [k for k in ('new', 'champion') if k in exit_scores]
    if ai:
        exit_best = max(ai, key=lambda k: (exit_scores[k]['total'], k == 'champion'))
    else:
        exit_best = 'champion' if champ and champ[1] is not None else 'rule'
    chosen_exit = dict(new=exit_model, champion=champ[1] if champ else None).get(exit_best)
    threshold = exit_scores.get(exit_best, {}).get('threshold')
    if best == 'champion' and exit_best in ('champion',):
        set_champion(current, dict(entry='champion', exit='champion', exit_threshold=threshold))
        report['result'] = f'champion kept (exit threshold {threshold})'
        return finish(report)
    meta = dict(names=data.names + EXTRA_ENTRY, exit_names=(names + st_names) if chosen_exit is not None else None,
                entry_variant=best if best != 'champion' else champ[2].get('entry_variant'),
                entry_from=current if best == 'champion' else None, exit_mode='AI' if chosen_exit is not None else 'RULE',
                test=report['test'], scores=report['scores'], exit_scores=exit_scores, exit_threshold=threshold,
                trained=time.time(), settings=settings.model_dump())
    model_id = save(entry_model, chosen_exit, meta)
    set_champion(model_id, dict(entry=best, exit=exit_best, exit_threshold=threshold))
    report['result'] = f'champion {model_id} (entry {best}, exit {exit_best}, threshold {threshold})'
    return finish(report)


def load_long(tag):
    import lightgbm as lgb
    folder = LONG / tag
    if not (folder / 'meta.json').exists() or not (folder / 'entry.txt').exists():
        return None
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    return lgb.Booster(model_file=str(folder / 'entry.txt')), meta


def long_report():
    """Last long training (started, depth = days of history it had), {} = never; for the service's start."""
    try:
        return json.loads(LONG_REPORT.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {}


def run_long(settings=None, store=None, now=None, universe=None, depth=0):
    """Train the 90 / 180 day entry variants on the same split as the hourly run and save them as candidates."""
    settings = settings or Settings()
    store = store or BarStore()
    rng = np.random.default_rng(int(time.time()))
    started = time.time()
    symbols = universe or current_universe(store)
    last = max((store.last_minute(s) or 0) for s in symbols[:5]) if symbols else 0
    horizon = settings.label_horizon_min * 60
    test_end = (now or last + 60) - horizon
    test_start = test_end - settings.test_hours * 3600
    train_end = test_start - horizon
    # only as far back as the history reaches (no need to load a year of empty days)
    longest = min(max(d for _, d in LONG_VARIANTS), max(60, depth + 7)) if depth else max(d for _, d in LONG_VARIANTS)
    data = Dataset(store, symbols, train_end - longest * 86400, test_end, settings,
                   sparse_before=train_end - settings.train_days * 86400)
    report = dict(started=started, symbols=len(symbols), rows=int(len(data.time)), features=len(data.names or []),
                  test=[test_start, test_end], train_end=train_end, variants={}, depth=depth)
    if not len(data.time):
        report['error'] = 'no data'
    else:
        test = (data.time >= test_start) & (data.time < test_end)
        first = float(data.time.min())
        for tag, days in LONG_VARIANTS:
            mask = (data.time >= train_end - days * 86400) & (data.time + horizon <= test_start)
            # history does not reach back that far yet (for 90 % of the coins, or at all)
            if (depth and days > depth + 7) or first > train_end - days * 86400 + 7 * 86400:
                report['variants'][tag] = dict(skipped='history too short')
                continue
            X, y = data.entry_training(mask, rng, limit=LONG_ROWS)
            if len(y) < 5000:
                report['variants'][tag] = dict(skipped=f'{len(y)} rows')
                continue
            model = train_entry(X, y, data.names + EXTRA_ENTRY)
            del X, y
            score = evaluate_entry(model, data, test, settings)
            folder = LONG / tag
            folder.mkdir(parents=True, exist_ok=True)
            model.save_model(str(folder / 'entry.tmp'))
            os.replace(folder / 'entry.tmp', folder / 'entry.txt')
            meta = dict(names=data.names + EXTRA_ENTRY, tag=tag, days=days, rows=int(mask.sum()), train_end=train_end,
                        test=report['test'], score=score, trained=time.time())
            (folder / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf8')
            report['variants'][tag] = dict(rows=int(mask.sum()), **score)
    report['seconds'] = round(time.time() - started, 1)
    HOME.mkdir(parents=True, exist_ok=True)
    LONG_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding='utf8')
    return report


def finish(report):
    report['seconds'] = round(time.time() - report['started'], 1)
    HOME.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding='utf8')
    with HISTORY.open('a', encoding='utf8') as f:
        f.write(json.dumps(report, ensure_ascii=False, default=str) + '\n')
    return report


def current_universe(store):
    p = HOME / 'universe.json'
    if p.exists():
        return json.loads(p.read_text(encoding='utf8'))['symbols']
    return store.symbols()


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - LOCK.stat().st_mtime < 6 * 3600:
            print('training already running');return
        LOCK.unlink(missing_ok=True)
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        if '--long' in sys.argv:
            i = sys.argv.index('--long')
            report = run_long(depth=int(sys.argv[i + 1]) if len(sys.argv) > i + 1 else 0)
        else:
            report = run()
        print(json.dumps(report, ensure_ascii=False, default=str)[:2000])
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
