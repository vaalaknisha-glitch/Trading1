"""Owner 1.11 (plan «путь к $1500», stage 3, «годовое обучение»): the entry AI learned on a whole year.

One run, started on request (the file year_request in data/vivaly, the scanner launches `train --year`; owner 1.11 19:12
PC: start as soon as the data is there), never by the hourly training, which it does not change:

1. Decision rows of the last YEAR_DAYS days (the coins of each day's list, no survivors-only rows), every YEAR_EVERY_MIN
   minutes per coin (a year at the bot's 5 minutes would not fit in memory), the same features and «Скальп 15» labels
   as the hourly training (scalp.Data).
2. 12 honest month models: the year is cut into YEAR_PARTS equal parts; model k learns every other part (with
   EMBARGO_DAYS cut off at both ends of part k) and predicts part k, which it never saw. So every row of the year gets a
   prediction from a model that did not see it (out-of-fold, saved for the evaluator of stage 3b).
3. Per month and for the whole year (owner rule 4, «датчик качества»): the best 20 % of the predictions against the
   worst 20 % (net % of price after fees, 15-minute trades), and the trades at the entry thresholds YEAR_THRESHOLDS: all
   candidates and as the bot takes them (1 position, Settings.scalp_positions).
4. The final model learns the whole year (scalp.fit, same parameters), saved to models/scalp_year/<id>/ with the
   out-of-fold predictions. It is NOT put to work: stage 3b (shadow account, champion rule) decides that.
5. The working 7-day model against the year's model of the last part on the same rows after the working model's
   training (hours neither saw).
Report: data/vivaly/scalp_year.json (the panel and the owner's morning report read it).
"""
import json
import time
import numpy as np
from .bars import BarStore
from .config import HOME, Settings
from . import scalp, train

FOLDER = train.MODELS / 'scalp_year'
REPORT = HOME / 'scalp_year.json'
REQUEST = HOME / 'year_request'
LIVE_REQUEST = HOME / 'year_live_request'   # owner 1.11 20:13 PC: put the year model to work, every model new
YEAR_DAYS = 365
YEAR_EVERY_MIN = 60          # one decision per coin per hour (~100 coins x 24 x 365 = ~0.9 M rows, like 30 days at 5 min)
YEAR_PARTS = 12
EMBARGO_DAYS = 1             # rows this close to the predicted part are not learned (overlapping 15-minute labels, day features)
YEAR_THRESHOLDS = (-0.49, -0.3, -0.2, 0.0, 0.1)
TOP_SHARE = 0.2              # «датчик качества»: best 20 % against worst 20 %
SENSOR_GAP = 0.1             # the gap (% per trade) the owner's rule 4 asks for


def picked(data, rows, pred):
    """(best prediction, side +1/-1, net %, minutes held) of rows when the bot takes the better side."""
    best = pred.max(1)
    long_ = pred[:, 0] >= pred[:, 1]
    net = np.where(long_, data.net['LONG'][rows], data.net['SHORT'][rows]).astype(np.float64)
    held = np.where(long_, data.held['LONG'][rows], data.held['SHORT'][rows])
    return best, np.where(long_, 1.0, -1.0), net, held


def sensor(best, net):
    """Owner's rule 4: mean net of the best TOP_SHARE predictions against the worst TOP_SHARE."""
    ok = np.isfinite(best) & np.isfinite(net)
    best, net = best[ok], net[ok]
    if len(best) < 50:
        return dict(rows=int(len(best)), top=None, bottom=None, gap=None, ok=None)
    order = np.argsort(best)
    k = max(1, int(len(order) * TOP_SHARE))
    top, bottom = float(net[order[-k:]].mean()), float(net[order[:k]].mean())
    return dict(rows=int(len(best)), top=round(top, 4), bottom=round(bottom, 4), gap=round(top - bottom, 4),
                ok=bool(top - bottom >= SENSOR_GAP))


def stats(data, rows, pred, settings, days):
    """The numbers of one part: sensor, and per threshold all candidates and the bot's own trades."""
    best, side, net, held = picked(data, rows, pred)
    ok = np.isfinite(net) & np.isfinite(best)
    out = dict(rows=int(ok.sum()), sensor=sensor(best, net), thresholds={})
    times, syms = data.time[rows][ok], data.symbol[rows][ok]
    b, n, h = best[ok], net[ok], held[ok]
    for thr in YEAR_THRESHOLDS:
        cand = b >= thr
        taken = scalp.portfolio(times, syms, b, h, settings, thr)
        out['thresholds'][str(thr)] = dict(
            candidates=int(cand.sum()),
            cand_mean=round(float(n[cand].mean()), 4) if cand.any() else None,
            cand_win=round(float((n[cand] > 0).mean()), 3) if cand.any() else None,
            bot=scalp.summary(n[taken], days, settings))
    return out


def run(settings=None, store=None, now=None, universe=None):
    REQUEST.unlink(missing_ok=True)          # asked once: the scanner does not start it again
    settings = settings or Settings()
    store = store or BarStore()
    rng = np.random.default_rng(int(time.time()))
    started = time.time()
    ys = settings.model_copy(update=dict(scalp_every_min=YEAR_EVERY_MIN, scalp_live_min_finite=settings.scalp_year_live_min_finite))
    steps = YEAR_PARTS + 4
    train.progress('entry', 0, steps, 'год: признаки и метки', kind='year')
    symbols, members = train.coins(store, universe, settings)
    last = max((store.last_minute(s) or 0) for s in ['BTCUSDT', 'ETHUSDT'] + list(symbols[:5])) if symbols else 0
    end_data = now or last + 60
    complete = end_data - settings.scalp_hold_min * 60 - 60
    start = complete - YEAR_DAYS * 86400
    report = dict(kind='year', started=started, start=start, end=complete, every_min=YEAR_EVERY_MIN, parts=YEAR_PARTS,
                  embargo_days=EMBARGO_DAYS, symbols=len(symbols),
                  settings={k: v for k, v in settings.model_dump().items() if k.startswith('scalp_')})
    data = scalp.Data(store, symbols, members, start, complete, ys)
    report.update(rows=int(len(data.time)), features=len(data.names or []), data_s=round(time.time() - started))
    if not len(data.time):
        report['error'] = 'нет данных'
        return finish(report)
    t = data.time
    # the parts: equal spans of time; part k's rows are predicted by the model that learned the others
    edges = np.linspace(start, complete, YEAR_PARTS + 1)
    part = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, YEAR_PARTS - 1)
    usable = np.isfinite(data.stop)
    oof = np.full((len(t), 2), np.nan, np.float32)
    report['months'] = []
    emb = EMBARGO_DAYS * 86400
    last_model = None
    for k in range(YEAR_PARTS):
        train.progress('entry', k + 1, steps, f'год: модель месяца {k + 1} из {YEAR_PARTS}')
        lo, hi = edges[k], edges[k + 1]
        learn = (t < lo - emb) | (t >= hi + emb)
        X, y, names = data.training(learn, rng)
        model = scalp.fit(X, y, names)
        del X, y
        rows = np.flatnonzero((part == k) & usable)
        if len(rows):
            oof[rows] = scalp.predict(model, names, data.names, data.matrix, data.stop[rows], rows=rows)
        m = dict(part=k + 1, start=float(lo), end=float(hi), learned_rows=int(learn.sum()))
        if len(rows):
            m.update(stats(data, rows, oof[rows], settings, (hi - lo) / 86400))
        report['months'].append(m)
        if k == YEAR_PARTS - 1:
            last_model = (model, names)
        print(json.dumps(dict(part=k + 1, rows=int(len(rows)), sensor=m.get('sensor')), default=str), flush=True)
    rows = np.flatnonzero(usable & np.isfinite(oof[:, 0]))
    report['year'] = stats(data, rows, oof[rows], settings, YEAR_DAYS)
    good = [m for m in report['months'] if (m.get('sensor') or {}).get('ok')]
    report['months_sensor_ok'] = len(good)
    # 4. the final model: the whole year
    train.progress('entry', YEAR_PARTS + 1, steps, 'год: итоговая модель на всём годе')
    X, y, names = data.training(usable, rng)
    final = scalp.fit(X, y, names)
    del X, y
    # 5. the working 7-day model against the last part's year model on the hours after the working model's training
    train.progress('entry', YEAR_PARTS + 2, steps, 'год: сравнение с моделью в работе')
    report['vs_working'] = vs_working(data, last_model, settings, edges[-2])
    train.progress('entry', YEAR_PARTS + 3, steps, 'год: сохранение')
    report['model'] = save(final, names, data, oof, report)
    report['took_s'] = round(time.time() - started)
    return finish(report)


def vs_working(data, last_model, settings, part_start):
    """The working entry model (the first of settings.scalp_days) and the year model of the last part, on the same rows
    after the working model was trained (neither saw them)."""
    try:
        champ = scalp.champions()
    except Exception as e:
        return dict(error=repr(e)[:200])
    d = (list(settings.scalp_days) or [7])[0]
    work = champ.get(d)
    if not work or last_model is None:
        return dict(error='нет модели в работе')
    since = max(float(work.get('since') or 0), float(part_start))
    rows = np.flatnonzero((data.time >= since) & np.isfinite(data.stop))
    if len(rows) < 50:
        return dict(error='мало строк после обучения модели в работе', rows=int(len(rows)), since=since)
    days = (data.time[rows].max() - data.time[rows].min()) / 86400 or 1.0
    out = dict(since=since, rows=int(len(rows)), days=d, version=work.get('version'))
    p = scalp.predict(work['entry'], work['names'], data.names, data.matrix, data.stop[rows], rows=rows)
    out['working'] = stats(data, rows, p, settings, days) if p is not None else None
    model, names = last_model
    out['year'] = stats(data, rows, scalp.predict(model, names, data.names, data.matrix, data.stop[rows], rows=rows),
                        settings, days)
    return out


def save(final, names, data, oof, report):
    """models/scalp_year/<id>/: entry.txt (the year model), meta.json, oof.npz (every row's out-of-fold prediction with
    its time, coin, stop and net per side: the evaluator of stage 3b learns on them). The two newest runs are kept."""
    stamp = time.strftime('%Y%m%d_%H%M%S', time.gmtime())
    folder = FOLDER / stamp
    folder.mkdir(parents=True, exist_ok=True)
    final.save_model(str(folder / 'entry.txt'))
    np.savez_compressed(folder / 'oof.npz', time=data.time, symbol=data.symbol, stop=data.stop, oof=oof,
                        net_long=data.net['LONG'], net_short=data.net['SHORT'],
                        held_long=data.held['LONG'], held_short=data.held['SHORT'])
    meta = dict(id=stamp, names=list(names), trained=time.time(), start=report['start'], end=report['end'],
                every_min=YEAR_EVERY_MIN, parts=YEAR_PARTS, rows=report['rows'])
    (folder / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf8')
    import shutil
    for old in sorted(p for p in FOLDER.iterdir() if p.is_dir())[:-2]:
        shutil.rmtree(old, ignore_errors=True)
    return stamp


def latest():
    """The newest saved year model: (booster, names, id) or None."""
    import lightgbm as lgb
    if not FOLDER.exists():
        return None
    for folder in sorted((p for p in FOLDER.iterdir() if p.is_dir()), reverse=True):
        try:
            meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
            return lgb.Booster(model_file=str(folder / 'entry.txt')), meta['names'], meta['id']
        except (OSError, ValueError, KeyError, lgb.basic.LightGBMError):
            continue
    return None


def go_live(settings=None, store=None, now=None, universe=None):
    """Owner 1.11 20:13 PC: «поставь годовую модель на вход, оценщик под неё, ИИ выхода — всё новое, потом обучаются».
    Once, on request (LIVE_REQUEST, the scanner starts `train --year-live`):
    1. The checking model of the year model: the same year rows, learned only up to scalp.EXIT_DAYS + EMBARGO_DAYS days
       before now (plus the 15-minute label), so the 14 days of the evaluator's and exit AI's candidates and the 48 h
       check are hours it never saw.
    2. scalp.run(fresh=...): the version scalp_days[0] trades the newest year model (the one the yearly training saved),
       the entry evaluator and the exit AI learn anew on its candidates, no champion and no rollback, numbers from v1.
    The hourly training goes on after it as before (its new models have to beat this one by the champion rule)."""
    import gc
    LIVE_REQUEST.unlink(missing_ok=True)
    settings = settings or Settings()
    store = store or BarStore()
    got = latest()
    if got is None:
        return scalp.finish(dict(kind='scalp', started=time.time(), error='нет годовой модели: сначала годовое обучение'))
    work, work_names, source = got
    rng = np.random.default_rng(int(time.time()))
    train.progress('entry', 0, 2, 'годовая модель: проверочная модель (год без последних 15 дней)', kind='scalp')
    ys = settings.model_copy(update=dict(scalp_every_min=YEAR_EVERY_MIN, scalp_live_min_finite=settings.scalp_year_live_min_finite))
    symbols, members = train.coins(store, universe, settings)
    last = max((store.last_minute(s) or 0) for s in ['BTCUSDT', 'ETHUSDT'] + list(symbols[:5])) if symbols else 0
    end_data = now or last + 60
    complete = end_data - settings.scalp_hold_min * 60 - 60
    cut = complete - (scalp.EXIT_DAYS + EMBARGO_DAYS) * 86400 - settings.scalp_hold_min * 60
    data = scalp.Data(store, symbols, members, complete - YEAR_DAYS * 86400, cut, ys)
    if not len(data.time):
        return scalp.finish(dict(kind='scalp', started=time.time(), error='нет данных для проверочной годовой модели'))
    X, y, names = data.training(np.isfinite(data.stop), rng)
    check = scalp.fit(X, y, names)
    del X, y, data
    gc.collect()
    return scalp.run(settings, store, now, universe,
                     fresh=dict(days=(list(settings.scalp_days) or [7])[0], work=(work, work_names), check=(check, names),
                                source=source, check_end=cut))


def finish(report):
    report['finished'] = time.time()
    tmp = REPORT.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, default=str), encoding='utf8')
    tmp.replace(REPORT)
    return report


def last_report():
    try:
        return json.loads(REPORT.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return None
