"""Месячная история (owner 30.10.2026): the bot's whole «Скальп 15» chain replayed over a fixed month, nothing seen ahead.

Read-only for the live bot: it reads the bar store, the coin lists and the bot's settings, and writes only into its own
folder (default data/replay/<run>). Live trading, the live models and the live training are not touched.

Two passes:
 1. trainings: every --train-every-h hours of the month (plus --warm trainings before it, so the champion chain and the
    evaluators exist when trading starts) scalp.run() itself trains at that moment, on a bar store that has no minute at
    or after it (CutStore). Entry AI 7 / 14 / 30, the entry evaluator, the exit AI and the exit evaluator, every champion
    rule as live; only the rollback (shadow accounts PE / PX) is off. The models go to the run's own folder.
 2. trading: minute by minute the working models of that moment trade like the bot: every version's candidates from
    scalp_eval_floor_pct, the evaluator above scalp_eval_min_pct, best first, on O7 / O14 / O30 (scalp_positions places,
    one trade per coin, the coin paused pause_after_close_s after a close) and on R (real: every version's signals, a coin
    once at its highest score, real's places). A trade is held by the exit AI (+ exit evaluator) from minute
    scalp.EXIT_MIN_CLOSE_MIN, the exit AI working at each minute (a newer one takes over open trades), or the stop. Fees,
    slippage, spread and funding as in training.

Run from TradeGuard:  python scripts/month_replay.py --month main --label "что проверяем"
Then:                 python scripts/month_replay.py --compare data/replay/<run A> data/replay/<run B>
Variants of the exit AI (owner 31.10): --variants <file.json>, {"name": {"label": "...", "set": {setting: value}}}, the first
is the base. Every variant gets its own chain in <run>/<name>, on the same Data and the same entry model fits of each training
moment (SharedEntry) and the same random seed, so a variant costs a fraction of a run and differs only by what it changes.
"""
import argparse
import bisect
import calendar
import csv
import hashlib
import json
import os
import sqlite3
import sys
import time as _time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vivaly import config, labels, scalp, train, universe  # noqa: E402
from backend.vivaly.bars import BarStore, C, fill  # noqa: E402
from backend.vivaly.config import Settings  # noqa: E402

DAY = 86400
PC_TZ = 2 * 3600                  # the owner's PC clock is UTC+2
# owner 30.10: one fixed month for every check, a second one only before a change goes to real (fewer looks = less fitting)
MONTHS = {'main': ('2026-09-29', '2026-10-29'), 'control': ('2026-08-30', '2026-09-29')}
OUT = config.HOME.parent / 'replay'
JOURNAL = OUT / 'journal.jsonl'
LIVE_LOCK = train.LOCK            # the live training's lock (read before anything is redirected)
LIVE_PROGRESS = train.PROGRESS


def day_of(text):
    return calendar.timegm(_time.strptime(text, '%Y-%m-%d'))


def pc(t):
    return _time.strftime('%d.%m %H:%M', _time.gmtime(t + PC_TZ))


class CutStore(BarStore):
    """The bar store as it was at `cut`: no minute at or after it exists. Every replayed training reads through it, so a
    model cannot see a single candle after the moment it is trained."""

    def __init__(self, root=None, cut=None):
        super().__init__(root)
        self.cut = cut

    def __getstate__(self):           # sent to the training processes (train.coin_map) with the cut
        return {'root': self.root, 'cut': self.cut}

    def __setstate__(self, state):
        self.__init__(state['root'], state['cut'])

    def load(self, symbol, start, end):
        if self.cut is not None:
            end = min(end, self.cut // 60 * 60)
            start = min(start, end)
        return super().load(symbol, start, end)


class Clock:
    """scalp's `time` during a replayed training: time() is the replayed moment (+ the real seconds since), so the
    training's random seed, its model folder name and the champions' «since» belong to the replayed time."""

    def __init__(self):
        self.now = self.real = None
        self.frozen = False           # --variants: the same moment, so the same seed, for every variant

    def set(self, t):
        self.now, self.real = float(t), _time.time()

    def time(self):
        if self.now is None:
            return _time.time()
        return self.now if self.frozen else self.now + (_time.time() - self.real)

    def gmtime(self, secs=None):
        return _time.gmtime(self.time() if secs is None else secs)

    def __getattr__(self, name):
        return getattr(_time, name)


CLOCK = Clock()


def sandbox(out, home):
    """Everything the training writes goes into the run's folder; it reads the coin lists of `home`."""
    (out / 'models').mkdir(parents=True, exist_ok=True)
    scalp.FOLDER = out / 'models'
    scalp.REPORT = out / 'training.json'
    scalp.HISTORY = out / 'training_history.jsonl'
    scalp.PAPER_DB = out / 'no_paper.sqlite'          # the rollback is off: no paper trades are read
    scalp.KEEP = 10 ** 6                              # pass 2 needs every training's models
    scalp.time = CLOCK
    train.PROGRESS = out / 'progress.json'
    universe.PATH = home / 'universe_history.json'


REUSED = object()                     # SharedEntry: X of a training whose model already exists


class SharedEntry:
    """--variants: inside `with`, scalp.run() of every variant of one training moment shares the Data objects and the entry
    model fits (same rows = same model, by Data.training's mask); reset() at each new moment. exit_fit goes through
    scalp.fit too, with its own names list: never kept, every variant learns its own exit AI."""

    def __init__(self):
        self.data, self.fits, self.last = {}, {}, None
        self.saved = None

    def reset(self):
        self.data.clear()
        self.fits.clear()
        self.last = None

    def __enter__(self):
        self.saved = make, fit, training = scalp.Data, scalp.fit, scalp.Data.training

        def shared_data(store, symbols, members, start, end, settings):
            key = start, end, settings.scalp_every_min
            if key not in self.data:
                self.data[key] = make(store, symbols, members, start, end, settings)
            return self.data[key]

        def shared_training(data, mask, rng, live_min=None):
            key = hashlib.sha1(np.packbits(mask).tobytes()).hexdigest(), len(mask), live_min
            got = self.fits.get(key)
            if got:
                self.last = got
                return REUSED, np.empty(got['n']), got['names']
            X, y, names = training(data, mask, rng, live_min)
            self.last = dict(key=key, n=len(y), names=names)
            return X, y, names

        def shared_fit(X, y, names):
            if X is REUSED:
                return self.last['booster']
            booster, last = fit(X, y, names), self.last
            self.last = None
            if last and last['names'] is names:
                self.fits[last['key']] = dict(last, booster=booster)
            return booster

        make.training = shared_training
        scalp.Data, scalp.fit = shared_data, shared_fit
        return self

    def __exit__(self, *exc):
        make, fit, training = self.saved
        scalp.Data, scalp.fit, make.training = make, fit, training
        self.reset()


def live_settings(home, overrides):
    """The bot's own settings (vivaly.sqlite kv 'settings', read only) + --set overrides; the rollback off (not simulated)."""
    stored, limits = {}, {}
    db = home / 'vivaly.sqlite'
    if db.exists():
        try:
            c = sqlite3.connect(f'file:{db.as_posix()}?mode=ro', uri=True, timeout=10)
            try:
                for key in ('settings', 'limits'):
                    row = c.execute('SELECT v FROM kv WHERE k=?', (key,)).fetchone()
                    if row:
                        (stored if key == 'settings' else limits).update(json.loads(row[0]))
            finally:
                c.close()
        except sqlite3.Error:
            pass
    s = Settings(**{**stored, **overrides})
    return s.model_copy(update=dict(scalp_rollback_trades=0)), limits


def parse_set(items):
    out = {}
    for item in items or []:
        k, _, v = item.partition('=')
        try:
            out[k.strip()] = json.loads(v)
        except ValueError:
            out[k.strip()] = v
    return out


def wait_for_live_training(log):
    """Owner 29.10 (the PC hung during training): a replayed training never runs beside the live one."""
    said = False
    while lock_alive(LIVE_LOCK):
        if not said:
            log('ждём: идёт обучение живого бота')
            said = True
        _time.sleep(20)


def lock_alive(lock):
    try:
        if _time.time() - lock.stat().st_mtime >= 6 * 3600:
            return False
        text = lock.read_text(encoding='ascii').strip()
    except (OSError, ValueError):
        return False
    return train.pid_alive(int(text)) if text.isdigit() else True


def below_normal_priority():
    """The replay gives way to the live bot (Windows BELOW_NORMAL; training processes inherit it)."""
    try:
        if os.name == 'nt':
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p      # 64-bit handle: the default int did not reach it
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
        else:
            os.nice(10)
    except Exception:
        pass


# ------------------------------------------------------------------ pass 1: trainings
def brief(report):
    """What a training decided, for blocks.json and the report."""
    champ = {str(d): dict(kept=c.get('kept'), version=c.get('version'), why=c.get('why'))
             for d, c in (report.get('champion') or {}).items()}
    pick = lambda k: {x: (report.get(k) or {}).get(x) for x in ('kept', 'reason', 'version')}
    return dict(version=report.get('version'), model=report.get('model'), error=report.get('error'), entry=champ,
                evaluator=pick('evaluator'), exit=pick('exit_champion'), exit_gate=pick('exit_gate'), trail_check=report.get('trail_check'),
                seconds=report.get('seconds'))


def train_all(times, store, settings, out, log):
    path = out / 'blocks.json'
    blocks = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
    done = {b['t'] for b in blocks}
    started, n0 = _time.time(), len(blocks)
    for i, t in enumerate(times):
        if t in done:
            continue
        wait_for_live_training(log)
        store.cut = t
        CLOCK.set(t)
        a = _time.time()
        report = scalp.run(settings, store, now=t)
        CLOCK.now = None
        blocks.append(dict(t=t, **brief(report)))
        path.write_text(json.dumps(blocks, ensure_ascii=False, indent=1), encoding='utf8')
        made = len(blocks) - n0
        left = (len(times) - len(blocks)) * (_time.time() - started) / max(made, 1)
        log(f'обучение {len(blocks)}/{len(times)} на {pc(t)} (ПК): {report.get("version")} '
            f'{report.get("error") or ""} за {(_time.time() - a) / 60:.1f} мин; обучения закончатся ~{pc(_time.time() + left)}')
    return sorted(blocks, key=lambda b: b['t'])


def load_models(folder):
    """The working models of one training folder: entries {days: (booster, names)}, eval, exit (booster, names), gate."""
    import lightgbm as lgb
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    b = lambda name: lgb.Booster(model_file=str(folder / name)) if (folder / name).exists() else None
    entries = {int(d): (b(f'entry_d{d}.txt'), names) for d, names in (meta.get('entries') or {}).items()}
    ev = b('eval.txt') if meta.get('eval_names') in (scalp.EVAL_NAMES, scalp.EVAL_NAMES_V1) else None   # owner 30.10: + 'days'
    gate = b('exit_gate.txt') if meta.get('exit_gate_names') == scalp.EXIT_GATE_NAMES else None
    ex = b('exit.txt')
    champ = meta.get('champion') or {}
    ev_info = meta.get('evaluator') or {}                 # owner 30.10 (2.6): each version's trades on the evaluator's check
    ev_res = (ev_info.get('old') if ev_info.get('kept') else ev_info.get('new')) or {}
    counts = {int(d): int(v['trades']) for d, v in (ev_res.get('variants') or {}).items()
              if isinstance(v, dict) and v.get('trades') is not None}
    return dict(entries=entries, eval=ev, eval_counts=counts, exit=(ex, meta.get('exit_names')) if ex is not None else None, gate=gate,
                version=meta.get('version'), entry_versions={int(d): (champ.get(str(d)) or champ.get(d) or {}).get('version')
                                                             or meta.get('version') for d in entries},
                exit_version=meta.get('exit_version') or meta.get('version'),
                eval_version=meta.get('eval_version') or meta.get('version'))


def train_variants(times, store, variants, home, root, log):
    """Pass 1 of --variants: moment by moment, every variant trains its own chain in root/<name>. {name: blocks}."""
    paths = {n: root / n / 'blocks.json' for n in variants}
    blocks = {n: json.loads(p.read_text(encoding='utf8')) if p.exists() else [] for n, p in paths.items()}
    started, made = _time.time(), 0
    CLOCK.frozen = True
    with SharedEntry() as shared:
        for t in times:
            todo = [n for n in variants if all(b['t'] != t for b in blocks[n])]
            shared.reset()
            store.cut = t
            for n in todo:
                wait_for_live_training(log)
                sandbox(root / n, home)
                CLOCK.set(t)
                a = _time.time()
                report = scalp.run(variants[n], store, now=t)
                CLOCK.now = None
                blocks[n].append(dict(t=t, **brief(report)))
                paths[n].write_text(json.dumps(blocks[n], ensure_ascii=False, indent=1), encoding='utf8')
                made += 1
                left = (len(times) * len(variants) - sum(map(len, blocks.values()))) * (_time.time() - started) / made
                log(f'{n}: обучение {len(blocks[n])}/{len(times)} на {pc(t)} (ПК): {report.get("version")} '
                    f'{report.get("error") or ""} за {(_time.time() - a) / 60:.1f} мин; обучения закончатся ~{pc(_time.time() + left)}')
    CLOCK.frozen = False
    return {n: sorted(b, key=lambda x: x['t']) for n, b in blocks.items()}


# ------------------------------------------------------------------ pass 2: trading
class ReplayHold(scalp.ExitHold):
    """scalp.ExitHold with the exit AI (and exit evaluator) that works at each minute of the trade (owner: a new exit model
    takes over the open trades) and the funding the position pays. works(t): the models working at time t."""

    def __init__(self, data, works, settings, horizon=scalp.EXIT_MAX_MIN, limit=True):
        self.data, self.settings, self.works = data, settings, works
        # owner 30.10: the bot has no time limit (exit AI or stop); `limit` closes at minute `horizon` like the check,
        # without it the trade runs on to the cap `horizon` (the exit AI asked every minute of the first hour, then
        # every EXIT_STEP_MIN minutes, as the bot asks)
        self.horizon, self.limit = int(horizon), limit
        self.steps = np.r_[np.arange(1, 61), np.arange(65, self.horizon, scalp.EXIT_STEP_MIN)]
        self.cost = settings.round_trip_cost()
        self.bars, self.rows, self.memo = {}, {}, {}
        for sym in np.unique(data.symbol):
            r = np.flatnonzero(data.symbol == sym)
            r = r[np.argsort(data.minute[r])]
            self.rows[sym] = (data.minute[r], r)

    def _trade(self, row, sign, pred):
        d, m, cost = self.data, self.horizon, self.cost
        sym, a, stop = d.symbol[row], int(d.minute[row]), float(d.stop[row])
        if sym not in self.bars:
            t, raw = d.store.load(sym, *d.span)
            lo = int(self.rows[sym][0][0])
            self.bars[sym] = (lo, t[lo:].copy(), raw[lo:].copy(), fill(raw)[lo:].copy())
            del raw
        lo, tt, raw, x = self.bars[sym]
        frac = stop / 100
        _, clo, best, worst, s, fill_, bad = scalp.paths(x, raw, np.array([a - lo]), sign, np.array([frac]), m)
        if bad[0]:
            return None
        s, clo, best, worst = int(s[0]), clo[0], best[0], worst[0]
        at, rr = self.rows[sym]
        k = self.steps
        pos = np.minimum(np.searchsorted(at, a + k), len(at) - 1)
        if not (at[pos] == a + k).all():
            return None
        k = k[k <= min(s, m - 1)]
        t0 = float(d.time[row])
        funding = lambda held: labels.funding_paid(tt, raw[:, C['funding_rate']], np.array([a - lo]), np.array([held]), sign)[0]
        if len(k):
            now = clo[k - 1] - cost
            state = np.column_stack([now * 100, k, (best[k - 1] - cost) * 100, (worst[k - 1] - cost) * 100,
                                     np.full(len(k), pred), np.full(len(k), sign), np.full(len(k), stop),
                                     (clo[k - 1] + frac) * 100]).astype(np.float32)
            feats = d.matrix[rr[pos[:len(k)]]]
            close = np.zeros(len(k), bool)
            who = [self.works(t0 + int(j) * 60) for j in k]
            for w in {id(w): w for w in who}.values():
                sel = np.flatnonzero([v is w for v in who])
                if w['exit'] is None:                         # no exit AI yet: the bot closes at minute 60
                    close[sel] = k[sel] >= 60
                    continue
                p = scalp.exit_predict(w['exit'][0], w['exit'][1], d.names, feats[sel], state[sel])
                if p is None:
                    continue
                c = (p < 0) & (k[sel] >= scalp.EXIT_MIN_CLOSE_MIN)
                if w['gate'] is not None and c.any():
                    j = np.flatnonzero(c)
                    score = scalp.exit_gate_score(w['gate'], d.names, feats[sel][j], state[sel][j], p[j], train.threads())
                    if score is not None:
                        c[j] = score <= 0
                close[sel] = c
            hit = np.flatnonzero(close)
            if len(hit):
                j = int(k[hit[0]])
                return float((now[hit[0]] - funding(j)) * 100), j, 'AI_EXIT', who[hit[0]]['exit_version']
        if s < m:
            return float((fill_[0] - cost - funding(s + 1)) * 100), s + 1, 'STOP', None
        return float((clo[-1] - cost - funding(m)) * 100), m, f'TIME_{m}' if self.limit else f'CAP_{m}', None


class Book:
    """One account: at most `places` open trades, one per coin, the coin paused `pause` s after its close."""

    def __init__(self, name, places, pause):
        self.name, self.places, self.pause = name, places, pause
        self.open, self.paused, self.trades = [], {}, []

    def free(self, t, sym):
        self.open = [(e, s) for e, s in self.open if e > t]
        return len(self.open) < self.places and all(s != sym for _, s in self.open) and self.paused.get(sym, 0) <= t

    def take(self, t, sym, minutes, trade):
        end = t + int(minutes) * 60
        self.open.append((end, sym))
        self.paused[sym] = end + self.pause
        self.trades.append(trade)


def members_of(home, settings, first, last):
    hist = {int(k): v for k, v in json.loads((home / 'universe_history.json').read_text(encoding='utf8'))['days'].items()} \
        if (home / 'universe_history.json').exists() else {}
    return universe.members(hist, first // DAY - 1, last // DAY + 1) if hist else None


def trade_block(k, t0, blocks, models, store, settings, books, members, horizon=scalp.EXIT_MAX_MIN, limit=True):
    """The working models of training k trade from t0 (its time, or the month's start) to the next training's."""
    t1 = blocks[k]['t1']
    w = models[k]
    if not w['entries']:
        return 0
    days = set(range(t0 // DAY, (t1 - 1) // DAY + 1))
    syms = sorted(s for s, ds in members.items() if ds & days) if members is not None else store.symbols()
    syms = [s for s in syms if s in set(store.symbols())]
    reach = (horizon + 2) * 60
    store.cut = t1 + reach + 60                           # the trades' outcomes only: decisions stop at t1
    data = scalp.Data(store, syms, None, t0, t1 + reach, settings.model_copy(update=dict(scalp_every_min=1)))
    if not len(data.time):
        return 0
    member = np.ones(len(data.time), bool) if members is None else np.array(
        [int(tt) // DAY in members.get(s, ()) for s, tt in zip(data.symbol, data.time)])      # coin_rows' day rule
    rows = np.flatnonzero(np.isfinite(data.stop) & (data.time < t1) & member)
    events = []
    for d, (booster, names) in sorted(w['entries'].items()):
        pred = scalp.predict(booster, names, data.names, data.matrix, data.stop[rows], rows=rows)
        if pred is None or w['eval'] is None:             # live: no evaluator (or other features) = no entries
            continue
        need, counts = settings.scalp_eval_version_min_trades, w.get('eval_counts') or {}
        if need and counts and counts.get(d, 0) < need:   # owner 30.10 (2.6): like engine.eval_version_ok
            continue
        best = pred.max(1)
        keep = np.flatnonzero(best >= settings.scalp_eval_floor_pct)
        r, sign = rows[keep], np.where(pred[keep, 0] >= pred[keep, 1], 1.0, -1.0)
        score = scalp.eval_score(w['eval'], data.names, data.matrix, r, sign, data.stop[r], best[keep], train.threads(), d)
        if score is None:
            continue
        ok = score > settings.scalp_eval_min_pct
        events += [(float(data.time[i]), -float(sc), d, int(i), float(sg), float(p))
                   for i, sg, p, sc in zip(r[ok], sign[ok], best[keep][ok], score[ok])]
    starts = [b['t'] for b in blocks]
    works = lambda t: models[max(k, bisect.bisect_right(starts, t) - 1)]      # a newer exit AI takes over open trades
    hold = ReplayHold(data, works, settings, horizon, limit)
    n = 0
    for t, neg, d, i, sg, p in sorted(events):
        sym = str(data.symbol[i])
        for book in (books.get(f'O{d}'), books['R']):
            if book is None or not book.free(t, sym):
                continue
            got = hold.trade(i, sg, p)
            if got is None:
                continue
            net, minutes, reason, exit_v = got
            book.take(t, sym, minutes, dict(account=book.name, days=d, symbol=sym, side='LONG' if sg > 0 else 'SHORT',
                                            opened=t, minutes=minutes, net_pct=round(net, 4), reason=reason,
                                            entry_pred=round(p, 4), eval_pct=round(-neg, 4), stop_pct=round(float(data.stop[i]), 3),
                                            entry_version=w['entry_versions'].get(d), eval_version=w['eval_version'],
                                            exit_version=exit_v or works(t + minutes * 60)['exit_version']))
            n += 1
    del data, hold
    return n


# ------------------------------------------------------------------ results
def stats(trades, settings, real=None, start=None, weeks=4):
    net = np.array([x['net_pct'] for x in trades], np.float64)
    share = settings.scalp_leverage * settings.scalp_deposit_share
    out = dict(trades=int(len(net)), mean=round(float(net.mean()), 4) if len(net) else None,
               win=round(float((net > 0).mean()), 3) if len(net) else None, deposit_pct=round(float(net.sum()) * share, 2),
               stops=sum(x['reason'] == 'STOP' for x in trades),
               by_time=sum(x['reason'].startswith(('TIME_', 'CAP_')) for x in trades),
               minutes=round(float(np.median([x['minutes'] for x in trades])), 1) if trades else None)
    curve = np.cumsum(net * share) if len(net) else np.zeros(1)
    out['max_drawdown_pct'] = round(float((np.maximum.accumulate(np.r_[0, curve]) - np.r_[0, curve]).max()), 2)
    if real:
        out['usdt'] = round(float(net.sum()) / 100 * real['margin'] * real['leverage'], 2)
    if start is not None:
        wk = [int((x['opened'] - start) // (7 * DAY)) for x in trades]
        out['weeks'] = [round(float(sum(n for n, w in zip(net, wk) if min(w, weeks - 1) == j)) * share, 2) for j in range(weeks)]
    return out


def summarize(books, settings, limits, start, end, label, month, overrides):
    real = dict(margin=float(limits.get('margin_usdt', 10)), leverage=int(limits.get('leverage', 1)))
    weeks = max(1, round((end - start) / (7 * DAY)))
    acc = {name: stats(b.trades, settings, real if name == 'R' else None, start, weeks) for name, b in books.items()}
    o = [x for n, b in books.items() if n.startswith('O') for x in b.trades]
    acc['O_all'] = stats(o, settings, None, start, weeks)
    days = int((end - start) // DAY)
    daily = {}
    for name, b in books.items():
        for x in b.trades:
            day = _time.strftime('%Y-%m-%d', _time.gmtime(x['opened']))
            daily.setdefault(day, {}).setdefault(name, 0.0)
            daily[day][name] += x['net_pct'] * settings.scalp_leverage * settings.scalp_deposit_share
    return dict(label=label, month=month, start=start, end=end, days=days, overrides=overrides, real=real,
                accounts=acc, daily={d: {k: round(v, 2) for k, v in r.items()} for d, r in sorted(daily.items())},
                settings={k: v for k, v in settings.model_dump().items() if k.startswith('scalp_') or k in
                          ('taker_fee', 'slippage', 'pause_after_close_s')})


ACC_TITLE = lambda n: {'R': 'реал (R)', 'O_all': 'все O вместе'}.get(n, n)


def report_md(summary, blocks, path):
    s, lines = summary, []
    lines += [f"# Месячная история: {s['label'] or 'без подписи'}", '',
              f"Месяц `{s['month']}`: {pc(s['start'])} – {pc(s['end'])} (время ПК), {s['days']} дн. "
              f"Изменения против бота: {json.dumps(s['overrides'], ensure_ascii=False) if s['overrides'] else 'нет, как сейчас'}.", '',
              '% депозита: сделка 10 % депозита с плечом 5x, как на счетах O. Реал: те же сделки в % и в USDT при '
              f"марже {s['real']['margin']:g} USDT и плече {s['real']['leverage']}x.", '',
              ('Выход: ' + (f"закрытие на {s['hold_limit_min']}-й минуте, если раньше не закрыли ИИ выхода или стоп."
                            if s.get('hold_limit_min') else f"без лимита времени, как бот сейчас (прогон ведёт сделку до "
                            f"{s.get('cap_min')} мин, столбец «По времени» = дошли до этого края).")), '',
              '| Счёт | Сделок | % на сделку | Прибыльных | % депозита | По неделям | Худшая просадка | Стопов | По времени | Минут (медиана) |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for name, a in s['accounts'].items():
        usd = f" ({a['usdt']:+g} USDT)" if 'usdt' in a else ''
        lines.append(f"| {ACC_TITLE(name)} | {a['trades']} | {fmt(a['mean'])} | {pct(a['win'])} | {a['deposit_pct']:+.2f}{usd} | "
                     f"{' / '.join(f'{w:+.1f}' for w in a.get('weeks', []))} | −{a['max_drawdown_pct']:.2f} | {a['stops']} | {a['by_time']} | {a['minutes'] or '—'} |")
    lines += ['', '## Обучения', '', '| Когда (ПК) | Модель | Вход 7 / 14 / 30 | Оценщик входа | ИИ выхода | Оценщик выхода |',
              '|---|---|---|---|---|---|']
    for b in blocks:
        ent = ' / '.join(('остался ' if (c or {}).get('kept') else 'новый ') + str((c or {}).get('version') or '')
                         for c in [b['entry'].get(d) for d in sorted(b['entry'], key=int)]) or (b.get('error') or '—')
        kept = lambda x: '—' if not x or x.get('kept') is None else ('остался' if x['kept'] else 'новый')
        lines.append(f"| {pc(b['t'])} | {b.get('version') or '—'} | {ent} | {kept(b['evaluator'])} | {kept(b['exit'])} | "
                     f"{kept(b['exit_gate'])} |")
    lines += ['', '## Что прогон не повторяет', '',
              '- Обучение не каждый час, а раз в шаг прогона (`--train-every-h`).',
              '- Откат на прежнюю модель (теневые счета PE / PX) не считается.',
              '- Вход по закрытию минуты + половина спреда + проскальзывание; стоп по минутным high / low.',
              '- Стакан и ликвидации записываются только с 25.10: в более раннем месяце их нет.',
              '- Один месяц рынка: это ориентир, а не обещание.']
    path.write_text('\n'.join(lines) + '\n', encoding='utf8')


def fmt(v):
    return '—' if v is None else f'{v:+.3f} %'


def pct(v):
    return '—' if v is None else f'{100 * v:.0f} %'


def compare(a_dir, b_dir):
    """Run B against run A, week by week (owner 30.10: better only when better in most weeks, not in the sum alone)."""
    a, b = (json.loads((Path(p) / 'summary.json').read_text(encoding='utf8')) for p in (a_dir, b_dir))
    mode = lambda r: f"закрытие на {r['hold_limit_min']} мин" if r.get('hold_limit_min') else 'без лимита времени'
    out = [f"A: {a['label']} ({a['month']}, {mode(a)})", f"B: {b['label']} ({b['month']}, {mode(b)})"]
    if a['month'] != b['month']:
        out.append('ВНИМАНИЕ: разные месяцы, сравнивать нельзя')
    for name in b['accounts']:
        x, y = a['accounts'].get(name), b['accounts'][name]
        if not x:
            continue
        wins = sum(q > p for p, q in zip(x.get('weeks', []), y.get('weeks', [])))
        n = len(y.get('weeks', []))
        need = n - 1 if n > 2 else n
        verdict = 'B лучше' if wins >= need and y['deposit_pct'] > x['deposit_pct'] else 'B не лучше'
        out.append(f"{ACC_TITLE(name)}: % депозита {x['deposit_pct']:+.2f} -> {y['deposit_pct']:+.2f}, "
                   f"сделок {x['trades']} -> {y['trades']}, % на сделку {fmt(x['mean'])} -> {fmt(y['mean'])}, "
                   f"лучше в {wins} из {n} недель: {verdict}")
    return '\n'.join(out)


def journal_note(month):
    try:
        runs = [json.loads(line) for line in JOURNAL.read_text(encoding='utf8').splitlines() if line.strip()]
    except OSError:
        runs = []
    same = [r for r in runs if r.get('month') == month]
    return len(same)


def commit_of():
    """The code's commit, read from .git (no git command: never run on the PC copy)."""
    try:
        head = (ROOT.parent / '.git' / 'HEAD').read_text().strip()
        if head.startswith('ref:'):
            return (ROOT.parent / '.git' / head[5:]).read_text().strip()[:9]
        return head[:9]
    except OSError:
        return None


def trade_and_report(out, home, blocks, store, settings, limits, start, end, args, overrides, places, log):
    """Pass 2 and the results of one run (or one variant): scalp.FOLDER is its models' folder."""
    horizon, limit = (args.hold_limit_min, True) if args.hold_limit_min else (args.cap_min, False)
    log('выход: ' + (f'закрытие на {horizon}-й минуте' if limit else f'без лимита времени (прогон ведёт сделку до {horizon} мин)'))
    for j, b in enumerate(blocks):
        b['t1'] = blocks[j + 1]['t'] if j + 1 < len(blocks) else end
    models = [load_models(scalp.FOLDER / b['model']) if b.get('model') else dict(entries={}, eval=None, exit=None, gate=None,
              version=None, entry_versions={}, exit_version=None, eval_version=None) for b in blocks]
    members = members_of(home, settings, start, end)
    books = {f'O{d}': Book(f'O{d}', settings.scalp_positions, settings.pause_after_close_s) for d in settings.scalp_days}
    books['R'] = Book('R', places, settings.pause_after_close_s)
    for k, b in enumerate(blocks):
        if b['t1'] <= start:                    # warm-up trainings do not trade
            continue
        if b['t'] >= end:
            continue
        n = trade_block(k, max(b['t'], start), blocks, models, store, settings, books, members, horizon, limit)
        log(f'торговля {pc(max(b["t"], start))} – {pc(b["t1"])}: {n} сделок')
    trades = sorted((x for bk in books.values() for x in bk.trades), key=lambda x: (x['opened'], x['account']))
    with (out / 'trades.csv').open('w', newline='', encoding='utf8') as f:
        cols = ['account', 'days', 'symbol', 'side', 'opened', 'opened_pc', 'minutes', 'net_pct', 'reason', 'entry_pred',
                'eval_pct', 'stop_pct', 'entry_version', 'eval_version', 'exit_version']
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for x in trades:
            wr.writerow(dict(x, opened_pc=pc(x['opened'])))
    summary = summarize(books, settings, limits, start, end, args.label, args.month, overrides)
    summary.update(commit=commit_of(), train_every_h=args.train_every_h, real_places=places, folder=str(out),
                   hold_limit_min=args.hold_limit_min, cap_min=None if limit else horizon)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')
    report_md(summary, blocks, out / 'otchet.md')
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open('a', encoding='utf8') as f:
        f.write(json.dumps(dict(t=_time.time(), month=args.month, label=args.label, overrides=overrides, folder=str(out),
                                commit=summary['commit'], accounts={k: dict(trades=v['trades'], deposit_pct=v['deposit_pct'],
                                                                             weeks=v.get('weeks')) for k, v in summary['accounts'].items()}),
                           ensure_ascii=False) + '\n')
    log(f"готово: {out / 'otchet.md'}")


def run_variants(args, home, out, store, start, end, places, log):
    """--variants: the first variant is the base, the others are compared with it week by week."""
    spec = json.loads(Path(args.variants).read_text(encoding='utf8'))
    made = {n: live_settings(home, v.get('set') or {}) for n, v in spec.items()}
    step = int(args.train_every_h * 3600)
    times = [start - j * step for j in range(args.warm, 0, -1)] + list(range(start, end, step))
    blocks = train_variants(times, store, {n: m[0] for n, m in made.items()}, home, out, log)
    base = next(iter(spec))
    for n, v in spec.items():
        if (out / n / 'summary.json').exists():
            continue
        args.label = v.get('label') or n
        sandbox(out / n, home)
        trade_and_report(out / n, home, blocks[n], store, made[n][0], made[n][1], start, end, args, v.get('set') or {}, places, log)
    text = '\n\n'.join(compare(out / base, out / n) for n in spec if n != base)
    (out / 'compare.txt').write_text(text + '\n', encoding='utf8')
    log('сравнение:\n' + text)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Месячная история «Скальп 15»: прогон всей цепочки бота без подглядывания')
    ap.add_argument('--month', default='main', help='main (29.09–29.10), control (30.08–29.09) или ГГГГ-ММ-ДД:ГГГГ-ММ-ДД')
    ap.add_argument('--label', default='', help='что проверяем (пишется в журнал)')
    ap.add_argument('--set', action='append', help='настройка бота на этот прогон, например scalp_eval_min_pct=0.1')
    ap.add_argument('--train-every-h', type=float, default=24.0)
    ap.add_argument('--warm', type=int, default=2, help='обучений до начала месяца (чемпионы и оценщики уже есть)')
    ap.add_argument('--home', default=str(config.HOME), help='папка данных бота (свечи, списки монет, настройки)')
    ap.add_argument('--out', default=None, help='папка прогона (по умолчанию data/replay/<месяц>_<время>)')
    ap.add_argument('--resume', default=None, help='папка прерванного прогона: продолжить')
    ap.add_argument('--share', type=float, default=0.3, help='доля ядер ПК для обучения (живое обучение: 0.6)')
    ap.add_argument('--real-places', type=int, default=None, help='мест реала (по умолчанию как у реала сейчас)')
    ap.add_argument('--hold-limit-min', type=int, default=None,
                    help='закрывать сделку на этой минуте (по умолчанию: без лимита, как бот сейчас)')
    ap.add_argument('--cap-min', type=int, default=720, help='без лимита: дальше этой минуты прогон сделку не ведёт')
    ap.add_argument('--from-trainings', default=None,
                    help='папка готового прогона: взять его обучения, считать только торговлю (быстро)')
    ap.add_argument('--variants', default=None, help='json {имя: {label, set}}: варианты на одних входах, первый = база')
    ap.add_argument('--compare', nargs=2, metavar=('A', 'B'), help='сравнить два готовых прогона по неделям')
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    if args.compare:
        print(compare(*args.compare))
        return 0
    train.quiet_warnings()
    below_normal_priority()
    train.LOAD_SHARE = args.share
    home = Path(args.home)
    if args.month in MONTHS:
        a, b = MONTHS[args.month]
    else:
        a, _, b = args.month.partition(':')
    start, end = day_of(a), day_of(b)
    out = Path(args.resume) if args.resume else Path(args.out or OUT / f"{args.month.replace(':', '_')}_{_time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    overrides = parse_set(args.set)
    if args.resume and (out / 'args.json').exists():
        old = json.loads((out / 'args.json').read_text(encoding='utf8'))
        overrides, args.train_every_h, args.warm, args.label = old['overrides'], old['train_every_h'], old['warm'], old['label']
        args.hold_limit_min, args.cap_min = old.get('hold_limit_min'), old.get('cap_min', args.cap_min)
        args.from_trainings = old.get('from_trainings')
    settings, limits = live_settings(home, overrides)
    places = args.real_places or int(limits.get('active_bots', 1))
    (out / 'args.json').write_text(json.dumps(dict(month=args.month, label=args.label, overrides=overrides,
                                                   train_every_h=args.train_every_h, warm=args.warm, real_places=places,
                                                   hold_limit_min=args.hold_limit_min, cap_min=args.cap_min,
                                                   from_trainings=args.from_trainings,
                                                   commit=commit_of()), ensure_ascii=False, indent=1), encoding='utf8')
    logf = (out / 'log.txt').open('a', encoding='utf8')

    def log(text):
        line = f"{_time.strftime('%d.%m %H:%M', _time.gmtime(_time.time() + PC_TZ))} {text}"
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    looks = journal_note(args.month)
    log(f"месяц {args.month}: {pc(start)} – {pc(end)}; этот месяц уже прогоняли {looks} раз; изменения: {overrides or 'нет'}")
    if args.month == 'control' and looks:
        log('контрольный месяц: каждый лишний взгляд на него делает его менее честным')
    sandbox(out, home)
    store = CutStore(home / 'bars')
    if args.variants:
        run_variants(args, home, out, store, start, end, places, log)
        return 0
    if args.from_trainings:            # the trainings of another run (they do not depend on how trades are held)
        src = Path(args.from_trainings)
        scalp.FOLDER = src / 'models'
        blocks = sorted(json.loads((src / 'blocks.json').read_text(encoding='utf8')), key=lambda b: b['t'])
        log(f'обучения взяты из {src}')
    else:
        step = int(args.train_every_h * 3600)
        times = [start - j * step for j in range(args.warm, 0, -1)] + list(range(start, end, step))
        blocks = train_all(times, store, settings, out, log)
    trade_and_report(out, home, blocks, store, settings, limits, start, end, args, overrides, places, log)
    return 0


if __name__ == '__main__':
    sys.exit(main())
