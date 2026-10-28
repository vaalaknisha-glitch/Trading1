"""Hourly training of the entry and exit AI.

Owner 26.10 (audit): no choice on one 6 h window, no 18 h old model, no 100 % shorts. Every hour:
- recipes (training window 7 / 14 / 30 days, and the time cost per hour held 0 / 0.05 / 0.15 %) are each trained twice:
  an evaluation model on decisions that end before the last `test_hours` (48 h), which then trades those hours in a
  portfolio like the bot's (at most 10 positions, one per coin, each held until its stop / break-even / 6 h);
  and the working model on everything with complete labels (up to now - 6 h);
- every working model of the previous hours is also scored on the decisions that came after it was trained (a true
  forward test, kept for `ledger_hours`); once the recipes have `ledger_min_hours` of it, they are compared on it;
- the best recipe trades with its fresh working model; another recipe replaces it only when clearly better;
- target: net result after costs minus the time cost, relative to the average coin at the same moment (same side and
  stop level), so the AI learns which coins are better rather than "the market fell, short everything".
Long variants (60 ... 360 days, python -m backend.vivaly.train --long) train a working model every 12 h and join the
comparison through the forward test. Exit AI: always on; its closing threshold is chosen on the first half of the test
trades and checked on the second half, then it is retrained on everything.

Run: python -m backend.vivaly.train   (the service starts it every hour, below normal priority)
     python -m backend.vivaly.train --long <days of history>
"""
import collections
import json
import os
import pickle
import shutil
import sys
import time
import numpy as np
from .bars import BarStore, fill, C
from .config import HOME, STOP_GRID_PCT, Settings
from . import features, labels, universe

MODELS = HOME / 'models'
RECIPE_MODELS = MODELS / 'recipes'
# Owner 27.10 (training audit): a fast recipe trades a model that learned up to the last minutes, but its trades are
# scored only 6 h later (stop / break-even), when the next hours' model has replaced it; the forward test scores the
# same recipe learned up to the end of a whole trade, kept in this subfolder.
SCORED = 'scored'
REPORT = HOME / 'training.json'
HISTORY = HOME / 'training_history.jsonl'
LEDGER = HOME / 'ledger.json'
LOCK = HOME / 'train.lock'
BUSY = 3                                    # exit code: another training holds the lock
EXTRA_ENTRY = ['side', 'stop_pct', 'stop_to_atr_5', 'stop_to_atr_60']
STATE = ['pos_unrealized', 'pos_best', 'pos_hours', 'pos_stop_pct', 'pos_to_stop', 'pos_be_on', 'pos_side']
NEEDED = ('m5_atr_14', 'm60_atr_14')       # entry_extra uses them
DROP = ('book_known', 'liq_known')          # "this row is from the last days" flags, never learned
MIN_FINITE = 0.5                            # a feature is used only when known on at least half of the training rows
# recipe: (tag, days, time cost % per hour held; None = settings.hold_cost_pct_per_h)
VARIANTS = (('d7', 7, None), ('d14', 14, None), ('d30', 30, None), ('d14_t0', 14, 0.0), ('d14_t15', 14, 0.15))
# Owner 26.10 (overnight review): the entry AI learns "better than the typical coin", so it also entered when every coin
# was expected to lose. A gated recipe uses the same entry model as its base recipe plus a second model of the plain
# net result after costs (no market subtracted), and enters only when that one also expects at least min_net_pct.
# Owner 27.10 (training audit): d14_g removed, 0 forward trades in 19 h; the mechanism stays for a new gated recipe.
GATED = {}
# Owner 26.10 (thread "Choose new AI models and training approaches"): three entry targets compete. 'rel' (the
# recipes above: better than the typical coin), 'goal' (plain net result after costs, held with stop / break-even up
# to goal_horizon_min) and 'fast' (+fast_take_pct net before the stop within fast_horizon_min, else closed at market).
# Recipes are compared on % of the deposit per day, since the targets trade at different frequencies and hold times.
TARGET_VARIANTS = (('goal_d14', 14, 0.0), ('goal_d30', 30, 0.0), ('fast_d14', 14, 0.0), ('fast_d30', 30, 0.0))
VARIANTS = VARIANTS + TARGET_VARIANTS
TARGETS = ('rel', 'goal', 'fast')
# owner 26.10: short names on the pages and in replies (numbered like he asked: "цель 1", ...)
TARGET_TITLE = {'rel': 'цель 1: лучше средней монеты', 'goal': 'цель 2: чистый плюс', 'fast': 'цель 3: +1 % быстро'}
MIN_TEST_TRADES = 20         # recipe choice: mean per trade counts only with this many trades on the 48 h test
MIN_FORWARD_TRADES = 30      # ... and on the forward test
BIAS_PRIOR = 50              # level_bias: a level's correction is shrunk as if it had this many more trades at 0
# Owner 26.10: also long history so the AI sees other market regimes: 60, 90 ... 360 days, each as soon as the
# background download reaches it; decisions every 15 min for the last 30 days and every 60 min before that (memory).
# Owner 27.10 (training audit): d150 ... d330 removed, 0 forward trades and most of the long run's hour.
LONG_VARIANTS = tuple((f'd{d}', d, None) for d in (60, 90, 120, 360))
# owner 27.10: the other entry targets learn from the long history too
LONG_VARIANTS += tuple((f'{t}_d{d}', d, 0.0) for t in ('goal', 'fast') for d in (90, 180, 360))
LONG = MODELS / 'long'
LONG_REPORT = HOME / 'training_long.json'
LONG_ROWS = 400_000          # at most this many decision rows per long variant (x2 sides) to fit in memory
# Exit AI is checked every EXIT_STEP minutes (owner 26.10: checked every minute it closed 193 of 199 paper trades
# after a median 6 minutes); it closes when it expects holding (minus the time cost) to lose more than a threshold.
# Owner 27.10: every minute during the first EXIT_FAST minutes of a trade (GRASS reached +2.2 % before the first
# 5-minute check and closed at -0.4 %; the trades last ~7 minutes now). Every 5 minutes after that keeps the training
# rows (features) within the hour. The thresholds are picked on these checks, so a too eager closer loses there.
EXIT_STEP = 5
EXIT_FAST = 30
# Exit AI loss functions that compete every hour (same trades, threshold picked on the first half of the test, the
# better value there wins, the second half is the reported check). huber (alpha 1) learns roughly the MEDIAN of
# "hold on": for scalping trades that is below zero even when the mean is not (most trades drift a little against,
# a few run far), so it closes winners early; l2 learns the MEAN, which is what the money follows.
EXIT_OBJECTIVES = ('l2', 'huber')
# Exit goals that compete every hour like the entry goals (owner 27.10): each answers "hold or close now" for its own
# horizon; minutes None = to the end of the trade (stop / break-even, at most exit_trade_min).
EXIT_GOALS = (('whole', None), ('h60', 60), ('h15', 15))
EXIT_GOAL_TITLES = {'rule': 'Без ИИ выхода (стоп и безубыток)', 'whole': 'Цель 1: до конца сделки', 'h60': 'Цель 2: ближайший час', 'h15': 'Цель 3: ближайшие 15 минут',
                    'trail_keep_profit': 'Цель 4: держать прибыль, трейлинг 1/1.5 ATR после плюса',
                    'trail_keep_entry': 'Цель 5: держать прибыль, трейлинг 1/1.5 ATR с входа',
                    'trail_run_profit': 'Цель 6: дать расти, трейлинг 2/3 ATR после плюса',
                    'trail_run_entry': 'Цель 7: дать расти, трейлинг 2/3 ATR с входа',
                    'trail_keep_profit_pct': 'Цель 8: держать прибыль, трейлинг 0.3/0.6 % после плюса',
                    'trail_keep_entry_pct': 'Цель 9: держать прибыль, трейлинг 0.3/0.6 % с входа',
                    'trail_run_profit_pct': 'Цель 10: дать расти, трейлинг 1/2 % после плюса',
                    'trail_run_entry_pct': 'Цель 11: дать расти, трейлинг 1/2 % с входа'}
# AI trailing stop goals (owner 27.10): every EXIT_STEP minutes the AI picks the trailing distance (in 15-minute ATRs of
# the coin) from the goal's menu, or closes now. "keep" = short trail (lock the profit in), "run" = long trail (let it
# grow); "profit" = the trailing stop never goes below break-even, "entry" = it may also cut a loser early. Step 2 (owner
# 27.10): they compete in the mean check like EXIT_GOALS; the winner moves the bot's stop (paper and real, engine.trail).
# Distances: 'atr' = 15-minute ATRs of the coin, 'pct' = % of price (owner 27.10: both compete).
TRAIL_GOALS = (('trail_keep_profit', True, (1.0, 1.5), 'atr'), ('trail_keep_entry', False, (1.0, 1.5), 'atr'),
               ('trail_run_profit', True, (2.0, 3.0), 'atr'), ('trail_run_entry', False, (2.0, 3.0), 'atr'),
               ('trail_keep_profit_pct', True, (0.3, 0.6), 'pct'), ('trail_keep_entry_pct', False, (0.3, 0.6), 'pct'),
               ('trail_run_profit_pct', True, (1.0, 2.0), 'pct'), ('trail_run_entry_pct', False, (1.0, 2.0), 'pct'))
TRAIL_ROWS = 60_000          # training checkpoints per trailing goal (each copied once per menu distance)
TRAIL_NAMES = {g for g, _, _, _ in TRAIL_GOALS}
# owner 27.10: the live exit goal = best MEAN CHECK (the half its threshold did not see) over this and the last
# EXIT_PICK_RUNS - 1 hourly trainings; the first half alone picked a goal that lost on the check (+1827 vs -5).
EXIT_PICK_RUNS = 6
RULE_GOAL = 'rule'           # no exit AI: stop and break-even only (competes in the mean check, audit P4)
EXIT_PICK_SHARE = 0.3        # exit_picks: share of a coin's candidate rows the exit AI learns on
EXIT_MIN_TEST_TRADES = 200   # fewer trades the bot would take in the test -> check on the entry AI's top scores
EXIT_MIN_ROWS = 2000         # checkpoints that end before the test, needed to compare the exit goals
EXIT_ROWS = 300_000          # about this many checkpoints of whole trades for the exit AI (memory / time)
EXIT_ROWS_PER_TRADE = 125    # checkpoints per trade (owner's data 26.10: ~98 every 5 minutes; +25 for the 1-minute
                             # first EXIT_FAST minutes), to pick the share of trades
EXIT_THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
MAX_POSITIONS = 10
KEEP_MODELS = 72             # champion folders kept (one per hour = 3 days); older ones are removed
STOP_FLOOR_CHECK = (0.0, 1.0, 1.5, 2.0, 3.0)   # evaluate_entry also reports the test with these stop floors (x ATR15)
REPLAY_ROUNDS = 12          # evaluate_entry with the exit AI: replay rounds of newly taken trades (see there)
# Owner 27.10: the entry AI learns on trades closed by the live exit AI (relabel_exit), not by the stop / break-even
# rule. It checks them every this many minutes: the dataset's decision rows, whose features are already computed.
EXIT_LABEL_STEP = 15
# Owner 27.10 17:50: all three entry goals learn on trades closed by the live exit AI; 'fast' trades are ordinary
# ones (trade_of), so its label is the net result of that trade minus the time cost, like 'goal' on the 6 h horizon
EXIT_LABEL_TARGETS = ('rel', 'goal', 'fast')
FEW_SLOTS = (1, 3)           # evaluate_entry also reports the portfolio with this many slots (real: 1 bot)
SIDE_LIMIT = 0.85            # side_check: one side above this share of the chosen recipe's test trades is flagged
LOAD_SHARE = 0.8             # owner 27.10: training may use about 80 % of the PC's cores (threads(), coin_map())
PARALLEL_MIN_COINS = 8       # coin_map: fewer coins run in this process (starting the processes costs seconds)
PARAMS = dict(objective='huber', alpha=1.0, learning_rate=0.05, num_leaves=31, min_data_in_leaf=200,
              feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1)


def threads():
    # owner 27.10: the PC had half its cores idle during training; he wants it loaded to about 80 % (LOAD_SHARE). The
    # trainer runs at below-normal priority (engine starts it so), so the live bot still gets the CPU first.
    # Inside a coin_map process: 1 (the processes already fill those cores)
    if _IN_POOL:
        return 1
    return max(1, int((os.cpu_count() or 2) * LOAD_SHARE))


_IN_POOL = False
_POOL = None
_CALLS = [0]
_SHARED = {}     # in a coin_map process: path of the last call's shared arguments -> those arguments


def _in_pool():
    global _IN_POOL
    _IN_POOL = True


def _call(fn, item, path):
    if path not in _SHARED:
        _SHARED.clear()
        with open(path, 'rb') as f:
            _SHARED[path] = pickle.load(f)
    return fn(item, *_SHARED[path])


def coin_map(fn, items, *shared):
    """[fn(item, *shared) for item in items], in order. Owner 27.10 (speed): the per-coin feature, label and replay
    work is Python / numpy on one core, so with many coins it runs in threads() processes. The processes are started
    once per training and kept (starting them costs seconds on Windows, and exit_replay runs many times); the shared
    arguments go to a temporary file that each process reads once per call. fn: a module-level function (it is sent
    to the processes by name)."""
    global _POOL
    items = list(items)
    if _IN_POOL or min(threads(), len(items)) < 2 or len(items) < PARALLEL_MIN_COINS:
        return [fn(item, *shared) for item in items]
    import tempfile
    from concurrent.futures import ProcessPoolExecutor
    if _POOL is None:
        _POOL = ProcessPoolExecutor(threads(), initializer=_in_pool)
    _CALLS[0] += 1
    fd, path = tempfile.mkstemp(suffix='.pkl', prefix=f'vivaly_shared_{os.getpid()}_{_CALLS[0]}_')
    try:
        with os.fdopen(fd, 'wb') as f:
            pickle.dump(shared, f, protocol=pickle.HIGHEST_PROTOCOL)
        return list(_POOL.map(_call, [fn] * len(items), items, [path] * len(items)))
    finally:
        os.remove(path)


def target_of(tag):
    """Entry target of a recipe tag: 'goal_d14' -> 'goal', 'fast_d30' -> 'fast', everything else 'rel'."""
    head = str(tag or '').split('_')[0]
    return head if head in TARGETS else 'rel'


def horizon_min(target, settings):
    """Minutes a decision needs after it before its label of this target is complete."""
    return {'goal': settings.goal_horizon_min, 'fast': settings.fast_horizon_min}.get(target, settings.label_horizon_min)


def trade_of(target):
    """Which trades score a target's entries: 'fast' is only what the entry AI learns (owner 26.10: price should go
    +1 % our way within 15 min); its trades are ordinary ones like the bot trades them (stop, break-even, exit AI), so
    they are scored with the 'rel' trade labels. 'goal' trades are held to its longer horizon."""
    return 'rel' if target == 'fast' else target


def scored_horizon_min(target, settings):
    """Minutes after a decision until both its training label and its scored trade are complete."""
    return max(horizon_min(target, settings), horizon_min(trade_of(target), settings))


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


def columns(names, wanted):
    """Positions of the model's features among the computed ones, None when one is missing."""
    pos = {n: i for i, n in enumerate(names)}
    if any(n not in pos for n in wanted):
        return None
    return [pos[n] for n in wanted]


def entry_predict(booster, model_names, names, matrix):
    """Predicted value (markets x 16, side-major) of an entry model whose meta names are model_names (its features +
    EXTRA_ENTRY); names / matrix: all computed features. None when the model needs a feature that is not computed."""
    base = list(model_names[:-len(EXTRA_ENTRY)])
    cols = columns(names, base)
    if cols is None:
        return None
    if not len(matrix):
        return np.empty((0, 2 * len(STOP_GRID_PCT)))
    return booster.predict(candidates(base, matrix[:, cols]), num_threads=threads()).reshape(len(matrix), -1)


def select(names, matrix, rng, sample=50_000):
    """Features used by one model: known on at least MIN_FINITE of its training rows (the archive history has no
    order book, premium or liquidations), without the DROP flags."""
    if len(matrix) > sample:
        matrix = matrix[np.sort(rng.choice(len(matrix), size=sample, replace=False))]
    share = np.isfinite(matrix).mean(0) if len(matrix) else np.zeros(len(names))
    return [n for n, s in zip(names, share) if n not in DROP and (s >= MIN_FINITE or n in NEEDED)]


def group_median(groups, values, min_count=10):
    """Median over the rows with the same group (decision time) per column, NaN-aware; NaN with fewer than min_count.
    The median, not the mean: a few coins that pump 30 % lift the mean of every long, so the typical coin would look
    "worse than the market" as a long and the AI shorted everything (26.10 check on the owner's data)."""
    order = np.argsort(groups, kind='stable')
    g = groups[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    ends = np.r_[starts[1:], len(g)]
    v = values[order].astype(np.float64)
    out = np.full_like(v, np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for a, b in zip(starts, ends):
                block = v[a:b]
                m = np.nanmedian(block, axis=0)
                m[np.isfinite(block).sum(0) < min_count] = np.nan
                out[a:b] = m
    res = np.empty_like(out)
    res[order] = out
    return res.astype(np.float32)


def group_mean(groups, values, min_count=10):
    """Mean over the rows with the same group (decision time) per column, NaN-aware; NaN with fewer than min_count."""
    order = np.argsort(groups, kind='stable')
    g = groups[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    v = values[order].astype(np.float64)
    ok = np.isfinite(v)
    sums = np.add.reduceat(np.where(ok, v, 0.0), starts, axis=0)
    counts = np.add.reduceat(ok.astype(np.int64), starts, axis=0)
    with np.errstate(all='ignore'):
        mean = np.where(counts >= min_count, sums / counts, np.nan)
    sizes = np.diff(np.r_[starts, len(g)])
    out = np.empty_like(v)
    out[order] = np.repeat(mean, sizes, axis=0)
    return out.astype(np.float32)


def target_labels(targets, settings, t, x, at, raw):
    """{target: (labels, minutes held)} of the extra targets for the rows `at` (x: filled minutes)."""
    out = {}
    for tg in targets:
        if tg == 'goal':
            s = settings.model_copy(update=dict(label_horizon_min=settings.goal_horizon_min))
            out[tg] = labels.entry_labels(t, x, at, STOP_GRID_PCT, s, raw)
        elif tg == 'fast':
            out[tg] = labels.fast_labels(t, x, at, STOP_GRID_PCT, settings, raw)
    return out


def chunked(targets, ref, t, raw, at, settings, chunk_days):
    """Long history: features and labels month by month (each with its warm-up before and label horizon after),
    so memory does not grow with the length of the history."""
    longest = max([settings.label_horizon_min] + [horizon_min(tg, settings) for tg in targets])
    warm, after = settings.history_days * 1440, longest + 2
    parts, labs, helds, names = [], {'LONG': [], 'SHORT': []}, {'LONG': [], 'SHORT': []}, None
    extra = {tg: ({'LONG': [], 'SHORT': []}, {'LONG': [], 'SHORT': []}) for tg in targets}
    for seg in np.split(at, np.flatnonzero(np.diff(at // (chunk_days * 1440))) + 1):
        lo, hi = max(0, int(seg[0]) - warm), min(len(t), int(seg[-1]) + after)
        part = [r[lo:hi] if r is not None else None for r in (ref['btc'], ref['eth'])]
        names, m = features.compute(t[lo:hi], raw[lo:hi], seg - lo, *part)
        xf = fill(raw[lo:hi])
        lab, held = labels.entry_labels(t[lo:hi], xf, seg - lo, STOP_GRID_PCT, settings, raw[lo:hi])
        parts.append(m)
        for k in labs:
            labs[k].append(lab[k])
            helds[k].append(held[k])
        for tg, (tl, th) in target_labels(targets, settings, t[lo:hi], xf, seg - lo, raw[lo:hi]).items():
            for k in tl:
                extra[tg][0][k].append(tl[k])
                extra[tg][1][k].append(th[k])
    return (names, np.vstack(parts), {k: np.vstack(v) for k, v in labs.items()},
            {k: np.vstack(v) for k, v in helds.items()},
            {tg: ({k: np.vstack(v) for k, v in a.items()}, {k: np.vstack(v) for k, v in b.items()})
             for tg, (a, b) in extra.items()})


def coin_rows(item, store, span, start, end, settings, every_min, sparse_before, sparse_min, chunk_days, ref, targets):
    """One coin of a Dataset (run by coin_map): (symbol, decision minutes, decision times, feature names, features,
    labels, minutes held, extra targets' labels) or None when it has no decision rows. item: (symbol, days it was in
    the list or None)."""
    sym, member_days = item
    t, raw = store.load(sym, *span)
    if not len(t) or np.isfinite(raw[:, C['close']]).sum() < 1440 * 3:
        return None
    step = np.where(t < sparse_before, sparse_min, every_min) if sparse_before else every_min
    at = np.flatnonzero((t >= start) & (t < end) & ((t + 60) % (step * 60) == 0) & np.isfinite(raw[:, C['close']]))
    at = at[at >= 1440]
    if member_days is not None:      # only the days the coin was in the list (no survivors-only training)
        days = np.fromiter(member_days, np.int64)
        at = at[np.isin((t[at] + 60) // 86400, days)]
    if not len(at):
        return None
    if end - start <= 60 * 86400:
        names, m = features.compute(t, raw, at, ref['btc'], ref['eth'])
        xf = fill(raw)
        lab, held = labels.entry_labels(t, xf, at, STOP_GRID_PCT, settings, raw)
        extra = target_labels(targets, settings, t, xf, at, raw)
    else:
        names, m, lab, held, extra = chunked(targets, ref, t, raw, at, settings, chunk_days)
    return sym, at, t[at] + 60, names, m, lab, held, extra


class Dataset:
    """Feature rows at decision times for all coins, with labels (net % after costs, minutes held) for every side and
    stop level and the average of all coins at the same moment.
    targets: the entry targets to label besides 'rel' (the stop / break-even labels of label_horizon_min, which the
    median-relative target and the exit AI use): 'goal' (the same with goal_horizon_min) and 'fast' (labels.fast_labels).
    """

    def __init__(self, store, symbols, start, end, settings, every_min=15, sparse_before=None, sparse_min=60,
                 chunk_days=30, members=None, targets=('rel',)):
        self.names, self.rows, self.times, self.symbols = None, [], [], []
        self.labels, self.held = {'LONG': [], 'SHORT': []}, {'LONG': [], 'SHORT': []}
        self.targets = tuple(t for t in targets if t != 'rel')
        self.tlabels = {t: {'LONG': [], 'SHORT': []} for t in self.targets}
        self.theld = {t: {'LONG': [], 'SHORT': []} for t in self.targets}
        self.x_parts = []
        self.xlab = {}          # target -> {side: (level, result %, minutes)} from relabel_exit (owner 27.10)
        self.test_exit = None   # exit AI that did not see the 48 h test (exit_labels)
        self.settings = settings
        warm = settings.history_days * 86400
        ref = self.ref = {}
        longest = max([settings.label_horizon_min] + [horizon_min(t, settings) for t in self.targets])
        self.store, self.span = store, (start - warm, end + longest * 60 + 60)
        for tag, sym in (('btc', 'BTCUSDT'), ('eth', 'ETHUSDT')):
            t, x = store.load(sym, *self.span)
            ref[tag] = fill(x)[:, C['close']] if len(x) and np.isfinite(x[:, C['close']]).any() else None
        items = [(sym, None if members is None else tuple(members.get(sym, ()))) for sym in symbols]
        for got in coin_map(coin_rows, items, store, self.span, start, end, settings, every_min, sparse_before,
                            sparse_min, chunk_days, ref, self.targets):
            if got is None:
                continue
            sym, at, tt, names, m, lab, held, extra = got
            self.names = names
            self.rows.append(m)
            self.times.append(tt)
            self.symbols.extend([sym] * len(at))
            for s in lab:
                self.labels[s].append(lab[s].astype(np.float32))
                self.held[s].append(np.clip(held[s], -1, 32000).astype(np.int16))
            for tg, (tl, th) in extra.items():
                for s in tl:
                    self.tlabels[tg][s].append(tl[s].astype(np.float32))
                    self.theld[tg][s].append(np.clip(th[s], -1, 32000).astype(np.int16))
            self.x_parts.append((sym, at, sum(len(r) for r in self.rows) - len(at)))
        if self.rows:
            self.matrix = np.vstack(self.rows)
            self.time = np.concatenate(self.times)
            self.names, self.matrix = features.cross_section(self.names, self.matrix, self.time)
            self.labels = {s: np.vstack(v) for s, v in self.labels.items()}
            self.held = {s: np.vstack(v) for s, v in self.held.items()}
            self.tlabels = {t: {s: np.vstack(v) for s, v in d.items()} for t, d in self.tlabels.items()}
            self.theld = {t: {s: np.vstack(v) for s, v in d.items()} for t, d in self.theld.items()}
            hours = {s: np.where(self.held[s] >= 0, self.held[s], np.nan).astype(np.float32) / 60 for s in self.held}
            self.market = {s: group_median(self.time, self.labels[s]) for s in self.labels}
            self.market_hours = {s: group_median(self.time, hours[s]) for s in self.labels}
        else:
            self.matrix, self.time = np.empty((0, 0), np.float32), np.empty(0)
        self.symbol = np.array(self.symbols)
        self.rows = self.times = None

    def target_labels(self, t, x, at, raw):
        return target_labels(self.targets, self.settings, t, x, at, raw)

    def lab(self, target='rel'):
        """(labels, minutes held) of an entry target: side -> (rows x stop levels)."""
        if target in (None, 'rel'):
            return self.labels, self.held
        return self.tlabels[target], self.theld[target]

    def chunked(self, t, raw, at, settings, chunk_days):
        return chunked(self.targets, self.ref, t, raw, at, settings, chunk_days)

    def load(self, sym):
        t, raw = self.store.load(sym, *self.span)
        return t, raw

    def target(self, side, idx, level, lam, absolute=False, target='rel'):
        """Training target: (net - time cost) of this coin minus the same for the typical (median) coin at that moment,
        minus the round-trip cost (a typical coin is worth "only the costs"). absolute: the plain net result minus the
        time cost (the gate model of a GATED recipe). target 'goal' / 'fast': that target's plain net result minus the
        time cost (owner 26.10: no typical coin subtracted)."""
        lv = (idx, level)
        got = None if absolute else self.xlab.get(target or 'rel')
        if got is not None:
            # the trade closed by the live exit AI (relabel_exit, owner 27.10) at the level relabel_exit drew
            _, res, mins = got[side]
            held = mins[idx].astype(np.float64)
            own = res[idx] - lam * np.where(held >= 0, held, np.nan) / 60
            if target not in (None, 'rel'):
                return own
            market = group_median(self.time[idx], own[:, None])[:, 0]
            return own - market - self.settings.round_trip_cost() * 100
        if target not in (None, 'rel'):
            labs, helds = self.lab(target)
            held = helds[side][lv].astype(np.float64)
            return labs[side][lv] - lam * np.where(held >= 0, held, np.nan) / 60
        held = self.held[side][lv].astype(np.float64)
        own = self.labels[side][lv] - lam * np.where(held >= 0, held, np.nan) / 60
        if absolute:
            return own
        market = self.market[side][lv] - lam * self.market_hours[side][lv]
        return own - market - self.settings.round_trip_cost() * 100

    def entry_training(self, mask, rng, lam, limit=None, absolute=False, target='rel'):
        """One random stop level per (row, side): the level is an input, so the model learns all levels.
        Returns (X, y, feature names of X)."""
        idx = np.flatnonzero(mask)
        if limit and len(idx) > limit:
            idx = np.sort(rng.choice(idx, size=limit, replace=False))
        use = select(self.names, self.matrix[idx], rng)
        cols = columns(self.names, use)
        parts, ys = [], []
        got = None if absolute else self.xlab.get(target or 'rel')
        for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
            lv = rng.integers(0, len(STOP_GRID_PCT), size=len(idx)) if got is None else got[side][0][idx]
            y = self.target(side, idx, lv, lam, absolute, target)
            ok = np.isfinite(y)
            base = self.matrix[idx[ok]][:, cols]
            stops = np.asarray(STOP_GRID_PCT)[lv[ok]]
            parts.append(np.hstack([base, entry_extra(use, base, np.full(ok.sum(), sign), stops)]))
            ys.append(y[ok])
        if not parts or not sum(len(v) for v in ys):
            return np.empty((0, len(use) + len(EXTRA_ENTRY)), np.float32), np.empty(0), use + EXTRA_ENTRY
        return np.vstack(parts), np.clip(np.concatenate(ys), -10, 10), use + EXTRA_ENTRY


def train_entry(X, y, names, rounds=300):
    import lightgbm as lgb
    ds = lgb.Dataset(X, y, feature_name=[n for n in names], free_raw_data=True)
    return lgb.train({**PARAMS, 'num_threads': threads()}, ds, num_boost_round=rounds)


def stop_floor(names, matrix, k):
    """(markets x levels) True where the stop level is at least k 15-minute ATRs of the coin (owner 26.10: no stop
    inside the coin's ordinary noise). Unknown ATR or k = 0: every level allowed."""
    ok = np.ones((len(matrix), len(STOP_GRID_PCT)), bool)
    if not k or 'm15_atr_14' not in names:
        return ok
    atr = matrix[:, names.index('m15_atr_14')].astype(np.float64)
    with np.errstate(invalid='ignore'):
        return ok & ~(np.asarray(STOP_GRID_PCT)[None, :] / 100 < k * atr[:, None])


def choose(pred, settings, stop_ok=None, gate=None):
    """pred: (markets x 16) predicted value for side-major (LONG levels, SHORT levels). Best allowed choice per market.
    stop_ok: allowed stop levels, (levels,) for all markets or (markets x levels).
    gate: the same shape, predicted plain net result (GATED recipes): choices below settings.min_net_pct are not allowed."""
    p = pred.copy()
    if stop_ok is not None:
        ok = np.broadcast_to(np.asarray(stop_ok, bool), (len(p), len(STOP_GRID_PCT)))
        p[~np.hstack([ok, ok])] = -np.inf
    if gate is not None:
        p[~(gate >= settings.min_net_pct)] = -np.inf
    best = p.argmax(1)
    value = p[np.arange(len(p)), best]
    side = np.where(best < len(STOP_GRID_PCT), 1, -1)
    level = best % len(STOP_GRID_PCT)
    return side, level, value, value >= settings.min_edge_pct


def portfolio(times, symbols, value, take, result, held, slots=MAX_POSITIONS, side=None, lam=0.0, carry=None,
              picked_out=None, pause=None):
    """Trade the rows like the bot: decisions in time order, best value first, at most `slots` open positions and one
    per coin, each open until its exit (minutes held). Returns the summary (results in % of notional after costs).
    carry: {'ends': [...], 'busy': {symbol: end}} positions still open from the previous stretch of hours (forward
    ledger: without it every hourly piece started empty and refilled all slots, 26.10 ~1300 %/day); updated in place.
    picked_out: a list that receives the positions (in the given rows) of the trades taken.
    pause: seconds the coin stays blocked after a trade ends (owner 27.10: 15 min after any closed paper trade)."""
    ok = take & np.isfinite(result) & (held > 0)
    idx = np.flatnonzero(ok)
    idx = idx[np.lexsort((-value[idx], times[idx]))]
    busy, ends, picked = {}, [], []
    if carry is not None:
        busy, ends = carry.setdefault('busy', {}), carry.setdefault('ends', [])
    for i in idx:
        t = times[i]
        ends = [e for e in ends if e > t]
        if len(ends) >= slots or busy.get(symbols[i], 0) > t:
            continue
        end = t + held[i] * 60
        ends.append(end)
        busy[symbols[i]] = end + (pause or 0.0)
        picked.append(i)
    if carry is not None:
        last = float(times[idx].max()) if len(idx) else 0.0
        carry['ends'] = [float(e) for e in ends if e > last]
        carry['busy'] = {str(k): float(v) for k, v in busy.items() if v > last}
    picked = np.asarray(picked, dtype=np.int64)
    if picked_out is not None:
        picked_out.extend(int(i) for i in picked)
    out = dict(total=0.0, trades=0, mean=None, win=None, hours=None, long=0, short=0, long_total=0.0, short_total=0.0,
               value=0.0)
    if not len(picked):
        return out
    r, h = result[picked], held[picked] / 60
    out.update(total=round(float(r.sum()), 3), trades=int(len(picked)), mean=round(float(r.mean()), 4),
               win=round(float((r > 0).mean()), 3), hours=round(float(h.mean()), 2),
               value=round(float((r - lam * h).sum()), 3))
    if side is not None:
        s = side[picked]
        out.update(long=int((s > 0).sum()), short=int((s < 0).sum()), long_total=round(float(r[s > 0].sum()), 3),
                   short_total=round(float(r[s < 0].sum()), 3))
    return out


def predictions(model, model_names, data, idx, gate=None, bias=None):
    """(entry predictions corrected by bias, gate predictions or None); (None, None) when a model needs other features.
    gate: (booster, names) of a GATED recipe; bias: level_bias of the model (16 values subtracted)."""
    pred = entry_predict(model, model_names, data.names, data.matrix[idx])
    if pred is None:
        return None, None
    if bias is not None:
        pred = pred - np.asarray(bias, dtype=np.float64)
    gp = None
    if gate is not None:
        gp = entry_predict(gate[0], gate[1], data.names, data.matrix[idx])
        if gp is None:
            return None, None
    return pred, gp


def level_bias(model, model_names, data, mask, settings, lam, gate=None, prior=BIAS_PRIOR, target='rel'):
    """Owner 26.10 (overnight review, option A): the AI takes the best of 16 estimates (side x stop level), so the
    winner is too optimistic, most of all where the estimate is noisy (tight stops: 25 of 30 paper trades took 1.3 %,
    14 were stopped in ~12 min). Per choice: how much the estimate of the choices it took exceeded their real target
    on the test, shrunk towards 0 by `prior` trades, never negative. The working model subtracts it before choosing."""
    idx = np.flatnonzero(mask)
    out = [0.0] * (2 * len(STOP_GRID_PCT))
    if model is None or not len(idx):
        return out
    pred, gp = predictions(model, model_names, data, idx, gate)
    if pred is None:
        return out
    floor = stop_floor(data.names, data.matrix[idx], settings.stop_floor_atr15)
    side, level, value, take = choose(pred, settings, floor, gate=gp)
    k = np.where(side == 1, level, level + len(STOP_GRID_PCT))
    for j in range(len(out)):
        sel = take & (k == j)
        if not sel.any():
            continue
        s_name = 'LONG' if j < len(STOP_GRID_PCT) else 'SHORT'
        real = data.target(s_name, idx[sel], np.full(sel.sum(), j % len(STOP_GRID_PCT)), lam, target=target)
        diff = pred[sel, j] - real
        diff = diff[np.isfinite(diff)]
        if len(diff):
            out[j] = round(max(0.0, float(diff.sum()) / (len(diff) + prior)), 4)
    return out


def exit_replay(data, rows, side, level, exit_ai, settings, target='rel'):
    """Result (% after costs) and minutes held of the entries at data rows `rows` when the exit AI closes them like the
    bot: checked every EXIT_STEP minutes, closed at the first check where it expects holding on to lose more than its
    threshold, else the stop / break-even label. Paths up to the entry label horizon (like the labels). Closed by the
    AI: result at that minute's close minus fees, slippage and half the spread at entry (funding left out, small over
    such holds).
    exit_ai: (booster, names, threshold[, trail]); trail = the champion's exit_trail (a trailing goal): every
    EXIT_STEP minutes the AI closes when its best hold value is below -threshold, else sets the trailing distance of
    its best value (like engine.trail_decision / trail_level and train.trail_check; the state features use the rule
    stop, like in training)."""
    booster, names, threshold, trail = (tuple(exit_ai) + (None,))[:4]
    labs, helds = data.lab(target)
    res = np.where(side == 1, labs['LONG'][rows, level], labs['SHORT'][rows, level]).astype(np.float64)
    held = np.where(side == 1, helds['LONG'][rows, level], helds['SHORT'][rows, level]).astype(np.float64)
    hz = settings.model_copy(update=dict(exit_trade_min=horizon_min(target, settings)))
    where = {}
    for sym, at, offset in data.x_parts:
        where[sym] = (at, offset)
    sym_of = data.symbol[rows]
    items = []
    for sym in np.unique(sym_of):
        sel = np.flatnonzero((sym_of == sym) & np.isfinite(res) & (held > 0))
        if not len(sel):
            continue
        at, offset = where[sym]
        items.append((sym, sel, (at[rows[sel] - offset], side[sel].astype(float), np.asarray(STOP_GRID_PCT)[level[sel]])))
    # each coin played in coin_map processes (owner 27.10, speed)
    for (sym, sel, _), got in zip(items, coin_map(coin_replay, items, data.store, data.span, data.ref, booster, names,
                                                  threshold, trail, hz, settings)):
        if got is not None:
            k, r, h = got
            res[sel[k]], held[sel[k]] = r, h
    return res, held


def coin_replay(item, store, span, ref, booster, names, threshold, trail, hz, settings):
    """One coin of exit_replay (run by coin_map): (positions in the coin's trades the exit AI changed, their result %
    after costs, minutes held), or None. item: (symbol, rows of exit_replay, (entry minute, side, stop %))."""
    sym, sel, trades = item
    cost = settings.round_trip_cost() * 100
    minute = trades[0]
    t, raw = store.load(sym, *span)
    x = fill(raw)
    p, st, tid, now, _, mins = labels.exit_paths(t, x, trades, hz, step=EXIT_STEP, fast=EXIT_FAST)
    if not len(p):
        return None
    fnames, m = features.compute(t, raw, p, ref['btc'], ref['eth'])
    if trail:
        cols = columns(fnames + STATE + ['trail_distance'], names)
        if cols is None:
            return None
        spread = np.nan_to_num(raw[minute, C['spread_bps']], nan=2.0) / 100
        r, h = trail_replay(booster, cols, np.hstack([m, st]), fnames, tid, mins, trail, threshold,
                            labels.trade_windows(x, trades, hz), trades[2] / 100, settings)
        ok = np.flatnonzero(np.isfinite(r))
        return ok, r[ok] * 100 - cost - spread[ok] / 2, h[ok]
    cols = columns(fnames + STATE, names)
    if cols is None:
        return None
    pred = booster.predict(np.hstack([m, st])[:, cols], num_threads=threads())
    flag = np.flatnonzero(pred < -threshold)
    if not len(flag):
        return None
    first, pos = np.unique(tid[flag], return_index=True)
    k = flag[pos]
    spread = np.nan_to_num(raw[minute[first], C['spread_bps']], nan=2.0) / 100
    return first, now[k] - cost - spread / 2, st[k, STATE.index('pos_hours')] * 60


def trail_replay(booster, cols, X, fnames, tid, mins, trail, threshold, win, pct, settings):
    """Trades played with a trailing exit AI (exit_replay): X the checkpoint rows (features + STATE) of exit_paths,
    every EXIT_STEP minutes while the rule trade is open; win their minute paths (labels.trade_windows), pct the stop
    (fraction). Returns (result fraction before costs, minutes held) per trade."""
    mults = np.asarray(trail['mults'], np.float64)
    pred = np.column_stack([booster.predict(np.hstack([X, np.full((len(X), 1), m, np.float32)])[:, cols],
                                            num_threads=threads()) for m in mults]) if len(X) else np.empty((0, len(mults)))
    if trail.get('unit') == 'pct':
        scale = np.full(len(X), 0.01)
    else:
        scale = row_atr(fnames, X)
    first = np.full(len(win), -1, np.int64)
    seen, at = np.unique(tid, return_index=True)
    first[seen] = at
    best_val, best_i = (pred.max(1), pred.argmax(1)) if len(X) else (np.empty(0), np.empty(0, np.int64))

    def decide(live, m):
        ok = (first[live] >= 0) & (m < mins[live])
        r = np.where(ok, first[live] + labels.checkpoint_index(m, EXIT_STEP, EXIT_FAST), 0)
        close = ok & (best_val[r] < -threshold)
        return close, np.where(ok, mults[best_i[r]] * scale[r], np.nan)

    n = np.arange(len(win))
    return labels.trail_sim(win, n, np.zeros(len(n), np.int64), np.full(len(n), -np.inf), -pct,
                            pct * settings.be_at_r, settings.round_trip_cost(), np.inf, bool(trail.get('after_profit')),
                            decide, EXIT_STEP, EXIT_FAST)


def exit_ai_of(champ, info, settings):
    """(booster, names, threshold, trail) of the champion's exit AI, None when it has none (stop / break-even only)."""
    if not champ or champ[1] is None or not champ[2].get('exit_names'):
        return None
    return (champ[1], champ[2]['exit_names'],
            float(first_set(info.get('exit_threshold'), champ[2].get('exit_threshold'), settings.exit_margin_pct)),
            champ[2].get('exit_trail'))


def relabel_exit(data, exit_ai, settings, target, rng, upto, lo=-np.inf, hi=np.inf, out=None):
    """Owner 27.10: the entry AI learns on trades closed the way the bot closes them, by the live exit AI (whichever
    exit goal won; a trailing goal moves the stop), not by the stop / break-even rule. For every row whose trade
    ends before `upto` and both sides: one random stop level (the level is an input of the entry model), the trade
    played with that exit AI, checked every EXIT_LABEL_STEP minutes on the coin's next decision rows (features
    already computed; the state features use the rule stop, like in training). Result after fees, slippage and half
    the spread (funding left out). Returns {side: (level per row, result % per row (NaN = not relabelled),
    minutes held)} or None when the exit AI's features are not in the data. lo, hi: only rows with lo <= time < hi
    (filled into `out`, the result of an earlier call on other rows: same levels).
    Coins are played in coin_map processes (owner 27.10, speed); they read the feature rows from a temporary copy of
    the matrix on disk (memory-mapped) instead of each getting their own copy."""
    booster, enames, threshold, trail = (tuple(exit_ai) + (None,))[:4]
    hz = settings.model_copy(update=dict(exit_trade_min=horizon_min(trade_of(target), settings)))
    cols = columns(data.names + STATE + (['trail_distance'] if trail else []), enames)
    if cols is None or not len(data.time):
        return None
    n = len(data.time)
    atr = row_atr(data.names, data.matrix) if trail and trail.get('unit') != 'pct' else None
    if out is None:
        out = {side: (rng.integers(0, len(STOP_GRID_PCT), size=n), np.full(n, np.nan, np.float32),
                      np.full(n, -1, np.int32)) for side in ('LONG', 'SHORT')}
    rule_labs = data.lab(trade_of(target))[0]
    items = []
    for sym, at, off in data.x_parts:
        tt = data.time[off:off + len(at)]
        j = np.flatnonzero((tt + hz.exit_trade_min * 60 <= upto) & (tt >= lo) & (tt < hi))
        if not len(j):
            continue
        lv = {side: out[side][0][off + j] for side in out}
        ok = {side: np.isfinite(rule_labs[side][off + j, lv[side]]) for side in out}
        items.append((sym, at, off, j, lv, ok, None if atr is None else atr[off:off + len(at)]))
    if not items:
        return out
    parallel = min(threads(), len(items)) >= 2 and len(items) >= PARALLEL_MIN_COINS
    matrix, path = data.matrix, None
    if parallel:
        import tempfile
        fd, path = tempfile.mkstemp(suffix='.npy', prefix='vivaly_relabel_')
        os.close(fd)
        np.save(path, data.matrix)
        matrix = path
    try:
        got = coin_map(relabel_coin, items, matrix, booster, cols, threshold, trail, hz, settings, data.store,
                       data.span)
    finally:
        if path:
            os.remove(path)
    for (sym, at, off, j, *_), played in zip(items, got):
        for side, (r, mins) in played.items():
            out[side][1][off + j] = r
            out[side][2][off + j] = mins
    return out


def relabel_coin(item, matrix, booster, cols, threshold, trail, hz, settings, store, span):
    """One coin of relabel_exit (run by coin_map): {side: (result % per row j (NaN = not relabelled), minutes held)}.
    matrix: the Dataset's feature rows, or the path of their copy on disk."""
    sym, at, off, j, lv, rule_ok, atr = item
    if isinstance(matrix, str):
        matrix = np.load(matrix, mmap_mode='r')
    rows = matrix[off:off + len(at)]
    step, cost = EXIT_LABEL_STEP, settings.round_trip_cost()
    mults = np.asarray(trail['mults'], np.float64) if trail else None
    t, raw = store.load(sym, *span)
    x = fill(raw)
    spread = np.nan_to_num(raw[at[j], C['spread_bps']], nan=2.0) / 1e4
    played = {}
    for side, sign in (('LONG', 1.0), ('SHORT', -1.0)):
        pct = np.asarray(STOP_GRID_PCT)[lv[side]] / 100
        win = labels.trade_windows(x, (at[j], np.full(len(j), sign)), hz)
        best_acc = np.fmax.accumulate(np.nan_to_num(win[:, :, 0], nan=-np.inf), axis=1)

        def decide(live, m):
            want = at[j[live]] + m
            jj = np.minimum(np.searchsorted(at, want), len(at) - 1)
            ok = at[jj] == want                       # the coin's decision row m minutes later
            cur = win[live, m - 1, 2].astype(np.float64)
            ok &= np.isfinite(cur)
            cur = np.nan_to_num(cur)
            best = best_acc[live, m - 1].astype(np.float64)
            p_ = pct[live]
            be_on = best >= p_ * settings.be_at_r
            stop = np.where(be_on, cost, -p_)          # rule stop, fraction in the trade's direction
            to_stop = sign * ((1 + sign * cur) / (1 + sign * stop) - 1) * 100
            state = np.column_stack([cur * 100, best * 100, np.full(len(live), m / 60), p_ * 100, to_stop,
                                     be_on, np.full(len(live), sign)]).astype(np.float32)
            X = np.hstack([np.asarray(rows[jj]), state])
            if trail:
                pred = np.column_stack([booster.predict(np.hstack([X, np.full((len(X), 1), mm, np.float32)])[:, cols],
                                                        num_threads=threads()) for mm in mults])
                value, pick_ = pred.max(1), pred.argmax(1)
                scale = np.full(len(live), 0.01) if atr is None else atr[jj]
                close = ok & (value < -threshold)
                return close, np.where(ok & ~close, mults[pick_] * scale, np.nan)
            value = booster.predict(X[:, cols], num_threads=threads())
            return ok & (value < -threshold), np.full(len(live), np.nan)

        r, mins = labels.trail_sim(win, np.arange(len(j)), np.zeros(len(j), np.int64), np.full(len(j), -np.inf),
                                   -pct, pct * settings.be_at_r, cost, np.inf,
                                   bool(trail and trail.get('after_profit')), decide, step)
        good = rule_ok[side] & np.isfinite(win[:, -1, 2])
        played[side] = (np.where(good, (r - cost - spread / 2) * 100, np.nan), np.where(good, mins, -1))
    return played


def unseen_exit(data, champ, settings, rng, lo, hi, end_data):
    """The champion's exit goal (same goal, loss, threshold and trailing menu) trained again only on trades that start
    at lo or later and end before hi, picked like in the hourly run (the champion's entry AI, mode 'learn'). The
    entry labels of other hours are played with it, so the exit AI never closes a trade it learned on (owner 27.10:
    the live exit AI saw these hours and closed them too well). None when there are too few trades."""
    meta = champ[2]
    goal, trail = meta.get('exit_goal'), meta.get('exit_trail')
    lam = meta.get('lam')
    lam = settings.hold_cost_pct_per_h if lam is None else lam
    mask = (data.time >= lo) & (data.time + settings.exit_trade_min * 60 <= min(hi, end_data))
    picked = int(EXIT_PICK_SHARE * mask.sum())
    share = min(1.0, EXIT_ROWS / 2 / max(1, picked * EXIT_ROWS_PER_TRADE))
    wins = []
    ex = exit_test(data, champ[0], meta.get('names'), mask, settings, rng, share, wins, mode='learn')
    if not ex[0]:
        return None
    names, parts = exit_matrix(data, ex[0], ex[1])
    X = np.vstack(parts)
    del parts
    if len(X) < EXIT_MIN_ROWS:
        return None
    use = select(names, X, rng)
    use = [n for n in use if n not in STATE] + STATE
    cols = columns(names, use)
    threshold = float(first_set(meta.get('exit_threshold'), settings.exit_margin_pct))
    if trail:
        spec = next(t for t in TRAIL_GOALS if t[0] == trail['goal'])
        model = trail_fit(X, names, cols, use, trail_rows(np.ones(len(X), bool), rng), np.concatenate(wins), ex,
                          spec, settings, lam)
        return model, use + ['trail_distance'], threshold, trail
    horizon = dict(EXIT_GOALS).get(goal)
    y = np.clip(exit_targets(ex, lam, horizon), -10, 10)
    objective = meta.get('exit_objective') if meta.get('exit_objective') in EXIT_OBJECTIVES else EXIT_OBJECTIVES[0]
    return train_exit(X[:, cols], y, use, objective), use, threshold, None


def exit_labels(data, champ, champ_exit, settings, rng, upto, test_start=None):
    """Owner 27.10: entry recipes learn on trades closed by the live exit AI's goal (whichever exit goal won last
    hour), not by the stop / break-even rule (data.xlab); with no exit AI (the rule won) the rule labels stay.
    Honest version (27.10 evening): the live exit AI learned on these same hours, so it closed them far too well (48 h
    test +35...+210 %, ~500 trades per recipe). The rows are split in two halves by time; each half is played with the
    exit goal trained only on the other half (a gap of the longest trade between them, and nothing from the 48 h
    test). data.test_exit: the one trained on the older half, it closes the 48 h test trades. Report entry."""
    data.test_exit = None
    if champ_exit is None:
        return dict(exit=RULE_GOAL)
    goal, started = champ[2].get('exit_goal'), time.time()
    gap = max(horizon_min(t, settings) for t in TARGETS) * 60
    ends = data.time + horizon_min('rel', settings) * 60
    mid = float(np.median(data.time[ends <= upto])) if (ends <= upto).any() else None
    try:
        if mid is None:
            return dict(exit=goal, error='no complete rows')
        old = unseen_exit(data, champ, settings, rng, -np.inf, mid, upto)
        new = unseen_exit(data, champ, settings, rng, mid + gap, test_start or np.inf, upto)
        if old is None or new is None:
            return dict(exit=goal, error='too few exit trades in a half', mid=mid)
        fitted = time.time()
        played = {}            # 'fast' trades are 'rel' ones: played once, the targets differ in the formula
        for tg in EXIT_LABEL_TARGETS:
            kind = trade_of(tg)
            if kind not in played:
                got = relabel_exit(data, new, settings, tg, rng, upto, hi=mid)        # older half: the newer model
                played[kind] = None if got is None else relabel_exit(data, old, settings, tg, rng, upto, lo=mid,
                                                                     out=got)
            if played[kind] is not None:
                data.xlab[tg] = played[kind]
    except Exception as exc:       # never stops the training: the rule labels stay this time
        data.xlab = {}
        return dict(exit=goal, error=type(exc).__name__ + ': ' + str(exc)[:200])
    data.test_exit = old
    done = {tg: int(sum(np.isfinite(v[1]).sum() for v in d.values())) for tg, d in data.xlab.items()}
    return dict(exit=goal, trades=done, mid=mid, fit_seconds=round(fitted - started),
                seconds=round(time.time() - started))


def evaluate_entry(model, model_names, data, mask, settings, lam=None, carry=None, gate=None, bias=None, floors=False,
                   exit_ai=None, target='rel'):
    """Portfolio trading of the rows in mask: best side / level per market when the AI expects >= min_edge.
    carry: open positions from the previous hours (forward ledger, see portfolio); gate, bias: see predictions.
    exit_ai: (booster, names, threshold) - the trades taken are closed by this exit AI like in the bot (exit_replay),
    otherwise by the stop / break-even only (labels).
    Stop levels under settings.stop_floor_atr15 are not allowed; floors=True also reports the result with each
    STOP_FLOOR_CHECK floor (same predictions), out['floors'].
    target: the entry target of the model; its trades are scored with trade_of(target) labels (fast entries are
    ordinary trades: stop, break-even, exit AI, like in the bot)."""
    lam = settings.hold_cost_pct_per_h if lam is None else lam
    target = trade_of(target)
    labs, helds = data.lab(target)
    idx = np.flatnonzero(mask)
    if model is None or not len(idx):
        return portfolio(np.empty(0), np.empty(0), np.empty(0), np.empty(0, bool), np.empty(0), np.empty(0))
    pred, gp = predictions(model, model_names, data, idx, gate, bias)
    if pred is None:
        return dict(total=None, trades=0, note='other features')
    def chosen(k):
        side, level, value, take = choose(pred, settings, stop_floor(data.names, data.matrix[idx], k), gate=gp)
        res = np.where(side == 1, labs['LONG'][idx, level], labs['SHORT'][idx, level])
        held = np.where(side == 1, helds['LONG'][idx, level], helds['SHORT'][idx, level]).astype(np.float64)
        return side, level, value, take, res, held

    side, level, value, take, res, held = chosen(settings.stop_floor_atr15)
    replayed, pause = None, float(settings.pause_after_close_s)
    if exit_ai is not None:
        # the exit AI changes how long trades hold slots, so which trades are taken: replay the taken ones until the
        # set no longer changes (copy of carry: the real one is updated once, by the final pass)
        replayed = np.zeros(len(idx), bool)
        for _ in range(REPLAY_ROUNDS):
            got = []
            c = None if carry is None else json.loads(json.dumps(carry))
            portfolio(data.time[idx], data.symbol[idx], value, take, res, held, side=side, lam=lam, carry=c,
                      picked_out=got, pause=pause)
            new = np.asarray([i for i in got if not replayed[i]], dtype=np.int64)
            if not len(new):
                break
            r, h = exit_replay(data, idx[new], side[new], level[new], exit_ai, settings, target)
            res, held = res.copy(), held.copy()
            res[new], held[new] = r, h
            replayed[new] = True
    out = portfolio(data.time[idx], data.symbol[idx], value, take, res, held, side=side, lam=lam, carry=carry, pause=pause)
    out['above_edge'] = int(take.sum())
    out['exit'] = 'AI' if exit_ai is not None else 'rule'
    if replayed is not None:
        got = []
        portfolio(data.time[idx], data.symbol[idx], value, take, res, held, picked_out=got,
                  carry=None if carry is None else json.loads(json.dumps(carry)), pause=pause)
        out['replayed'] = round(float(replayed[got].mean()), 3) if got else None   # share of taken trades replayed
    # real trading runs 1 bot (owner's setting) or a few: the same trades with fewer slots
    for n in FEW_SLOTS:
        few = portfolio(data.time[idx], data.symbol[idx], value, take, res, held, slots=n, side=side, lam=lam, pause=pause)
        out[f'slots{n}'] = {k: few[k] for k in ('total', 'trades', 'mean', 'win', 'hours', 'long', 'short')}
    lv = level[take & np.isfinite(res)]
    out['stops'] = {str(p): int((lv == j).sum()) for j, p in enumerate(STOP_GRID_PCT) if (lv == j).any()}
    if floors:
        out['floors'] = {}
        for k in STOP_FLOOR_CHECK:
            _, _, v, tk, r, h = chosen(k)
            f = portfolio(data.time[idx], data.symbol[idx], v, tk, r, h, lam=lam, pause=pause)
            out['floors'][str(k)] = {key: f[key] for key in ('total', 'trades', 'mean', 'win', 'hours')}
    return out


def baselines(data, mask, settings, rng):
    """Random entries with one side for all (stop level 2 %), same portfolio rules: the market's own result."""
    idx = np.flatnonzero(mask)
    level = STOP_GRID_PCT.index(2.0)
    out = {}
    for side in ('LONG', 'SHORT'):
        res, held = data.labels[side][idx, level], data.held[side][idx, level].astype(np.float64)
        out['all_' + side.lower()] = portfolio(data.time[idx], data.symbol[idx], rng.random(len(idx)),
                                               np.ones(len(idx), bool), res, held, lam=settings.hold_cost_pct_per_h,
                                               pause=float(settings.pause_after_close_s))
    return out


# ------------------------------------------------------------------ models on disk
def save_booster(model, folder, meta, name='entry'):
    folder.mkdir(parents=True, exist_ok=True)
    model.save_model(str(folder / f'{name}.tmp'))
    os.replace(folder / f'{name}.tmp', folder / f'{name}.txt')
    (folder / 'meta.tmp').write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding='utf8')
    os.replace(folder / 'meta.tmp', folder / 'meta.json')


def load_booster(folder, name='entry'):
    import lightgbm as lgb
    if not (folder / 'meta.json').exists() or not (folder / f'{name}.txt').exists():
        return None
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    return lgb.Booster(model_file=str(folder / f'{name}.txt')), meta


def load_long(tag):
    return load_booster(LONG / tag)


def gate_of(folder_or_tag, meta):
    """Gate model (booster, names) of a GATED recipe's working model or of a champion folder, else None."""
    import lightgbm as lgb
    if not meta or not meta.get('gate_names'):
        return None
    folder = folder_or_tag if not isinstance(folder_or_tag, str) else RECIPE_MODELS / folder_or_tag
    if not (folder / 'gate.txt').exists():
        return None
    return lgb.Booster(model_file=str(folder / 'gate.txt')), meta['gate_names']


def working(tag, scored=False):
    """The recipe's newest working model: (booster, meta) or None. meta: names, fit_end (last decision it learned).
    scored: the model the forward test scores (see SCORED), where the recipe has one."""
    folder = (LONG if tag in dict((t, d) for t, d, _ in LONG_VARIANTS) else RECIPE_MODELS) / tag
    if scored and (folder / SCORED).exists():
        folder = folder / SCORED
    got = load_booster(folder)
    if got and 'fit_end' not in got[1]:
        got[1]['fit_end'] = got[1].get('train_end', 0)   # long models of PR #94/#95
    return got


def save(entry, exit_, meta, gate=None):
    stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    folder = MODELS / stamp
    folder.mkdir(parents=True, exist_ok=True)
    entry.save_model(str(folder / 'entry.txt'))
    if gate is not None:
        gate.save_model(str(folder / 'gate.txt'))
    if exit_ is not None:
        exit_.save_model(str(folder / 'exit.txt'))
    (folder / 'meta.json').write_text(json.dumps({**meta, 'id': stamp}, ensure_ascii=False, indent=1, default=str),
                                      encoding='utf8')
    return stamp


def load(model_id):
    import lightgbm as lgb
    folder = MODELS / model_id
    entry = lgb.Booster(model_file=str(folder / 'entry.txt'))
    exit_ = lgb.Booster(model_file=str(folder / 'exit.txt')) if (folder / 'exit.txt').exists() else None
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    return entry, exit_, meta


def champion_info():
    p = MODELS / 'champion.json'
    try:
        return json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def champion_id():
    return champion_info().get('id')


def set_champion(model_id, info):
    """Owner 26.10: every working model gets a short version name for the pages and for talking about it: vN.M, N
    grows when another recipe takes over, M with every hourly retrain of the same recipe (v3.0, v3.1, ... v4.0)."""
    MODELS.mkdir(parents=True, exist_ok=True)
    old, since = champion_info(), time.time()
    same = bool(old.get('recipe')) and old.get('recipe') == info.get('recipe')
    if same:
        since = old.get('since', since)
    major, minor = int(old.get('major') or 0), int(old.get('minor') or 0)
    major, minor = (major, minor + 1) if same and old.get('major') else (major + 1, 0)
    target = info.get('target') or target_of(info.get('recipe'))
    tmp = MODELS / 'champion.tmp'
    tmp.write_text(json.dumps({**info, 'id': model_id, 'since': since, 'major': major, 'minor': minor,
                               'version': f'v{major}.{minor}', 'target': target,
                               'target_title': TARGET_TITLE.get(target)}, ensure_ascii=False), encoding='utf8')
    tmp.replace(MODELS / 'champion.json')


def prune(keep_id):
    """Hourly champion folders older than the last KEEP_MODELS (the working one is always kept)."""
    stamps = sorted(p.name for p in MODELS.iterdir() if p.is_dir() and p.name[:8].isdigit() and '-' in p.name)
    for name in stamps[:-KEEP_MODELS]:
        if name != keep_id:
            shutil.rmtree(MODELS / name, ignore_errors=True)


# ------------------------------------------------------------------ forward test of the working models
def read_ledger():
    try:
        return json.loads(LEDGER.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {}


def update_ledger(ledger, data, upto, settings, tags, exit_ai=None, end_data=None, rule_tags=()):
    """Score each recipe's working model on the decisions after it was trained and not scored yet (up to `upto`),
    closed by exit_ai (the champion's exit AI: trained before these hours) like the bot, see evaluate_entry.
    end_data: the last minute of data; a target with a longer label (goal: 12 h) is scored only up to end_data minus
    its horizon, so a decision is scored once its whole trade is in the data.
    rule_tags: recipes also scored without exit AI on the same hours (the one in work; twice the time per recipe)."""
    keep_from = upto - settings.ledger_hours * 3600
    for tag in tags:
        got = working(tag, scored=True)
        if got is None:
            continue
        model, meta = got
        target = meta.get('target') or target_of(tag)
        until = upto if end_data is None else min(upto, end_data - scored_horizon_min(target, settings) * 60)
        book = ledger.setdefault(tag, dict(until=0, entries=[]))
        lo = max(float(meta['fit_end']), float(book.get('until', 0)))
        mask = (data.time > lo) & (data.time <= until)
        if mask.any():
            lam = meta.get('lam', settings.hold_cost_pct_per_h)
            # positions of the previous hours still hold their slots (the bot keeps them too)
            carry = book.setdefault('open', dict(ends=[], busy={}))
            carry['ends'] = [e for e in carry.get('ends', []) if e > lo]
            carry['busy'] = {k: v for k, v in carry.get('busy', {}).items() if v > lo}
            r = evaluate_entry(model, meta['names'], data, mask, settings, lam, carry=carry,
                               gate=gate_of(tag, meta), bias=meta.get('level_bias'), exit_ai=exit_ai, target=target)
            if r.get('total') is not None:
                entry = dict(lo=lo, hi=until, model=meta.get('trained'), exit=r.get('exit'), **{k: r[k] for k in (
                    'total', 'trades', 'value', 'long', 'short', 'long_total', 'short_total')})
                if exit_ai is not None and tag in rule_tags:     # the same hours without exit AI (stop / break-even), to compare (audit P7)
                    plain = book.setdefault('open_rule', dict(ends=[], busy={}))
                    plain['ends'] = [e for e in plain.get('ends', []) if e > lo]
                    plain['busy'] = {k: v for k, v in plain.get('busy', {}).items() if v > lo}
                    q = evaluate_entry(model, meta['names'], data, mask, settings, lam, carry=plain, gate=gate_of(tag, meta),
                                       bias=meta.get('level_bias'), target=target)
                    entry.update(rule_total=q.get('total') or 0.0, rule_trades=q.get('trades') or 0)
                book['entries'].append(entry)
            book['until'] = until
        book['entries'] = [e for e in book['entries'] if e['hi'] > keep_from]
    return ledger


def ledger_score(book):
    """Forward result per 24 h over the kept hours (sum of the trades' % in a 10-slot portfolio: / 10 = % of a
    deposit split into 10 equal positions), and the hours covered. Used to compare recipes; pages show it only
    from ledger_min_hours on (from 1-2 h it was extrapolated x13 and looked like 1300 %/day)."""
    entries = book.get('entries', []) if book else []
    hours = sum(e['hi'] - e['lo'] for e in entries) / 3600
    if not hours:
        return None, 0.0
    return round(sum(e['total'] for e in entries) / hours * 24, 3), round(hours, 1)


def ledger_exit(book):
    """Forward hours closed by the exit AI vs the same hours without it (entries scored both ways, audit P7):
    dict(ai, rule: sum of % per 24 h, hours) or None."""
    entries = [e for e in (book.get('entries', []) if book else []) if e.get('rule_total') is not None]
    hours = sum(e['hi'] - e['lo'] for e in entries) / 3600
    if not hours:
        return None
    return dict(ai=round(sum(e['total'] for e in entries) / hours * 24, 3),
                rule=round(sum(e['rule_total'] for e in entries) / hours * 24, 3), hours=round(hours, 1))


def ledger_trades(book):
    """(trades, mean % per trade after costs) over the kept forward hours."""
    entries = book.get('entries', []) if book else []
    n = sum(int(e.get('trades') or 0) for e in entries)
    return n, (round(sum(e['total'] for e in entries) / n, 4) if n else None)


def pick(scores, current, margin):
    """Best recipe by score; the current one stays unless another beats it by `margin`."""
    have = {k: v for k, v in scores.items() if v is not None}
    if not have:
        return None
    best = max(have, key=lambda k: (have[k], k == current))
    if current in have and best != current and have[best] < have[current] + margin:
        return current
    return best


# ------------------------------------------------------------------ exit AI
def exit_picks(data, model, model_names, mask, settings, rng, share=1.0, mode='top'):
    """Trades for the exit AI, a random `share` of them. Yields (symbol, (entry minute, side, stop %)). Without entry AI: random candidates. mode (audit P5, owner 27.10):
    'top'   - the entries the entry AI likes most (top EXIT_PICK_SHARE of its scores; before 27.10 for all);
    'bot'   - the entries the bot would take (expected value >= min_edge_pct), the check;
    'learn' - those first, filled up with random other candidates to EXIT_PICK_SHARE of the coin's rows (learning
              also sees other trades).
    Both keep at most EXIT_PICK_SHARE of the coin's rows (a random part of the takes when the bot would take more)."""
    for sym, at, offset in data.x_parts:
        sel = np.flatnonzero(mask[offset:offset + len(at)])
        if not len(sel):
            continue
        use = offset + sel
        pred = entry_predict(model, model_names, data.names, data.matrix[use]) if model is not None else None
        if pred is not None:
            side, level, value, take = choose(pred, settings, stop_floor(data.names, data.matrix[use], settings.stop_floor_atr15))
            room = int(np.ceil(EXIT_PICK_SHARE * len(use)))      # bounds the time / memory like before
            yes, rest = np.flatnonzero(take), np.flatnonzero(~take)
            if mode in ('bot', 'learn') and len(yes) >= room:
                pick_ = np.sort(rng.choice(yes, room, replace=False))
            elif mode == 'bot':
                pick_ = yes
            elif mode == 'learn':
                pick_ = np.sort(np.concatenate([yes, rng.choice(rest, room - len(yes), replace=False)]))
            else:
                pick_ = np.flatnonzero(value >= np.quantile(value, 1 - EXIT_PICK_SHARE))
        else:
            side = rng.choice([1, -1], size=len(use))
            level = rng.integers(0, len(STOP_GRID_PCT), size=len(use))
            pick_ = np.arange(len(use))
        if share < 1:
            pick_ = pick_[rng.random(len(pick_)) < share]
        if not len(pick_):
            continue
        yield sym, (at[sel[pick_]], side[pick_].astype(float), np.asarray(STOP_GRID_PCT)[level[pick_]])


def coin_paths(item, store, span, settings, with_windows):
    """One coin of exit_test (run by coin_map): labels.exit_paths of its trades, their entry times and (with_windows)
    their minute paths. item: (symbol, (entry minute, side, stop %))."""
    sym, trades = item
    t, raw = store.load(sym, *span)
    x = fill(raw)
    p, st, tid, now, rule, m = labels.exit_paths(t, x, trades, settings, step=EXIT_STEP, fast=EXIT_FAST)
    win = labels.trade_windows(x, trades, settings) if with_windows else None
    return p, st, tid, now, rule, m, t[trades[0]], win


def exit_test(data, model, model_names, mask, settings, rng, share=1.0, windows=None, mode='top'):
    """Whole trades, checked every EXIT_STEP minutes like the bot does: the test trades, and the training trades of
    the exit AI (see exit_targets; a random `share` of them). Returns (rows, states, trade number per row, result if
    closed there per row, rule result per trade, rule minutes per trade, entry time per trade)."""
    rows, states, tids, nows, rules, mins, starts = [], [], [], [], [], [], []
    picks = list(exit_picks(data, model, model_names, mask, settings, rng, share, mode))
    # the paths of each coin's trades in coin_map processes (owner 27.10, speed)
    for (sym, trades), (p, st, tid, now, rule, m, start, win) in zip(
            picks, coin_map(coin_paths, picks, data.store, data.span, settings, windows is not None)):
        if windows is not None:                  # minute paths of the trades, same order as the rule results
            windows.append(win)
        base = sum(len(r) for r in rules)
        rules.append(rule)
        mins.append(m)
        starts.append(start)
        if len(p):
            rows.append((sym, p))
            states.append(st)
            tids.append(tid + base)
            nows.append(now)
    if not rules:
        return [], [], np.empty(0, np.int64), np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    cat = lambda v, dt: np.concatenate(v) if v else np.empty(0, dt)
    return (rows, states, cat(tids, np.int64), cat(nows, float), np.concatenate(rules), np.concatenate(mins),
            np.concatenate(starts))


def exit_targets(paths, lam=0.0, horizon=None):
    """Target of every checkpoint of whole trades (exit_test output): what holding on to the end of the trade (stop /
    break-even, at most exit_trade_min) adds to the result compared with closing now (%), minus the time cost lam % per
    hour until then. Owner 26.10: the old target was "hold 4 h more" from random moments, learned with huber (about the
    median); it said "close" for almost every trade at the first check (paper A: 180 of 224 AI closes after 6 min, the
    hold value about -0.86 - 0.5 x the open profit). On the owner's 26.10 data (2591 test trades, second half of the
    48 h test, before costs) stop/break-even only made -715 %, the old exit AI -526 %, this target with l2 -252 %.
    Re-fitting it on the AI's own later closes (Longstaff-Schwartz rounds) was unstable there (-289 ... -705 %)."""
    _, states, tid, now, rule, mins, _ = paths
    if not len(tid):
        return np.empty(0)
    hours = np.vstack(states)[:, STATE.index('pos_hours')]
    if horizon is None:
        return rule[tid] - now - lam * (mins[tid] / 60 - hours)
    # `horizon` minutes more: the last checkpoint at or before that minute (a trade's checkpoints are consecutive,
    # labels.checkpoint_minutes), or the rule result when the trade ends before it
    minute = np.rint(hours * 60).astype(np.int64)
    key = tid.astype(np.int64) * 1_000_000 + minute             # increasing: rows by trade, then by minute
    target = minute + horizon
    at = np.searchsorted(key, tid.astype(np.int64) * 1_000_000 + target, side='right') - 1
    open_then = target < mins[tid]
    future = np.where(open_then, now[at], rule[tid])
    held = np.where(open_then, (np.rint(hours[at] * 60) - minute) / 60, mins[tid] / 60 - hours)
    return future - now - lam * held


def trail_state(paths, settings):
    """Trade state at every checkpoint for trail_sim (fractions relative to the entry): minute, best, stop, trigger."""
    _, states, tid, now, rule, mins, _ = paths
    st = np.vstack(states)
    pct = st[:, STATE.index('pos_stop_pct')] / 100
    minute = np.rint(st[:, STATE.index('pos_hours')] * 60).astype(np.int64)
    best = st[:, STATE.index('pos_best')] / 100
    stop = np.where(st[:, STATE.index('pos_be_on')] > 0, settings.round_trip_cost(), -pct)
    return minute, best, stop, pct * settings.be_at_r


def row_atr(names, X):
    """15-minute ATR of the coin at every checkpoint (fraction of price); unknown -> the median."""
    if 'm15_atr_14' not in names:
        return np.full(len(X), 0.005)
    atr = X[:, names.index('m15_atr_14')].astype(np.float64)
    fill_ = np.nanmedian(atr) if np.isfinite(atr).any() else 0.005
    return np.where(np.isfinite(atr) & (atr > 0), atr, fill_)


def trail_targets(win, paths, rows, atr, mult, only_profit, settings, lam=0.0):
    """Target of trailing goal rows: the rest of the trade with a trailing stop of mult ATRs from this checkpoint on,
    minus closing now (%), minus the time cost lam % per hour until it ends."""
    minute, best, stop, trig = trail_state(paths, settings)
    tid, now = paths[2], paths[3]
    res, end = labels.trail_sim(win, tid[rows], minute[rows], best[rows], stop[rows], trig[rows],
                                settings.round_trip_cost(), mult * atr[rows], only_profit)
    return res * 100 - now[rows] - lam * (end - minute[rows]) / 60


def trail_check(win, paths, part, pred, atr, mults, only_profit, settings, threshold=None, lam=0.0, shift=None):
    """Test trades in `part` played with the trailing exit AI like the bot would: from the entry under the stop /
    break-even rule; every EXIT_STEP minutes (while the rule trade is open) it closes when its best hold value is below
    -threshold, else sets the trailing distance of its best value. pred: (checkpoint rows x distances). shift: per
    trade correction from this simulation to the rule labels (gap fills at the open), so totals compare with
    evaluate_exit. Best threshold by value when threshold is None."""
    _, states, tid, now, rule, mins, _ = paths
    trades = np.flatnonzero(part & np.isfinite(rule))
    st = np.vstack(states)
    pct = st[:, STATE.index('pos_stop_pct')] / 100
    first = np.full(len(rule), -1, np.int64)        # first checkpoint row of each trade (rows are consecutive)
    seen, at = np.unique(tid, return_index=True)
    first[seen] = at
    stop_pct = np.full(len(rule), np.nan)
    stop_pct[tid] = pct
    mults = np.asarray(mults, np.float64)
    best_val, best_i = pred.max(1), pred.argmax(1)
    cost = settings.round_trip_cost()

    def play(th):
        def decide(live, m):
            n = trades[live]
            ok = (first[n] >= 0) & (m < mins[n])
            r = np.where(ok, first[n] + labels.checkpoint_index(m, EXIT_STEP, EXIT_FAST), 0)
            close = ok & (best_val[r] < -th)
            new = np.where(ok, mults[best_i[r]] * atr[r], np.nan)
            return close, new
        sp = np.nan_to_num(stop_pct[trades], nan=0.02)
        res, end = labels.trail_sim(win, trades, np.zeros(len(trades), np.int64), np.full(len(trades), -np.inf),
                                    -sp, sp * settings.be_at_r, cost, np.inf, only_profit, decide, EXIT_STEP,
                                    EXIT_FAST)
        res = res * 100 + (shift[trades] if shift is not None else 0)
        hours = end / 60
        return dict(total=round(float(res.sum()), 3), value=round(float((res - lam * hours).sum()), 3),
                    trades=int(len(trades)), closes=int((end < mins[trades]).sum()),
                    hours=round(float(hours.mean()), 2) if len(trades) else None, threshold=th)

    if threshold is not None:
        return play(threshold)
    return max((play(th) for th in EXIT_THRESHOLDS), key=lambda r: r['value'])


def trail_shift(win, paths, settings):
    """Per trade: rule label minus this module's rule replay (stop fills at the open on gaps in the labels)."""
    _, states, tid, now, rule, mins, _ = paths
    st = np.vstack(states)
    sp = np.full(len(rule), 0.02)
    sp[tid] = st[:, STATE.index('pos_stop_pct')] / 100
    n = np.arange(len(rule))
    res, _ = labels.trail_sim(win, n, np.zeros(len(n), np.int64), np.full(len(n), -np.inf), -sp,
                              sp * settings.be_at_r, settings.round_trip_cost(), np.inf, False)
    return np.nan_to_num(rule - res * 100)


def trail_rows(mask, rng):
    rows = np.flatnonzero(mask)
    if len(rows) > TRAIL_ROWS:
        rows = np.sort(rng.choice(rows, size=TRAIL_ROWS, replace=False))
    return rows


def trail_scale(names, X, unit):
    """Price fraction of one menu step at every checkpoint: the coin's 15-minute ATR, or 1 % for 'pct' goals."""
    return row_atr(names, X) if unit == 'atr' else np.full(len(X), 0.01)


def trail_fit(X, names, cols, use, rows, win, paths, spec, settings, lam):
    """l2 model of a trailing goal on checkpoint `rows`: every row once per menu distance, the distance as the
    feature 'trail_distance' (the bot predicts each distance and keeps the best, engine.trail_decision)."""
    _, only_profit, mults, unit = spec
    scale = trail_scale(names, X, unit)
    Xg = np.vstack([np.hstack([X[rows][:, cols], np.full((len(rows), 1), m, np.float32)]) for m in mults])
    yg = np.concatenate([np.clip(trail_targets(win, paths, rows, scale, m, only_profit, settings, lam), -10, 10)
                         for m in mults])
    ok = np.isfinite(yg)
    return train_exit(Xg[ok], yg[ok], use + ['trail_distance'], 'l2')


def trail_goals(X, names, cols, use, before, ex_train, win_train, ex_test, win_test, tparts, first, settings, lam, rng):
    """TRAIL_GOALS on the same trades as the other exit goals: a model per goal (l2, the distance in ATRs as one more
    feature) learns on checkpoints of trades that end before the test; threshold on the first half of the test trades,
    check on the second, like EXIT_GOALS. live=True (owner 27.10, step 2): they compete in the mean check."""
    win, twin = np.concatenate(win_train), np.concatenate(win_test)
    tX = np.vstack(tparts)
    rows = trail_rows(before, rng)
    shift = trail_shift(twin, ex_test, settings)
    out = {}
    for spec in TRAIL_GOALS:
        g, only_profit, mults, unit = spec
        tscale = trail_scale(names, tX, unit)
        ev = trail_fit(X, names, cols, use, rows, win, ex_train, spec, settings, lam)
        pred = np.column_stack([ev.predict(np.hstack([tX[:, cols], np.full((len(tX), 1), m, np.float32)]),
                                           num_threads=threads()) for m in mults])
        choice = trail_check(twin, ex_test, first, pred, tscale, mults, only_profit, settings, lam=lam, shift=shift)
        check = trail_check(twin, ex_test, ~first, pred, tscale, mults, only_profit, settings, choice['threshold'], lam,
                            shift)
        out[g] = dict(goal=g, minutes=None, objective='l2', choice=choice, check=check, live=True,
                      trail=list(mults), unit=unit, after_profit=only_profit)
    return out


def first_set(*values):
    """First value that is not None (an exit threshold of 0.0 is a real choice, not "missing")."""
    return next((v for v in values if v is not None), None)


def past_exit_checks(runs=EXIT_PICK_RUNS - 1, path=None):
    """{goal: [(check value, check trades), ...]} of the exit goals in the last `runs` hourly trainings that compared
    them (each check is on trades its model and threshold did not see)."""
    path = path or HISTORY
    out = {}
    if not path.exists():
        return out
    with path.open(encoding='utf8') as f:
        lines = list(collections.deque(f, maxlen=8 * runs + 8))
    found = 0
    for line in reversed(lines):
        if found >= runs:
            break
        try:
            scores = json.loads(line).get('exit_scores') or {}
        except ValueError:
            continue
        objs, rule = scores.get('objectives') or {}, scores.get('rule') or {}
        checks = {g: r.get('check') or {} for g, r in objs.items() if isinstance(r, dict)}
        values = {g: (c['value'], c.get('trades')) for g, c in checks.items()
                  if (g in dict(EXIT_GOALS) or g in TRAIL_NAMES) and c.get('value') is not None}
        if values and rule.get('value') is not None:
            values[RULE_GOAL] = (rule['value'], rule.get('trades'))
        if values:
            found += 1
            for g, (v, n) in values.items():
                out.setdefault(g, []).append((float(v), int(n or 0)))
    return out


def pick_exit_goal(goals, past, rule=None):
    """Live exit goal: best mean check over this training and the past ones (only goals the bot can run). rule = the
    check without exit AI (stop / break-even): it competes too (owner 27.10, audit P4), RULE_GOAL = the bot runs it.
    The mean is per trade: all check values over all check trades of these runs (audit 27.10: since P5 a check has
    ~150 bot trades instead of ~2500, so a mean of sums let the older, bigger runs decide). A past run without the
    trade count weighs like this one."""
    means = {}
    cands = dict(goals)
    if rule is not None:
        cands[RULE_GOAL] = dict(live=True, check=rule)
    for g, r in cands.items():
        if r.get('live') and r.get('check') is not None:
            n_now = int(r['check'].get('trades') or 0) or 1
            vals = [(r['check']['value'], n_now)] + [(v, n or n_now) for v, n in past.get(g, [])]
            means[g] = (round(sum(v for v, _ in vals) / sum(n for _, n in vals), 4), len(vals))
    goal = max(means, key=lambda g: means[g][0])
    return dict(goal=goal, by='check', runs=max(n for _, n in means.values()),
                mean={g: m for g, (m, _) in means.items()})


def coin_features(item, store, span, ref):
    """Features of one coin at the minutes p (run by coin_map). item: (symbol, p)."""
    sym, p = item
    t, raw = store.load(sym, *span)
    return features.compute(t, raw, p, ref['btc'], ref['eth'])


def exit_matrix(data, rows, states):
    got = coin_map(coin_features, rows, data.store, data.span, data.ref)
    names = got[-1][0] if got else None
    return (names or []) + STATE, [np.hstack([m, st]) for (_, m), st in zip(got, states)]


def evaluate_exit(pred, test, part, settings, threshold=None, lam=None):
    """Sum over the test trades in `part` (% of notional before costs, which every trade pays once anyway; value =
    sum minus the time cost lam, the entry recipe's) for the given threshold, or the best threshold by value.
    pred None = stop / BE only."""
    _, states, tid, now, rule, mins, _ = test
    lam = settings.hold_cost_pct_per_h if lam is None else lam
    ok = part & np.isfinite(rule)
    pos_hours = np.vstack(states)[:, STATE.index('pos_hours')] if states else np.empty(0)

    def score(th):
        res, hours = rule.copy(), mins / 60
        closes = 0
        if pred is not None and len(tid) and th is not None:
            flag = np.flatnonzero(pred < -th)
            if len(flag):
                first, at = np.unique(tid[flag], return_index=True)
                res, hours = res.copy(), hours.copy()
                res[first] = now[flag[at]]
                hours[first] = pos_hours[flag[at]]
                closes = int(ok[first].sum())
        return dict(total=round(float(res[ok].sum()), 3), value=round(float((res[ok] - lam * hours[ok]).sum()), 3),
                    trades=int(ok.sum()), closes=closes, hours=round(float(hours[ok].mean()), 2) if ok.any() else None,
                    threshold=th)

    if pred is None:
        return score(None)
    if threshold is not None:
        return score(threshold)
    return max((score(th) for th in EXIT_THRESHOLDS), key=lambda r: r['value'])


def train_exit(X, y, names, objective='huber'):
    import lightgbm as lgb
    params = {**PARAMS, 'objective': objective, 'num_threads': threads()}
    return lgb.train(params, lgb.Dataset(X, y, feature_name=names), 200)


def exit_predict(booster, model_names, names, parts):
    cols = columns(names, model_names)
    if cols is None or not parts:
        return None
    return booster.predict(np.vstack(parts)[:, cols], num_threads=threads())


# ------------------------------------------------------------------ hourly run
def run(settings=None, store=None, now=None, universe=None):
    settings = settings or Settings()
    store = store or BarStore()
    rng = np.random.default_rng(int(time.time()))
    started = time.time()
    symbols, members = coins(store, universe, settings)
    last = max((store.last_minute(s) or 0) for s in ['BTCUSDT', 'ETHUSDT'] + list(symbols[:5])) if symbols else 0
    end_data = (now or last + 60)
    horizon = settings.label_horizon_min * 60
    complete = end_data - horizon                 # decisions up to here have their whole label
    test_end = complete
    test_start = test_end - settings.test_hours * 3600
    train_end = test_start - horizon              # evaluation models: labels end before the test
    longest = max(d for _, d, _ in VARIANTS)
    # the longest label (goal target) moves that target's test and training window back by the extra hours
    extra = max(horizon_min(t, settings) for t in TARGETS) * 60 - horizon
    # the fast target's working model learns up to the last minutes (its label needs fast_horizon_min only)
    fresh = end_data - horizon_min('fast', settings) * 60
    data = Dataset(store, symbols, train_end - 2 * extra - longest * 86400, fresh, settings, members=members,
                   targets=TARGETS)
    built = round(time.time() - started)
    # Owner 27.10 (training audit): every recipe is tested on one common 48 h window, the one of the longest trade
    # (goal: ends at now - 12 h), so the targets are compared on the same hours
    common_end = min(complete, end_data - max(scored_horizon_min(t, settings) for t in TARGETS) * 60)
    report = dict(started=started, symbols=len(symbols), rows=int(len(data.time)), features=len(data.names or []),
                  test=[common_end - settings.test_hours * 3600, common_end], train_end=train_end, fit_end=complete,
                  variants={}, kind='hourly')
    if not len(data.time):
        report['error'] = 'no data'
        return finish(report)
    info = champion_info()
    current = info.get('recipe')
    if not current and info.get('id'):
        try:
            current = load(info['id'])[2].get('entry_variant')
        except Exception:
            current = None
    champ = None
    if info.get('id'):
        try:
            champ = load(info['id'])
        except Exception:
            champ = None
    report['champion_before'] = info.get('id')
    report['recipe_before'] = current
    report['champion_trained'] = champ[2].get('trained') if champ else None
    test = (data.time >= test_start) & (data.time < test_end)
    report['baselines'] = baselines(data, test, settings, rng)
    # forward test of last hour's working models (before they are replaced), closed by the champion's exit AI like
    # the bot (it was trained before these hours)
    champ_exit = exit_ai_of(champ, info, settings)
    ledger = update_ledger(read_ledger(), data, complete, settings, [t for t, _, _ in VARIANTS + LONG_VARIANTS],
                           exit_ai=champ_exit, end_data=end_data, rule_tags=(current,))
    report['exit_forward'] = ledger_exit(ledger.get(current)) if current else None
    ledgered = round(time.time() - started)
    report['entry_labels'] = exit_labels(data, champ, champ_exit, settings, rng, end_data,
                                         test_start=common_end - settings.test_hours * 3600)
    # the 48 h test is closed by the exit goal trained only on older hours (or the champion's when there is none)
    test_exit = data.test_exit or champ_exit
    # seconds since the start, for the slow parts: features and labels, forward test (ledger), exit-AI entry labels
    report['timing'] = dict(dataset=built, ledger=ledgered, data=round(time.time() - started))
    evals, scores, works = {}, {}, {}
    for tag, days, lam in VARIANTS:
        lam = settings.hold_cost_pct_per_h if lam is None else lam
        target = target_of(tag)
        # each target's own label horizon: the working model learns up to where its labels are complete (goal:
        # now - 12 h), the evaluation model up to the common test window
        h_t = scored_horizon_min(target, settings) * 60
        t_end = min(complete, end_data - h_t)
        t_start = common_end - settings.test_hours * 3600
        test_t = (data.time >= t_start) & (data.time < common_end)
        mask = (data.time >= t_start - h_t - days * 86400) & (data.time + h_t <= t_start)
        fit = (data.time >= t_end - days * 86400) & (data.time <= t_end)
        gate = gate_work = None
        if tag in GATED:
            # the base recipe's entry models + a plain-net model as the gate
            base = GATED[tag]
            if base not in evals or base not in works:
                report['variants'][tag] = dict(skipped=f'no {base}')
                continue
            X, y, gnames = data.entry_training(mask, rng, lam, absolute=True)
            if len(y) < 5000:
                report['variants'][tag] = dict(skipped=f'{len(y)} rows')
                continue
            gate = (train_entry(X, y, gnames), gnames)
            del X, y
            model, names = evals[base]
            work, wnames = works[base]
            X, y, gwnames = data.entry_training(fit, rng, lam, absolute=True)
            gate_work = (train_entry(X, y, gwnames), gwnames)
            del X, y
        else:
            X, y, names = data.entry_training(mask, rng, lam, target=target)
            if len(y) < 5000:
                report['variants'][tag] = dict(skipped=f'{len(y)} rows')
                continue
            model = train_entry(X, y, names)
            del X, y
            # working model: the same recipe on everything with complete labels
            X, y, wnames = data.entry_training(fit, rng, lam, target=target)
            work = train_entry(X, y, wnames)
            del X, y
            works[tag] = (work, wnames)
            fresh_work = None      # exit-AI labels of the last 6 h are not complete: the model above is the freshest
            if target == 'fast' and 'fast' not in data.xlab:
                # Owner 27.10 (training audit): the bot trades a fast model that learned up to the last minutes; the
                # one above (up to now - 6 h, the end of a whole trade) stays for the forward test (see SCORED)
                fit_fresh = (data.time >= fresh - days * 86400) & (data.time <= fresh)
                X, y, fnames = data.entry_training(fit_fresh, rng, lam, target=target)
                fresh_work = (train_entry(X, y, fnames), fnames) if len(y) >= 5000 else None
                del X, y
        evals[tag] = (model, names)
        scores[tag] = evaluate_entry(model, names, data, test_t, settings, lam, gate=gate, floors=True, target=target,
                                     exit_ai=test_exit)
        scores[tag].update(target=target, test=[t_start, common_end])
        # the evaluation model's optimism per choice on the test it did not see -> correction of the working model
        bias = level_bias(model, names, data, test_t, settings, lam, gate, target=target)
        wmeta = dict(names=wnames, tag=tag, days=days, lam=lam, fit_end=t_end, rows=int(fit.sum()),
                     trained=time.time(), level_bias=bias, target=target)
        if gate_work is not None:
            wmeta['gate_names'] = gate_work[1]
            save_booster(gate_work[0], RECIPE_MODELS / tag, wmeta, name='gate')
        if target == 'fast':
            save_booster(work, RECIPE_MODELS / tag / SCORED, wmeta)
            if fresh_work is not None:
                wmeta = dict(wmeta, names=fresh_work[1], fit_end=fresh, rows=int(fit_fresh.sum()))
                work = fresh_work[0]
        save_booster(work, RECIPE_MODELS / tag, wmeta)
        report['variants'][tag] = dict(rows=int(mask.sum()), lam=lam, level_bias=bias, gated=tag in GATED,
                                       **scores[tag])
    for tag, days, lam in LONG_VARIANTS:
        got = working(tag)
        if got is None:
            continue
        model, meta = got
        target = meta.get('target') or target_of(tag)
        h_t = scored_horizon_min(target, settings) * 60
        t_start = common_end - settings.test_hours * 3600
        if meta['fit_end'] + h_t <= t_start:   # it has not seen the test hours
            test_t = (data.time >= t_start) & (data.time < common_end)
            r = evaluate_entry(model, meta['names'], data, test_t, settings, meta.get('lam'), target=target,
                               exit_ai=test_exit)
            if r.get('total') is not None:
                r.update(target=target, test=[t_start, common_end])
                scores[tag] = r
                evals[tag] = (model, meta['names'])
                report['variants'][tag] = dict(rows=meta.get('rows'), trained=meta.get('trained'), **r)
                continue
        report['variants'][tag] = dict(rows=meta.get('rows'), trained=meta.get('trained'), note='forward test only')
    report['scores'] = scores
    report['timing']['entry'] = round(time.time() - started)
    # comparison: forward test once enough recipes have it, else the 48 h test
    forward = {}
    for tag in [t for t, _, _ in VARIANTS + LONG_VARIANTS]:
        per_day, hours = ledger_score(ledger.get(tag))
        if per_day is not None:
            trades, mean = ledger_trades(ledger.get(tag))
            forward[tag] = dict(per_day=per_day, hours=hours, entries=len(ledger[tag]['entries']), trades=trades,
                                mean=mean)
    report['forward'] = forward
    # Owner 26.10 (three entry targets): compare recipes on % of the deposit per day (deposit = MAX_POSITIONS equal
    # positions), only recipes with enough trades; the targets trade at different frequencies and hold times, so the
    # mean per trade alone would favour one rare lucky trade. Switch only when better by switch_margin_day_pct.
    ready = {k: v['per_day'] / MAX_POSITIONS for k, v in forward.items() if v['hours'] >= settings.ledger_min_hours
             and (v.get('trades') or 0) >= MIN_FORWARD_TRADES}
    for k, v in forward.items():
        v['deposit_day_pct'] = round(v['per_day'] / MAX_POSITIONS, 3)
    days_test = settings.test_hours / 24
    if len(ready) >= 2:
        basis, basis_scores = 'forward', ready
    else:
        basis, basis_scores = 'test', {k: v['total'] / days_test / MAX_POSITIONS for k, v in scores.items()
                                       if (v.get('trades') or 0) >= MIN_TEST_TRADES and v.get('total') is not None}
        if not basis_scores:      # nobody traded enough: all recipes, so there is still a working recipe
            basis, basis_scores = 'test_sum', {k: v['total'] / days_test / MAX_POSITIONS for k, v in scores.items()
                                               if v.get('total') is not None}
    report['basis'] = basis
    report['basis_scores'] = {k: round(v, 3) for k, v in basis_scores.items()}
    available = {k: v for k, v in basis_scores.items() if working(k) is not None}
    best = pick(available, current, settings.switch_margin_day_pct)
    if best is None:
        report['error'] = 'too little data'
        LEDGER.write_text(json.dumps(ledger, default=str), encoding='utf8')
        return finish(report)
    entry_model, entry_meta = working(best)
    entry_names = entry_meta['names']
    lam = entry_meta.get('lam')
    lam = settings.hold_cost_pct_per_h if lam is None else lam   # the exit AI weighs time like the chosen entry recipe
    report['side_check'] = side_check(scores.get(best), best)
    # exit AI on trades the chosen recipe would take (its evaluation model where it has one: it did not see the test)
    pm, pnames = evals.get(best, (entry_model, entry_names))
    # whole trades of the recipe (up to exit_trade_min); the evaluation model learns on the ones that end before the
    # test. About EXIT_ROWS checkpoints (a share of the trades) to bound the time and memory of the features.
    whole = data.time + settings.exit_trade_min * 60 <= end_data
    picked = int(EXIT_PICK_SHARE * (whole & (data.time <= complete)).sum())   # exit_picks 'learn': this share of rows
    share = min(1.0, EXIT_ROWS / max(1, picked * EXIT_ROWS_PER_TRADE))
    win_train, win_test = [], []
    ex_train = exit_test(data, pm, pnames, whole & (data.time <= complete), settings, rng, share, win_train, mode='learn')
    # test trades whose whole life (up to exit_trade_min) is in the data: the ones the bot would take; too few of
    # them (a recipe that rarely trades) -> the entry AI's top scores as before
    ex_test = exit_test(data, pm, pnames, test & whole, settings, rng, windows=win_test, mode='bot')
    test_picks = 'bot'
    if len(ex_test[4]) < EXIT_MIN_TEST_TRADES:
        win_test = []
        ex_test = exit_test(data, pm, pnames, test & whole, settings, rng, windows=win_test)
        test_picks = 'top'
    exit_model, exit_names, threshold, exit_scores, objective, goal = None, None, None, {}, None, None
    exit_trail = None           # the winning trailing goal's menu (engine moves the stop), None = close-or-hold AI
    if ex_train[0]:
        names, parts = exit_matrix(data, ex_train[0], ex_train[1])
        X = np.vstack(parts)
        del parts
        ys = {g: np.clip(exit_targets(ex_train, lam, h), -10, 10) for g, h in EXIT_GOALS}
        tid = ex_train[2]
        ends = ex_train[6] + ex_train[5] * 60       # entry time + minutes to the stop / break-even / limit
        before = ends[tid] <= test_start
        use = select(names, X[before] if before.any() else X, rng)
        use = [n for n in use if n not in STATE] + STATE
        cols = columns(names, use)
        objective = (champ[2].get('exit_objective') if champ else None) or EXIT_OBJECTIVES[0]
        goal = (champ[2].get('exit_goal') if champ else None) or EXIT_GOALS[0][0]
        report['exit_rows'] = dict(rows=int(len(X)), before_test=int(before.sum()), trades=int(len(ex_train[4])),
                                   share=round(share, 3), test_trades=int(len(ex_test[4])), test_picks=test_picks)
        if ex_test[0] and before.sum() >= EXIT_MIN_ROWS:
            _, tparts = exit_matrix(data, ex_test[0], ex_test[1])
            order = np.argsort(ex_test[6], kind='stable')
            first = np.zeros(len(ex_test[4]), bool)
            first[order[:len(order) // 2]] = True
            # every goal x loss function on the same trades: threshold and winner on the first half, check on the second
            tried, goals = {}, {}
            for g, h in EXIT_GOALS:
                for obj in EXIT_OBJECTIVES:
                    ev = train_exit(X[before][:, cols], ys[g][before], use, obj)
                    pred = exit_predict(ev, use, names, tparts)
                    choice = evaluate_exit(pred, ex_test, first, settings, lam=lam)
                    tried[(g, obj)] = dict(goal=g, minutes=h, objective=obj, choice=choice, live=True,
                                           check=evaluate_exit(pred, ex_test, ~first, settings, choice['threshold'], lam))
                goals[g] = max((tried[(g, o)] for o in EXIT_OBJECTIVES), key=lambda r: r['choice']['value'])
            rule = evaluate_exit(None, ex_test, ~first, settings, lam=lam)
            try:        # an error here never stops the hourly training: the trailing goals then sit this hour out
                goals.update(trail_goals(X, names, cols, use, before, ex_train, win_train, ex_test, win_test, tparts,
                                         first, settings, lam, rng))
            except Exception as exc:
                report['trail_error'] = type(exc).__name__ + ': ' + str(exc)[:200]
            exit_pick = pick_exit_goal(goals, past_exit_checks(), rule)
            best_try = goals.get(exit_pick['goal']) or dict(goal=RULE_GOAL, objective=None, choice=None, check=rule)
            goal, objective = best_try['goal'], best_try['objective']
            threshold = best_try['choice']['threshold'] if best_try['choice'] else None
            # panel (tab «ИИ выход»): objectives = the competing goals (best loss function of each), objective = winner
            exit_scores = dict(choice=best_try['choice'], check=best_try['check'],
                               rule=rule, lam=lam,
                               objective=goal, loss=objective, objectives=goals, goal_titles=EXIT_GOAL_TITLES, pick=exit_pick,
                               losses={o: tried[(goal, o)] for o in EXIT_OBJECTIVES} if goal in ys else {},
                               target=RULE_GOAL if goal == RULE_GOAL else 'trailing' if goal in TRAIL_NAMES
                               else 'whole_trade' if dict(EXIT_GOALS)[goal] is None else f'hold_{dict(EXIT_GOALS)[goal]}m')
        if goal in TRAIL_NAMES:    # a trailing goal won: its model on all checkpoints (the bot moves the stop with it)
            spec = next(t for t in TRAIL_GOALS if t[0] == goal)
            try:
                exit_model = trail_fit(X, names, cols, use, trail_rows(np.ones(len(X), bool), rng),
                                       np.concatenate(win_train), ex_train, spec, settings, lam)
                exit_names, objective = use + ['trail_distance'], 'l2'
                exit_trail = dict(goal=goal, mults=list(spec[2]), unit=spec[3], after_profit=spec[1])
            except Exception as exc:
                report['trail_error'] = 'final: ' + type(exc).__name__ + ': ' + str(exc)[:200]
                goal = EXIT_GOALS[0][0]
                threshold = None
        if goal != RULE_GOAL and exit_model is None:   # the rule won the mean check (or last time, no check now)
            if goal not in ys:
                goal = EXIT_GOALS[0][0]
            if objective not in EXIT_OBJECTIVES:
                objective = EXIT_OBJECTIVES[0]
            exit_model = train_exit(X[:, cols], ys[goal], use, objective)
            exit_names = use
        del X, ys
    if exit_model is None and goal != RULE_GOAL and champ and champ[1] is not None:
        exit_model, exit_names = champ[1], champ[2].get('exit_names')   # never without exit AI
        objective, goal = champ[2].get('exit_objective'), champ[2].get('exit_goal')
        exit_trail = champ[2].get('exit_trail')
    if threshold is None:
        threshold = first_set(info.get('exit_threshold'), settings.exit_margin_pct)
    report['exit_scores'] = exit_scores
    report['timing']['exit'] = round(time.time() - started)
    LEDGER.write_text(json.dumps(ledger, default=str), encoding='utf8')
    gate = gate_of(best, entry_meta)
    meta = dict(names=entry_names, exit_names=exit_names, entry_variant=best, recipe=best, lam=entry_meta.get('lam'),
                gate_names=gate[1] if gate else None, level_bias=entry_meta.get('level_bias'),
                fit_end=entry_meta['fit_end'], exit_mode='AI' if exit_model is not None else 'RULE', basis=basis,
                test=report['test'], scores=scores, forward=forward, exit_scores=exit_scores,
                exit_threshold=threshold, exit_objective=objective, exit_goal=goal, exit_trail=exit_trail,
                trained=time.time(), settings=settings.model_dump(),
                target=entry_meta.get('target') or target_of(best))
    model_id = save(entry_model, exit_model, meta, gate=gate[0] if gate else None)
    set_champion(model_id, dict(recipe=best, entry=best, target=meta['target'], exit='AI' if exit_model is not None else 'RULE',
                                exit_threshold=threshold))
    prune(model_id)
    kept = best == current
    report['recipe'] = best
    report['result'] = (f'recipe {best} kept, retrained' if kept else f'recipe {best} replaces {current}') + \
        f' (model {model_id}, basis {basis}, exit threshold {threshold})'
    return finish(report)


def side_check(score, recipe, limit=SIDE_LIMIT):
    """Share of longs of the chosen recipe on the test; a warning when one side took more than `limit` of the trades
    (one 48 h window favours one side: the forward test shows whether the recipe really picks coins)."""
    if not score or not score.get('trades') or score.get('long') is None:
        return None
    share = score['long'] / score['trades']
    out = dict(recipe=recipe, long_share=round(share, 3), trades=score['trades'])
    if max(share, 1 - share) > limit:
        out['warning'] = ('LONG' if share > 0.5 else 'SHORT') + f' {round(100 * max(share, 1 - share))} %'
    return out


def data_time_of(data, minutes_rows):
    """Decision time (end of the minute) of exit rows given as minute indices of a coin's grid from data.load()."""
    return data.span[0] // 60 * 60 + (np.asarray(minutes_rows) + 1) * 60


def long_report():
    """Last long training (started, depth = days of history it had), {} = never; for the service's start."""
    try:
        return json.loads(LONG_REPORT.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {}


def run_long(settings=None, store=None, now=None, universe=None, depth=0):
    """Working models of the long variants on everything with complete labels; the hourly run scores them on the
    hours that come after (forward test) and on its 48 h test while they have not seen it."""
    settings = settings or Settings()
    store = store or BarStore()
    rng = np.random.default_rng(int(time.time()))
    started = time.time()
    symbols, members = coins(store, universe, settings)
    last = max((store.last_minute(s) or 0) for s in ['BTCUSDT', 'ETHUSDT'] + list(symbols[:5])) if symbols else 0
    horizon = settings.label_horizon_min * 60
    complete = (now or last + 60) - horizon
    # only as far back as the history reaches (no need to load a year of empty days)
    deepest = max(d for _, d, _ in LONG_VARIANTS)
    longest = min(deepest, max(60, depth + 7)) if depth else deepest
    data = Dataset(store, symbols, complete - longest * 86400, complete, settings,
                   sparse_before=complete - settings.train_days * 86400, members=members, targets=TARGETS)
    report = dict(started=started, symbols=len(symbols), rows=int(len(data.time)), features=len(data.names or []),
                  fit_end=complete, variants={}, depth=depth)
    if not len(data.time):
        report['error'] = 'no data'
    else:
        info = champion_info()
        try:
            champ = load(info['id']) if info.get('id') else None
        except Exception:
            champ = None
        report['entry_labels'] = exit_labels(data, champ, exit_ai_of(champ, info, settings), settings, rng,
                                             now or last + 60)
        first = float(data.time.min())
        for tag, days, lam in LONG_VARIANTS:
            lam = settings.hold_cost_pct_per_h if lam is None else lam
            target = target_of(tag)
            # a longer label (goal: 12 h) is complete only that much earlier
            fit_end = (now or last + 60) - scored_horizon_min(target, settings) * 60
            fit_end = min(complete, fit_end)
            mask = (data.time >= fit_end - days * 86400) & (data.time <= fit_end)
            # history does not reach back that far yet (for 90 % of the coins, or at all)
            if (depth and days > depth + 7) or first > complete - days * 86400 + 7 * 86400:
                report['variants'][tag] = dict(skipped='history too short')
                continue
            X, y, names = data.entry_training(mask, rng, lam, limit=LONG_ROWS, target=target)
            if len(y) < 5000:
                report['variants'][tag] = dict(skipped=f'{len(y)} rows')
                continue
            model = train_entry(X, y, names)
            del X, y
            save_booster(model, LONG / tag, dict(names=names, tag=tag, days=days, lam=lam, rows=int(mask.sum()),
                                                 fit_end=fit_end, trained=time.time(), target=target))
            report['variants'][tag] = dict(rows=int(mask.sum()), features=len(names) - len(EXTRA_ENTRY))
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


def coins(store, given, settings):
    """Coins to train on and the days of each (universe.py lists); without lists: today's coins, all days."""
    if given:
        return given, None
    history = universe.load()
    if history:
        today = max(history)
        members = universe.members(history, today - (settings.long_days + settings.history_days + 3), today)
        have = set(store.symbols())
        return sorted(s for s in members if s in have), members
    return current_universe(store), None


def current_universe(store):
    p = HOME / 'universe.json'
    if p.exists():
        return json.loads(p.read_text(encoding='utf8'))['symbols']
    return store.symbols()


def pid_alive(pid):
    """True while process `pid` runs. On Windows os.kill(pid, 0) would END the process, so ask the kernel instead."""
    if pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_holder_alive():
    """The lock holds the trainer's PID (27.10). A lock left by a reboot or a killed trainer (its process is gone) must not
    refuse every hourly training for 6 h; a lock without a PID (older code) counts as alive until it is 6 h old."""
    try:
        if time.time() - LOCK.stat().st_mtime >= 6 * 3600:
            return False
        text = LOCK.read_text(encoding='ascii').strip()
    except (OSError, ValueError):
        return False
    return pid_alive(int(text)) if text.isdigit() else True


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if lock_holder_alive():
            print('training already running')
            sys.exit(BUSY)   # the scanner retries a refused long run instead of waiting 6 h (27.10)
        print('stale train.lock (its training is gone): taken over')
        LOCK.unlink(missing_ok=True)
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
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
