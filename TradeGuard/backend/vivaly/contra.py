"""«Контр-пробой» (owner 1.11.2026): one rule instead of the AI models, paper and real alike.

Signal (checked every minute on every coin of the list, the research of 31.10-1.11 in
_research / idealnye_vhody_2026-11-01, 3 months x 270 coins: +0.47 % per trade after costs with the 5 % stop, 1530 trades):
- the minute is "explosive": ATR(28 minutes) / price is in the top CONTRA quantile (Settings.contra_quantile, 0.5 %) of the
  coin's own minutes over the last Settings.contra_lookback_days; one signal per coin per Settings.contra_dedupe_min (60);
- the minute closed ABOVE the previous day's high -> SHORT, BELOW the previous day's low -> LONG. The day levels are
  measured Settings.contra_level_lag_min (240) minutes earlier, so the move itself does not shift them.
- entry at market right after the minute closes; hard stop Settings.contra_stop_pct (5 %) of the entry price on the exchange
  (paper: by quotes and candle wicks); closed at market after Settings.contra_hold_min (60) minutes. No take, no trailing,
  no break-even (all of them were worse on the history).

Filter ladder (owner 1.11, fully automatic): LEVELS from 'none' to the strictest 'volume'; every hour the level goes one step
up (stricter) when the last Settings.contra_ladder_window_h hours had at least contra_ladder_up_trades entries and one step
down when they had none. Each level is one condition on the signal's context: atr15 (15-minute ATR >= contra_filter_atr15_pct
of the price), move4h (|move over 4 h| >= contra_filter_move4h_pct), volume (the day's turnover >= contra_filter_volume x the
week's daily mean). On the history: none +0.47 % (1530 trades), atr15 +0.86 (677), move4h +1.17 (525), volume +0.91 (369).

Evaluator (owner 1.11: only because it passed the honest test, ocenshchik_test.md): a small LightGBM on the signal's context
(FEATURES) predicts the net % of the trade; the signal is taken when the prediction is above Settings.contra_eval_min_pct (0).
Learned on Aug-Sep, checked on Oct: top 20 % +0.52 %, bottom 20 % -0.08 %; as the filter "prediction > 0" it keeps 3/4 of the
signals and lifts the mean from +0.24 to +0.36 %. Retrained once a day (run()); the new model replaces the working one only
when it ranks the signals since the working one went to work at least as well (fresh rows, never seen by the working one).

Nothing here looks into the future: every feature uses minutes up to the signal minute, the levels four hours earlier.
"""
import json
import os
import time
import numpy as np
from .bars import BarStore, C, COLS
from .config import HOME, Settings
from . import universe

TARGET = 'contra'
TITLE = 'Контр-пробой'
FOLDER = HOME / 'models' / 'contra'
REPORT = HOME / 'contra_training.json'
HISTORY = HOME / 'contra_history.jsonl'
LOCK = HOME / 'contra_train.lock'
DAY = 1440
WEEK = 7 * DAY
LEVELS = ('none', 'atr15', 'move4h', 'volume')
LEVEL_TITLE = {'none': 'без фильтра', 'atr15': 'размах 15 минут', 'move4h': 'ход за 4 часа', 'volume': 'объём дня'}
# the context of a signal, computed from the coin's minutes up to the signal minute (order = the model's columns)
FEATURES = ['ret_4h', 'ret_1d', 'ret_3d', 'ret_7d', 'pos_1d', 'pos_7d', 'break_1d_hi', 'break_1d_lo', 'break_7d_hi',
            'break_7d_lo', 'up_share_4h', 'slope_4h', 'slope_1d', 'compress_4h_vs_1d', 'compress_1d_vs_7d', 'hh_hl_4h',
            'slope_hi_4h', 'slope_lo_4h', 'vol_1d_vs_7d', 'atr15_pct', 'atr28_pct', 'atr28_rel', 'minute_ret', 'taker_share',
            'vol_minute_vs_1h', 'spread_bps', 'btc_ret_4h', 'btc_ret_1d', 'side', 's_ret_4h', 's_ret_1d', 's_btc_4h', 's_minute']
EVAL_PARAMS = dict(objective='regression', learning_rate=0.03, num_leaves=7, min_data_in_leaf=30, feature_fraction=0.7,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=2)
EVAL_ROUNDS = 150
EVAL_MIN_ROWS = 200          # fewer labelled signals: no evaluator is made


# ------------------------------------------------------------------ rolling helpers (NaN = unknown minute)
def rolling_ext(a, w, fn):
    """Max (fn=np.fmax) or min (np.fmin) of a[i-w+1 .. i] for every i (shorter windows at the start), O(n)."""
    a = np.asarray(a, np.float64)
    n = len(a)
    if n == 0 or w <= 1:
        return a.copy()
    pad = (-n) % w
    b = np.concatenate([a, np.full(pad, np.nan)]).reshape(-1, w)
    pre = fn.accumulate(b, axis=1).ravel()[:n]
    suf = fn.accumulate(b[:, ::-1], axis=1)[:, ::-1].ravel()[:n]
    out = pre.copy()
    i = np.arange(w - 1, n)
    out[i] = fn(suf[i - w + 1], pre[i])
    return out


def rolling_mean(a, w, min_count=None):
    """Mean of the known values in a[i-w+1 .. i]; NaN when fewer than min_count (default: half the window) are known."""
    a = np.asarray(a, np.float64)
    ok = np.isfinite(a)
    s = np.concatenate([[0.0], np.cumsum(np.where(ok, a, 0.0))])
    k = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(len(a))
    lo = np.maximum(0, i - w + 1)
    total, count = s[i + 1] - s[lo], k[i + 1] - k[lo]
    need = (w // 2) if min_count is None else min_count
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(count >= max(1, need), total / np.maximum(count, 1), np.nan)


def rolling_sum(a, w):
    a = np.asarray(a, np.float64)
    s = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(a), a, 0.0))])
    i = np.arange(len(a))
    return s[i + 1] - s[np.maximum(0, i - w + 1)]


def shift(a, k):
    """a[i-k] for every i (NaN at the start)."""
    out = np.full(len(a), np.nan)
    if k < len(a):
        out[k:] = a[:len(a) - k]
    return out


def true_range(x):
    h, lo, c = x[:, C['high']], x[:, C['low']], x[:, C['close']]
    pc = shift(c, 1)
    return np.fmax(h - lo, np.fmax(np.abs(h - pc), np.abs(lo - pc)))


def atr_pct(x, minutes):
    """ATR over `minutes` as a fraction of the close (the volatility measure of the signal)."""
    return rolling_mean(true_range(x), minutes, min_count=max(2, minutes * 2 // 3)) / x[:, C['close']]


def threshold(atr28, settings: Settings, mask=None):
    """The coin's own bar of an explosive minute: the contra_quantile of its ATR28 / price over the known minutes
    (mask: only these minutes count, e.g. the days the coin was in the list)."""
    v = atr28[np.isfinite(atr28) & (mask if mask is not None else True)]
    if len(v) < settings.contra_min_minutes:
        return np.nan
    return float(np.quantile(v, settings.contra_quantile))


# ------------------------------------------------------------------ the signal and its context
def levels(x, lag):
    """Previous-day and previous-week high / low as they were `lag` minutes before each minute."""
    h, lo = x[:, C['high']], x[:, C['low']]
    return (shift(rolling_ext(h, DAY, np.fmax), lag), shift(rolling_ext(lo, DAY, np.fmin), lag),
            shift(rolling_ext(h, WEEK, np.fmax), lag), shift(rolling_ext(lo, WEEK, np.fmin), lag))


def sides(x, atr28, thr, settings: Settings):
    """Per minute: +1 LONG (closed below the previous day's low), -1 SHORT (above its high), 0 none. Only explosive minutes
    (ATR28 / price >= thr) with a known close; the levels are measured contra_level_lag_min earlier."""
    c = x[:, C['close']]
    hi1, lo1, _, _ = levels(x, settings.contra_level_lag_min)
    hot = np.isfinite(atr28) & (atr28 >= thr) & np.isfinite(c) & np.isfinite(hi1) & np.isfinite(lo1)
    side = np.zeros(len(c), np.int8)
    side[hot & (c > hi1)] = -1
    side[hot & (c < lo1)] = 1
    return side


def title2(settings: Settings):
    """The name of the filtered variant (paper K2, real «с фильтром»): «Контр-пробой +1,8»."""
    return f'{TITLE} +{settings.contra_min_spike_pct:g}'.replace('.', ',')


def spike_pct(x, at, side, minutes):
    """How far the price ran in the breakout's direction (against the trade) over the last `minutes` minutes up to the close
    of minute `at`, in % (NaN when unknown): -side * (close[at] / close[at - minutes] - 1)."""
    at, side = np.asarray(at, np.int64), np.asarray(side, np.float64)
    c = x[:, C['close']]
    prev = np.where(at - minutes >= 0, c[np.maximum(at - minutes, 0)], np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        return 100 * -side * (c[at] / prev - 1)


def spike_ok(x, at, side, settings: Settings):
    """The spike filter (owner 1.11): the run of contra_spike_min minutes must be >= contra_min_spike_pct % (0 = off)."""
    if settings.contra_min_spike_pct <= 0:
        return np.ones(len(at), bool)
    sp = spike_pct(x, at, side, settings.contra_spike_min)
    return np.isfinite(sp) & (sp >= settings.contra_min_spike_pct)


def dedupe(idx, side, every):
    """One signal per `every` minutes: the first of a run (a coin's explosion lasts several minutes)."""
    keep, last = [], -10 ** 9
    for i, s in zip(idx, side):
        if i - last >= every:
            keep.append(i)
            last = i
    return np.asarray(keep, np.int64)


def context(x, at, side, atr28, thr, btc=None):
    """FEATURES of the signals at rows `at` (sides +1 / -1): the context of the coin before the explosive minute.
    btc: BTC close on the coin's minute grid (None = unknown). Returns len(at) x len(FEATURES)."""
    at = np.asarray(at, np.int64)
    side = np.asarray(side, np.float64)
    c, o, h, lo = x[:, C['close']], x[:, C['open']], x[:, C['high']], x[:, C['low']]
    qv, tb = x[:, C['quote_volume']], x[:, C['taker_buy_quote']]
    n = len(c)
    f = {}
    ci = c[at]
    back = lambda k: c[np.maximum(at - k, 0)] * np.where(at - k >= 0, 1.0, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        f['ret_4h'], f['ret_1d'] = ci / back(240) - 1, ci / back(DAY) - 1
        f['ret_3d'], f['ret_7d'] = ci / back(3 * DAY) - 1, ci / back(WEEK) - 1
        hi1n, lo1n = rolling_ext(h, DAY, np.fmax), rolling_ext(lo, DAY, np.fmin)
        hi7n, lo7n = rolling_ext(h, WEEK, np.fmax), rolling_ext(lo, WEEK, np.fmin)
        f['pos_1d'] = (ci - lo1n[at]) / (hi1n[at] - lo1n[at])
        f['pos_7d'] = (ci - lo7n[at]) / (hi7n[at] - lo7n[at])
        hi1, lo1, hi7, lo7 = (v[at] for v in levels(x, 240))
        f['break_1d_hi'], f['break_1d_lo'] = ci / hi1 - 1, ci / lo1 - 1
        f['break_7d_hi'], f['break_7d_lo'] = ci / hi7 - 1, ci / lo7 - 1
        r1 = c / shift(c, 1) - 1
        f['up_share_4h'] = rolling_mean((r1 > 0).astype(np.float64), 240)[at]
        m60, m240, m1440 = rolling_mean(c, 60), rolling_mean(c, 240), rolling_mean(c, DAY)
        f['slope_4h'] = (m60[at] - m240[at]) / ci                  # the last hour against the 4 hours
        f['slope_1d'] = (m240[at] - m1440[at]) / ci                # the 4 hours against the day
        hi4, lo4 = rolling_ext(h, 240, np.fmax), rolling_ext(lo, 240, np.fmin)
        f['compress_4h_vs_1d'] = (hi4[at] - lo4[at]) / (hi1n[at] - lo1n[at])
        f['compress_1d_vs_7d'] = (hi1n[at] - lo1n[at]) / (hi7n[at] - lo7n[at])
        # higher highs minus lower lows over the 4 hours before the signal, in 15-minute blocks (-1 .. 1)
        bh, bl = rolling_ext(h, 15, np.fmax), rolling_ext(lo, 15, np.fmin)
        blocks = at[:, None] - 15 * np.arange(1, 17)[None, :]
        ok = blocks - 15 >= 0
        bi, bp = np.maximum(blocks, 0), np.maximum(blocks - 15, 0)
        f['hh_hl_4h'] = np.where(ok, (bh[bi] > bh[bp]).astype(float) - (bl[bi] < bl[bp]), 0.0).sum(1) / 16
        h2, l2 = rolling_ext(h, 120, np.fmax), rolling_ext(lo, 120, np.fmin)
        f['slope_hi_4h'] = (h2[at] - shift(h2, 120)[at]) / ci       # the last 2 hours' high against the 2 before
        f['slope_lo_4h'] = (l2[at] - shift(l2, 120)[at]) / ci
        f['vol_1d_vs_7d'] = rolling_sum(qv, DAY)[at] / (rolling_sum(qv, WEEK)[at] / 7)
        f['atr15_pct'] = atr_pct(x, 15)[at]
        f['atr28_pct'] = atr28[at]
        f['atr28_rel'] = atr28[at] / thr
        f['minute_ret'] = ci / o[at] - 1
        f['taker_share'] = tb[at] / qv[at]
        f['vol_minute_vs_1h'] = qv[at] / rolling_mean(qv, 60)[at]
        f['spread_bps'] = x[at, C['spread_bps']]
        if btc is not None and len(btc) == n:
            bb = lambda k: btc[np.maximum(at - k, 0)] * np.where(at - k >= 0, 1.0, np.nan)
            f['btc_ret_4h'], f['btc_ret_1d'] = btc[at] / bb(240) - 1, btc[at] / bb(DAY) - 1
        else:
            f['btc_ret_4h'] = f['btc_ret_1d'] = np.full(len(at), np.nan)
        f['side'] = side
        f['s_ret_4h'], f['s_ret_1d'] = side * f['ret_4h'], side * f['ret_1d']
        f['s_btc_4h'], f['s_minute'] = side * f['btc_ret_4h'], side * f['minute_ret']
    out = np.column_stack([np.asarray(f[k], np.float64) for k in FEATURES]) if len(at) else np.empty((0, len(FEATURES)))
    out[~np.isfinite(out)] = np.nan
    return out


def filter_ok(level, feats, settings: Settings):
    """Does the signal (one FEATURES row) pass the ladder level? Unknown values do not pass."""
    name = LEVELS[int(level)] if isinstance(level, (int, np.integer)) else level
    v = dict(zip(FEATURES, np.asarray(feats, np.float64)))
    if name == 'none':
        return True
    if name == 'atr15':
        return bool(v['atr15_pct'] * 100 >= settings.contra_filter_atr15_pct)
    if name == 'move4h':
        return bool(abs(v['ret_4h']) * 100 >= settings.contra_filter_move4h_pct)
    if name == 'volume':
        return bool(v['vol_1d_vs_7d'] >= settings.contra_filter_volume)
    return False


def filter_values(feats):
    """The three filter values of a signal for the page (percent / ratio), None when unknown."""
    v = dict(zip(FEATURES, np.asarray(feats, np.float64)))
    f = lambda z: None if not np.isfinite(z) else round(float(z), 3)
    return dict(atr15_pct=f(v['atr15_pct'] * 100), move4h_pct=f(v['ret_4h'] * 100), volume_x=f(v['vol_1d_vs_7d']))


# ------------------------------------------------------------------ outcomes for the evaluator's label
def outcomes(x, at, side, settings: Settings):
    """Net % of the price of the trade entered at the close of minute `at` (side +1 / -1), stop contra_stop_pct, closed at the
    close of minute at + contra_hold_min; NaN when the path runs past the data or over unknown minutes. A stop fills at its
    level or at the minute open beyond it. Costs: the round trip (fees + slippage), like paper and real."""
    at, side = np.asarray(at, np.int64), np.asarray(side, np.float64)
    m, stop, cost = settings.contra_hold_min, settings.contra_stop_pct / 100, settings.round_trip_cost()
    n = len(x)
    idx = np.minimum(at[:, None] + np.arange(1, m + 1)[None, :], n - 1)
    e = x[at, C['close']][:, None]
    s = side[:, None]
    hi, lo, opn, clo = x[idx, C['high']] / e - 1, x[idx, C['low']] / e - 1, x[idx, C['open']] / e - 1, x[idx, C['close']] / e - 1
    adv = np.where(s > 0, lo, -hi)
    hit = adv <= -stop
    first = np.where(hit.any(1), hit.argmax(1), m)
    rows = np.arange(len(at))
    fill_ = np.minimum(-stop, (s * opn)[rows, np.minimum(first, m - 1)])
    gross = np.where(first < m, fill_, (s * clo)[:, -1])
    bad = (at + m >= n) | ~np.isfinite(x[idx, C['close']]).all(1) | ~np.isfinite(e[:, 0])
    return np.where(bad, np.nan, (gross - cost) * 100)


# ------------------------------------------------------------------ one coin: signals of a span (training and tests)
def scan(t, x, settings: Settings, btc=None, thr=None, mask=None):
    """All signals of the coin over the loaded minutes: dict(at, side, feats, thr); thr: the explosive bar (computed from
    this span when None, as in training; the live bot uses the last contra_lookback_days). mask: the minutes the coin was in
    the list (the bar and the signals come only from them, like the running bot that scans the list's coins)."""
    atr28 = atr_pct(x, settings.contra_atr_min)
    if thr is None:
        thr = threshold(atr28, settings, mask)
    if not np.isfinite(thr):
        return dict(at=np.empty(0, np.int64), side=np.empty(0, np.int8), feats=np.empty((0, len(FEATURES))), thr=thr)
    side = sides(x, atr28, thr, settings)
    if mask is not None:
        side = np.where(mask, side, 0)
    idx = np.flatnonzero(side)
    at = dedupe(idx, side[idx], settings.contra_dedupe_min)
    return dict(at=at, side=side[at], feats=context(x, at, side[at], atr28, thr, btc), thr=thr,
                spike=spike_pct(x, at, side[at], settings.contra_spike_min))   # K2 / real «с фильтром»: spike_ok()


def btc_on_grid(store: BarStore, t, start, end):
    """BTC close on the coin's minute grid (carried forward over holes), None without BTC history."""
    bt, bx = store.load('BTCUSDT', start, end)
    c = bx[:, C['close']]
    if not np.isfinite(c).any():
        return None
    pos = np.searchsorted(bt, t, side='right') - 1
    out = np.where(pos >= 0, c[np.maximum(pos, 0)], np.nan)
    ok = np.isfinite(out)
    if not ok.any():
        return None
    last = np.maximum.accumulate(np.where(ok, np.arange(len(out)), 0))
    return out[last]


def build_rows(store: BarStore, symbols, start, end, settings: Settings, log=None, members=None):
    """Labelled signals of the coins in [start, end) (seconds): dict(t, symbol, side, feats, net). The coin's bar is
    computed from the loaded span (contra_lookback_days before `start` are loaded as warm-up and not used as rows).
    members: symbol -> set of day numbers the coin was in the list (universe.members): only those minutes give signals, as
    the running bot scans only the list's coins (the research of 1.11 was on the list's coins: +0.47 % per trade; on every
    coin with the turnover it was +0.07 %)."""
    warm = start - settings.contra_lookback_days * 86400
    T, S, D, F, Y = [], [], [], [], []
    for k, sym in enumerate(symbols):
        t, x = store.load(sym, warm, end)
        if len(t) < settings.contra_min_minutes or not np.isfinite(x[:, C['close']]).any():
            continue
        mask = None
        if members is not None:
            days = members.get(sym)
            if not days:
                continue
            mask = np.isin(t // 86400, np.fromiter(days, np.int64))
            if mask.sum() < settings.contra_min_minutes:
                continue
        got = scan(t, x, settings, btc_on_grid(store, t, warm, end), mask=mask)
        at = got['at']
        keep = t[at] >= start
        if not keep.any():
            continue
        at, side, feats = at[keep], got['side'][keep], got['feats'][keep]
        net = outcomes(x, at, side, settings)
        T.append(t[at]); S.extend([sym] * len(at)); D.append(side); F.append(feats); Y.append(net)
        if log and k % 25 == 0:
            log(f'{k + 1}/{len(symbols)} coins, {sum(len(v) for v in T)} signals')
    if not T:
        return dict(t=np.empty(0, np.int64), symbol=np.empty(0, object), side=np.empty(0, np.int8),
                    feats=np.empty((0, len(FEATURES))), net=np.empty(0))
    return dict(t=np.concatenate(T), symbol=np.array(S, object), side=np.concatenate(D), feats=np.vstack(F), net=np.concatenate(Y))


# ------------------------------------------------------------------ evaluator: fit, score, champion
def fit(feats, net, seed=1):
    import lightgbm as lgb
    ok = np.isfinite(net)
    return lgb.train(dict(EVAL_PARAMS, seed=seed), lgb.Dataset(feats[ok], net[ok], feature_name=FEATURES, free_raw_data=False),
                     num_boost_round=EVAL_ROUNDS)


def predict(booster, feats):
    feats = np.asarray(feats, np.float64)
    if booster is None or not len(feats):
        return np.full(len(feats), np.nan)
    return np.asarray(booster.predict(feats.reshape(len(feats), -1), num_threads=1), np.float64)


def ranking(pred, net):
    """How a model sorts the trades: mean net of its top 20 % and bottom 20 %, their gap, the mean of what it takes (pred > 0).
    None with fewer than 10 trades."""
    ok = np.isfinite(pred) & np.isfinite(net)
    p, y = pred[ok], net[ok]
    if len(y) < 10:
        return None
    q = np.quantile(p, [0.2, 0.8])
    top, bot, taken = y[p >= q[1]], y[p <= q[0]], y[p > 0]
    return dict(trades=int(len(y)), top20=round(float(top.mean()), 3), bottom20=round(float(bot.mean()), 3),
                gap=round(float(top.mean() - bot.mean()), 3), all=round(float(y.mean()), 3),
                taken=int(len(taken)), taken_mean=round(float(taken.mean()), 3) if len(taken) else None,
                spearman=round(float(np.corrcoef(np.argsort(np.argsort(p)), np.argsort(np.argsort(y)))[0, 1]), 3))


def champion_info():
    p = FOLDER / 'champion.json'
    try:
        return json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
    except ValueError:
        return {}


def load():
    """The working evaluator: dict(id, version, booster, since, trained, rows) or None (no evaluator = every signal passes)."""
    info = champion_info()
    if not info.get('id'):
        return None
    folder = FOLDER / info['id']
    if not (folder / 'eval.txt').exists():
        return None
    import lightgbm as lgb
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    if meta.get('names') != FEATURES:
        return None            # another feature set: the next training makes a new one
    return dict(id=info['id'], version=info.get('version'), booster=lgb.Booster(model_file=str(folder / 'eval.txt')),
                since=info.get('since'), trained=meta.get('trained'), rows=meta.get('rows'))


def save(booster, meta, replace=True):
    """Writes the model under FOLDER/<id>; replace: it becomes the champion (version k<n>, since now)."""
    cid = time.strftime('%Y%m%d_%H%M%S') + '_' + os.urandom(2).hex()
    folder = FOLDER / cid
    folder.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(folder / 'eval.txt'))
    (folder / 'meta.json').write_text(json.dumps(dict(meta, names=FEATURES), ensure_ascii=False, default=float), encoding='utf8')
    if replace:
        info = champion_info()
        n = int(str(info.get('version') or 'k0')[1:] or 0) + 1
        tmp = FOLDER / 'champion.tmp'
        tmp.write_text(json.dumps(dict(id=cid, version=f'k{n}', since=time.time())), encoding='utf8')
        tmp.replace(FOLDER / 'champion.json')
    return cid


def last_report():
    try:
        return json.loads(REPORT.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return None


def finish(report):
    report['seconds'] = round(time.time() - report['started'], 1)
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = REPORT.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding='utf8')
    tmp.replace(REPORT)
    try:
        with HISTORY.open('a', encoding='utf8') as f:
            f.write(json.dumps(report, ensure_ascii=False, default=str) + '\n')
    except OSError:
        pass
    return report


def training_members(settings: Settings, now):
    """symbol -> days of the training window the coin was in the list (universe.py); the rows come only from them."""
    today = int(now) // 86400
    return universe.members(universe.load(), today - settings.contra_eval_days - 1, today)


def champion_step(rows, old, settings: Settings, now, log=None):
    """Owner 1.11 (honest rule): the new evaluator replaces the working one only on the rows since the working one went to
    work (fresh, it never saw them), both models judged there, the candidate learned only before them. Needs
    contra_eval_min_fresh fresh rows; fewer = the working one stays («рано судить»). No working one: the first model with
    EVAL_MIN_ROWS rows goes in. Returns (deploy: bool, report dict)."""
    t, feats, net = rows['t'], rows['feats'], rows['net']
    labelled = np.isfinite(net)
    rep = dict(rows=int(labelled.sum()))
    if labelled.sum() < EVAL_MIN_ROWS:
        return False, dict(rep, reason='мало сигналов с итогом', need=EVAL_MIN_ROWS)
    if old is None:
        return True, dict(rep, reason='первый оценщик')
    since = float(old.get('since') or 0)
    fresh = labelled & (t >= since)
    rep.update(old_version=old.get('version'), fresh=int(fresh.sum()), since=since)
    if fresh.sum() < settings.contra_eval_min_fresh:
        return False, dict(rep, reason='рано судить: мало свежих сигналов после прежнего оценщика', need=settings.contra_eval_min_fresh)
    before = labelled & (t < since)
    if before.sum() < EVAL_MIN_ROWS:
        return False, dict(rep, reason='мало сигналов до свежих часов для честного кандидата')
    cand = fit(feats[before], net[before])
    new_r, old_r = ranking(predict(cand, feats[fresh]), net[fresh]), ranking(predict(old['booster'], feats[fresh]), net[fresh])
    rep.update(new=new_r, old=old_r)
    better = new_r is not None and old_r is not None and new_r['gap'] >= old_r['gap'] + settings.contra_eval_step_pct
    return better, dict(rep, reason='новый сортирует свежие сигналы лучше' if better else 'прежний сортирует свежие сигналы не хуже')


def run(settings: Settings | None = None, store: BarStore | None = None, now=None, log=print):
    """One training (daily, engine.trainer_loop): labelled signals of the last contra_eval_days, the champion step, the new
    model fitted on everything when it goes in. Writes REPORT / HISTORY and the models under FOLDER."""
    settings = settings or Settings()
    store = store or BarStore()
    now = now or time.time()
    report = dict(kind='contra', started=now)
    try:
        if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 2 * 3600:
            return finish(dict(report, error='another training runs', result='busy'))
        HOME.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(str(os.getpid()), encoding='utf8')
        members = training_members(settings, now)
        syms = sorted(members)
        start = int(now) - settings.contra_eval_days * 86400
        end = int(now) // 60 * 60 - (settings.contra_hold_min + 2) * 60     # the last trades need their 60 minutes
        log(f'contra: {len(syms)} coins, window {settings.contra_eval_days} days')
        rows = build_rows(store, syms, start, end, settings, log, members)
        old = load()
        deploy, step = champion_step(rows, old, settings, now, log)
        report.update(coins=len(syms), signals=int(len(rows['t'])), step=step)
        if deploy:
            booster = fit(rows['feats'], rows['net'])
            labelled = np.isfinite(rows['net'])
            cid = save(booster, dict(trained=now, rows=int(labelled.sum()), window_days=settings.contra_eval_days,
                                     fit=ranking(predict(booster, rows['feats'][labelled]), rows['net'][labelled]),
                                     step=step))
            info = champion_info()
            report.update(result='new', id=cid, version=info.get('version'))
        else:
            report.update(result='kept', version=(old or {}).get('version'))
    except Exception as exc:
        report.update(error=f'{type(exc).__name__}: {exc}'[:300])
        if log:
            log('contra: ' + report['error'])
    finally:
        LOCK.unlink(missing_ok=True)
    return finish(report)


# ------------------------------------------------------------------ the live side (engine.py)
class Live:
    """State of the rule in the running bot: the coins' bars (hourly), the filter ladder, the evaluator, the recent signals."""

    def __init__(self, store, settings: Settings):
        self.store, self.settings = store, settings
        self.thr = {}                     # symbol -> (computed at, bar)
        self.last_signal = {}             # symbol -> minute of its last signal (one per contra_dedupe_min)
        self.ladder = store.get('contra_ladder') or dict(level=0, changed=None, checked=None, steps=[])
        self.recent = store.get('contra_recent') or []        # the last signals for the page
        self.model = None
        self.model_stamp = None
        self.model_error = None
        self.today = dict(signals=0, taken=0, day=None)

    # -- models
    def load_model(self):
        p = FOLDER / 'champion.json'
        stamp = p.stat().st_mtime if p.exists() else None
        if stamp == self.model_stamp and (self.model is not None or stamp is None):
            return
        try:
            self.model = load()
            self.model_error = None
        except Exception as exc:
            self.model_error = type(exc).__name__ + ': ' + str(exc)[:160]
        self.model_stamp = stamp

    # -- the bar of each coin
    def bar(self, sym, t, x, now):
        """ATR28 / price quantile of the coin's last contra_lookback_days (recomputed once an hour)."""
        got = self.thr.get(sym)
        if got and now - got[0] < 3600:
            return got[1]
        s = self.settings
        keep = t >= now - s.contra_lookback_days * 86400
        thr = threshold(atr_pct(x[keep], s.contra_atr_min), s) if keep.any() else np.nan
        self.thr[sym] = (now, thr)
        return thr

    def signal(self, sym, t, x, now, btc=None):
        """The coin's last closed minute: a signal dict (side, feats, filters, thr, atr) or None. One per contra_dedupe_min.
        btc: BTC's close on the coin's minute grid, or a function that returns it (called only for a signal)."""
        s = self.settings
        if len(t) < s.contra_atr_min + 2 or not np.isfinite(x[-1, C['close']]):
            return None
        last = int(t[-1])
        if last - self.last_signal.get(sym, -10 ** 9) < s.contra_dedupe_min * 60:
            return None
        thr = self.bar(sym, t, x, now)
        if not np.isfinite(thr):
            return None
        tail = x[-(s.contra_atr_min + 1):]
        atr = float(atr_pct(tail, s.contra_atr_min)[-1])
        if not np.isfinite(atr) or atr < thr:
            return None
        atr28 = atr_pct(x, s.contra_atr_min)            # the explosive minute is rare: the full context only then
        side = sides(x, atr28, thr, s)[-1]
        if not side:
            return None
        i = len(x) - 1
        if callable(btc):                                # the engine gives BTC's closes only when a signal needs them
            btc = btc()
        feats = context(x, [i], [side], atr28, thr, btc)[0]
        self.last_signal[sym] = last
        spike = float(spike_pct(x, [i], [side], s.contra_spike_min)[0])   # the run before the entry (K2 / real «с фильтром»)
        return dict(symbol=sym, t=last, side='LONG' if side > 0 else 'SHORT', feats=feats, thr=thr, atr28_pct=atr,
                    spike_pct=spike, spike_ok=bool(spike_ok(x, [i], [side], s)[0]), filters=filter_values(feats),
                    level=self.level_name())

    # -- the filter ladder
    def level_name(self):
        return LEVELS[int(self.ladder.get('level', 0))]

    def passes(self, feats):
        return filter_ok(self.level_name(), feats, self.settings)

    def ladder_tick(self, now, entries_window):
        """Once an hour (owner 1.11): with at least contra_ladder_up_trades entries in the last contra_ladder_window_h hours
        the filter gets one step stricter, with none one step looser. entries_window: entries of the deciding paper account
        in that window."""
        s = self.settings
        checked = self.ladder.get('checked') or 0
        if now - checked < 3600:
            return
        level = int(self.ladder.get('level', 0))
        new = level
        if entries_window >= s.contra_ladder_up_trades and level < len(LEVELS) - 1:
            new = level + 1
        elif entries_window == 0 and level > 0:
            new = level - 1
        self.ladder['checked'] = now
        if new != level:
            self.ladder.update(level=new, changed=now)
            self.ladder['steps'] = (self.ladder.get('steps') or [])[-50:] + [dict(t=now, before=LEVELS[level], after=LEVELS[new],
                                                                                 entries=int(entries_window))]
            self.store.event('CONTRA_FILTER', dict(before=LEVELS[level], after=LEVELS[new], entries=int(entries_window)))
        self.store.set('contra_ladder', self.ladder)

    # -- bookkeeping for the page
    def note(self, sig, taken, why, pred, taken2=False, why2=None):
        day = time.strftime('%Y-%m-%d', time.localtime(sig['t']))
        if self.today.get('day') != day:
            self.today = dict(signals=0, taken=0, taken2=0, day=day)
        self.today['signals'] += 1
        self.today['taken'] += bool(taken)
        self.today['taken2'] = self.today.get('taken2', 0) + bool(taken2)
        sp = sig.get('spike_pct')
        self.recent = (self.recent + [dict(t=sig['t'], symbol=sig['symbol'], side=sig['side'], taken=bool(taken), why=why,
                                           taken2=bool(taken2), why2=why2,
                                           spike_pct=None if sp is None or not np.isfinite(sp) else round(float(sp), 3),
                                           eval_pct=None if pred is None or not np.isfinite(pred) else round(float(pred), 3),
                                           level=sig['level'], atr28_pct=round(sig['atr28_pct'] * 100, 3), **sig['filters'])])[-300:]
        self.store.set('contra_recent', self.recent)

    def status(self):
        m = self.model
        return dict(title=TITLE, title2=title2(self.settings), spike_min_pct=self.settings.contra_min_spike_pct,
                    spike_min=self.settings.contra_spike_min,
                    target=TARGET, level=self.level_name(), level_title=LEVEL_TITLE[self.level_name()],
                    levels=[dict(key=k, title=LEVEL_TITLE[k]) for k in LEVELS], ladder=self.ladder, today=self.today,
                    recent=self.recent[-120:], evaluator=None if not m else dict(version=m['version'], since=m['since'],
                                                                              trained=m['trained'], rows=m['rows']),
                    evaluator_error=self.model_error, report=last_report())


if __name__ == '__main__':
    run()
