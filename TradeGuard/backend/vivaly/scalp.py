"""«Скальп 15»: the one entry goal and its exit AI (owner 28.10.2026, agreed in the project chat).

Replaces the entry goals 1-4 and the exit goals of train.py (kept there, switched off: Settings.entry_mode 'goals').

Entry AI. Every scalp_every_min minutes per coin (every phase of the 5 and 15 minute candles, the bot decides every
minute), for LONG and SHORT: the trade entered at the close of that minute (+- half the spread), closed at market
scalp_hold_min (15) minutes later, or at its hard stop when that comes first. Stop = scalp_stop_atr15 (2) x the coin's
15-minute ATR, at least scalp_stop_min_pct, at most scalp_stop_max_pct (10 %) of the price; a coin whose stop would be
wider than scalp_skip_stop_pct (8 %, owner 29.10) is not entered, learned or tested. The label is the net result
after fees, slippage and funding, with losses x scalp_loss_mult (2) and stop-outs x scalp_stop_mult (3); profits as they
are. Regression, the bigger the better. With the evaluator on (owner 30.10, Settings.scalp_eval) the prediction only makes
candidates (from scalp_eval_floor_pct, -0.6 %) and the entry evaluator decides; without it the bot enters from
scalp_min_pred_pct (-0.2 %).

Exit AI (owner 28.10). Its cards are the trades the bot would take: the candidates the working entry evaluator passes
(oof_trades; without the evaluator those from scalp_min_pred_pct), each version's own prediction by a model of that
version that did not see those days (version_preds, owner 30.10). Minutes 1 ... 60 of such a trade and then every
EXIT_STEP_MIN up to EXIT_MAX_MIN (240) are its cards: the coin's market features at that minute plus the trade's own state (net
result now after fees, minutes in the trade, best and worst net result so far, the entry prediction, side, stop). The
label = result of holding to the end (minute EXIT_MAX_MIN, 240, or the stop) minus result of closing now, after fees, with
penalties: closing early would miss upside -> the missed part x2 (x3 above 2 %); holding loses -> the loss x1, from 1 % x2,
from 3 % x3, from 4 % of the price x4 (owner 31.10, was a flat x1: the AI held losing trades to the stop), at least x3 when the
stop is hit. The bot asks it every minute and closes when the prediction is below 0 (owner 29.10: not before minute
EXIT_MIN_CLOSE_MIN, until then only the stop). Owner 1.11 (22:25 PC): «holding to the end» means holding as the bot really
holds, rule_path: the take or the protection ladder, minute 5, the spike close and the time limit rule_horizon (60) —
the cards, the evaluator's labels and every check (ExitHold) follow the same live rules; before, they held to the stop
or minute 240 and the models learned a trade the bot no longer makes. The exchange stop stays as protection.

Order book, liquidations, premium (owner 29.10 21:37 PC): the versions 7 / 14 / 30 and the exit AI take them when
known on Settings.scalp_live_min_finite (2 %) of their rows, so they learn them on the recorded days (since 26.10).

B versions (owner 29.10, off since 21:37 PC, scalp_book_min_pred_pct None): the same goal learned on 7 and 14 days (Settings.scalp_book_days) with the live order book,
liquidations and premium forced in (BOOK_MIN_FINITE; recorded since 26.10, empty in older rows), checked on the last
scalp_book_test_hours, paper accounts B7 / B14 from scalp_book_min_pred_pct, never for real.

Every scalp_train_every_s (1 h, owner 29.10 21:37 PC), also when a version kept its model (owner 30.10 22:01 PC: no
30-minute retry any more, it loaded the PC too much); no extra training because nothing traded. The models are checked on the last
scalp_test_hours that the checking models did not see. Exit AI champion (owner 29.10): the fresh exit AI goes live only
when its checking model beats the working one's checking model on the same check trades by scalp_champion_margin_pct
% per trade, with at least scalp_champion_min_per_day trades per day of the test; otherwise the working exit AI stays
(exit_champion; the same Settings as the entry champion).

Entry evaluator (owner 30.10, «ИИ-оценщик»). The entry AI only gives candidates (prediction >= scalp_eval_floor_pct); one
small model for all versions decides which of them to take, accounts O7 / O14 / O30, instead of the fixed thresholds of S
and F. Its cards are the candidates of the last EXIT_DAYS days, every version's own (version_preds: each part predicted
by a model of that version that learned only the days before it; the version is a feature, 'days'); the label is the
net % of the trade after fees, held like the bot holds it by an exit AI and an exit evaluator that did not see its half
(exit_oof). Owner 30.10 («отдельная разметка»): the checking evaluators learn a second marking of the part before the
check only (exit_marks), so neither they nor their helpers saw the check. Up to EVAL_MAX_TRADES (15 000) trades get cards.
It sees the entry prediction, side, stop and the formation (EVAL_*: where the price came from, its place in the range,
volume, volatility, BTC, funding), signed in the trade's direction. Entry when it expects more than scalp_eval_min_pct.
Its champion rule: Settings.scalp_eval_min_trades and scalp_champion_deposit_step on the 48 h check (eval_champion).

Exit evaluator (owner 30.10, «оценщик выхода»). When the exit AI says close, it decides whether to close now or hold on: a
small model on the moments the exit AI said close (an exit AI that did not see that half), label = net % of holding to the
end minus closing now, same formation as the entry evaluator plus the trade's state and the exit AI's prediction. Above 0:
hold, the exit AI asks again next minute. Paper and real alike. Champion: exit_gate_champion.

Safeguards of the champion rule (owner 30.10): halves_better (a new model must win each 24 h half of the check too) and
rollback (prev_models, rollback_verdict: the replaced model trades on in the background, accounts PE / PX, and comes back
when the new one is clearly worse over the next Settings.scalp_rollback_trades trades).

Run: python -m backend.vivaly.train   (the scanner starts it; Settings.entry_mode 'scalp15' runs this module)
"""
import json
import os
import shutil
import sqlite3
import time
import numpy as np
from .bars import BarStore, fill, C
from .config import HOME, Settings
from . import features, labels, train

FOLDER = train.MODELS / 'scalp'
REPORT = HOME / 'scalp_training.json'
HISTORY = HOME / 'scalp_history.jsonl'
PAPER_DB = HOME / 'vivaly.sqlite'
TARGET = 'scalp15'
TITLE = 'Скальп 15'
SIDES = (('LONG', 1.0), ('SHORT', -1.0))
ENTRY_EXTRA = ['side', 'stop_pct']
# owner 30.10 (14:48 PC): no closing by time, the exit AI or the stop ends a trade. EXIT_MAX_MIN is only how far the labels
# look (was 60, the closing minute). Cards: every minute of the first hour, then every EXIT_STEP_MIN (memory / time); the
# bot asks at the same minutes.
EXIT_MAX_MIN = 240
EXIT_STEP_MIN = 5
EXIT_STEPS = np.r_[np.arange(1, 61), np.arange(65, EXIT_MAX_MIN, EXIT_STEP_MIN)]
EXIT_MIN_CLOSE_MIN = 5       # owner 29.10: the exit AI may close from minute 5; before that only the stop (cards stay 1..59)
EXIT_STATE = ['pos_net', 'pos_minutes', 'pos_best', 'pos_worst', 'pos_entry_pred', 'pos_side', 'pos_stop_pct',
              'pos_to_stop']
EXIT_MISSED_BIG = 2.0        # % of missed upside above which closing early counts EXIT_MISSED_BIG_MULT
# owner 29.10: the label's penalties (hold to the end minus close now). Missed upside x2 / x3, held into the stop x3.
# Owner 31.10 (01:45 PC): the held loss grows with its size: Settings.scalp_exit_held_edges / _mults.
EXIT_MISSED_MULT = 2.0
EXIT_MISSED_BIG_MULT = 3.0
EXIT_STOP_MULT = 3.0
EXIT_MIN_TRADES = 1000       # fewer entries >= scalp_min_pred_pct in the window: the best predictions fill up to this many cards
EXIT_MAX_TRADES = 4000       # at most this many trades (x 59 minutes) for the exit AI (memory / time)
LABEL_CLIP = (-30.0, 20.0)
ROUNDS = 300
KEEP = 24                    # model folders kept (one per 2 h = two days; was 96 at two a hour)
PREDICT_ROWS = 50_000         # rows per piece when an entry model predicts many rows (memory)
COPY_ROWS = 50_000            # rows per piece when Data.training copies its rows (memory, owner 29.10)
SELECT_SAMPLE = 50_000        # rows train.select looks at (its default sample)
PARAMS = dict(train.PARAMS, objective='regression')   # l2: the mean, which is what the money follows
# owner 29.10: the B versions (Settings.scalp_book_*) take the live-only features (order book, liquidations, premium)
# when known on at least this share of their training rows (the others need train.LIVE_MIN_FINITE, 80 %)
BOOK_MIN_FINITE = 0.02
# owner 30.10: the evaluator's formation features. SIGNED: moves, + = in the trade's direction. RANGE (name, top): a place
# in a range, for a short counted from the top. LEVEL: the same for both sides.
EVAL_SIGNED = ('m5_ret_1', 'm5_ret_3', 'm5_ret_12', 'm15_ret_12', 'm60_ret_6', 'ret_1440', 'vs_btc_60', 'btc_ret_60',
               'btc_ret_240', 'm60_ema_dist_50', 'funding_rate')
EVAL_RANGE = (('m5_donchian_55', 1.0), ('m15_donchian_55', 1.0), ('m60_donchian_55', 1.0), ('m15_rsi_14', 100.0),
              ('m60_rsi_14', 100.0))
EVAL_LEVEL = ('m5_vol_z', 'm15_vol_ratio_50', 'm60_atr_ratio', 'm15_bb_width', 'm60_adx', 'qv_log_1440')
EVAL_FEATURES = list(EVAL_SIGNED) + [n for n, _ in EVAL_RANGE] + list(EVAL_LEVEL)
# owner 30.10 (16:20 PC): + 'days', the version whose prediction it is (each version's own predictions, their scales differ).
# An evaluator learned before keeps its names (EVAL_NAMES_V1) and still counts, by the names its model carries.
EVAL_NAMES_V1 = EVAL_FEATURES + ['side', 'stop_pct', 'entry_pred']
EVAL_NAMES = EVAL_NAMES_V1 + ['days']
EVAL_PARAMS = dict(objective='regression', learning_rate=0.03, num_leaves=7, min_data_in_leaf=60, feature_fraction=0.7,
                   bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0, verbose=-1)
EVAL_ROUNDS = 150
EVAL_CLIP = (-8.0, 8.0)
EVAL_MAX_TRADES = 15000      # owner 30.10 (16:20 PC): at most this many candidates (with the exit AI's trades) get exit cards (was 4000)
EVAL_MIN_CARDS = 300         # fewer labelled candidates: no new evaluator
EXIT_GATE_NAMES = EVAL_FEATURES + EXIT_STATE + ['exit_pred']
EXIT_GATE_PARAMS = dict(EVAL_PARAMS, min_data_in_leaf=200)
EXIT_GATE_ROWS = 225_000     # owner 30.10 (16:45 PC): at most this many "close" moments learned (was 60 000, x3.75 like the cards)
EXIT_GATE_MIN_ROWS = 2000    # fewer: no new exit evaluator


def held_mult(loss, settings):
    """Penalty of a held loss (% of the price, > 0): scalp_exit_held_mults by scalp_exit_held_edges."""
    return np.asarray(settings.scalp_exit_held_mults)[np.searchsorted(settings.scalp_exit_held_edges, loss, side='right')]


def stop_pct(atr15, settings):
    """Hard stop in % of the price from the 15-minute ATR (fraction of price); NaN when the ATR is unknown or the stop
    is wider than scalp_skip_stop_pct (owner 29.10: no entry there, and the row is not learned or tested)."""
    with np.errstate(invalid='ignore'):
        v = settings.scalp_stop_atr15 * np.asarray(atr15, np.float64) * 100
        if settings.scalp_skip_stop_pct is not None:
            v = np.where(v > settings.scalp_skip_stop_pct, np.nan, v)
        return np.where(np.isfinite(v), np.clip(v, settings.scalp_stop_min_pct, settings.scalp_stop_max_pct), np.nan)


def paths(x, raw, at, sign, stop_frac, minutes):
    """Trades entered at the close of minutes `at` (side sign, stop as a fraction of the entry), for `minutes` minutes.
    Returns (entry price, close result n x m, best n x m, worst n x m, stop minute index (m = not hit), stop fill result,
    bad rows: path past the data or unknown minutes). Results are fractions of the entry in the trade's direction,
    before costs; a stop fills at its level or at the minute open beyond it (gap), checked before anything else."""
    n = len(x)
    at = np.asarray(at, np.int64)
    gap = np.concatenate([[0], np.cumsum(np.isnan(raw[:, C['close']]))])
    idx = at[:, None] + np.arange(1, minutes + 1)[None, :]
    bad = (idx[:, -1] >= n) | (gap[np.minimum(at + minutes + 1, n)] - gap[np.minimum(at + 1, n)] > 0)
    idx = np.minimum(idx, n - 1)
    spread = np.nan_to_num(x[at, C['spread_bps']], nan=2.0) / 1e4
    entry = x[at, C['close']] * (1 + sign * spread / 2)
    e = entry[:, None]
    hi, lo = x[idx, C['high']] / e - 1, x[idx, C['low']] / e - 1
    fav, adv = (hi, lo) if sign > 0 else (-lo, -hi)
    clo = sign * (x[idx, C['close']] / e - 1)
    opn = sign * (x[idx, C['open']] / e - 1)
    hit = adv <= -np.asarray(stop_frac)[:, None]
    s = np.where(hit.any(1), hit.argmax(1), minutes)
    rows = np.arange(len(at))
    fill_ = np.minimum(-np.asarray(stop_frac), opn[rows, np.minimum(s, minutes - 1)])
    best = np.maximum.accumulate(fav, axis=1)
    worst = np.minimum.accumulate(adv, axis=1)
    return entry, clo, best, worst, s, fill_, bad | ~np.isfinite(stop_frac)


REASONS = ('OPEN', 'STOP', 'LADDER', 'TAKE', 'TAKE_BE', 'MIN5', 'SPIKE', 'TIME')


def rule_horizon(settings):
    """Minutes a trade may live under the live rules: Settings.scalp_time_limit_min, else EXIT_MAX_MIN (the labels' reach)."""
    limit = settings.scalp_time_limit_min
    return int(min(limit, EXIT_MAX_MIN)) if limit else EXIT_MAX_MIN


def rule_costs(settings):
    """(market close, limit take) round-trip costs as fractions of the price: the entry pays taker + slippage (its price
    already holds half the spread), a market close the same, a resting limit take the maker fee without slippage."""
    market = settings.round_trip_cost()
    take = settings.taker_fee + settings.slippage + (settings.maker_fee if settings.scalp_limit_take else
                                                     settings.taker_fee + settings.slippage)
    return market, take


def rule_path(x, raw, at, sign, stop_pct, settings, minutes=None):
    """Owner 1.11 (22:25 PC): the trade as the bot really holds it, minute by minute on the bars, without the exit AI —
    the rules of ladder.py, engine.min5_rule, engine.spike_close and the time limit, paper and real alike:
    - the hard stop (checked first inside a minute, filled at its level or the minute's open beyond it);
    - the take max(scalp_take_min_pct, scalp_take_steps x step), step = stop / scalp_stop_atr15, a resting limit (maker
      fee); a trade whose take is above the minimum has no take but the ladder: from +scalp_take_min_pct the stop at
      break-even + scalp_be_net_pct, scalp_lock_steps further at +scalp_lock_net_pct, then trailing scalp_trail_steps
      behind the best price (a stop moved to or past the minute's close closes at that close, like the bot's next quote);
    - minute scalp_min5_min: below scalp_min5_deep_pct after costs closed (MIN5), below 0 the take moves to break-even
      + scalp_be_net_pct (every trade, the ladder's too);
    - a spike: the close moved our way by scalp_spike_stop x the stop within scalp_spike_min minutes and the trade is
      above 0 after costs (SPIKE);
    - the time limit rule_horizon (TIME).
    With these settings off (the rules before the plan) it is the stop / EXIT_MAX_MIN path of before.
    Returns dict(entry, clo n x m, best n x m, worst n x m (fractions of the entry in the trade's direction, before
    costs), end (0-based index of the closing minute, m = still open after the last minute), result (gross fraction at
    the close), cost (per row, fraction: the take pays the maker fee), reason (index into REASONS), bad)."""
    n = len(x)
    at = np.asarray(at, np.int64)
    m = rule_horizon(settings) if minutes is None else int(minutes)
    gap = np.concatenate([[0], np.cumsum(np.isnan(raw[:, C['close']]))])
    idx = at[:, None] + np.arange(1, m + 1)[None, :]
    bad = (idx[:, -1] >= n) | (gap[np.minimum(at + m + 1, n)] - gap[np.minimum(at + 1, n)] > 0)
    idx = np.minimum(idx, n - 1)
    spread = np.nan_to_num(x[at, C['spread_bps']], nan=2.0) / 1e4
    entry = x[at, C['close']] * (1 + sign * spread / 2)
    e = entry[:, None]
    hi, lo = x[idx, C['high']] / e - 1, x[idx, C['low']] / e - 1
    fav, adv = (hi, lo) if sign > 0 else (-lo, -hi)
    clo = sign * (x[idx, C['close']] / e - 1)
    opn = sign * (x[idx, C['open']] / e - 1)
    stop_frac = np.asarray(stop_pct, np.float64) / 100
    bad = bad | ~np.isfinite(stop_frac)
    rows = len(at)
    s = settings
    cost_market, cost_take = rule_costs(s)
    exit_cost = s.taker_fee + s.taker_fee + s.slippage          # ladder.exit_cost: the entry's fee and a market exit
    take_on = s.scalp_take_min_pct is not None
    step = stop_frac / s.scalp_stop_atr15
    first = (s.scalp_take_min_pct or 0.0) / 100
    take = np.maximum(first, s.scalp_take_steps * step) if take_on else np.full(rows, np.inf)
    ladder = (take > first + 1e-11) if take_on else np.zeros(rows, bool)
    has_take = ~ladder if take_on else np.zeros(rows, bool)
    if s.scalp_rr:                             # owner 2.11 «1 к 3»: the take at scalp_rr x the stop, no ladder
        take = np.where(np.isfinite(stop_frac), s.scalp_rr * stop_frac, np.inf)
        ladder, has_take = np.zeros(rows, bool), np.ones(rows, bool)
    be_level = exit_cost + s.scalp_be_net_pct / 100
    lock_level = exit_cost + s.scalp_lock_net_pct / 100
    second = first + s.scalp_lock_steps * step
    stop = -np.where(np.isfinite(stop_frac), stop_frac, 1.0)
    best = np.full(rows, -np.inf)
    end = np.full(rows, m, np.int64)
    result = np.full(rows, np.nan)
    cost = np.full(rows, cost_market)
    reason = np.zeros(rows, np.int8)
    open_ = np.ones(rows, bool)
    for k in range(m):
        live = open_
        if not live.any():
            break
        # 1. the hard stop (or the ladder's stop), filled at its level or the open beyond it
        hit = live & (adv[:, k] <= stop)
        result[hit] = np.minimum(stop[hit], opn[hit, k])
        reason[hit] = np.where(reason[hit] == 2, 2, 1)
        end[hit] = k
        open_ = open_ & ~hit
        live = open_
        # 2. the take: a resting limit, filled once the price trades past it
        tk = live & has_take & (fav[:, k] > take)
        result[tk], cost[tk], end[tk] = take[tk], cost_take, k
        reason[tk] = np.where(reason[tk] == 4, 4, 3)
        open_ = open_ & ~tk
        live = open_
        best = np.where(live, np.maximum(best, fav[:, k]), best)
        now = clo[:, k] - cost_market
        close_now = np.zeros(rows, bool)
        # 3. the ladder: break-even, the lock, the trailing stop; only tighter; past the close -> closed at the close
        if ladder.any():
            lv = np.where(best >= first - 1e-11, be_level, -np.inf)
            trail = best - s.scalp_trail_steps * step
            lv = np.where(best >= second - 1e-11, np.maximum(lock_level, trail), lv)
            moved = live & ladder & (lv > stop + 1e-11)
            if moved.any():
                reason[moved] = 2
                stop = np.where(moved, lv, stop)
                past = moved & (stop >= clo[:, k])
                close_now |= past
        # 4. minute scalp_min5_min: deep -> closed, below 0 -> the take at break-even
        if s.scalp_min5_min and k + 1 == s.scalp_min5_min:
            deep = live & (now < s.scalp_min5_deep_pct / 100)
            reason[deep] = 5
            close_now |= deep
            be = live & ~deep & (now < 0)
            take = np.where(be, cost_take - s.slippage + s.scalp_be_net_pct / 100, take)   # ladder.net_price, maker=limit take
            has_take = has_take | be
            reason[be] = np.where(reason[be] == 2, 2, 4)
        # 5. a spike in our favour
        if s.scalp_spike_stop and k >= s.scalp_spike_min:
            run = clo[:, k] - clo[:, k - s.scalp_spike_min]
            spike = live & ~close_now & (run >= s.scalp_spike_stop * np.abs(stop_frac)) & (now > 0)
            reason[spike] = 6
            close_now |= spike
        # 6. the time limit
        if k == m - 1 and s.scalp_time_limit_min:
            tl = live & ~close_now
            reason[tl] = 7
            close_now |= tl
        done = live & close_now
        result[done], end[done] = clo[done, k], k
        open_ = open_ & ~done
    # a take-be after minute 5 that closed as a take keeps reason 4; a ladder stop keeps 2
    reason = np.where(open_, 0, reason)
    worst = np.minimum.accumulate(adv, axis=1)
    bestm = np.maximum.accumulate(fav, axis=1)
    return dict(entry=entry, clo=clo, best=bestm, worst=worst, end=end, result=result, cost=cost, reason=reason,
                bad=bad, horizon=m)


def entry_labels(t, x, raw, at, stop, settings):
    """{side: (net %, label %, minutes held, best %, worst %)} of the «Скальп 15» trade (module doc). stop: % of price
    per row. best / worst (owner 28.10, statistics only): the highest and the lowest point of the trade while it was
    open, after the round-trip costs; a stopped trade's worst is its stop fill."""
    if settings.scalp_label_rules:
        return rule_labels(t, x, raw, at, stop, settings)
    h, cost = settings.scalp_hold_min, settings.round_trip_cost()
    out = {}
    for side, sign in SIDES:
        _, clo, best, worst, s, fill_, bad = paths(x, raw, at, sign, stop / 100, h)
        stopped = s < h
        held = np.where(stopped, s + 1, h)
        rows = np.arange(len(held))
        mfe = (best[rows, held - 1] - cost) * 100
        mae = (np.where(stopped, fill_, worst[rows, held - 1]) - cost) * 100
        gross = np.where(stopped, fill_, clo[:, -1])
        net = (gross - cost - labels.funding_paid(t, raw[:, C['funding_rate']], np.asarray(at), held, sign)) * 100
        lab = np.where(net >= 0, net, net * np.where(stopped, settings.scalp_stop_mult, settings.scalp_loss_mult))
        net, lab = np.where(bad, np.nan, net), np.where(bad, np.nan, lab)
        mfe, mae = np.where(bad, np.nan, mfe), np.where(bad, np.nan, mae)
        out[side] = (net.astype(np.float32), lab.astype(np.float32), held.astype(np.int16), mfe.astype(np.float32),
                     mae.astype(np.float32))
    return out


def rule_labels(t, x, raw, at, stop, settings):
    """Owner 2.11 («1 к 3», Settings.scalp_label_rules): entry_labels of the trade exactly as the bot holds it (rule_path:
    stop, take scalp_rr x the stop, time limit), net % after fees, slippage and funding; the label is that net (with
    scalp_loss_mult / scalp_stop_mult, 1 = no penalties). Same tuple per side as entry_labels; a row whose trade is still
    open at the horizon closes at the last minute's close."""
    out = {}
    for side, sign in SIDES:
        rp = rule_path(x, raw, at, sign, stop, settings)
        m, rows = rp['horizon'], np.arange(len(at))
        end = np.minimum(rp['end'], m - 1)
        held = end + 1
        gross = np.where(np.isfinite(rp['result']), rp['result'], rp['clo'][rows, end])
        cost = np.where(np.isfinite(rp['result']), rp['cost'], settings.round_trip_cost())
        net = (gross - cost - labels.funding_paid(t, raw[:, C['funding_rate']], np.asarray(at), held, sign)) * 100
        stopped = rp['reason'] == 1
        lab = np.where(net >= 0, net, net * np.where(stopped, settings.scalp_stop_mult, settings.scalp_loss_mult))
        mfe = (rp['best'][rows, end] - settings.round_trip_cost()) * 100
        mae = np.where(stopped, net, (rp['worst'][rows, end] - settings.round_trip_cost()) * 100)
        bad = rp['bad'] | ~np.isfinite(net)
        f = lambda v: np.where(bad, np.nan, v).astype(np.float32)
        out[side] = (f(net), f(lab), held.astype(np.int16), f(mfe), f(mae))
    return out


def decision_minutes(t, raw, start, end, every):
    at = np.flatnonzero((t >= start) & (t < end) & ((t + 60) % (every * 60) == 0) & np.isfinite(raw[:, C['close']]))
    return at[at >= 1440]


def coin_rows(item, store, span, start, end, settings, ref):
    """One coin (train.coin_map): (symbol, decision minutes, times, feature names, features, stop %, labels) or None."""
    sym, member_days = item
    if member_days is not None and not any(start < d * 86400 + 86400 and d * 86400 <= end for d in member_days):
        # 30.10: the coin lists of the past year hold ~410 coins, the window's days only ~160: the others gave no rows
        # anyway, but their ~55 day files each were read first (most of the "data" step)
        return None
    t, raw = store.load(sym, *span)
    if not len(t) or np.isfinite(raw[:, C['close']]).sum() < 1440 * 3:
        return None
    at = decision_minutes(t, raw, start, end, settings.scalp_every_min)
    if member_days is not None:      # only the days the coin was in the list (no survivors-only training)
        at = at[np.isin((t[at] + 60) // 86400, np.fromiter(member_days, np.int64))]
    if not len(at):
        return None
    names, m = features.compute(t, raw, at, ref['btc'], ref['eth'])
    stop = stop_pct(m[:, names.index('m15_atr_14')], settings)
    return sym, at, t[at] + 60, names, m, stop.astype(np.float32), entry_labels(t, fill(raw), raw, at, stop, settings)


class Data:
    """Decision rows of all coins: features (with the cross-coin ranks), stop %, «Скальп 15» net / label per side."""

    def __init__(self, store, symbols, members, start, end, settings):
        self.settings, self.store = settings, store
        warm = settings.history_days * 86400
        self.span = (start - warm, end + (EXIT_MAX_MIN + settings.scalp_hold_min + 2) * 60)
        self.ref = {}
        for tag, sym in (('btc', 'BTCUSDT'), ('eth', 'ETHUSDT')):
            t, x = store.load(sym, *self.span)
            self.ref[tag] = fill(x)[:, C['close']] if len(x) and np.isfinite(x[:, C['close']]).any() else None
        items = [(s, None if members is None else tuple(members.get(s, ()))) for s in symbols]
        mats, times, syms, stops, idx = [], [], [], [], []
        lab = {s: ([], [], [], [], []) for s, _ in SIDES}
        self.names = None
        for got in train.coin_map(coin_rows, items, store, self.span, start, end, settings, self.ref):
            if got is None:
                continue
            sym, at, tt, names, m, stop, lb = got
            self.names = names
            mats.append(m)
            times.append(tt)
            syms.extend([sym] * len(at))
            stops.append(stop)
            idx.append(at)
            for s in lab:
                for j in range(5):
                    lab[s][j].append(lb[s][j])
        if not mats:
            self.matrix, self.time, self.symbol = np.empty((0, 0), np.float32), np.empty(0), np.empty(0, str)
            return
        self.time = np.concatenate(times)
        # owner 29.10 (memory): the coins' rows go into one matrix that already has the cross-coin columns, each coin's
        # part freed as it is copied (np.vstack + cross_section held three copies at once: ~7 GB)
        width = len(self.names)
        big = np.empty((len(self.time), width + features.cross_width(self.names)), np.float32)
        a = 0
        while mats:
            m = mats.pop(0)
            big[a:a + len(m), :width] = m
            a += len(m)
            del m
        self.names, self.matrix = features.cross_section(self.names, big, self.time, inplace=True)
        del big
        self.symbol = np.array(syms)
        self.stop = np.concatenate(stops)
        self.minute = np.concatenate(idx)
        self.net = {s: np.concatenate(v[0]) for s, v in lab.items()}
        self.label = {s: np.concatenate(v[1]) for s, v in lab.items()}
        self.held = {s: np.concatenate(v[2]) for s, v in lab.items()}
        self.best = {s: np.concatenate(v[3]) for s, v in lab.items()}
        self.worst = {s: np.concatenate(v[4]) for s, v in lab.items()}

    def training(self, mask, rng, live_min=None, use=None):
        """(X, y, names): one row per decision and side; y = the «Скальп 15» label. live_min: see train.select (the B
        versions pass BOOK_MIN_FINITE; default Settings.scalp_live_min_finite, owner 29.10). use (owner 1.11, the
        fine-tune): these feature names instead of select's choice (a working model's names without ENTRY_EXTRA); a name
        not computed any more falls back to select."""
        live_min = self.settings.scalp_live_min_finite if live_min is None else live_min
        rows = np.flatnonzero(mask & np.isfinite(self.stop))
        # owner 29.10 (memory): the same rows and numbers as before without the full copies (matrix[rows] of up to 1M
        # rows for train.select, then per side a full-width copy, hstack and vstack: ~15 GB peak). select draws its
        # sample with the same rng call here, so it picks the same features. Owner 30.10 (memory): X is not copied at
        # all (TrainRows); the copy was over half of the training's peak (~6 of ~11 GB on the 30 days).
        probe = rows
        if len(rows) > SELECT_SAMPLE:
            probe = rows[np.sort(rng.choice(len(rows), size=SELECT_SAMPLE, replace=False))]
        if use is not None and train.columns(self.names, use) is not None:
            use = list(use)
        else:
            use = train.select(self.names, self.matrix[probe], rng, sample=SELECT_SAMPLE, live_min=live_min)
        cols = np.asarray(train.columns(self.names, use))
        sides, ys = [], []
        for side, sign in SIDES:
            y = self.label[side][rows]
            ok = np.isfinite(y)
            sides.append((rows[ok], sign))
            ys.append(y[ok])
        X = TrainRows(self.matrix, self.stop, sides, cols)
        return X, np.clip(np.concatenate(ys), *LABEL_CLIP), use + ENTRY_EXTRA

    def keep_eval_features(self):
        """Owner 30.10 (memory): once the entry models are trained only the evaluator reads these rows, its few columns:
        the rest goes before the exit cards (~4 GB; the peak of the training was entry rows + cards)."""
        cols = train.columns(self.names, EVAL_FEATURES)
        if cols is not None:
            self.names, self.matrix = list(EVAL_FEATURES), self.matrix[:, cols]


class TrainRows:
    """The training rows of Data.training as LightGBM reads them, without a copy of them in memory: it takes its sample
    row by row, then bins the rows in pieces of batch_size (a lightgbm.Sequence, fit registers it: this module loads in
    the coin_map processes, which do not need lightgbm). rows[i]: the columns `cols` of matrix + ENTRY_EXTRA."""
    batch_size = COPY_ROWS

    def __init__(self, matrix, stop, sides, cols):
        self.matrix, self.stop, self.cols = matrix, stop, cols
        self.rows = np.concatenate([r for r, _ in sides])
        self.sign = np.concatenate([np.full(len(r), sign, np.float32) for r, sign in sides])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if isinstance(i, (int, np.integer)):
            r, n = self.rows[i], len(self.cols)
            row = np.empty(n + len(ENTRY_EXTRA), np.float64)         # its sample: doubles
            row[:n] = self.matrix[r].take(self.cols)
            row[n], row[n + 1] = self.sign[i], self.stop[r]
            return row
        r = self.rows[i]
        out = np.empty((len(r), len(self.cols) + len(ENTRY_EXTRA)), np.float32)
        out[:, :len(self.cols)] = self.matrix[np.ix_(r, self.cols)]
        out[:, len(self.cols)] = self.sign[i]
        out[:, len(self.cols) + 1] = self.stop[r]
        return out


class CardRows:
    """Rows `rows` of the exit cards as LightGBM reads them (see TrainRows): the columns `cols` of the features + state."""
    batch_size = COPY_ROWS

    def __init__(self, cards, rows, cols):
        self.features, self.state, self.rows, self.cols = cards['features'], cards['state'], rows, np.asarray(cols)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if isinstance(i, (int, np.integer)):
            r = self.rows[i]
            return np.r_[self.features[r].take(self.cols), self.state[r]].astype(np.float64)
        r = self.rows[i]
        out = np.empty((len(r), len(self.cols) + self.state.shape[1]), np.float32)
        out[:, :len(self.cols)] = self.features[np.ix_(r, self.cols)]
        out[:, len(self.cols):] = self.state[r]
        return out


def fit(X, y, names, init_model=None, rounds=None, max_rows=None, rng=None):
    """LightGBM on X (a TrainRows / CardRows sequence or a matrix). init_model (owner 1.11, plan stage 3 «дообучение»):
    continue that booster with `rounds` more trees (default Settings.scalp_fine_rounds via the caller); its feature
    names must be `names`. The rows are then read into memory (at most max_rows, sampled with rng): LightGBM computes
    the starting scores from them, which it cannot do on a sequence without a sparse copy."""
    import lightgbm as lgb
    lgb.Sequence.register(TrainRows)
    lgb.Sequence.register(CardRows)
    if init_model is not None:
        if list(init_model.feature_name()) != list(names):
            raise ValueError('fine-tune: the working model has other features')
        rows = np.arange(len(y))
        if max_rows and len(rows) > max_rows:
            rows = np.sort((rng or np.random.default_rng(0)).choice(len(rows), size=max_rows, replace=False))
        X = X[rows] if isinstance(X, (TrainRows, CardRows)) else np.asarray(X)[rows]
        y = np.asarray(y)[rows]
        ds = lgb.Dataset(X, y, feature_name=list(names), free_raw_data=True)
        return lgb.train({**PARAMS, 'num_threads': train.threads()}, ds, num_boost_round=int(rounds or ROUNDS),
                         init_model=init_model, keep_training_booster=False)
    ds = lgb.Dataset(X, y, feature_name=list(names), free_raw_data=True)
    return lgb.train({**PARAMS, 'num_threads': train.threads()}, ds, num_boost_round=int(rounds or ROUNDS))


def fine_tune(settings, base, names):
    """Owner 1.11: may the hourly challenger be `base` (the working booster with feature names `names`) plus more trees?
    Not for a model on the 1-minute candles (owner 30.10: those count as none). Returns the kwargs of fit or None."""
    if not settings.scalp_fine_tune or base is None or not names or train.uses_minute_bars(names):
        return None
    return dict(init_model=base, rounds=settings.scalp_fine_rounds, max_rows=settings.scalp_fine_rows)


def tuned_info(booster, base, version):
    """The report's note of a fine-tuned model: whose trees it continues and how many it has now."""
    return dict(**({'from': version} if version else {}), trees=int(booster.num_trees()),
                base_trees=int(base.num_trees()) if base is not None else None)


def predict(booster, model_names, names, matrix, stop, rows=None):
    """Predicted «Скальп 15» value (rows x 2: LONG, SHORT) of an entry model; None when a feature is not computed.
    rows: predict only these rows of `matrix` (stop: one value per row of `rows`); each piece copies just its rows and
    the model's columns (30.10: the callers copied matrix[rows] whole first, ~600 MB for the 48 h test)."""
    cols = train.columns(names, list(model_names[:-len(ENTRY_EXTRA)]))
    if cols is None:
        return None
    n = len(matrix) if rows is None else len(rows)
    if not n:
        return np.empty((0, 2))
    stop = np.asarray(stop, np.float32)[:, None]
    out = []
    # 29.10: in pieces of PREDICT_ROWS (one copy of 250k rows x 480 features is ~460 MB; the PC ran out of memory)
    for a in range(0, n, PREDICT_ROWS):
        if rows is None:
            base = matrix[a:a + PREDICT_ROWS][:, cols]
        else:
            base = matrix[np.ix_(np.asarray(rows[a:a + PREDICT_ROWS]), np.asarray(cols))]
        st = stop[a:a + PREDICT_ROWS]
        out.append(np.column_stack([booster.predict(np.hstack([base, np.full_like(st, sign), st]),
                                                    num_threads=train.threads(len(st))) for _, sign in SIDES]))
        del base
    return np.vstack(out)


def portfolio(times, symbols, value, minutes, settings, threshold, above=False):
    """Rows the bot would take: decisions in time order (best value first), value >= threshold (> with above, like the
    F accounts), at most scalp_positions open, one per coin, the coin paused pause_after_close_s after its trade.
    minutes: how long each trade stays open, or a function of the row asked only for the rows taken (None: not taken)."""
    order = np.lexsort((-value, times))
    open_, pause, taken = [], {}, []
    for i in order:
        if not (value[i] > threshold if above else value[i] >= threshold):
            continue
        t, sym = times[i], symbols[i]
        open_ = [(e, s) for e, s in open_ if e > t]
        if len(open_) >= settings.scalp_positions or any(s == sym for _, s in open_) or pause.get(sym, 0) > t:
            continue
        held = minutes(i) if callable(minutes) else int(minutes[i])
        if held is None:
            continue
        end = t + int(held) * 60
        open_.append((end, sym))
        pause[sym] = end + settings.pause_after_close_s
        taken.append(i)
    return np.array(taken, np.int64)


def summary(net, days, settings):
    net = np.asarray(net, np.float64)
    net = net[np.isfinite(net)]
    if not len(net):
        return dict(trades=0, mean=None, total=0.0, win=None, per_day=0.0, deposit_pct=0.0)
    share = settings.scalp_leverage * settings.scalp_deposit_share       # % of the deposit per % of the price
    return dict(trades=int(len(net)), mean=round(float(net.mean()), 4), total=round(float(net.sum()), 3),
                win=round(float((net > 0).mean()), 3), per_day=round(len(net) / max(days, 1e-9), 2),
                deposit_pct=round(float(net.sum()) * share, 3))


def k_coefs(best, worst, stop, settings):
    """Owner 29.10 (23:09 PC): the two coefficients of trades held 15 minutes (or to the stop), each 0..1. best / worst:
    the trade's highest and lowest point, % of the price after the round-trip costs (Data.best / Data.worst); stop: its
    stop, % of the price. K- = how far the price went against the trade in parts of the stop (a stopped trade = 1);
    K+ = how far it went our way in parts of the take = 2 stops (1:2). Price moves without costs. (K- mean, K+ mean)."""
    cost = settings.round_trip_cost() * 100
    stop = np.asarray(stop, np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        km = np.clip(-(np.asarray(worst, np.float64) + cost) / stop, 0, 1)
        kp = np.clip((np.asarray(best, np.float64) + cost) / (2 * stop), 0, 1)
    mean = lambda v: round(float(np.nanmean(v)), 3) if len(v) and np.isfinite(v).any() else None
    return mean(km), mean(kp)


def entry_check(data, model, names, test, settings, threshold=None, hours=None):
    """The 48 h-free test of the entry AI: what the bot would have taken there (15-minute trades) and how the
    predictions looked (best per decision time, share above the threshold). threshold / hours: the B versions'
    (default scalp_min_pred_pct / scalp_test_hours)."""
    threshold = settings.scalp_min_pred_pct if threshold is None else threshold
    rows = np.flatnonzero(test & np.isfinite(data.stop))
    pred = predict(model, names, data.names, data.matrix, data.stop[rows], rows=rows)
    best = pred.max(1)
    side = np.where(pred[:, 0] >= pred[:, 1], 'LONG', 'SHORT')
    pick = lambda d: np.where(side == 'LONG', d['LONG'][rows], d['SHORT'][rows])
    held, net, best_pt, worst_pt = pick(data.held), pick(data.net), pick(data.best), pick(data.worst)
    ok = np.isfinite(net)
    taken = portfolio(data.time[rows][ok], data.symbol[rows][ok], best[ok], held[ok], settings, threshold)
    days = (hours or settings.scalp_test_hours) / 24
    res = summary(net[ok][taken], days, settings)
    tk = np.flatnonzero(ok)[taken]
    mean = lambda v: round(float(np.nanmean(v)), 3) if len(v) and np.isfinite(v).any() else None
    # owner 28.10: the mean best and worst point of the test trades while open (after costs; a stop = its stop)
    res.update(best_mean=mean(best_pt[tk]), worst_mean=mean(worst_pt[tk]))
    res['k_minus'], res['k_plus'] = k_coefs(best_pt[tk], worst_pt[tk], data.stop[rows][tk], settings)
    res.update(long=int((side[tk] == 'LONG').sum()), short=int((side[tk] == 'SHORT').sum()),
               stops=int((held[tk] < settings.scalp_hold_min).sum()), decisions=int(len(rows)),
               above=int((best >= threshold).sum()),
               max_pred=round(float(best.max()), 3) if len(best) else None,
               p99=round(float(np.quantile(best, 0.99)), 3) if len(best) else None,
               # owner 28.10: the plain truth of the best-predicted decisions, also when none reaches the threshold
               top100=summary(net[ok][np.argsort(-best[ok])[:100]], days, settings)['mean'])
    # owner 30.10: the check's two halves (scalp_champion_halves)
    late = data.time[rows][tk] >= (data.time[rows].min() + data.time[rows].max()) / 2 if len(rows) else np.empty(0, bool)
    res['halves'] = [summary(net[tk][h], days / 2, settings)['deposit_pct'] if h.any() else None for h in (~late, late)]
    trades = dict(row=rows[tk], side=np.where(side[tk] == 'LONG', 1.0, -1.0), pred=best[tk])
    cand = dict(row=rows[ok], side=np.where(side[ok] == 'LONG', 1.0, -1.0), pred=best[ok])
    return res, trades, cand


# ------------------------------------------------------------------ exit AI
def exit_coin(item, store, span, settings, ref):
    """Exit cards of one coin's trades (train.coin_map). item: (symbol, decision times, sides, stop %, entry predictions,
    trade numbers). Returns (feature names, features, state, label, trade numbers, minute, net now %, net of holding
    to the end %, stopped) or None."""
    sym, times, sides, stops, preds, tids = item
    t, raw = store.load(sym, *span)
    if not len(t):
        return None
    at = np.searchsorted(t, np.asarray(times) - 60)
    ok = (at < len(t)) & (t[np.minimum(at, len(t) - 1)] == np.asarray(times) - 60)
    x = fill(raw)
    m, cost = rule_horizon(settings), settings.round_trip_cost()
    rows, state, lab, tid, mins, now_l, hold_l, stop_l = [], [], [], [], [], [], [], []
    for sign in (1.0, -1.0):
        sel = np.flatnonzero(ok & (np.asarray(sides) == sign))
        if not len(sel):
            continue
        a = at[sel]
        frac = np.asarray(stops)[sel] / 100
        # owner 1.11 (22:25 PC): the trade under the live rules (take, ladder, minute 5, spike, time limit), not the
        # stop / 240-minute hold of before: the label is what holding on really gives the bot
        rp = rule_path(x, raw, a, sign, np.asarray(stops)[sel], settings)
        clo, best, worst, s, bad = rp['clo'], rp['best'], rp['worst'], rp['end'], rp['bad']
        hold = np.where(s < m, rp['result'] - rp['cost'], clo[:, -1] - cost)   # holding to the end, after fees
        stopped = rp['reason'] == 1
        for j in np.flatnonzero(~bad):
            k = EXIT_STEPS[EXIT_STEPS <= min(int(s[j]), m - 1)]           # still open after minute k
            if not len(k):
                continue
            now = clo[j, k - 1] - cost
            diff = (hold[j] - now) * 100
            held = held_mult(-diff, settings)
            mult = np.where(diff >= 0, np.where(diff > EXIT_MISSED_BIG, EXIT_MISSED_BIG_MULT, EXIT_MISSED_MULT),
                            np.maximum(held, EXIT_STOP_MULT) if stopped[j] else held)
            rows.append(a[j] + k)
            state.append(np.column_stack([now * 100, k, (best[j, k - 1] - cost) * 100, (worst[j, k - 1] - cost) * 100,
                                          np.full(len(k), preds[sel[j]]), np.full(len(k), sign),
                                          np.full(len(k), stops[sel[j]]), (clo[j, k - 1] + frac[j]) * 100]))
            lab.append(diff * mult)
            tid.append(np.full(len(k), tids[sel[j]]))
            mins.append(k)
            now_l.append(now * 100)
            hold_l.append(np.full(len(k), hold[j] * 100))
            stop_l.append(np.full(len(k), stopped[j]))
    if not rows:
        return None
    r = np.concatenate(rows)
    uniq, inv = np.unique(r, return_inverse=True)
    names, f = features.compute(t, raw, uniq, ref['btc'], ref['eth'])
    cat = lambda v: np.concatenate(v)
    return (names, f[inv], np.vstack(state).astype(np.float32), cat(lab).astype(np.float32), cat(tid), cat(mins),
            cat(now_l).astype(np.float32), cat(hold_l).astype(np.float32), cat(stop_l))


def exit_cards(data, trades, settings):
    """Cards of trades {'row', 'side', 'pred'} (rows of data). Returns a dict of arrays, or None."""
    groups = {}
    for n, (i, sd, pr) in enumerate(zip(trades['row'], trades['side'], trades['pred'])):
        groups.setdefault(data.symbol[i], []).append((data.time[i], sd, data.stop[i], pr, n))
    items = [(sym, *map(np.array, zip(*v))) for sym, v in groups.items()]
    parts = [g for g in train.coin_map(exit_coin, items, data.store, data.span, settings, data.ref) if g is not None]
    if not parts:
        return None
    names = parts[0][0]
    keys = ('features', 'state', 'label', 'trade', 'minute', 'now', 'hold', 'stopped')
    out = {k: np.concatenate([p[j + 1] for p in parts]) for j, k in enumerate(keys) if k != 'features'}
    # owner 30.10 (memory): each coin's features freed as they are copied (np.vstack held both, twice the cards)
    out['features'] = np.empty((len(out['label']), parts[0][1].shape[1]), parts[0][1].dtype)
    a = 0
    while parts:
        f = parts.pop(0)[1]
        out['features'][a:a + len(f)] = f
        a += len(f)
        del f
    out['names'] = names
    out['horizon'] = rule_horizon(settings)
    return out


def exit_fit(cards, rng, live_min=train.LIVE_MIN_FINITE, rows=None, tune=None, use=None):
    """Exit AI on the card rows `rows` (default all). Owner 30.10 (memory): no copy of them; select draws its sample with
    the same rng call here, like Data.training. tune / use (owner 1.11): fine_tune's kwargs and the working exit AI's
    names (with EXIT_STATE): the working model plus more trees on these cards; a name not computed falls back to a new model."""
    rows = np.arange(len(cards['label'])) if rows is None else rows
    probe = rows
    if len(rows) > SELECT_SAMPLE:
        probe = rows[np.sort(rng.choice(len(rows), size=SELECT_SAMPLE, replace=False))]
    base = None if use is None else list(use)[:-len(EXIT_STATE)]
    if tune and base is not None and train.columns(cards['names'], base) is not None:
        use = base
    else:
        tune = None
        use = [n for n in train.select(cards['names'], cards['features'][probe], rng, sample=SELECT_SAMPLE, live_min=live_min)]
    cols = train.columns(cards['names'], use)
    return (fit(CardRows(cards, rows, cols), np.clip(cards['label'][rows], *LABEL_CLIP), use + EXIT_STATE, rng=rng, **(tune or {})),
            use + EXIT_STATE)


def exit_predict(booster, model_names, names, features_, state):
    cols = train.columns(names, list(model_names[:-len(EXIT_STATE)]))
    if cols is None:
        return None
    return booster.predict(np.hstack([np.atleast_2d(features_)[:, cols], np.atleast_2d(state)]), num_threads=1)


def exit_check(cards, booster, names, gate=None, since=None):
    """Test trades closed by the exit AI (first minute from EXIT_MIN_CLOSE_MIN with its prediction below 0, else held to
    the end) against holding
    15 minutes and holding to the end. % of the price per trade after fees. cards['late'] (by trade number): the second
    half of the check, gives `halves`, the AI's mean in each half. gate: the exit evaluator that may hold a close on."""
    pred = exit_predict(booster, names, cards['names'], cards['features'], cards['state'])
    out = dict(trades=0)
    if pred is None or not len(pred):
        return out
    close = (pred < 0) & (cards['minute'] >= EXIT_MIN_CLOSE_MIN)
    if gate is not None:
        r = np.flatnonzero(close)
        score = exit_gate_score(gate, cards['names'], cards['features'][r], cards['state'][r], pred[r], train.threads())
        if score is None:
            return out
        close[r] = score <= 0
    res, closed, minute, h15 = [], 0, [], []
    for n in np.unique(cards['trade']):
        r = np.flatnonzero(cards['trade'] == n)
        r = r[np.argsort(cards['minute'][r])]
        hit = np.flatnonzero(close[r])
        if len(hit):
            res.append(cards['now'][r[hit[0]]])
            minute.append(int(cards['minute'][r[hit[0]]]))
            closed += 1
        else:
            res.append(cards['hold'][r[0]])
            minute.append(int(cards.get('horizon') or EXIT_MAX_MIN))
        at15 = r[cards['minute'][r] == 15]
        h15.append(cards['now'][at15[0]] if len(at15) else cards['hold'][r[0]])
    hold = [cards['hold'][np.flatnonzero(cards['trade'] == n)[0]] for n in np.unique(cards['trade'])]
    mean = lambda v: round(float(np.mean(v)), 4)
    out = dict(trades=len(res), ai=mean(res), hold15=mean(h15), hold60=mean(hold), ai_closed=closed,
               minutes=round(float(np.median(minute)), 1))
    if cards.get('late') is not None:
        late, got = cards['late'][np.unique(cards['trade'])], np.asarray(res)
        out['halves'] = [mean(got[h]) if h.any() else None for h in (~late, late)]
    if since is not None and cards.get('t') is not None:     # owner 30.10 (2.5): the trades entered after `since`
        tt = cards['t'][np.unique(cards['trade'])]
        f = tt >= since
        got = np.asarray(res)[f]
        out['fresh'] = dict(since=since, trades=int(len(got)), ai=mean(got) if len(got) else None)
        if len(got):                           # owner 31.10: halves of the honest hours, the same split for every model
            late = tt[f] >= fresh_mid(tt, since)
            out['fresh']['halves'] = [mean(got[h]) if h.any() else None for h in (~late, late)]
    return out


def check_trades(checks):
    """The exit AI's check trades (owner 29.10): the 48 h test trades of every version together, one per decision row
    (versions taking the same coin at the same minute count it once). With only the best version's trades the check
    often had 1 trade (30 days: 1 trade, best by % of deposit) and the exit champion could never reach its minimum.
    checks: days -> (result, trades, candidates) of entry_check."""
    parts = [checks[d][1] for d in sorted(checks) if len(checks[d][1]['row'])]
    if not parts:
        return next(iter(checks.values()))[1]
    row = np.concatenate([p['row'] for p in parts])
    _, first = np.unique(row, return_index=True)
    first = np.sort(first)
    return {k: np.concatenate([p[k] for p in parts])[first] for k in parts[0]}


def halves_better(new, old):
    """Owner 30.10: the new model is better in both halves of the check. new / old: the two halves' numbers; no number
    for the new one loses, none for the old one wins. Without halves (a model checked before the rule): True."""
    if not new or not old:
        return True
    return all(n is not None and (o is None or n > o) for n, o in zip(new, old))


def eval_trades(data, checks, evaluator, settings, hold=None, picked=None):
    """Owner 30.10: the exit AI's check trades = what the bot takes on the check, the candidates the evaluator passes, one
    at a time per coin, held by the working exit AI from the entry on (hold: ExitHold, no 15 minutes), every version
    together (check_trades without an evaluator). picked: a dict that gets the threshold used (owner 2.11)."""
    if evaluator is None:
        return check_trades(checks)
    found = []
    for d in sorted(checks):
        c = checks[d][2]
        keep = np.flatnonzero(c['pred'] >= settings.scalp_eval_floor_pct)
        if not len(keep):
            continue
        r = c['row'][keep]
        score = eval_score(evaluator, data.names, data.matrix, r, c['side'][keep], data.stop[r], c['pred'][keep], train.threads(), d)
        if score is None:
            return check_trades(checks)
        found.append((c, keep, r, np.asarray(score, np.float64)))   # float64: the picked threshold sits just below a score
    if not found:
        return check_trades(checks)

    def take(threshold):
        parts = []
        for c, keep, r, score in found:
            def minutes(i, c=c, keep=keep, r=r):
                if hold is None:
                    return settings.scalp_hold_min
                done = hold.trade(int(r[i]), float(c['side'][keep[i]]), float(c['pred'][keep[i]]))
                return None if done is None else done[1]

            got = keep[portfolio(data.time[r], data.symbol[r], score, minutes, settings, threshold, True)]
            parts.append({k: c[k][got] for k in c})
        return parts

    threshold = settings.scalp_eval_min_pct
    if settings.scalp_eval_min_per_day is not None:
        # owner 2.11 (01:51 PC): at the fixed threshold the evaluator may pass nothing on the check, then the exit AI and
        # the evaluator get no check at all and the threshold is never picked: the check trades come from the threshold
        # that gives scalp_eval_min_per_day trades a day (pick_threshold), the same rule as the evaluator's own
        need = int(np.ceil(settings.scalp_eval_min_per_day * settings.scalp_test_hours / 24))
        threshold = pick_threshold(np.concatenate([f[3] for f in found]),
                                   lambda t: sum(len(p['row']) for p in take(t)), need, threshold)
        if picked is not None:
            picked.update(threshold, per_day=settings.scalp_eval_min_per_day, source='check_trades')
        threshold = threshold['value']
    parts = take(threshold)
    row = np.concatenate([p['row'] for p in parts])
    _, first = np.unique(row, return_index=True)
    first = np.sort(first)
    return {k: np.concatenate([p[k] for p in parts])[first] for k in parts[0]}


def exit_since(champ):
    """Owner 31.10: when the working exit AI went to work (its honest check hours start here), None without one."""
    if not champ or champ.get('exit') is None:
        return None
    return champ['meta'].get('exit_trained') or model_time(champ['meta'].get('exit_from') or champ['id'])


def exit_champion(tcards, new, champ, settings):
    """owner 29.10: does the fresh exit AI replace the working one? tcards: the check trades (exit_cards of eval_trades:
    what the bot takes on the check, every version together); new: exit_check of the fresh checking exit AI on them; champ: the working models (load()) or
    None. Both checking models learned only cards before their own test, so neither saw these trades (the champion's
    working model did see most of them: that is why its checking model is compared). Returns dict(kept, reason,
    min_trades, new, old, from, version)."""
    need, margin = int(np.ceil(settings.scalp_champion_min_per_day * settings.scalp_test_hours / 24)), settings.scalp_champion_margin_pct
    out = dict(kept=False, min_trades=need, margin=margin, new=new or dict(trades=0), old=None)
    if not settings.scalp_champion:
        return dict(out, reason='правило чемпиона выключено: новый ИИ выхода')
    if not champ or champ.get('exit') is None:
        return dict(out, reason='нет действующего ИИ выхода')
    out.update({'from': champ['meta'].get('exit_from') or champ['id'],
                'version': champ['meta'].get('exit_version') or champ.get('version')})
    if champ.get('exit_check') is None:
        return dict(out, reason='у действующего ИИ выхода нет проверочной модели (обучен до правила чемпиона)')
    since = exit_since(champ)
    old = (exit_check(tcards, champ['exit_check'], champ['meta']['exit_check_names'], since=since) if tcards is not None
           else dict(trades=0))
    out['old'] = old
    if not (new or {}).get('trades'):
        return dict(out, kept=True, reason='нет проверки: остаётся действующий')
    if not old.get('trades'):
        return dict(out, reason='действующий не может посчитать эти сделки (нет его признаков)')
    if new['trades'] < need:
        return dict(out, kept=True, reason=f"мало сделок в проверке ({new['trades']} < {need}): остаётся действующий")
    if settings.scalp_champion_replace_minute and train.uses_minute_bars(champ['meta']['exit_check_names']):
        # owner 30.10: the working exit AI still uses the 1-minute candles: it counts as none
        return dict(out, reason='действующий ИИ выхода на минутных свечах, у нового хватает сделок: новый')
    if champ.get('rolled_back'):
        return dict(out, kept=True, reason='откат: новый был хуже прежнего на сделках бота')
    if settings.scalp_champion_fresh and since is not None:
        # owner 31.10 («честная проверка»): only the check trades entered after the working one went to work
        of, nf = old.get('fresh') or dict(trades=0), (new or {}).get('fresh')
        out['honest'] = dict(since=since, new=nf, old=of)
        if old['trades'] < need:
            return dict(out, reason=f"у действующего {old['trades']} сделок на всей проверке, нужно от {need}: новый")
        if (of.get('trades') or 0) < need or nf is None:
            return dict(out, kept=True, reason=f"рано судить: у действующего {of.get('trades') or 0} сделок после "
                                               f"его принятия, нужно от {need}: остаётся действующий")
        if (nf.get('trades') or 0) < need or nf.get('ai') is None:
            return dict(out, kept=True, reason=f"у нового {nf.get('trades') or 0} сделок на честных часах, нужно от {need}: "
                                               f"остаётся действующий")
        gain = nf['ai'] - of['ai']
        if round(gain, 6) < margin:
            return dict(out, kept=True, reason=f"на честных часах новый не лучше на {margin:g} % ({gain:+.2f} %): остаётся действующий")
        if settings.scalp_champion_halves and not halves_better(nf.get('halves'), of.get('halves')):
            return dict(out, kept=True, reason=f"на честных часах новый не лучше в обеих половинах ({nf.get('halves')} против "
                                               f"{of.get('halves')}): остаётся действующий")
        return dict(out, reason=f"на честных часах новый лучше на {gain:.2f} % на сделку")
    if round(new['ai'] - old['ai'], 6) >= margin:          # rounded: 0.30 - 0.20 is 0.0999... in floats
        if settings.scalp_champion_halves and not halves_better(new.get('halves'), old.get('halves')):
            return dict(out, kept=True, reason=f"новый не лучше в обеих половинах проверки ({new.get('halves')} против "
                                               f"{old.get('halves')}): остаётся действующий")
        return dict(out, reason=f"новый лучше на {new['ai'] - old['ai']:.2f} % на сделку")
    return dict(out, kept=True, reason=f"новый не лучше на {margin:g} % ({new['ai'] - old['ai']:+.2f} %): остаётся действующий")


class ExitHold:
    """Test trades held like the bot holds them (owner 29.10): open until the exit AI's first minute (from
    EXIT_MIN_CLOSE_MIN) with a prediction below 0 (closed at that minute's close), the stop, or minute EXIT_MAX_MIN. data: the test Data (every minute), whose
    rows give the coin's features at each minute of the trade; booster / names: the checking exit AI."""

    def __init__(self, data, booster, names, settings, gate=None):
        self.data, self.booster, self.settings, self.gate = data, booster, settings, gate
        self.cols = train.columns(data.names, list(names[:-len(EXIT_STATE)]))
        self.cost = settings.round_trip_cost()
        self.bars, self.rows, self.memo = {}, {}, {}
        for sym in np.unique(data.symbol):
            r = np.flatnonzero(data.symbol == sym)
            r = r[np.argsort(data.minute[r])]
            self.rows[sym] = (data.minute[r], r)

    def trade(self, row, sign, pred):
        """(net % of the price after fees, minutes held) of the test trade at data row `row`, or None when a minute of
        its hour is unknown or past the test window (the last hour of the test)."""
        key = (row, sign, round(pred, 6))
        if key not in self.memo:
            self.memo[key] = self._trade(row, sign, pred)
        return self.memo[key]

    def _trade(self, row, sign, pred):
        d, m, cost = self.data, rule_horizon(self.settings), self.cost
        if self.cols is None:
            return None
        sym, a, stop = d.symbol[row], int(d.minute[row]), float(d.stop[row])
        if sym not in self.bars:             # only the test part of the coin's bars (the warm-up days are ~10x bigger)
            _, raw = d.store.load(sym, *d.span)
            lo = int(self.rows[sym][0][0])
            self.bars[sym] = (lo, raw[lo:].copy(), fill(raw)[lo:].copy())
            del raw
        lo, raw, x = self.bars[sym]
        frac = stop / 100
        # owner 1.11 (22:25 PC): held under the live rules (rule_path), the exit AI may close earlier
        rp = rule_path(x, raw, np.array([a - lo]), sign, np.array([stop]), self.settings)
        if rp['bad'][0]:
            return None
        s, clo, best, worst = int(rp['end'][0]), rp['clo'][0], rp['best'][0], rp['worst'][0]
        k = EXIT_STEPS[EXIT_STEPS <= m]
        if not self.settings.scalp_exit_ai:       # owner 2.11 «1 к 3»: only the rules hold the trade
            k = k[:0]
        at, rr = self.rows[sym]
        pos = np.minimum(np.searchsorted(at, a + k), len(at) - 1)
        if not (at[pos] == a + k).all():           # every minute of the trade's life must be a test row
            return None
        k = k[k <= min(s, m - 1)]                 # still open after minute k
        if len(k):
            now = clo[k - 1] - cost
            state = np.column_stack([now * 100, k, (best[k - 1] - cost) * 100, (worst[k - 1] - cost) * 100,
                                     np.full(len(k), pred), np.full(len(k), sign), np.full(len(k), stop),
                                     (clo[k - 1] + frac) * 100])
            p = self.booster.predict(np.hstack([d.matrix[rr[pos[:len(k)]]][:, self.cols], state]),
                                     num_threads=train.threads(len(k)))
            close = (p < 0) & (k >= EXIT_MIN_CLOSE_MIN)
            if self.gate is not None and close.any():
                c = np.flatnonzero(close)
                score = exit_gate_score(self.gate, d.names, d.matrix[rr[pos[:len(k)]][c]], state[c], p[c], train.threads(len(c)))
                if score is not None:
                    close[c] = score <= 0
            hit = np.flatnonzero(close)
            if len(hit):
                return float(now[hit[0]] * 100), int(k[hit[0]])
        if s < m:
            return float((rp['result'][0] - rp['cost'][0]) * 100), s + 1
        return float((clo[-1] - cost) * 100), m


def exit_hold_check(hold, data, cand, settings, threshold, above, hours=None, value=None, since=None):
    """The 48 h test of one entry version with the trades held by the exit AI (ExitHold): what the bot would have taken
    from `threshold` (above: strictly above, like F) with scalp_positions slots and the coin pause. hours: the length of
    the test (the B versions: scalp_book_test_hours). value: what picks and ranks the entries (the evaluator's score),
    default the entry prediction."""
    got = {}

    def minutes(i):
        r = hold.trade(int(cand['row'][i]), float(cand['side'][i]), float(cand['pred'][i]))
        if r is not None:
            got[i] = r
        return None if r is None else r[1]

    taken = portfolio(data.time[cand['row']], data.symbol[cand['row']], cand['pred'] if value is None else value, minutes,
                      settings, threshold, above)
    res = summary([got[i][0] for i in taken], (hours or settings.scalp_test_hours) / 24, settings)
    if len(taken):
        t = data.time[cand['row']]
        late = t[taken] >= (t.min() + t.max()) / 2                  # owner 30.10: the two halves of the check
        nets = np.array([got[i][0] for i in taken])
        res['halves'] = [summary(nets[h], 1.0, settings)['deposit_pct'] if h.any() else 0.0 for h in (~late, late)]
        res.update(minutes=round(float(np.median([got[i][1] for i in taken])), 1),
                   ai_closed=int(sum(got[i][1] < rule_horizon(settings) for i in taken)))
        if since is not None:                  # owner 30.10 (2.5): only the trades entered after `since`
            f = t[taken] >= since
            mid = fresh_mid(data.time, since)      # owner 31.10: the same split for every model on this check
            res['fresh'] = fresh_summary(nets[f], settings, since, t[taken][f] >= mid)
    elif since is not None:
        res['fresh'] = fresh_summary([], settings, since, [])
    res.update(threshold=threshold, above=above, hold='exit_ai')
    return res


def version_preds(data, settings, rng, lo, test_start, end_exit, models, whole=()):
    """Owner 30.10 (16:20 PC): every version's own predictions on the rows of the window [lo, end_exit), each by a model
    of that version that learned only its days before the row's part: the window before the test in two parts, each
    predicted by a model of the version on its scalp_days before that part; the test by the version's checking model
    (models: days -> (booster, names), learned before the test). No model saw the rows it predicts or the 48 h check.
    whole: versions whose model in `models` predicts the whole window (owner 1.11, the year model's start: its checking
    model learned only the year before the window). {days: (rows, sides, preds)}."""
    t, hold = data.time, settings.scalp_hold_min * 60
    mid = (lo + test_start) / 2
    out = {}
    for d in sorted(models):
        rows, sides, preds = [], [], []
        parts = ([(lo, end_exit, models[d])] if d in whole else
                 [(lo, mid, None), (mid, test_start, None), (test_start, end_exit, models[d])])
        for a, b, got in parts:
            target = np.flatnonzero((t >= a) & (t < min(b, end_exit)) & np.isfinite(data.stop))
            if not len(target):
                continue
            if got is None:
                X, y, names = data.training((t >= a - hold - d * 86400) & (t < a - hold), rng)
                if len(y) < 2000:
                    continue
                booster = fit(X, y, names)
                del X, y
            else:
                booster, names = got
            p = predict(booster, names, data.names, data.matrix, data.stop[target], rows=target)
            if p is None:
                continue
            rows.append(target)
            sides.append(np.where(p[:, 0] >= p[:, 1], 1.0, -1.0))
            preds.append(p.max(1))
        if rows:
            out[d] = tuple(np.concatenate(v) for v in (rows, sides, preds))
    return out


def oof_trades(data, settings, rng, lo, test_start, end_exit, models, evaluator=None, whole=()):
    """Entries the bot would take in the window [lo, end_exit) (rows whose EXIT_MAX_MIN minutes are not over yet are
    left out), from every version's own out-of-sample predictions (version_preds, owner 30.10 16:20 PC; were two
    half-window models for all versions). With the evaluator on: the candidates from scalp_eval_floor_pct the working
    evaluator passes (best filled up to EXIT_MIN_TRADES; without one, a sample of all) are the exit AI's trades, the
    other candidates get evaluator cards too, up to EVAL_MAX_TRADES trades. A coin's minute and side is one trade
    however many versions want it. Returns (trades dict(row, side, pred, exit), candidates dict(row, side, pred, days,
    trade: its number in trades or -1), report)."""
    vp = version_preds(data, settings, rng, lo, test_start, end_exit, models, whole)
    empty = np.empty(0, np.int64)
    if not vp:
        z = dict(row=empty, side=np.empty(0), pred=np.empty(0))
        return dict(z, exit=np.empty(0, bool)), dict(z, days=empty, trade=empty), dict(source='none', trades=0, above=0, candidates=0)
    row = np.concatenate([v[0] for v in vp.values()])
    side = np.concatenate([v[1] for v in vp.values()])
    pred = np.concatenate([v[2] for v in vp.values()])
    days = np.concatenate([np.full(len(v[0]), d, np.int64) for d, v in vp.items()])
    above = int((pred >= settings.scalp_min_pred_pct).sum())
    if settings.scalp_eval:
        wide = np.flatnonzero(pred >= settings.scalp_eval_floor_pct)
        score = None
        if evaluator is not None and len(wide):
            score = np.empty(len(wide))
            for d in np.unique(days[wide]):
                w = np.flatnonzero(days[wide] == d)
                r = row[wide[w]]
                got = eval_score(evaluator, data.names, data.matrix, r, side[wide[w]], data.stop[r], pred[wide[w]],
                                 train.threads(), int(d))
                if got is None:
                    score = None
                    break
                score[w] = got
        if score is None:
            rank, source = rng.permutation(len(wide)), 'candidates'
            n_take = EXIT_MIN_TRADES
        else:
            # owner 1.11 (audit O2): the working evaluator learned these very days and knows how its candidates ended: its
            # best-ranked ones were the trades it remembers winning, so the exit AI learned on too-good trades. It now only
            # sets how many trades the exit AI learns; which candidates is a random draw (the evaluator's pool likewise)
            n_take = max(int((score > settings.scalp_eval_min_pct).sum()), EXIT_MIN_TRADES)
            rank, source = rng.permutation(len(wide)), 'evaluator_count'
        order = wide[rank]
    else:
        order = np.argsort(-pred)
        n_take = max(above, EXIT_MIN_TRADES)
        source = 'threshold' if above >= EXIT_MIN_TRADES else 'top'
    # one trade per coin minute and side: its first (best ranked) candidate gives the entry prediction
    key = row[order] * 2 + (side[order] > 0)
    _, first = np.unique(key, return_index=True)
    take_pos = np.sort(first[first < n_take])
    rest_pos = np.sort(first[first >= n_take])
    if len(take_pos) > EXIT_MAX_TRADES:
        take_pos = np.sort(rng.choice(take_pos, EXIT_MAX_TRADES, replace=False))
    room = max(EVAL_MAX_TRADES - len(take_pos), 0) if settings.scalp_eval else 0
    if len(rest_pos) > room:
        rest_pos = np.sort(rng.choice(rest_pos, room, replace=False))
    pos = np.concatenate([take_pos, rest_pos]).astype(np.int64)
    pick = order[pos]
    trades = dict(row=row[pick], side=side[pick], pred=pred[pick], exit=np.arange(len(pick)) < len(take_pos))
    number = {int(k): n for n, k in enumerate(key[pos])}
    if settings.scalp_eval:
        c = wide
        ck = row[c] * 2 + (side[c] > 0)
        num = np.array([number.get(int(k), -1) for k in ck], np.int64)
        cands = dict(row=row[c], side=side[c], pred=pred[c], days=days[c], trade=num)
    else:
        cands = dict(row=empty, side=np.empty(0), pred=np.empty(0), days=empty, trade=empty)
    info = dict(source=source, trades=int(len(take_pos)), above=above, candidates=int(len(pick)),
                versions={int(d): int(len(v[0])) for d, v in vp.items()},
                version_candidates={int(d): int((cands['days'] == d).sum()) for d in vp})
    return trades, cands, info


# ------------------------------------------------------------------ entry evaluator (owner 30.10)
def card_subset(cards, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in cards.items()}


def exit_outcome(cards, pred, gate=None):
    """{trade number: net % after fees} of the trades held by this exit AI (pred: its prediction per card row, NaN: none),
    the rule of exit_check. gate (owner 30.10 16:20 PC): the exit evaluator's score per card row, above 0 holds a close
    on (NaN: no score, the close stands)."""
    order = np.lexsort((cards['minute'], cards['trade']))
    trade = cards['trade'][order]
    first = np.flatnonzero(np.r_[True, trade[1:] != trade[:-1]])
    with np.errstate(invalid='ignore'):
        close = (pred < 0) & (cards['minute'] >= EXIT_MIN_CLOSE_MIN)
        if gate is not None:
            close &= ~(gate > 0)
    out = {}
    for a, b in zip(first, np.r_[first[1:], len(order)]):
        r = order[a:b]
        if np.isnan(pred[r]).all():
            continue
        hit = np.flatnonzero(close[r])
        out[int(trade[a])] = float(cards['now'][r[hit[0]]] if len(hit) else cards['hold'][r[0]])
    return out


def exit_oof(data, trades, cards, settings, rng, before=None, gate=False):
    """Per card row the prediction of an exit AI that learned all candidates of the other half of the window (NaN: no
    such model). With only the exit AI's ~500 trades of a half it closed too early, most trades at minute 5, and the
    labels showed 21 % winners against 39 % on the check. gate (owner 30.10 16:20 PC): also an exit evaluator per half
    (learned on the other half's close moments, like exit_gate_fit), its score at the target half's close moments.
    before (owner 30.10, «отдельная разметка» for the checking models): only the trades whose EXIT_MAX_MIN minutes end
    before this time are marked and learned, halves of that part: the checking evaluators learn labels of helpers that
    never saw the check. Returns (pred, gate score or None); (None, None) without cards."""
    if cards is None:
        return None, None
    t = data.time[trades['row']][cards['trade']]
    gap = (EXIT_MAX_MIN + 1) * 60
    part = np.ones(len(t), bool) if before is None else t < before - gap
    out = np.full(len(t), np.nan, np.float32)
    if not part.any():
        return out, (np.full(len(t), np.nan, np.float32) if gate else None)
    mid = (t[part].min() + t[part].max()) / 2
    pairs = [(part & (t < mid), part & (t >= mid + gap)), (part & (t >= mid), part & (t < mid - gap))]
    for target, learn in pairs:
        if learn.sum() < 2000 or not target.any():
            continue
        booster, names = exit_fit(cards, rng, settings.scalp_live_min_finite, rows=np.flatnonzero(learn))
        r = np.flatnonzero(target)
        for a in range(0, len(r), PREDICT_ROWS):              # owner 30.10 (memory): in pieces, like predict
            part = r[a:a + PREDICT_ROWS]
            out[part] = exit_predict(booster, names, cards['names'], cards['features'][part], cards['state'][part])
        del booster
    if not gate:
        return out, None
    score = np.full(len(t), np.nan, np.float32)
    for target, learn in pairs:
        g = exit_gate_fit(cards, out, learn, rng)
        if g is None:
            continue
        with np.errstate(invalid='ignore'):
            r = np.flatnonzero(target & (out < 0) & (cards['minute'] >= EXIT_MIN_CLOSE_MIN))
        if len(r):
            got = exit_gate_score(g, cards['names'], cards['features'][r], cards['state'][r], out[r], train.threads())
            if got is not None:
                score[r] = got
        del g
    return out, score


def exit_marks(data, trades, cards, settings, rng, test_start):
    """Owner 30.10 («отдельная разметка»): the cards marked twice by exit_oof, 'work' over the whole window (the working
    evaluators) and 'check' only the part before the check (the checking evaluators, which the champion rule compares on
    the check). Each (pred, gate score or None)."""
    gate = settings.scalp_exit_eval
    return dict(work=exit_oof(data, trades, cards, settings, rng, gate=gate),
                check=exit_oof(data, trades, cards, settings, rng, before=test_start, gate=gate))


def eval_cards(cands, cards, oof, settings, gate=None):
    """The evaluator's cards: every version's candidate (oof_trades) whose trade has exit cards, dict(row, side, pred,
    days, net), net = held by the exit AI of exit_oof (and its exit evaluator, gate). None without any."""
    if cards is None or oof is None or cands is None or not len(cands['row']):
        return None
    got = exit_outcome(cards, oof, gate)
    if not got:
        return None
    n = np.flatnonzero(np.isin(cands['trade'], np.fromiter(got, np.int64)))
    n = n[cands['pred'][n] >= settings.scalp_eval_floor_pct]
    if not len(n):
        return None
    return dict(row=cands['row'][n], side=cands['side'][n], pred=cands['pred'][n], days=cands['days'][n],
                net=np.array([got[int(i)] for i in cands['trade'][n]], np.float32))


def signed_formation(x, sign):
    """Formation columns (EVAL_FEATURES) in the trade's direction, in place."""
    a, b = len(EVAL_SIGNED), len(EVAL_SIGNED) + len(EVAL_RANGE)
    x[:, :a] *= sign[:, None]
    short = sign < 0
    x[short, a:b] = np.array([top for _, top in EVAL_RANGE], np.float32) - x[short, a:b]
    return x


def exit_gate_rows(names, features, state, pred):
    """The exit evaluator's input (EXIT_GATE_NAMES), None when a feature is not computed."""
    cols = train.columns(names, EVAL_FEATURES)
    if cols is None:
        return None
    state = np.atleast_2d(state).astype(np.float32)
    x = np.atleast_2d(features)[:, cols].astype(np.float32)
    return np.column_stack([signed_formation(x, state[:, EXIT_STATE.index('pos_side')]), state, np.asarray(pred, np.float32)])


def exit_gate_score(booster, names, features, state, pred, threads=1):
    """Net % the exit evaluator expects from holding on instead of closing now; None when a feature is not computed."""
    if not len(np.atleast_1d(pred)):
        return np.empty(0)
    x = exit_gate_rows(names, features, state, pred)
    return None if x is None else booster.predict(x, num_threads=threads)


def exit_gate_fit(cards, oof, mask, rng):
    """Learns the moments of `mask` the exit AI said close. None with too few."""
    import lightgbm as lgb
    with np.errstate(invalid='ignore'):
        r = np.flatnonzero(mask & (oof < 0) & (cards['minute'] >= EXIT_MIN_CLOSE_MIN))
    if len(r) < EXIT_GATE_MIN_ROWS:
        return None
    if len(r) > EXIT_GATE_ROWS:
        r = np.sort(rng.choice(r, EXIT_GATE_ROWS, replace=False))
    X = exit_gate_rows(cards['names'], cards['features'][r], cards['state'][r], oof[r])
    y = np.clip(cards['hold'][r] - cards['now'][r], *EVAL_CLIP)
    ds = lgb.Dataset(X, y, feature_name=EXIT_GATE_NAMES, free_raw_data=True)
    return lgb.train({**EXIT_GATE_PARAMS, 'num_threads': train.threads()}, ds, num_boost_round=EVAL_ROUNDS)


def exit_gate_champion(new, ref, plain, settings):
    """Owner 30.10: does the fresh exit evaluator replace ref, the working one on the check? The exit AI's rule. Without
    a working one the first goes in with enough trades, like the entry evaluator (plain: the exit AI alone, for the
    report). (keep_old, why)."""
    what = 'действующий оценщик выхода'
    need = int(np.ceil(settings.scalp_champion_min_per_day * settings.scalp_test_hours / 24))
    margin = settings.scalp_champion_margin_pct
    if (new or {}).get('trades', 0) < need:
        return True, f"мало сделок на проверке ({(new or {}).get('trades', 0)} < {need}): остаётся {what}"
    if ref is None:
        return False, f"действующего оценщика выхода нет: новый ({new['ai'] - plain['ai']:+.2f} % к ИИ выхода без оценщика)"
    if settings.scalp_champion_fresh and ref.get('fresh') is not None:
        # owner 31.10 («честная проверка»): both only on the check trades after the working one went to work
        rf, nf = ref['fresh'], new.get('fresh') or dict(trades=0)
        if (ref.get('trades') or 0) < need:
            return False, f"у действующего оценщика выхода {ref.get('trades') or 0} сделок на всей проверке, нужно от {need}: новый"
        if (rf.get('trades') or 0) < need:
            return True, f"рано судить: у действующего {rf.get('trades') or 0} сделок после его принятия, нужно от {need}: остаётся {what}"
        if (nf.get('trades') or 0) < need or nf.get('ai') is None:
            return True, f"у нового {nf.get('trades') or 0} сделок на честных часах, нужно от {need}: остаётся {what}"
        new, ref = dict(new, ai=nf['ai'], halves=nf.get('halves')), dict(ref, ai=rf['ai'], halves=rf.get('halves'))
    gain = new['ai'] - ref['ai']
    if round(gain, 6) < margin:
        return True, f'новый не лучше на {margin:g} % ({gain:+.2f} %): остаётся {what}'
    if settings.scalp_champion_halves and not halves_better(new.get('halves'), ref.get('halves')):
        return True, f"новый не лучше в обеих половинах проверки ({new.get('halves')} против {ref.get('halves')}): остаётся {what}"
    return False, f'новый лучше на {gain:.2f} % на сделку, чем {what}'


def exit_gate_step(data, trades, cards, marks, tcards, hb, hn, champ, settings, rng, test_start, back=None):
    """One training of the exit evaluator. Returns (working booster, checking booster, report): the working pair stays when
    the new one does not pass. tcards, hb, hn: the check trades and the exit AI's checking model. marks: exit_marks (the
    checking model learns the separate marking of the part before the check)."""
    work = (champ or {}).get('exit_gate'), (champ or {}).get('exit_gate_check')
    plain = exit_check(tcards, hb, hn)
    info = dict(kept=True, plain=plain, new=None, old=None)
    if back:                                   # owner 30.10 (2.7): the replaced one came back, it stays this training
        return work + (dict(info, reason=f'откат: {back}'),)
    t = data.time[trades['row']][cards['trade']]
    check = exit_gate_fit(cards, marks['check'][0], t < test_start - (EXIT_MAX_MIN + 1) * 60, rng)
    if check is None:
        return work + (dict(info, reason='мало моментов закрытия'),)
    since = model_time((champ or {}).get('meta', {}).get('exit_gate_from') or (champ or {}).get('id'))
    new = exit_check(tcards, hb, hn, check, since if work[1] is not None else None)
    old = exit_check(tcards, hb, hn, work[1], since) if work[1] is not None else None
    keep, why = exit_gate_champion(new, old if (old or {}).get('trades') else None, plain, settings)
    info.update(new=new, old=old, kept=keep, reason=why)
    if keep:
        return work + (info,)
    return exit_gate_fit(cards, marks['work'][0], np.ones(len(t), bool), rng), check, info


def eval_rows(names, matrix, rows, sign, stop, pred, days=None, want=EVAL_NAMES):
    """The evaluator's input for these rows of `matrix` (want: EVAL_NAMES, or EVAL_NAMES_V1 for an evaluator learned
    before 'days'), None when a feature is not computed. days: the version of each prediction (one number or one per row)."""
    cols = train.columns(names, EVAL_FEATURES)
    if cols is None:
        return None
    x = matrix[np.ix_(np.asarray(rows), np.asarray(cols))].astype(np.float32)
    sign = np.asarray(sign, np.float32)
    out = [signed_formation(x, sign), sign, np.asarray(stop, np.float32), np.asarray(pred, np.float32)]
    if 'days' in want:
        out.append(np.broadcast_to(np.asarray(np.nan if days is None else days, np.float32), sign.shape))
    return np.column_stack(out)


def eval_names_of(booster):
    """The input names of an evaluator model (EVAL_NAMES or the older EVAL_NAMES_V1)."""
    got = list(booster.feature_name()) if hasattr(booster, 'feature_name') else EVAL_NAMES_V1
    return EVAL_NAMES if got == EVAL_NAMES else EVAL_NAMES_V1


def eval_fit(data, pool, mask=None):
    import lightgbm as lgb
    mask = np.ones(len(pool['row']), bool) if mask is None else mask
    r = pool['row'][mask]
    X = eval_rows(data.names, data.matrix, r, pool['side'][mask], data.stop[r], pool['pred'][mask], pool['days'][mask])
    ds = lgb.Dataset(X, np.clip(pool['net'][mask], *EVAL_CLIP), feature_name=EVAL_NAMES, free_raw_data=True)
    return lgb.train({**EVAL_PARAMS, 'num_threads': train.threads()}, ds, num_boost_round=EVAL_ROUNDS)


def eval_score(booster, names, matrix, rows, sign, stop, pred, threads=1, days=None):
    """Net % the evaluator expects from these candidates of version `days`; None when a feature is not computed."""
    if not len(rows):
        return np.empty(0)
    x = eval_rows(names, matrix, rows, sign, stop, pred, days, eval_names_of(booster))
    return None if x is None else booster.predict(x, num_threads=threads)


RANK_MIN = 200          # owner 31.10: fewer honest candidates than this: «мало данных» for the quality gauge
RANK_GAP_PCT = 0.1      # top 20 % must beat the bottom 20 % by this much (% of the price per trade after fees)


def rank_corr(a, b):
    """Spearman rank correlation of two arrays (no scipy on the PC)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    c = np.corrcoef(ra, rb)[0, 1]
    return None if not np.isfinite(c) else round(float(c), 3)


def rank_split(value, net):
    """Mean net of the top and the bottom 20 % by value, and their rank correlation."""
    lo, hi = np.quantile(value, [0.2, 0.8])
    top, bottom = net[value >= hi], net[value <= lo]
    return dict(top=round(float(top.mean()), 4), bottom=round(float(bottom.mean()), 4),
                gap=round(float(top.mean() - bottom.mean()), 4), rho=rank_corr(value, net))


def entry_ranking(tdata, champs, evaluator, settings, eval_since=None):
    """Owner 31.10 (the quality gauge): do the working entry models and the working entry evaluator tell good entries from
    bad ones on the honest check hours (after both went to work)? Every candidate from scalp_eval_floor_pct with its
    15-minute result after fees (the entry label): mean of the top 20 % against the bottom 20 % by the evaluator's score
    and by the entry prediction. dict(versions {days: ...}, ok, text). Never raises."""
    out = dict(versions={}, gap_needed=RANK_GAP_PCT, min_candidates=RANK_MIN)
    try:
        for d, c in sorted(champs.items()):
            since = max(x for x in (c.get('since'), eval_since, float(tdata.time.min())) if x is not None)
            rows = np.flatnonzero(np.isfinite(tdata.stop) & (tdata.time >= since))
            info = dict(since=since, candidates=0)
            out['versions'][d] = info
            if not len(rows):
                continue
            pred = predict(c['entry'], c['names'], tdata.names, tdata.matrix, tdata.stop[rows], rows=rows)
            if pred is None:
                info['note'] = 'нет признаков модели'
                continue
            best, sign = pred.max(1), np.where(pred[:, 0] >= pred[:, 1], 1.0, -1.0)
            net = np.where(sign > 0, tdata.net['LONG'][rows], tdata.net['SHORT'][rows]).astype(np.float64)
            k = np.flatnonzero((best >= settings.scalp_eval_floor_pct) & np.isfinite(net))
            info['candidates'] = int(len(k))
            if len(k) < RANK_MIN:
                continue
            info['entry'] = rank_split(best[k], net[k])
            info['mean'] = round(float(net[k].mean()), 4)
            if evaluator is not None:
                r = rows[k]
                score = eval_score(evaluator, tdata.names, tdata.matrix, r, sign[k], tdata.stop[r], best[k], train.threads(), d)
                if score is not None:
                    info['eval'] = rank_split(score, net[k])
                    taken = score > settings.scalp_eval_min_pct
                    info['eval_taken'] = dict(trades=int(taken.sum()),
                                              mean=round(float(net[k][taken].mean()), 4) if taken.any() else None)
        judged = [v.get('eval') or v.get('entry') for v in out['versions'].values() if v.get('eval') or v.get('entry')]
        if not judged:
            out.update(ok=None, text='мало данных на честных часах')
        else:
            good = [j['gap'] >= RANK_GAP_PCT for j in judged]
            out['ok'] = all(good)
            out['text'] = ('отбор входа работает: лучшие 20 % заметно лучше худших' if all(good) else
                           'вход не отличает хорошие сделки от плохих' if not any(good) else
                           'отбор входа работает не во всех версиях')
    except Exception as e:                     # the gauge is information only: training goes on
        out.update(ok=None, text='датчик не посчитался', error=repr(e))
    return out


def fresh_summary(net, settings, since, late=None):
    """Owner 30.10 (2.5): the numbers of a working model on the check hours after it went to work (since), which it was
    not chosen on. dict(since, trades, mean, total, deposit_pct, halves). late (owner 31.10): per trade, in the second
    half of those hours (fresh_mid), gives `halves` (% of deposit in each half) for the honest champion rule."""
    net = np.asarray(net, np.float64)
    r = summary(net, 1.0, settings)
    out = dict(since=since, trades=r['trades'], mean=r['mean'], total=r['total'], deposit_pct=r['deposit_pct'])
    if late is not None:
        late = np.asarray(late, bool)
        out['halves'] = [summary(net[h], 1.0, settings)['deposit_pct'] if h.any() else 0.0 for h in (~late, late)]
    return out


def fresh_mid(times, since):
    """Owner 31.10: the middle of the honest hours [since, last time] (both models are split at the same moment)."""
    times = np.asarray(times, np.float64)
    if not len(times):
        return float(since)
    return (max(float(since), float(times.min())) + float(times.max())) / 2


def honest_since(c):
    """Owner 31.10: from when a working model's check hours are honest: the time it went to work (None: unknown)."""
    return None if not c else c.get('since')


def model_time(stamp):
    """The time of a model folder's name (UTC '%Y%m%d-%H%M%S'), None when it is not one."""
    try:
        import calendar
        return float(calendar.timegm(time.strptime(str(stamp), '%Y%m%d-%H%M%S')))
    except (TypeError, ValueError):
        return None


def eval_values(booster, data, cand, settings, days=None):
    """The evaluator's score of one version's 48 h candidates (from scalp_eval_floor_pct; -inf elsewhere), None when a
    feature is not computed. booster None: the entry prediction itself (no evaluator)."""
    rows = np.flatnonzero(cand['pred'] >= settings.scalp_eval_floor_pct)
    value = np.full(len(cand['pred']), -np.inf)
    if booster is None:
        value[rows] = cand['pred'][rows]
        return value
    r = cand['row'][rows]
    got = eval_score(booster, data.names, data.matrix, r, cand['side'][rows], data.stop[r], cand['pred'][rows],
                     train.threads(), days)
    if got is None:
        return None
    value[rows] = got
    return value


def eval_hold(booster, data, cand, hold, settings, days=None, since=None, threshold=None, value=None):
    """One version's 48 h check held by the exit AI (hold): its candidates from scalp_eval_floor_pct taken by the evaluator
    (booster; None: all of them), like an O account. exit_hold_check's result, None when a feature is not computed.
    threshold (owner 2.11): the evaluator's picked threshold instead of scalp_eval_min_pct; value: its scores, computed
    already (eval_values)."""
    if value is None:
        value = eval_values(booster, data, cand, settings, days)
        if value is None:
            return None
    if booster is None:
        threshold, above = settings.scalp_eval_floor_pct, False
    else:
        threshold, above = (settings.scalp_eval_min_pct if threshold is None else threshold), True
    return exit_hold_check(hold, data, cand, settings, threshold, above, value=value, since=since)


def pick_threshold(scores, trades_at, need, start):
    """Owner 2.11 (00:37 PC, «в сутки должно быть минимум 30 сделок»): the highest threshold not above `start` at which
    trades_at(threshold) (the 48 h check's trade count, strictly above) reaches `need`; the scores below `start` are tried
    at up to THRESHOLD_STEPS quantiles, and when none reaches need the lowest one (every candidate) is taken.
    Returns dict(value, trades, need, tried)."""
    tried = 0
    got = trades_at(start)
    tried += 1
    if got >= need or not need:
        return dict(value=float(start), trades=int(got), need=int(need), tried=tried)
    below = np.asarray([v for v in scores if np.isfinite(v) and v <= start], np.float64)
    if not len(below):
        return dict(value=float(start), trades=int(got), need=int(need), tried=tried)
    steps = np.unique(np.quantile(below, np.linspace(1, 0, THRESHOLD_STEPS + 1)[1:]))[::-1]
    value, best = float(start), int(got)
    for t in steps:
        t = float(np.nextafter(t, -np.inf))         # the check takes strictly above: this score itself passes
        got = trades_at(t)
        tried += 1
        value, best = t, int(got)
        if got >= need:
            break
    return dict(value=value, trades=best, need=int(need), tried=tried)


THRESHOLD_STEPS = 25


def eval_threshold(booster, data, checks, hold, settings, since=None):
    """Owner 2.11: the evaluator's threshold that gives at least scalp_eval_min_per_day trades a day on its 48 h check
    (pick_threshold over every version together), starting from scalp_eval_min_pct. None: no such rule (the fixed
    threshold), or a feature is not computed. With it, the check at that threshold (eval_check's result)."""
    per_day = settings.scalp_eval_min_per_day
    if per_day is None or booster is None:
        return None, None
    values = {}
    for d, (_, _, cand) in checks.items():
        v = eval_values(booster, data, cand, settings, d)
        if v is None:
            return None, None
        values[d] = v
    need = int(np.ceil(per_day * settings.scalp_test_hours / 24))
    results = {}

    def trades_at(t):
        res = eval_check(booster, data, checks, hold, settings, since, threshold=t, values=values)
        results[t] = res
        return res['trades']

    picked = pick_threshold(np.concatenate(list(values.values())), trades_at, need, settings.scalp_eval_min_pct)
    picked['per_day'] = per_day
    return picked, results[picked['value']]


def eval_check(booster, data, checks, hold, settings, since=None, threshold=None, values=None):
    """The 48 h check of an evaluator (booster; None: all candidates from scalp_eval_floor_pct, no evaluator): every version
    trades its candidates like the bot, held by the exit AI. dict(trades, mean, total, deposit_pct, halves, variants) or None (no
    features). threshold / values (owner 2.11): see eval_hold."""
    variants, total, trades, deposit, halves = {}, 0.0, 0, 0.0, [0.0, 0.0]
    for d, (_, _, cand) in checks.items():
        res = eval_hold(booster, data, cand, hold, settings, d, since, threshold, None if values is None else values[d])
        if res is None:
            return None
        variants[d] = res
        trades += res['trades']
        total += res['total']
        deposit += res['deposit_pct']
        halves = [a + b for a, b in zip(halves, res.get('halves') or (0.0, 0.0))]
    out = dict(trades=trades, mean=round(total / trades, 4) if trades else None, total=round(total, 3),
               deposit_pct=round(deposit, 3), halves=[round(h, 3) for h in halves], variants=variants)
    if since is not None:                      # owner 30.10 (2.5): all versions together after `since`
        fr = [v['fresh'] for v in variants.values() if v.get('fresh')]
        n = sum(f['trades'] for f in fr)
        tot = sum((f['mean'] or 0.0) * f['trades'] for f in fr)
        out['fresh'] = dict(since=since, trades=n, mean=round(tot / n, 4) if n else None, total=round(tot, 3),
                            deposit_pct=round(sum(f['deposit_pct'] for f in fr), 3),
                            halves=[round(sum((f.get('halves') or (0.0, 0.0))[i] for f in fr), 3) for i in (0, 1)])
    return out


def eval_champion(new, old, settings):
    """Owner 30.10: does the fresh evaluator replace the working one? new / old: eval_check of their checking models on the
    same 48 h (old None: no working evaluator or it cannot count them). (keep_old, why)."""
    need, step = settings.scalp_eval_min_trades, settings.scalp_champion_deposit_step
    if not (new or {}).get('trades'):
        return old is not None, 'у нового нет сделок на проверке' + (': остаётся действующий' if old else '')
    if old is None:
        return False, 'действующего оценщика нет: новый'
    if new['trades'] < need:
        return True, f"у нового {new['trades']} сделок, нужно от {need}: остаётся действующий"
    if old['trades'] < need:
        return False, f"у действующего {old['trades']} сделок, нужно от {need}: новый"
    if settings.scalp_champion_fresh and old.get('fresh') is not None:
        # owner 31.10 («честная проверка»): both only on the check hours after the working one went to work
        of, nf = old['fresh'], new.get('fresh') or dict(trades=0)
        if (of.get('trades') or 0) < need:
            return True, f"рано судить: у действующего {of.get('trades') or 0} сделок после его принятия, нужно от {need}: остаётся действующий"
        if (nf.get('trades') or 0) < need:
            return True, f"у нового {nf.get('trades') or 0} сделок на честных часах, нужно от {need}: остаётся действующий"
        new, old = nf, of
    gain = new['deposit_pct'] - old['deposit_pct']
    if round(gain, 6) < step:
        return True, f"новый не лучше на {step:g} % депозита ({gain:+.2f} %): остаётся действующий"
    if settings.scalp_champion_halves and not halves_better(new.get('halves'), old.get('halves')):
        return True, f"новый не лучше в обеих половинах проверки ({new.get('halves')} против {old.get('halves')}): остаётся действующий"
    return False, f"новый лучше на {gain:.2f} % депозита за проверку"


def eval_step(data, tdata, cands, cards, marks, checks, hold, champ, settings, test_start, back=None):
    """One training of the evaluator. Returns (working booster, checking booster, report): the working pair stays when the
    new one does not pass. The checking model learns the candidates before the test, marked separately (marks['check'],
    owner 30.10: helpers that never saw the check); the working one all of them (marks['work'])."""
    work = (champ or {}).get('eval'), (champ or {}).get('eval_check')
    info = dict(kept=work[0] is not None, floor=settings.scalp_eval_floor_pct, days=EXIT_DAYS, cards=0, new=None, old=None,
                base=eval_check(None, tdata, checks, hold, settings))
    if back:                                   # owner 30.10 (2.7): the replaced one came back, it stays this training
        return work + (dict(info, kept=True, reason=f'откат: {back}'),)
    pool = eval_cards(cands, cards, marks['work'][0], settings, marks['work'][1])
    info['cards'] = 0 if pool is None else int(len(pool['row']))
    info['gate_labels'] = marks['work'][1] is not None
    if pool is None or len(pool['row']) < EVAL_MIN_CARDS:
        return work + (dict(info, reason=f"мало карточек ({info['cards']} < {EVAL_MIN_CARDS})"),)
    info.update(net=round(float(pool['net'].mean()), 4), win=round(float((pool['net'] > 0).mean()), 3))
    early = eval_cards(cands, cards, marks['check'][0], settings, marks['check'][1])
    before = (np.zeros(0, bool) if early is None else
              data.time[early['row']] < test_start - (EXIT_MAX_MIN + 1) * 60)
    info['check_cards'] = int(before.sum())
    if before.sum() < EVAL_MIN_CARDS // 2:
        return work + (dict(info, reason=f'мало карточек до проверки ({int(before.sum())})'),)
    check = eval_fit(data, early, before)
    since = model_time((champ or {}).get('meta', {}).get('eval_from') or (champ or {}).get('id'))
    new = eval_check(check, tdata, checks, hold, settings, since if work[1] is not None else None)
    old = eval_check(work[1], tdata, checks, hold, settings, since) if work[1] is not None else None
    keep, why = eval_champion(new, old, settings)
    if old and old.get('fresh'):               # owner 30.10 (2.5): the working one on the hours after it went to work
        info['old_fresh'] = old['fresh']
    info.update(new=new, old=old, kept=keep, reason=why)
    # owner 2.11 (00:37 PC): the working evaluator's threshold = the one that gives scalp_eval_min_per_day trades a day on
    # its check; the check at that threshold is the one the page and the «10 check trades» rule read (meta['evaluator'])
    chosen = work[1] if keep else check
    picked, rechecked = eval_threshold(chosen, tdata, checks, hold, settings, since if (keep or work[1] is not None) else None)
    if picked is not None:
        info['threshold'] = picked
        if rechecked is not None:
            info['old' if keep else 'new'] = rechecked
    if keep:
        return work + (info,)
    return eval_fit(data, pool), check, info


# ------------------------------------------------------------------ models on disk
def champion_info():
    try:
        return json.loads((FOLDER / 'champion.json').read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {}


def save(entries, exit_, meta, book=None, checks=None, exit_check_=None, eval_=None, eval_check_=None, prev=None,
         gate=None, gate_check=None, restart=False):
    """entries: days -> entry booster (one per version); meta['entries']: days -> its feature names. book: the B versions
    (days -> booster, owner 29.10), meta['book_entries']: their feature names. checks: days -> the checking model of the
    version's working model (owner 29.10, the champion rule), meta['check_entries']: its feature names.
    meta['champion'][d] with model None (the new model won) gets this folder's id and version. exit_check_: the exit
    AI's checking model (owner 29.10, the exit champion compares it), meta['exit_check_names']. eval_ / eval_check_: the
    entry evaluator and its checking model (owner 30.10). prev: the replaced models (prev_models), kept for the rollback.
    restart: owner 1.11 (the year model's start, all models new): the numbers start again from v1."""
    stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    folder = FOLDER / stamp
    folder.mkdir(parents=True, exist_ok=True)
    for d, booster in entries.items():
        booster.save_model(str(folder / f'entry_d{d}.txt'))
    for d, booster in (checks or {}).items():
        booster.save_model(str(folder / f'entry_check_d{d}.txt'))
    for d, booster in (book or {}).items():
        booster.save_model(str(folder / f'entry_b{d}.txt'))
    if exit_ is not None:
        exit_.save_model(str(folder / 'exit.txt'))
    if exit_check_ is not None:
        exit_check_.save_model(str(folder / 'exit_check.txt'))
    if eval_ is not None:
        eval_.save_model(str(folder / 'eval.txt'))
    if eval_check_ is not None:
        eval_check_.save_model(str(folder / 'eval_check.txt'))
    if gate is not None:
        gate.save_model(str(folder / 'exit_gate.txt'))
    if gate_check is not None:
        gate_check.save_model(str(folder / 'exit_gate_check.txt'))
    meta = dict(meta, rollback=save_prev(folder, prev)) if prev else meta
    old = {} if restart else champion_info()
    n = int(old.get('n') or 0) + 1
    meta = {**meta, 'id': stamp, 'version': f'v{n}', 'target': TARGET, 'target_title': TITLE}
    for c in (meta.get('champion') or {}).values():
        if c.get('model') is None:
            c.update(model=stamp, version=f'v{n}', since=time.time())
    (folder / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding='utf8')
    tmp = FOLDER / 'champion.tmp'
    tmp.write_text(json.dumps(dict(id=stamp, n=n, version=f'v{n}', target=TARGET, target_title=TITLE,
                                   since=old.get('since') or time.time(),
                                   restarted=time.time() if restart else old.get('restarted')), ensure_ascii=False), encoding='utf8')
    tmp.replace(FOLDER / 'champion.json')
    stamps = sorted(p.name for p in FOLDER.iterdir() if p.is_dir())
    for name in stamps[:-KEEP]:
        if name != stamp:
            shutil.rmtree(FOLDER / name, ignore_errors=True)
    return meta


def save_prev(folder, prev):
    """Writes the replaced models into the new model folder (each training carries them on), returns meta['rollback']."""
    out = dict(entry={}, exit=None)
    for d, r in prev['entry'].items():
        r['entry'].save_model(str(folder / f'prev_entry_d{d}.txt'))
        r['check'].save_model(str(folder / f'prev_entry_check_d{d}.txt'))
        out['entry'][d] = {k: v for k, v in r.items() if k not in ('entry', 'check')}
    if prev['exit']:
        prev['exit']['exit'].save_model(str(folder / 'prev_exit.txt'))
        prev['exit']['exit_check'].save_model(str(folder / 'prev_exit_check.txt'))
        out['exit'] = {k: v for k, v in prev['exit'].items() if k not in ('exit', 'exit_check')}
    for tag in ('eval', 'exit_gate'):               # owner 30.10 (2.7): the replaced evaluators
        r = prev.get(tag)
        if r:
            r['model_'].save_model(str(folder / f'prev_{tag}.txt'))
            r['check_'].save_model(str(folder / f'prev_{tag}_check.txt'))
            out[tag] = {k: v for k, v in r.items() if k not in ('model_', 'check_')}
    return out


def prev_models(info=None):
    """The models the working ones replaced (owner 30.10, rollback): dict(entry {days: dict(entry, check, names, check_names,
    model, version, champ_since, since)}, exit dict(exit, exit_check, names, check_names, model, version, trained, since)
    or None)."""
    import lightgbm as lgb
    empty = dict(entry={}, exit=None, eval=None, exit_gate=None)
    info = info or champion_info()
    if not info.get('id'):
        return empty
    folder = FOLDER / info['id']
    try:
        rb = json.loads((folder / 'meta.json').read_text(encoding='utf8')).get('rollback') or {}
        entry = {int(d): dict(r, entry=lgb.Booster(model_file=str(folder / f'prev_entry_d{d}.txt')),
                              check=lgb.Booster(model_file=str(folder / f'prev_entry_check_d{d}.txt')))
                 for d, r in (rb.get('entry') or {}).items()}
        ex = rb.get('exit')
        if ex:
            ex = dict(ex, exit=lgb.Booster(model_file=str(folder / 'prev_exit.txt')),
                      exit_check=lgb.Booster(model_file=str(folder / 'prev_exit_check.txt')))
        out = dict(entry=entry, exit=ex or None, eval=None, exit_gate=None)
        for tag in ('eval', 'exit_gate'):           # owner 30.10 (2.7): the replaced evaluators, model_ / check_
            r = rb.get(tag)
            if r:
                out[tag] = dict(r, model_=lgb.Booster(model_file=str(folder / f'prev_{tag}.txt')),
                                check_=lgb.Booster(model_file=str(folder / f'prev_{tag}_check.txt')))
        return out
    except (OSError, ValueError, lgb.basic.LightGBMError):   # a broken file: nothing to roll back to
        return empty


def trade_net(accounts, since):
    """Net % of the price of each closed paper trade of these accounts opened since `since`."""
    try:
        c = sqlite3.connect(f'file:{PAPER_DB.as_posix()}?mode=ro', uri=True, timeout=10)
    except sqlite3.Error:
        return []
    try:
        marks = ','.join('?' * len(accounts))
        return [r[0] for r in c.execute(
            f"SELECT 100.0 * pnl / (json_extract(body,'$.margin') * json_extract(body,'$.leverage')) FROM trades "
            f"WHERE account IN ({marks}) AND opened >= ? AND closed IS NOT NULL", (*accounts, since))]
    except sqlite3.Error:
        return []
    finally:
        c.close()


def rollback_verdict(new, old, settings):
    """The working model's trades against the replaced one's (trade_net). Returns ('wait' | 'back' | 'stay', text):
    both sides need scalp_rollback_trades trades, then 'back' when the working one is worse by the margin."""
    need, margin = settings.scalp_rollback_trades, settings.scalp_rollback_margin_pct
    if min(len(new), len(old)) < need:
        return 'wait', f'сделок {len(new)} и {len(old)}, нужно по {need}'
    a, b = float(np.mean(new)), float(np.mean(old))
    text = f'новая {a:+.2f} % на сделку, прежняя {b:+.2f} % ({len(new)} и {len(old)} сделок)'
    return ('back', text) if b - a >= margin else ('stay', text)


def load():
    """The working «Скальп 15» models: dict(id, entries {days: booster}, book {days: booster} (the B versions), exit,
    exit_check (its checking model, None before 29.10), eval, eval_check (the evaluator, None before 30.10 or with other
    features), meta, version) or None."""
    import lightgbm as lgb
    info = champion_info()
    if not info.get('id'):
        return None
    folder = FOLDER / info['id']
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    exit_ = lgb.Booster(model_file=str(folder / 'exit.txt')) if (folder / 'exit.txt').exists() else None
    check = folder / 'exit_check.txt'
    exit_check_ = lgb.Booster(model_file=str(check)) if check.exists() and meta.get('exit_check_names') else None
    meta['entries'] = {int(d): names for d, names in meta['entries'].items()}     # JSON keys are text
    entries = {d: lgb.Booster(model_file=str(folder / f'entry_d{d}.txt')) for d in meta['entries']}
    meta['book_entries'] = {int(d): names for d, names in (meta.get('book_entries') or {}).items()}
    book = {d: lgb.Booster(model_file=str(folder / f'entry_b{d}.txt')) for d in meta['book_entries']}
    same = meta.get('eval_names') in (EVAL_NAMES, EVAL_NAMES_V1)
    ev = {f: lgb.Booster(model_file=str(folder / f'{f}.txt')) if same and (folder / f'{f}.txt').exists() else None
          for f in ('eval', 'eval_check')}
    same = meta.get('exit_gate_names') == EXIT_GATE_NAMES
    ev.update({f: lgb.Booster(model_file=str(folder / f'{f}.txt')) if same and (folder / f'{f}.txt').exists() else None
               for f in ('exit_gate', 'exit_gate_check')})
    return dict(id=info['id'], entries=entries, book=book, exit=exit_, exit_check=exit_check_, meta=meta,
                version=info.get('version'), prev=prev_models(info), **ev)


def champions():
    """Owner 29.10 (the champion rule): the working entry model of each version with its checking model, from the
    models in work: days -> dict(entry, names, check, check_names, model, version, since) (model / version / since: the
    training that made it). Versions saved before the rule (no checking model) are missing."""
    import lightgbm as lgb
    info = champion_info()
    if not info.get('id'):
        return {}
    folder = FOLDER / info['id']
    try:
        meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {}
    names, out = meta.get('entries') or {}, {}
    for d, check_names in (meta.get('check_entries') or {}).items():
        work, check = folder / f'entry_d{d}.txt', folder / f'entry_check_d{d}.txt'
        if d not in names or not work.exists() or not check.exists():
            continue
        origin = (meta.get('champion') or {}).get(d) or {}
        try:
            out[int(d)] = dict(entry=lgb.Booster(model_file=str(work)), names=names[d],
                               check=lgb.Booster(model_file=str(check)), check_names=check_names,
                               model=origin.get('model') or info['id'], version=origin.get('version') or info.get('version'),
                               since=origin.get('since') or meta.get('trained'), check_end=check_end_of(origin, meta))
        except Exception:                     # a broken file: that version simply has no champion
            continue
    return out


def check_end_of(origin, meta):
    """Owner 1.11 (audit O1): the last time whose data a version's checking model learned (its rows' labels included),
    None when unknown. Saved in meta['champion'][d]['check_end'] since 1.11. The year model that went to work before that
    (no number saved) learned the year up to EXIT_DAYS + 1 day before the end of its start's data (scalp_year.go_live),
    and that end came before `since` (when it was saved): `since` minus EXIT_DAYS + 1 days is later than its real end,
    so a window said to be unseen really was."""
    if origin.get('check_end') is not None:
        return float(origin['check_end'])
    if meta.get('year_entry') and origin.get('since'):
        return float(origin['since']) - (EXIT_DAYS + 1) * 86400
    return None


def entry_held(res, held):
    """Owner 30.10: an entry check (res of entry_check) with its trade numbers from the O-account check (eval_hold)."""
    return dict(res, trades=held['trades'], mean=held['mean'], deposit_pct=held['deposit_pct'], halves=held.get('halves'))


def champion_pick(new, old, settings, hours, minute=False, need=None):
    """Owner 29.10 (the champion rule): keep the version's working model (old: its entry_check on this test, None
    without a champion) or take the new one (new: the new checking model's). The new one needs at least
    scalp_champion_entry_min_per_day trades a day (owner 29.10 23:09 PC: 10), mean K- at most scalp_champion_k_minus_max
    and mean K+ at least scalp_champion_k_plus_min (k_coefs, hard bars, None = off), with scalp_champion_k_relative
    (owner 29.10 00:22 PC) a K+ above and a K- not above the champion's, and a mean net % per trade at least
    scalp_champion_margin_pct above the champion's (a champion with fewer trades counts 0 %). Owner 30.10 (02:05 PC):
    with scalp_champion_entry_rule 'k_plus' only the trades and a mean K+ at least scalp_champion_k_plus_step above the
    champion's count (a champion below the trades counts as none). Owner 30.10: minute = the champion still uses the
    1-minute candles (settings.scalp_champion_replace_minute): it counts as none once the new one has the trades.
    need: the trades asked, default from scalp_champion_entry_min_per_day (the O-account check: scalp_champion_held_min_trades).
    (keep_old, why)."""
    if old is None:
        return False, 'чемпиона нет: новая модель'
    need = settings.scalp_champion_entry_min_per_day * hours / 24 if need is None else need
    nt, nm = new.get('trades') or 0, new.get('mean')
    if nt < need or nm is None:
        return True, f'у новой {nt} сделок, нужно от {need:g}: остаётся прежняя'
    if minute:
        return False, 'прежняя модель на минутных свечах, у новой хватает сделок: новая'
    if settings.scalp_champion_entry_rule == 'deposit':
        nd, od, step = new.get('deposit_pct'), old.get('deposit_pct'), settings.scalp_champion_deposit_step
        if (old.get('trades') or 0) < need or od is None:
            return False, f"у прежней {old.get('trades') or 0} сделок, нужно от {need:g}: новая"
        if nd is None or nd < od + step - 1e-9:
            return True, f'у новой {nd} % депозита, у прежней {od} % (нужно выше на {step:g}): остаётся прежняя'
        if settings.scalp_champion_halves and not halves_better(new.get('halves'), old.get('halves')):
            return True, f"новая не лучше в обеих половинах проверки ({new.get('halves')} против {old.get('halves')}): остаётся прежняя"
        return False, f'у новой {nd} % депозита, у прежней {od} % (нужно выше на {step:g}): новая'
    if settings.scalp_champion_entry_rule == 'k_plus':
        kp, okp, step = new.get('k_plus'), old.get('k_plus'), settings.scalp_champion_k_plus_step
        if (old.get('trades') or 0) < need or okp is None:
            return False, f"у прежней {old.get('trades') or 0} сделок, нужно от {need:g}: новая"
        if kp is not None and kp >= okp + step - 1e-9:
            return False, f'у новой K+ {kp}, у прежней {okp} (нужно выше на {step:g}): новая'
        return True, f'у новой K+ {kp if kp is not None else "—"}, у прежней {okp} (нужно выше на {step:g}): остаётся прежняя'
    km, kp = new.get('k_minus'), new.get('k_plus')
    kmax, kmin = settings.scalp_champion_k_minus_max, settings.scalp_champion_k_plus_min
    if kmax is not None and (km is None or km > kmax + 1e-9):
        return True, f'у новой K− {km if km is not None else "—"}, нужно не больше {kmax:g}: остаётся прежняя'
    if kmin is not None and (kp is None or kp < kmin - 1e-9):
        return True, f'у новой K+ {kp if kp is not None else "—"}, нужно не меньше {kmin:g}: остаётся прежняя'
    if settings.scalp_champion_k_relative and (old.get('trades') or 0) >= need:
        # owner 29.10 00:22 PC: progress against the working model (a champion below the trades counts as none)
        okp, okm = old.get('k_plus'), old.get('k_minus')
        if okp is not None and (kp is None or kp <= okp + 1e-9):
            return True, f'у новой K+ {kp if kp is not None else "—"}, у прежней {okp}: нужно выше, остаётся прежняя'
        if okm is not None and (km is None or km > okm + 1e-9):
            return True, f'у новой K− {km if km is not None else "—"}, у прежней {okm}: нужно не больше, остаётся прежняя'
    om = old.get('mean') if (old.get('trades') or 0) >= need and old.get('mean') is not None else 0.0
    margin = settings.scalp_champion_margin_pct
    if nm >= om + margin - 1e-9:
        return False, f'новая {nm:+.3f} % на сделку против {om:+.3f} % (нужно на {margin:g} % больше): новая'
    return True, f'новая {nm:+.3f} % на сделку против {om:+.3f} % (нужно на {margin:g} % больше): остаётся прежняя'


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
    with HISTORY.open('a', encoding='utf8') as f:
        f.write(json.dumps(report, ensure_ascii=False, default=str) + '\n')
    return report


# ------------------------------------------------------------------ the training run
# owner 28.10: versions of the goal learned on the last 7, 14 and 30 days (Settings.scalp_days) all trade on paper, each
# on its own account (S7, S14, S30); real follows one of them (engine.real_version). Every run checks each version on
# the last scalp_test_hours that its checking model did not see (until the paper has trades, real follows the best of
# that check: net result of the trades it would have taken, then the mean of its 100 best-predicted decisions).
EXIT_DAYS = 14               # days of entries the exit AI's cards come from (one exit AI for all versions)


def exit_penalty(settings):
    """The exit AI's label penalties (owner 29.10), for the report and the panel's texts."""
    return dict(missed=EXIT_MISSED_MULT, missed_big=EXIT_MISSED_BIG_MULT, missed_big_pct=EXIT_MISSED_BIG,
                held_loss=settings.scalp_exit_held_mults[0], held_edges=list(settings.scalp_exit_held_edges),
                held_mults=list(settings.scalp_exit_held_mults), stop=EXIT_STOP_MULT)


def exit_rules(settings):
    """Owner 1.11: the live rules the exit AI's cards, the evaluator's labels and the checks hold the trades by (rule_path),
    for the report and the panel's texts."""
    s = settings
    return dict(horizon_min=rule_horizon(s), take_min_pct=s.scalp_take_min_pct, take_steps=s.scalp_take_steps,
                ladder=s.scalp_take_min_pct is not None, be_net_pct=s.scalp_be_net_pct, lock_net_pct=s.scalp_lock_net_pct,
                trail_steps=s.scalp_trail_steps, min5_min=s.scalp_min5_min, min5_deep_pct=s.scalp_min5_deep_pct,
                spike_stop=s.scalp_spike_stop, spike_min=s.scalp_spike_min, limit_take=s.scalp_limit_take)


def variant_score(res):
    return (res.get('total') or 0.0, res.get('top100') if res.get('top100') is not None else -1e9)


def book_days(settings):
    """Days of the B versions (owner 29.10), empty when they are off."""
    return list(settings.scalp_book_days) if settings.scalp_book_min_pred_pct is not None else []


def book_since(data):
    """First decision time with the live order book recorded (feature book_known), None without it."""
    if 'book_known' not in (data.names or []):
        return None
    known = data.matrix[:, data.names.index('book_known')] > 0
    return float(data.time[known].min()) if known.any() else None


def steps(settings):
    return 2 * len(settings.scalp_days) + 2 * len(book_days(settings)) + 2, 3 + bool(settings.scalp_eval) + bool(settings.scalp_exit_eval)


def run(settings=None, store=None, now=None, universe=None, fresh=None):
    """One training. fresh (owner 1.11 20:13 PC, the year model's start): dict(days, work=(booster, names),
    check=(booster, names), source) — every model new: the version `days` trades the year model (work) with its checking
    model (check: learned the year only up to EXIT_DAYS + 1 day before now, so it predicts the evaluator's and exit AI's
    candidates and the 48 h check honestly), the entry evaluator and the exit AI learn anew on its candidates, no champion
    and no rollback this time, numbers from v1."""
    settings = settings or Settings()
    store = store or BarStore()
    rng = np.random.default_rng(int(time.time()))
    started = time.time()
    train.progress('entry', 0, steps(settings)[0], 'данные: признаки и метки', kind='scalp')
    symbols, members = train.coins(store, universe, settings)
    last = max((store.last_minute(s) or 0) for s in ['BTCUSDT', 'ETHUSDT'] + list(symbols[:5])) if symbols else 0
    end_data = now or last + 60
    hold = settings.scalp_hold_min * 60
    complete = end_data - hold - 60                  # decisions before this have their 15-minute label
    end_exit = end_data - (EXIT_MAX_MIN + 1) * 60     # ... and their whole hour for the exit AI
    test_start = complete - settings.scalp_test_hours * 3600
    eval_mask_end = test_start - hold
    report = dict(kind='scalp', target=TARGET, started=started, symbols=len(symbols),
                  test=[test_start, complete],
                  settings={k: v for k, v in settings.model_dump().items() if k.startswith('scalp_')})
    bdays = book_days(settings)
    book_test_start = complete - settings.scalp_book_test_hours * 3600
    book_eval_end = book_test_start - hold
    exit_lo = complete - EXIT_DAYS * 86400
    # owner 30.10 (16:20 PC): the evaluator's cards come from every version's own predictions (version_preds): its
    # oldest part needs the version's days before the cards' window too
    start = min(eval_mask_end - max(list(settings.scalp_days) + bdays) * 86400,
                exit_lo - hold - max(settings.scalp_days) * 86400)
    data = Data(store, symbols, members, start, complete, settings)
    # owner 28.10: the test window decides every minute like the bot (training rows stay every scalp_every_min minutes;
    # every 4 minutes the test saw ~2.5x fewer trades than the bot would take)
    tdata = Data(store, symbols, members, test_start, complete, settings.model_copy(update=dict(scalp_every_min=1)))
    report.update(rows=int(len(data.time)), features=len(data.names or []), test_rows=int(len(tdata.time)),
                  exit_penalty=exit_penalty(settings), exit_min_close_min=EXIT_MIN_CLOSE_MIN, exit_rules=exit_rules(settings))
    timing = dict(data=round(time.time() - started))
    if not len(data.time) or not len(tdata.time):
        report['error'] = 'нет данных'
        return finish(report)
    t = data.time
    # 1. checking entry models: each learns its days before the test and trades the test like the bot
    days_list = list(settings.scalp_days)
    n_entry, n_exit = steps(settings)
    test = np.ones(len(tdata.time), bool)
    checks, report['variants'] = {}, {}
    # owner 29.10: the champion rule. champs: the working model of every version with its checking model; kept: the
    # versions whose champion stays (step 3 then copies it instead of training a new working model)
    champs = champions() if settings.scalp_champion and not fresh else {}
    check_models, kept, report['champion'] = {}, {}, {}
    check_ends = {}                            # owner 1.11 (audit O1): days -> end of its checking model's rows
    tuned, exit_tuned = {}, None              # owner 1.11: which challengers continue the working models (fine_tune)
    # owner 30.10: the rollback. prev: the replaced models; a working model clearly worse on paper goes back now
    prev, back = dict(entry={}, exit=None, eval=None, exit_gate=None), {}
    report['rollback'] = dict(entry={}, exit=None, eval=None, exit_gate=None)
    if settings.scalp_champion and settings.scalp_rollback_trades and settings.scalp_eval and not fresh:
        prev = prev_models()
    for d, r in list(prev['entry'].items()):
        state, text = rollback_verdict(trade_net([f'O{d}'], r['since']), trade_net([f'PE{d}'], r['since']), settings)
        report['rollback']['entry'][d] = dict(state=state, text=text, version=r['version'])
        if state == 'back':
            back[d] = text
            champs[d] = dict(entry=r['entry'], names=r['names'], check=r['check'], check_names=r['check_names'],
                             model=r['model'], version=r['version'], since=r.get('champ_since'))
        if state != 'wait':
            del prev['entry'][d]
    exit_back = None
    if prev['exit']:
        days_ = list(settings.scalp_days)
        state, exit_back = rollback_verdict(trade_net([f'O{d}' for d in days_], prev['exit']['since']),
                                            trade_net([f'PX{d}' for d in days_], prev['exit']['since']), settings)
        report['rollback']['exit'] = dict(state=state, text=exit_back, version=prev['exit']['version'])
        exit_prev, exit_back = prev['exit'], exit_back if state == 'back' else None
        if state != 'wait':
            prev['exit'] = None
    else:
        exit_prev = None
    try:
        champ = None if fresh else load()      # owner 1.11: the year model's start, all models new
    except Exception as e:                     # a broken folder: no champion, the fresh exit AI goes live
        champ, report['exit_champion_error'] = None, repr(e)
    if fresh:
        days_list = [fresh['days']]
        report.update(fresh=dict(source=fresh.get('source'), days=fresh['days']), year_entry=fresh.get('source'))
    if champ and exit_back:                    # owner 30.10: the replaced exit AI comes back
        champ.update(exit=exit_prev['exit'], exit_check=exit_prev['exit_check'], rolled_back=True)
        champ['meta'].update(exit_names=exit_prev['names'], exit_check_names=exit_prev['check_names'], exit_from=exit_prev['model'],
                             exit_version=exit_prev['version'], exit_trained=exit_prev.get('trained'))
    # owner 30.10 (2.7): the evaluators' rollback. PV<d>: the version's candidates through the replaced entry evaluator,
    # PG<d>: O's entries held with the replaced exit evaluator; the replaced one comes back when O is clearly worse
    gauge = dict(eval='PV', exit_gate='PG')
    eval_back = {}
    for tag, acc in gauge.items():
        r = prev.get(tag)
        if not r:
            continue
        days_ = list(settings.scalp_days)
        state, text = rollback_verdict(trade_net([f'O{d}' for d in days_], r['since']),
                                       trade_net([f'{acc}{d}' for d in days_], r['since']), settings)
        report['rollback'][tag] = dict(state=state, text=text, version=r.get('version'))
        if state == 'back' and champ:
            eval_back[tag] = text
            champ.update({tag: r['model_'], f'{tag}_check': r['check_']})
            champ['meta'].update({f'{tag}_from': r.get('model'), f'{tag}_version': r.get('version')})
        if state != 'wait':
            prev[tag] = None
    # owner 30.10: new and working entry model are judged on the trades the O accounts would take, by the same pair: the
    # working evaluator's and exit AI's checking models, which learned only trades before their own, earlier check
    held_eval = held_exit = None
    if (settings.scalp_champion and settings.scalp_eval and settings.scalp_champion_entry_rule == 'deposit' and champ
            and champ.get('eval_check') is not None and champ.get('exit_check') is not None):
        held_eval, held_exit = champ['eval_check'], ExitHold(tdata, champ['exit_check'], champ['meta']['exit_check_names'], settings,
                                                                  gate=champ.get('exit_gate_check'))
    no_eval_thr = (settings.scalp_eval_floor_pct if settings.scalp_eval and (fresh or (champ or {}).get('eval_check') is None)
                   else None)
    for i, d in enumerate(days_list):
        if fresh:
            train.progress('entry', 1 + i, n_entry, f'проверка годовой модели на последних {settings.scalp_test_hours} ч')
            booster, names = fresh['check']
            check_ends[d] = fresh['check_end'] + hold if fresh.get('check_end') is not None else None
        else:
            train.progress('entry', 1 + i, n_entry, f'проверка версии {d} дн. на последних {settings.scalp_test_hours} ч')
            # owner 1.11 (plan stage 3): the challenger's checking model = the working checking model + more trees on
            # the days before the check (the same features), so the year stays and the fresh days are learned on top
            c0 = champs.get(d)
            tune = fine_tune(settings, c0 and c0['check'], c0 and c0['check_names'])
            X, y, names = data.training((t >= eval_mask_end - d * 86400) & (t < eval_mask_end), rng,
                                        use=c0['check_names'][:-len(ENTRY_EXTRA)] if tune else None)
            if len(y) < 2000:
                report['variants'][d] = dict(skipped=f'{len(y)} строк')
                continue
            if tune and names != c0['check_names']:
                tune = None                   # a feature of the working model is not computed any more: a new model
            booster = fit(X, y, names, rng=rng, **(tune or {}))
            tuned[d] = tuned_info(booster, c0['check'], c0.get('version')) if tune else None
            del X, y
            check_ends[d] = eval_mask_end + hold          # its rows end at eval_mask_end, their labels a hold later
        # owner 1.11 (21:10 PC): with no working evaluator (the year model's start) the check trades are the candidates
        # from scalp_eval_floor_pct (what the bot passes to the evaluator), not the old S threshold: the year model's
        # predictions rarely reach -0.2 and with no check trades the evaluator was never trained
        res, trades_d, cand_d = entry_check(tdata, booster, names, test, settings, threshold=no_eval_thr)
        checks[d] = (res, trades_d, cand_d)
        check_models[d] = (booster, names)
        report['variants'][d] = res
        if fresh:                             # owner 1.11: the year model goes to work, no champion this time
            info = dict(kept=False, why='годовая модель: новый старт, все модели новые', model=None, version=None, since=None,
                        check_end=check_ends.get(d))
            report['variants'][d]['champion'] = info
            report['champion'][d] = info
            continue
        if not settings.scalp_champion:
            continue
        c, old = champs.get(d), None
        if c is not None:
            try:
                old = entry_check(tdata, c['check'], c['check_names'], test, settings, threshold=no_eval_thr)
            except Exception:                 # a feature the champion needs is not computed any more: no champion
                old = None
        minute = bool(c) and settings.scalp_champion_replace_minute and train.uses_minute_bars(c['check_names'])
        judged, judged_old, need, held = res, old[0] if old else None, None, False
        # owner 31.10 («честная проверка»): both models also on the check hours after the working one went to work
        since = honest_since(c) if settings.scalp_champion_fresh and old else None
        hn = ho = None
        if held_exit is not None:
            hn = eval_hold(held_eval, tdata, cand_d, held_exit, settings, d, since)
            ho = eval_hold(held_eval, tdata, old[2], held_exit, settings, d, c.get('since')) if old else None
            if hn is not None and (ho is not None or not old):
                judged, judged_old = entry_held(res, hn), entry_held(old[0], ho) if old else None
                need, held = settings.scalp_champion_held_min_trades, True
        brief = lambda r: dict(trades=r.get('trades'), mean=r.get('mean'), deposit_pct=r.get('deposit_pct'),
                               k_minus=r.get('k_minus'), k_plus=r.get('k_plus'), halves=r.get('halves'))
        honest = None
        if (held and since is not None and not minute and (ho or {}).get('fresh') and (hn or {}).get('fresh')
                and (judged_old.get('trades') or 0) >= need):
            hj, hjo = entry_held(res, hn['fresh']), entry_held(old[0], ho['fresh'])
            honest = dict(since=since, new=brief(hj), old=brief(hjo))
            if (hjo.get('trades') or 0) < need:
                keep, why = True, (f"рано судить: у прежней {hjo.get('trades') or 0} сделок после её принятия, "
                                   f"нужно от {need:g}: остаётся прежняя")
            else:
                keep, why = champion_pick(hj, hjo, settings, settings.scalp_test_hours, minute, need)
                why = f'на честных часах: {why}'
        else:
            keep, why = champion_pick(judged, judged_old, settings, settings.scalp_test_hours, minute, need)
        if d in back and old:                 # owner 30.10: this training the rolled back model stays
            keep, why = True, f'откат: {back[d]}'
        fresh_old = (ho or {}).get('fresh') if held else None     # owner 30.10 (2.5): the hours after it went to work
        info = dict(kept=keep, why=why, new=brief(judged), old=brief(judged_old) if judged_old else None, held=held,
                    old_fresh=fresh_old, honest=honest,
                    need=need if held else round(settings.scalp_champion_entry_min_per_day * settings.scalp_test_hours / 24, 2),
                    margin=settings.scalp_champion_margin_pct, k_minus_max=settings.scalp_champion_k_minus_max,
                    k_plus_min=settings.scalp_champion_k_plus_min, k_relative=settings.scalp_champion_k_relative,
                    rule=settings.scalp_champion_entry_rule, k_plus_step=settings.scalp_champion_k_plus_step)
        if keep:
            info.update(model=c['model'], version=c['version'], since=c['since'], check_end=c.get('check_end'))
            check_ends[d] = c.get('check_end')
            checks[d] = old
            check_models[d] = (c['check'], c['check_names'])
            kept[d] = c
            report['variants'][d] = dict(old[0])
        else:
            info.update(model=None, version=None, since=None, check_end=check_ends.get(d))
            if c is not None and not minute and settings.scalp_rollback_trades and settings.scalp_eval:
                prev['entry'][d] = dict(entry=c['entry'], check=c['check'], names=c['names'], check_names=c['check_names'],
                                        model=c['model'], version=c['version'], champ_since=c['since'], since=time.time())
        report['variants'][d]['champion'] = info
        report['champion'][d] = info
    del held_exit
    # owner 30.10 (22:01 PC): the next training always after scalp_train_every_s (1 h), also when a version kept its
    # model (the 30-minute retry of 29.10 23:09 PC is gone: it loaded the PC too much)
    report['next_every_s'] = settings.scalp_train_every_s
    if not checks:
        report['error'] = 'мало данных для обучения'
        return finish(report)
    # 1b. owner 29.10: the B versions (+ order book, liquidations, premium), checked on their own exam: the last
    # scalp_book_test_hours, by a model that learned its days before it (where the book was not recorded yet the features
    # are empty)
    bthr, bhours = settings.scalp_book_min_pred_pct, settings.scalp_book_test_hours
    since = book_since(data)
    book_checks, report['book_variants'] = {}, {}
    report.update(book_since=since, book_test=[book_test_start, complete], book_min_pred=bthr, book_test_hours=bhours)
    btest = tdata.time >= book_test_start
    for i, d in enumerate(bdays):
        train.progress('entry', 1 + len(days_list) + i, n_entry, f'проверка версии {d} дн. + стакан на последних {bhours} ч')
        X, y, names = data.training((t >= book_eval_end - d * 86400) & (t < book_eval_end), rng, live_min=BOOK_MIN_FINITE)
        if len(y) < 2000:
            report['book_variants'][d] = dict(skipped=f'{len(y)} строк')
            continue
        res, _, cand_d = entry_check(tdata, fit(X, y, names), names, btest, settings, bthr, bhours)
        del X, y
        res.update(live_features=sum(n.startswith(train.LIVE_ONLY) for n in names),
                   book_days=round(max(0.0, book_eval_end - max(since, book_eval_end - d * 86400)) / 86400, 2)
                   if since is not None else 0.0)
        book_checks[d] = cand_d
        report['book_variants'][d] = res
    best = max(checks, key=lambda d: variant_score(checks[d][0]))
    report.update(best_test=best, test_entry=checks[best][0])
    worker = None
    if champ and champ.get('exit_check') is not None:
        worker = ExitHold(tdata, champ['exit_check'], champ['meta']['exit_check_names'], settings, gate=champ.get('exit_gate_check'))
    early_pick = {}
    test_trades = eval_trades(tdata, checks, (champ or {}).get('eval_check') if settings.scalp_eval else None, settings, worker,
                              early_pick)
    del worker
    # owner 31.10 (the quality gauge): the models that traded these hours, on the hours after they went to work
    if champs:
        eval_since = model_time((champ or {}).get('meta', {}).get('eval_from') or (champ or {}).get('id')) if champ else None
        report['ranking'] = entry_ranking(tdata, champs, (champ or {}).get('eval') if settings.scalp_eval else None,
                                          settings, eval_since)
    # 2. entries for the exit AI's cards, predicted by models that did not see their days
    train.progress('entry', len(days_list) + len(bdays) + 1, n_entry, f'входы для карточек ИИ выхода и оценщика (прогнозы каждой версии, {2 * len(days_list)} модели)')
    # owner 1.11 (audit O1): a version whose checking model never saw the window (the year model in work: it learned the
    # year up to 15 days before its start) predicts the whole window itself, so the evaluator learns the predictions it
    # gets in work; before, only the year model's first training did that and later ones mixed in 7-day models'
    whole = tuple(d for d, e in check_ends.items() if d in check_models and e is not None and e <= exit_lo)
    report['exit_cards_whole'] = list(whole)
    trades, cands, report['exit_cards'] = oof_trades(data, settings, rng, exit_lo, test_start, end_exit, check_models,
                                                     (champ or {}).get('eval') if settings.scalp_eval else None,
                                                     whole=whole)
    report['exit_cards']['days'] = EXIT_DAYS
    # 3. the working entry models: every version on its days up to the last complete label
    entries, names_of = {}, {}
    for i, d in enumerate(days_list):
        train.progress('entry', len(days_list) + len(bdays) + 2 + i, n_entry, f'рабочая модель входа {d} дн.')
        if d in kept:                         # owner 29.10: the champion stays, its working model goes on
            entries[d], names_of[d] = kept[d]['entry'], kept[d]['names']
            continue
        if fresh:                             # owner 1.11: the year model itself
            entries[d], names_of[d] = fresh['work']
            continue
        c0 = champs.get(d)                    # owner 1.11: the working model + more trees on its last days (fine_tune)
        tune = fine_tune(settings, c0 and c0['entry'], c0 and c0['names'])
        X, y, names = data.training((t >= complete - d * 86400) & (t < complete), rng,
                                    use=c0['names'][:-len(ENTRY_EXTRA)] if tune else None)
        if len(y) < 2000:
            continue
        if tune and names != c0['names']:
            tune = None
        entries[d], names_of[d] = fit(X, y, names, rng=rng, **(tune or {})), names
        if tuned.get(d) is not None:
            tuned[d]['work_trees'] = int(entries[d].num_trees())
        del X, y
    book, book_names = {}, {}
    for i, d in enumerate(bdays):
        train.progress('entry', 2 * len(days_list) + len(bdays) + 2 + i, n_entry, f'рабочая модель входа {d} дн. + стакан')
        X, y, names = data.training((t >= complete - d * 86400) & (t < complete), rng, live_min=BOOK_MIN_FINITE)
        if len(y) < 2000:
            continue
        book[d], book_names[d] = fit(X, y, names), names
        del X, y
    timing['entry'] = round(time.time() - started)
    if not entries:
        report['error'] = 'мало данных для рабочих моделей'
        return finish(report)
    # 4. exit AI: cards, a checking model on the cards before the test, the working one on all of them
    train.progress('exit', 0, n_exit, 'карточки ИИ выхода (минуты 1–59)')
    data.keep_eval_features()
    pool_cards = exit_cards(data, trades, settings)
    # owner 30.10 (memory): `cards` without their features: exit_fit reads them from pool_cards by rows (exit_rows)
    cards = exit_rows = None
    if pool_cards is not None:
        exit_rows = np.flatnonzero(trades['exit'][pool_cards['trade']])
        cards = card_subset({k: v for k, v in pool_cards.items() if k != 'features'}, trades['exit'][pool_cards['trade']])
    exit_ = exit_names = ebooster = enames = None
    eval_ = eval_check_ = eval_info = gate_ = gate_check_ = gate_info = None
    decision = None
    if cards is not None and len(cards['label']) >= 2000:
        report['exit_cards'].update(rows=int(len(cards['label'])))
        train.progress('exit', 1, n_exit, 'проверка ИИ выхода на последних часах')
        ttime = data.time[trades['row']]
        before = ttime[cards['trade']] < test_start - (EXIT_MAX_MIN + 1) * 60
        tt = test_trades
        if len(tt['row']):
            keep = tdata.time[tt['row']] < end_exit          # test trades whose hour is over
            tt = {k: v[keep] for k, v in tt.items()}
        tcards = exit_cards(tdata, tt, settings) if len(tt['row']) else None
        if tcards is not None:                 # owner 30.10: the two halves of the check (scalp_champion_halves)
            tcards['late'] = tdata.time[tt['row']] >= (test_start + complete) / 2
            tcards['t'] = tdata.time[tt['row']]       # owner 30.10 (2.5): entry time per trade
        if before.sum() >= 2000 and tcards is not None:
            # owner 1.11 (plan stage 3): the challenger exit AI = the working checking exit AI + more trees on the new cards
            xt = fine_tune(settings, (champ or {}).get('exit_check'), (champ or {}).get('meta', {}).get('exit_check_names'))
            ebooster, enames = exit_fit(pool_cards, rng, settings.scalp_live_min_finite, rows=exit_rows[before], tune=xt,
                                        use=champ['meta']['exit_check_names'] if xt else None)
            if xt and enames == champ['meta']['exit_check_names']:
                exit_tuned = tuned_info(ebooster, champ['exit_check'], champ['meta'].get('exit_version') or champ.get('version'))
            new = exit_check(tcards, ebooster, enames, since=exit_since(champ))   # owner 31.10: also on the honest hours
            decision = exit_champion(tcards, new, champ, settings)
            report['test_exit'] = decision['old'] if decision['kept'] else new
            hb, hn = ((champ['exit_check'], champ['meta']['exit_check_names']) if decision['kept'] else (ebooster, enames))
            # owner 29.10: every version's 48 h test also held by this exit AI (the one that trades), from the S threshold
            # and above the F one
            marks = exit_marks(data, trades, pool_cards, settings, rng, test_start) if settings.scalp_eval else None
            oof = None if marks is None else marks['work'][0]
            if settings.scalp_exit_eval and oof is not None:
                train.progress('exit', 3, n_exit, 'оценщик выхода')
                gate_, gate_check_, gate_info = exit_gate_step(data, trades, pool_cards, marks, tcards, hb, hn, champ, settings,
                                                               rng, test_start, eval_back.get('exit_gate'))
            hold = ExitHold(tdata, hb, hn, settings, gate=gate_check_)
            rules = [(settings.scalp_min_pred_pct, False)]
            if settings.scalp_free_min_pred_pct is not None:
                rules.append((settings.scalp_free_min_pred_pct, True))
            for d, (_, _, cand_d) in checks.items():
                report['variants'][d]['exit_ai'] = [exit_hold_check(hold, tdata, cand_d, settings, thr, above)
                                                    for thr, above in rules]
            for d, cand_d in book_checks.items():          # owner 29.10: the B versions' exam held by the same exit AI
                report['book_variants'][d]['exit_ai'] = [exit_hold_check(hold, tdata, cand_d, settings, bthr, False, bhours)]
            if settings.scalp_eval:                       # owner 30.10: the evaluator, held by the same exit AI
                train.progress('exit', n_exit - 1, n_exit, 'оценщик входа')
                eval_, eval_check_, eval_info = eval_step(data, tdata, cands, pool_cards, marks, checks, hold, champ, settings,
                                                          test_start, eval_back.get('eval'))
            del hold
        else:
            report['test_exit'] = dict(trades=0, note='мало сделок для проверки')
            decision = exit_champion(None, None, champ, settings)
        if decision['kept']:
            ebooster = enames = None
        else:
            train.progress('exit', 2, n_exit, 'рабочая модель выхода')
            xt = fine_tune(settings, (champ or {}).get('exit'), (champ or {}).get('meta', {}).get('exit_names')) if exit_tuned else None
            exit_, exit_names = exit_fit(pool_cards, rng, settings.scalp_live_min_finite, rows=exit_rows, tune=xt,
                                         use=champ['meta']['exit_names'] if xt else None)
            if exit_tuned is not None and xt:
                exit_tuned['work_trees'] = int(exit_.num_trees())
    else:
        report['exit_cards'].update(rows=int(len(cards['label'])) if cards is not None else 0)
        decision = exit_champion(None, None, champ, settings)
        if not decision['kept']:
            report['exit_note'] = 'мало карточек: выход только по стопу'
    exit_from = None
    if decision['kept']:                        # owner 29.10: the working exit AI stays (copied into the new folder)
        exit_, exit_names = champ['exit'], champ['meta'].get('exit_names')
        ebooster, enames = champ.get('exit_check'), champ['meta'].get('exit_check_names')
        exit_from = dict(exit_from=decision['from'], exit_version=decision['version'],
                         exit_trained=champ['meta'].get('exit_trained') or champ['meta'].get('trained'))
    report['exit_champion'] = decision
    report['fine_tune'] = dict(on=bool(settings.scalp_fine_tune), rounds=settings.scalp_fine_rounds,
                               entry={int(d): v for d, v in tuned.items()}, exit=exit_tuned)
    del pool_cards
    if (not decision['kept'] and champ and champ.get('exit') is not None and champ.get('exit_check') is not None
            and exit_ is not champ['exit'] and settings.scalp_rollback_trades and settings.scalp_eval
            and not train.uses_minute_bars(champ['meta'].get('exit_check_names'))):
        prev['exit'] = dict(exit=champ['exit'], exit_check=champ['exit_check'], names=champ['meta'].get('exit_names'),
                            check_names=champ['meta'].get('exit_check_names'), model=decision.get('from'),
                            version=decision.get('version'), trained=champ['meta'].get('exit_trained') or champ['meta'].get('trained'),
                            since=time.time())
    # owner 30.10 (2.7): a replaced evaluator trades on in the background (PV / PG) for the rollback
    if champ and settings.scalp_rollback_trades and settings.scalp_eval:
        for tag, info_ in (('eval', eval_info), ('exit_gate', gate_info)):
            if (info_ and info_.get('kept') is False and champ.get(tag) is not None and champ.get(f'{tag}_check') is not None
                    and (eval_ if tag == 'eval' else gate_) is not champ.get(tag)):
                prev[tag] = dict(model_=champ[tag], check_=champ[f'{tag}_check'],
                                 model=champ['meta'].get(f'{tag}_from') or champ['id'],
                                 version=champ['meta'].get(f'{tag}_version') or champ.get('version'), since=time.time())
    if settings.scalp_eval and eval_info is None:       # no check this time: the working evaluator stays
        eval_, eval_check_ = (champ or {}).get('eval'), (champ or {}).get('eval_check')
        eval_info = dict(kept=eval_ is not None, reason='нет проверки: остаётся действующий' if eval_ is not None else 'нет проверки')
        if eval_ is not None and early_pick:   # owner 2.11: the threshold picked for the check trades
            eval_info['threshold'] = early_pick
    if settings.scalp_exit_eval and gate_info is None:   # no check this time: the working exit evaluator stays
        gate_, gate_check_ = (champ or {}).get('exit_gate'), (champ or {}).get('exit_gate_check')
        gate_info = dict(kept=True, reason='нет проверки: остаётся как есть')
    gate_from = {}
    if gate_info:
        report['exit_gate'] = gate_info
        if gate_info.get('kept') and champ and gate_ is not None:
            gate_from = dict(exit_gate_from=champ['meta'].get('exit_gate_from') or champ['id'],
                             exit_gate_version=champ['meta'].get('exit_gate_version') or champ.get('version'))
            gate_info['version'] = gate_from['exit_gate_version']
    eval_from = {}
    if eval_info:
        report['evaluator'] = eval_info
        if eval_info.get('kept') and champ and eval_ is not None:
            eval_from = dict(eval_from=champ['meta'].get('eval_from') or champ['id'],
                             eval_version=champ['meta'].get('eval_version') or champ.get('version'))
            eval_info.update({'from': eval_from['eval_from'], 'version': eval_from['eval_version']})
    year_entry = (fresh or {}).get('source')
    if not fresh and champ and all(d in kept for d in entries):
        year_entry = champ['meta'].get('year_entry')   # owner 1.11: the year model still trades
    report['year_entry'] = year_entry
    meta = dict(entries=names_of, exit_names=exit_names, trained=time.time(), fit_end=complete, recipe=TARGET,
                year_entry=year_entry,
                best_test=best, min_pred=settings.scalp_min_pred_pct, hold_min=settings.scalp_hold_min,
                exit_max_min=EXIT_MAX_MIN, variants=report['variants'], test_exit=report.get('test_exit'),
                check_entries={d: check_models[d][1] for d in entries if d in check_models},
                champion={d: report['champion'][d] for d in entries if d in report['champion']},
                exit_penalty=exit_penalty(settings), exit_min_close_min=EXIT_MIN_CLOSE_MIN, book_entries=book_names,
                book_variants=report['book_variants'], book_min_pred=bthr, book_test_hours=bhours, book_since=since,
                exit_check_names=enames if ebooster is not None else None, exit_champion=decision,
                eval_names=eval_names_of(eval_) if eval_ is not None else None, evaluator=eval_info, **eval_from,
                eval_threshold=(((eval_info or {}).get('threshold') or {}).get('value') if (eval_info or {}).get('threshold')
                                else ((champ or {}).get('meta') or {}).get('eval_threshold') if (eval_info or {}).get('kept') else None),
                exit_gate_names=EXIT_GATE_NAMES if gate_ is not None else None, exit_gate=gate_info, **gate_from,
                **(exit_from or {}))
    meta = save(entries, exit_, meta, book, {d: check_models[d][0] for d in entries if d in check_models},
                exit_check_=ebooster, eval_=eval_, eval_check_=eval_check_, prev=prev, gate=gate_, gate_check=gate_check_,
                restart=bool(fresh))
    report.update(model=meta['id'], version=meta['version'], restarted=champion_info().get('restarted'))
    report['champion'] = meta['champion']
    timing['exit'] = round(time.time() - started)
    report['timing'] = timing
    report['result'] = f"модель {meta['version']} в работе: версии {', '.join([f'{d} дн.' for d in entries] + [f'{d} дн. + стакан' for d in book])}"
    if decision['kept']:
        report['result'] += f"; ИИ выхода остался от {decision['version']}"
    if eval_from:
        report['result'] += f"; оценщик остался от {eval_from['eval_version']}"
    return finish(report)
