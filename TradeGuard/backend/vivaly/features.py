"""Feature engine of the new AI: several hundred causal signals from the minute bars.

compute() gives the features of one coin at chosen minute indices. Live and training call the same function.
A row describes the market right after minute i closed (times[i] + 60 s).
Groups: per timeframe 1m/5m/15m/1h/4h (trend, momentum, volatility, volume, taker flow, structure, candle),
order book and resting limit volume, funding / premium / open interest / long-short / liquidations,
volume profile, day levels, time, BTC/ETH and the coin against them. Cross-coin ranks: cross_section().
"""
import math
import numpy as np
from .bars import C, fill
from .config import TIMEFRAMES
from . import indicators as ind
from .labels import settlements

NAN = np.nan


def aggregate(times, x, k):
    """Clock-aligned k-minute bars. Returns group ids (start // 60k) and bar arrays."""
    if k == 1:
        g = times // 60
        o, h, l, c = (x[:, C[n]] for n in ('open', 'high', 'low', 'close'))
        v, qv, tr, tbq = (x[:, C[n]] for n in ('volume', 'quote_volume', 'trades', 'taker_buy_quote'))
        return g, dict(o=o, h=h, l=l, c=c, v=v, qv=qv, tr=tr, tbq=tbq)
    g = times // (60 * k)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    red = lambda col, f: f.reduceat(x[:, C[col]], starts)
    bars = dict(o=x[starts, C['open']], h=red('high', np.fmax), l=red('low', np.fmin),
                c=x[np.r_[starts[1:] - 1, len(x) - 1], C['close']],
                v=red('volume', np.add), qv=red('quote_volume', np.add), tr=red('trades', np.add),
                tbq=red('taker_buy_quote', np.add))
    return g[starts], bars


def timeframe_features(b, k):
    o, h, l, c, v, qv, tr, tbq = (b[n] for n in ('o', 'h', 'l', 'c', 'v', 'qv', 'tr', 'tbq'))
    f = {}
    with np.errstate(all='ignore'):
        lc = np.log(c)
        r1 = np.diff(lc, prepend=lc[0])
        for n in (1, 3, 6, 12, 24, 48):
            f[f'ret_{n}'] = lc - ind.shift(lc, n)
        spans = (9, 21, 50) if k >= 240 else (9, 21, 50, 100, 200)
        e = {n: ind.ema(c, n) for n in spans}
        for n in spans:
            f[f'ema_dist_{n}'] = c / e[n] - 1
        f['ema_slope_21'] = e[21] / ind.shift(e[21], 3) - 1
        f['ema_slope_50'] = e[50] / ind.shift(e[50], 3) - 1
        f['ema_cross_9_21'] = e[9] / e[21] - 1
        f['ema_cross_21_50'] = e[21] / e[50] - 1
        sma20, sd20 = ind.rmean(c, 20), ind.rstd(c, 20)
        f['sma_dist_20'] = c / sma20 - 1
        f['zscore_50'] = ind.safe_div(c - ind.rmean(c, 50), ind.rstd(c, 50))
        for n in (7, 14, 21):
            f[f'rsi_{n}'] = ind.rsi(c, n) / 100
        f['rsi_14_slope'] = f['rsi_14'] - ind.shift(f['rsi_14'], 3)
        hh14, ll14 = ind.rmax(h, 14), ind.rmin(l, 14)
        st = ind.safe_div(c - ll14, hh14 - ll14)
        f['stoch_k'] = st
        f['stoch_d'] = ind.rmean(st, 3)
        r14 = f['rsi_14']
        f['stoch_rsi'] = ind.safe_div(r14 - ind.rmin(r14, 14), ind.rmax(r14, 14) - ind.rmin(r14, 14))
        f['willr'] = ind.safe_div(hh14 - c, hh14 - ll14)
        macd = ind.ema(c, 12) - ind.ema(c, 26)
        sig = ind.ema(macd, 9)
        f['macd'] = macd / c
        f['macd_signal'] = sig / c
        f['macd_hist'] = (macd - sig) / c
        f['macd_hist_chg'] = f['macd_hist'] - ind.shift(f['macd_hist'], 3)
        tp = (h + l + c) / 3
        mad = ind.rmean(np.abs(tp - ind.rmean(tp, 20)), 20)
        f['cci'] = ind.safe_div(tp - ind.rmean(tp, 20), 0.015 * mad) / 100
        a, pdi, mdi = ind.adx(h, l, c, 14)
        f['adx'], f['pdi'], f['mdi'] = a / 100, pdi / 100, mdi / 100
        f['di_diff'] = (pdi - mdi) / 100
        tr_ = ind.true_range(h, l, c)
        atr = {n: ind.wilder(tr_, n) for n in (7, 14, 28)}
        for n in (7, 14, 28):
            f[f'atr_{n}'] = atr[n] / c
        f['atr_ratio'] = ind.safe_div(atr[7], atr[28])
        f['bb_pctb'] = ind.safe_div(c - (sma20 - 2 * sd20), 4 * sd20)
        f['bb_width'] = 4 * sd20 / c
        e20 = ind.ema(c, 20)
        f['keltner_pos'] = ind.safe_div(c - e20, 2 * atr[14])
        f['squeeze'] = ind.safe_div(4 * sd20, 4 * atr[14])
        for n in (20, 55):
            hh, ll = ind.rmax(h, n), ind.rmin(l, n)
            f[f'donchian_{n}'] = ind.safe_div(c - ll, hh - ll)
        for n in (20, 100):
            f[f'dist_high_{n}'] = c / ind.rmax(h, n) - 1
            f[f'dist_low_{n}'] = c / ind.rmin(l, n) - 1
        f['since_high_50'] = ind.rargmax_age(h, 50) / 50
        f['since_low_50'] = ind.rargmin_age(l, 50) / 50
        f['aroon'] = (ind.rargmin_age(l, 25) - ind.rargmax_age(h, 25)) / 25
        f['tenkan_dist'] = c / ((ind.rmax(h, 9) + ind.rmin(l, 9)) / 2) - 1
        f['kijun_dist'] = c / ((ind.rmax(h, 26) + ind.rmin(l, 26)) / 2) - 1
        f['rv_20'] = ind.rstd(r1, 20)
        f['rv_ratio'] = ind.safe_div(ind.rstd(r1, 10), ind.rstd(r1, 50))
        f['parkinson_20'] = np.sqrt(ind.rmean(np.log(h / l) ** 2, 20) / (4 * math.log(2)))
        f['skew_50'] = ind.rskew(r1, 50)
        f['kurt_50'] = ind.rkurt(r1, 50)
        f['autocorr_20'] = ind.rcorr(r1, ind.shift(r1, 1), 20)[0]
        f['er_10'] = ind.efficiency(c, 10)
        f['er_30'] = ind.efficiency(c, 30)
        ha_c = (o + h + l + c) / 4
        ha_o = ind.ema(ind.shift(ha_c, 1), alpha=0.5)
        f['ha_trend'] = (ha_c - ha_o) / c
        f['streak'] = ind.streak(c) / 20
        f['vol_z'] = ind.safe_div(v - ind.rmean(v, 20), ind.rstd(v, 20))
        f['vol_ratio_50'] = ind.safe_div(v, ind.rmean(v, 50))
        f['qv_log_20'] = np.log1p(ind.rmean(qv, 20))
        f['trades_z'] = ind.safe_div(tr - ind.rmean(tr, 20), ind.rstd(tr, 20))
        obv = np.cumsum(np.sign(r1) * v)
        f['obv_slope'] = ind.safe_div(obv - ind.shift(obv, 20), ind.rsum(v, 20))
        mf = tp * v
        pos = ind.rsum(np.where(np.diff(tp, prepend=tp[0]) > 0, mf, 0), 14)
        neg = ind.rsum(np.where(np.diff(tp, prepend=tp[0]) < 0, mf, 0), 14)
        f['mfi'] = ind.safe_div(pos, pos + neg)
        clv = ind.safe_div((c - l) - (h - c), h - l)
        f['cmf'] = ind.safe_div(ind.rsum(np.nan_to_num(clv) * v, 20), ind.rsum(v, 20))
        f['vwap_dist_20'] = c / ind.safe_div(ind.rsum(qv, 20), ind.rsum(v, 20)) - 1
        f['taker_ratio'] = ind.safe_div(tbq, qv)
        for n in (6, 24):
            f[f'taker_ratio_{n}'] = ind.safe_div(ind.rsum(tbq, n), ind.rsum(qv, n))
            f[f'cvd_{n}'] = ind.safe_div(ind.rsum(2 * tbq - qv, n), ind.rsum(qv, n))
        rng = h - l
        f['range'] = rng / c
        f['body'] = ind.safe_div(c - o, rng)
        f['upper_wick'] = ind.safe_div(h - np.maximum(o, c), rng)
        f['lower_wick'] = ind.safe_div(np.minimum(o, c) - l, rng)
    return f


def _profile(c, qv, i, n=1440, bins=48):
    lo, hi = np.nanmin(c[i - n + 1:i + 1]), np.nanmax(c[i - n + 1:i + 1])
    if not hi > lo:
        return NAN, NAN
    hist, edges = np.histogram(c[i - n + 1:i + 1], bins=bins, range=(lo, hi), weights=qv[i - n + 1:i + 1])
    poc = (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2
    order = np.argsort(hist)[::-1]
    area = order[:np.searchsorted(np.cumsum(hist[order]), 0.7 * hist.sum()) + 1]
    val, vah = edges[area.min()], edges[area.max() + 1]
    return c[i] / poc - 1, (c[i] - val) / (vah - val) if vah > val else NAN


# owner 29.10 (audit П1, measured on the PC 29.10: _research/oi_timing_2026-10-29): the Binance daily metrics archive
# stamps each 5-minute row 5 minutes EARLY. Its row T equals the openInterestHist row T + 5 min to the last digit
# (288 of 288 rows, 5 coins, 27.10), and an openInterestHist row T is the REST open interest at T (10-s polls, best
# shift -90..+10 s for 10 coins). So on archive days the model saw OI (and the long/short ratios of the same file)
# 5 minutes from the future. compute() moves those rows this many minutes later.
ARCHIVE_LATER_MIN = 5
ARCHIVE_COLS = ('oi_value', 'top_pos_ratio', 'global_acc_ratio')
# owner 29.10 (audit П2): oi_chg_5 = change between the last two different OI values (one step of the snapshot cycle),
# not «5 minutes back»: the live snapshot cycle was ~6 minutes, so every 5th-6th live minute compared a value with
# itself (0) while archive days never did
OI_CHG5_DISTINCT = True


def archive_rows_later(rows, minutes=None, columns=ARCHIVE_COLS):
    """Move the archive rows of `columns` `minutes` later (in place; negative = earlier). Archive rows are the lone
    values (none in the minute before and after); live minutes carry the snapshot every minute and stay as they are."""
    minutes = ARCHIVE_LATER_MIN if minutes is None else minutes
    n = len(rows)
    if not minutes or n < 3:
        return rows
    for col in columns:
        v = rows[:, C[col]]
        known = np.isfinite(v)
        lone = known & ~np.r_[False, known[:-1]] & ~np.r_[known[1:], False]
        src = np.flatnonzero(lone)
        dst = src + minutes
        ok = (dst >= 0) & (dst < n)
        ok[ok] = ~(known & ~lone)[dst[ok]]   # never over a live value
        vals = v[src[ok]].copy()
        v[src] = NAN                        # a row that cannot move (past the end of the window) is not known yet
        v[dst[ok]] = vals
    return rows


def last_step_change(v, max_age=10):
    """log(current / previous different value) of a carried-forward snapshot column; 0 when the value has not changed
    for more than max_age minutes, NaN before the first change or after a hole."""
    n = len(v)
    out = np.full(n, NAN)
    if n < 2:
        return out
    with np.errstate(all='ignore'):
        known = np.isfinite(v)
        prev_known = np.r_[False, known[:-1]]
        prev = np.r_[NAN, v[:-1]]
        step = known & prev_known & (v != prev)
        hole = ~known
        # index of the last step and of the last hole up to each row
        last_step = np.where(step, np.arange(n), -1)
        np.maximum.accumulate(last_step, out=last_step)
        last_hole = np.where(hole, np.arange(n), -1)
        np.maximum.accumulate(last_hole, out=last_hole)
        ok = known & (last_step > last_hole) & (last_step >= 0)
        j = np.maximum(last_step, 0)
        out[ok] = np.log(v[ok] / prev[j[ok]])
        age = np.arange(n) - j
        out[ok & (age > max_age)] = 0.0
    return out


def compute(times, rows, at, btc=None, eth=None):
    """Features of one coin at minute indices `at`. rows: raw minute bars (bars.COLS); btc/eth: their close
    prices on the same minute grid (optional). Returns (names, float32 matrix len(at) x F)."""
    # funding: only the settled rates (history and live then mean the same: the last paid rate), carried forward
    rows = rows.copy()
    fr = rows[:, C['funding_rate']]
    fr[~settlements(times, fr)] = NAN
    archive_rows_later(rows)
    x = fill(rows)
    at = np.asarray(at, dtype=np.int64)
    out = {}
    for k in TIMEFRAMES:
        g, b = aggregate(times, x, k)
        f = timeframe_features(b, k)
        if k == 1:
            pick = at
        else:
            # last bar of this timeframe that is closed when minute `i` closes
            closed = (times[at] + 60) // (60 * k) - 1
            pick = np.searchsorted(g, closed)
            ok = (pick < len(g)) & (g[np.minimum(pick, len(g) - 1)] == closed)
            pick = np.where(ok, pick, -1)
            # the forming bar so far
            start = times[at] // (60 * k) * (60 * k)
            first = np.searchsorted(times, start)
            c = x[:, C['close']]
            seg_hi = np.array([np.nanmax(x[a:i + 1, C['high']]) for a, i in zip(first, at)])
            seg_lo = np.array([np.nanmin(x[a:i + 1, C['low']]) for a, i in zip(first, at)])
            with np.errstate(all='ignore'):
                out[f'm{k}_form_ret'] = c[at] / x[first, C['open']] - 1
                out[f'm{k}_form_range'] = (seg_hi - seg_lo) / c[at]
                out[f'm{k}_form_pos'] = ind.safe_div(c[at] - seg_lo, seg_hi - seg_lo)
        for name, values in f.items():
            col = values[np.maximum(pick, 0)]
            if k != 1:
                col = np.where(pick >= 0, col, NAN)
            out[f'm{k}_{name}'] = col
    out.update(minute_features(times, x, rows, at, btc, eth))
    names = list(out)
    return names, np.column_stack([np.asarray(out[n], dtype=np.float64) for n in names]).astype(np.float32)


def minute_features(times, x, raw, at, btc, eth):
    f = {}
    c, qv = x[:, C['close']], x[:, C['quote_volume']]
    with np.errstate(all='ignore'):
        # --- order book and resting limit volume
        # history from the Binance archive has no book, premium or liquidations: these features stay NaN there
        # (never 0), so training uses them only where they were recorded
        seen = lambda col, n: ind.rmax(np.isfinite(col).astype(float), n) > 0
        sp = x[:, C['spread_bps']]
        f['book_spread_bps'] = sp
        f['book_spread_mean_60'] = np.where(seen(sp, 60), ind.rmean(np.nan_to_num(sp, nan=0), 60), NAN)
        qv60 = ind.rmean(qv, 60)
        for w in ('top5', 'top20', '50', '100'):
            b, a = x[:, C[f'bid_{w}']], x[:, C[f'ask_{w}']]
            f[f'book_imb_{w}'] = ind.safe_div(b - a, b + a)
            f[f'book_depth_{w}_rel'] = ind.safe_div(b + a, qv60)
        b20, b5 = f['book_imb_top20'], f['book_imb_top5']
        imb = np.nan_to_num(b20, nan=0)
        f['book_imb_top20_mean_5'] = np.where(seen(b20, 5), ind.rmean(imb, 5), NAN)
        f['book_imb_top20_mean_30'] = np.where(seen(b20, 30), ind.rmean(imb, 30), NAN)
        f['book_imb_top20_chg_5'] = b20 - ind.shift(b20, 5)
        f['book_imb_top5_mean_5'] = np.where(seen(b5, 5), ind.rmean(np.nan_to_num(b5, nan=0), 5), NAN)
        dep = x[:, C['bid_50']] + x[:, C['ask_50']]
        f['book_depth_50_chg_15'] = ind.safe_div(dep, ind.shift(dep, 15)) - 1
        f['book_wall_bid_bps'] = x[:, C['wall_bid_bps']]
        f['book_wall_ask_bps'] = x[:, C['wall_ask_bps']]
        f['book_wall_ratio'] = x[:, C['wall_ratio']]
        f['book_known'] = np.isfinite(x[:, C['bid_top20']]).astype(float)
        # --- funding, premium, open interest, long/short, liquidations
        fr = x[:, C['funding_rate']]
        f['funding_rate'] = fr * 1e4
        f['funding_z_7d'] = ind.safe_div(fr - ind.rmean(np.nan_to_num(fr), 10080), ind.rstd(np.nan_to_num(fr), 10080))
        f['premium_bps'] = x[:, C['premium']] * 1e4
        pm = x[:, C['premium']]
        f['premium_mean_60'] = np.where(seen(pm, 60), ind.rmean(np.nan_to_num(pm), 60) * 1e4, NAN)
        oi = x[:, C['oi_value']]
        for n in (5, 60, 240, 1440):
            f[f'oi_chg_{n}'] = np.log(oi / ind.shift(oi, n))
        if OI_CHG5_DISTINCT:
            f['oi_chg_5'] = last_step_change(oi)
        f['oi_to_turnover'] = ind.safe_div(oi, ind.rsum(qv, 1440))
        for col in ('top_pos_ratio', 'global_acc_ratio'):
            v = x[:, C[col]]
            f[col] = np.log(v)
            f[col + '_chg_60'] = np.log(v / ind.shift(v, 60))
            f[col + '_chg_240'] = np.log(v / ind.shift(v, 240))
        ll, ls = x[:, C['liq_long_usdt']], x[:, C['liq_short_usdt']]
        known_liq = np.isfinite(raw[:, C['liq_long_usdt']]) | np.isfinite(raw[:, C['liq_short_usdt']])
        for n in (5, 60):
            s_l, s_s = ind.rsum(ll, n), ind.rsum(ls, n)
            rec = ind.rmax(known_liq.astype(float), n) > 0
            f[f'liq_long_{n}'] = np.where(rec, ind.safe_div(s_l, ind.rsum(qv, n)), NAN)
            f[f'liq_short_{n}'] = np.where(rec, ind.safe_div(s_s, ind.rsum(qv, n)), NAN)
            f[f'liq_imb_{n}'] = np.where(rec, ind.safe_div(s_l - s_s, s_l + s_s), NAN)
        f['liq_known'] = ind.rmax(known_liq.astype(float), 60)
        # --- liquidity / dead market
        f['qv_log_60'] = np.log1p(ind.rsum(qv, 60))
        f['qv_log_1440'] = np.log1p(ind.rsum(qv, 1440))
        f['qv_ratio_60_1440'] = ind.safe_div(ind.rsum(qv, 60) * 24, ind.rsum(qv, 1440))
        f['trades_log_60'] = np.log1p(ind.rsum(x[:, C['trades']], 60))
        f['zero_volume_share_60'] = ind.rmean((x[:, C['volume']] <= 0).astype(float), 60)
        lc = np.log(c)
        r = np.diff(lc, prepend=lc[0])
        f['rv_1440'] = ind.rstd(r, 1440) * math.sqrt(1440)
        f['range_1440'] = ind.rmax(x[:, C['high']], 1440) / ind.rmin(x[:, C['low']], 1440) - 1
        # --- day levels (UTC)
        day = times // 86400
        first = np.r_[0, np.flatnonzero(np.diff(day)) + 1]
        day_start = first[np.searchsorted(first, np.arange(len(times)), side='right') - 1]
        f['day_ret'] = c / x[day_start, C['open']] - 1
        f['ret_1440'] = lc - ind.shift(lc, 1440)
        f['ret_4320'] = lc - ind.shift(lc, 4320)
        f['ret_10080'] = lc - ind.shift(lc, 10080)
        # --- BTC / ETH and the coin against them
        for tag, ref in (('btc', btc), ('eth', eth)):
            if ref is None:
                continue
            lr = np.log(ref)
            for n in (5, 15, 60, 240, 1440):
                f[f'{tag}_ret_{n}'] = lr - ind.shift(lr, n)
                f[f'vs_{tag}_{n}'] = (lc - ind.shift(lc, n)) - f[f'{tag}_ret_{n}']
            if tag == 'btc':
                r5, b5 = lc - ind.shift(lc, 5), lr - ind.shift(lr, 5)
                # 5-minute returns sampled every minute: overlapping, fine for a rolling relation
                corr, beta = ind.rcorr(np.nan_to_num(r5), np.nan_to_num(b5), 1440)
                f['btc_corr_1d'], f['btc_beta_1d'] = corr, beta
                f['btc_rv_60'] = ind.rstd(np.diff(lr, prepend=lr[0]), 60) * math.sqrt(60)
    out = {k: np.asarray(v, dtype=np.float64)[at] for k, v in f.items()}
    # --- volume profile of the last day and day high/low of yesterday (only at requested minutes)
    poc, va = np.full(len(at), NAN), np.full(len(at), NAN)
    for j, i in enumerate(at):
        if i >= 1439:
            poc[j], va[j] = _profile(c, qv, i)
    out['vp_poc_dist'], out['vp_value_pos'] = poc, va
    prev_hi, prev_lo = np.full(len(at), NAN), np.full(len(at), NAN)
    for j, i in enumerate(at):
        d0 = times[i] // 86400 * 86400
        a, b = np.searchsorted(times, d0 - 86400), np.searchsorted(times, d0)
        if b - a >= 1380:
            prev_hi[j] = c[i] / np.nanmax(x[a:b, C['high']]) - 1
            prev_lo[j] = c[i] / np.nanmin(x[a:b, C['low']]) - 1
    out['prev_day_high_dist'], out['prev_day_low_dist'] = prev_hi, prev_lo
    # --- time
    t = times[at] + 60
    hour = (t % 86400) / 3600
    out['hour_sin'], out['hour_cos'] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    dow = ((t // 86400) + 3) % 7
    out['dow_sin'], out['dow_cos'] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    out['to_funding'] = ((-t) % (8 * 3600)) / (8 * 3600)
    return out


BREADTH = (5, 15)
CROSS = ('m60_ret_1', 'm240_ret_1', 'ret_1440', 'm5_vol_z', 'm60_rsi_14', 'funding_rate', 'oi_chg_60', 'm60_atr_14')


def cross_section(names, matrix, groups):
    """Rank of a coin among all coins at the same decision time (0..1) and market breadth.
    groups: array of decision times, one per row."""
    idx = {n: names.index(n) for n in CROSS if n in names}
    # owner 28.10 («Скальп 15»): market breadth also over the last 5 and 15 minutes (share of coins up, mean move)
    fast = [(k, names.index(f'm{k}_ret_1')) for k in BREADTH if f'm{k}_ret_1' in names]
    extra = np.full((len(matrix), len(idx) + 2 + 2 * len(fast)), np.nan, dtype=np.float32)
    order = np.argsort(groups, kind='stable')
    g = groups[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        rows = order[a:b]
        for j, (n, col) in enumerate(idx.items()):
            v = matrix[rows, col].astype(np.float64)
            ok = np.isfinite(v)
            if ok.sum() >= 5:
                ranks = np.full(len(v), np.nan)
                ranks[ok] = (np.argsort(np.argsort(v[ok])) + 0.5) / ok.sum()
                extra[rows, j] = ranks
        if 'm60_ret_1' in idx:
            v = matrix[rows, idx['m60_ret_1']].astype(np.float64)
            ok = np.isfinite(v)
            if ok.sum() >= 5:
                extra[rows, len(idx)] = (v[ok] > 0).mean()
                extra[rows, len(idx) + 1] = v[ok].mean()
        for j, (k, col) in enumerate(fast):
            v = matrix[rows, col].astype(np.float64)
            ok = np.isfinite(v)
            if ok.sum() >= 5:
                extra[rows, len(idx) + 2 + 2 * j] = (v[ok] > 0).mean()
                extra[rows, len(idx) + 3 + 2 * j] = v[ok].mean()
    new = [f'xs_rank_{n}' for n in idx] + ['xs_breadth_60', 'xs_mean_ret_60'] + \
          [f'xs_{w}_{k}' for k, _ in fast for w in ('breadth', 'mean_ret')]
    return names + new, np.hstack([matrix, extra])
