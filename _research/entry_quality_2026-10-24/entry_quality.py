"""Качество входа отдельно от выхода (24.10.2026, вопрос Ивана: «может, вход хороший, а портит выход?»).

Сделки сканера с 12.10 (бумага + реал, выгрузка entry_threshold_2026-10-24/trades.csv.gz) и 1-минутные свечи Binance.
Для каждой сделки от цены входа, в R (R = расстояние до первоначального стопа) и в % цены:
  - куда ушла цена через 30 мин / 1 ч / 2 ч / 6 ч в сторону сделки;
  - максимум в нашу сторону (MFE) и против (MAE) за 6 ч;
  - один и тот же простой выход для всех: стоп −1R, цель +2R, 6 ч (если стоп и цель в одной минуте — считаем стоп);
  - то же для противоположной стороны в тот же момент (умеет ли модель выбирать сторону).
Издержки проекта 0.07 % (крупные) / 0.12 % (остальные) за сторону.
  python entry_quality.py trades.csv.gz k1m_dir out_dir
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

MAJORS = {'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT'}
H = 360  # минут


def candles(kdir, sym, cache={}):
    if sym not in cache:
        parts = []
        for p in sorted(Path(kdir).glob(f'{sym}_*.zip')):
            with zipfile.ZipFile(p) as z:
                with z.open(z.namelist()[0]) as f:
                    df = pd.read_csv(f, header=None, usecols=[0, 2, 3, 4])
            df = df[pd.to_numeric(df[0], errors='coerce').notna()].astype(float)
            parts.append(df)
        cache[sym] = (pd.concat(parts).drop_duplicates(0).sort_values(0).to_numpy() if parts else None)
    return cache[sym]


def path_stats(k, t_ms, entry, stop, sgn):
    i = np.searchsorted(k[:, 0], t_ms - 60_000, side='right')   # минута, в которой был вход
    w = k[i:i + H + 1]
    if len(w) < H + 1 or w[0, 0] > t_ms or w[-1, 0] - w[0, 0] != H * 60_000:
        return None
    hi, lo, cl = w[:, 1], w[:, 2], w[:, 3]
    fav = (hi - entry) if sgn > 0 else (entry - lo)
    adv = (entry - lo) if sgn > 0 else (hi - entry)
    out = {f'move_{m}m': sgn * (cl[m] - entry) / stop for m in (30, 60, 120, 360)}
    out['mfe'] = fav.max() / stop
    out['mae'] = adv.max() / stop
    hit_s = np.flatnonzero(adv >= stop)
    hit_t = np.flatnonzero(fav >= 2 * stop)
    s0 = hit_s[0] if len(hit_s) else 10 ** 9
    t0 = hit_t[0] if len(hit_t) else 10 ** 9
    out['fixed_gross'] = -1.0 if s0 <= t0 and s0 < 10 ** 9 else (2.0 if t0 < 10 ** 9 else out['move_360m'])
    return out


def tstat(x):
    x = pd.Series(x).dropna()
    return round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2) if len(x) > 2 else np.nan


def main(trades, kdir, out):
    out = Path(out)
    d = pd.read_csv(trades)
    d['stop'] = np.where(d.src == 'paper', d.risk, d.risk / d.qty)
    d['actual_r'] = np.where(d.src == 'paper', d.pnl / (d.qty * d.risk), d.pnl / d.risk)
    d['sgn'] = np.where(d.side == 'LONG', 1, -1)
    d['cost'] = np.where(d.sym.isin(MAJORS), 0.0007, 0.0012)
    rows = []
    for r in d.itertuples():
        k = candles(kdir, r.sym)
        if k is None or not (r.stop > 0):
            continue
        a = path_stats(k, r.opened * 1000, r.entry, r.stop, r.sgn)
        b = path_stats(k, r.opened * 1000, r.entry, r.stop, -r.sgn)
        if a is None:
            continue
        c_r = 2 * r.cost * r.entry / r.stop
        rows.append(dict(src=r.src, sym=r.sym, opened=r.opened, side=r.side, ev=r.ev, reason=r.reason,
                         stop_pct=100 * r.stop / r.entry, actual_r=r.actual_r, cost_r=c_r, **a,
                         fixed_net=a['fixed_gross'] - c_r, opp_fixed_net=b['fixed_gross'] - c_r,
                         opp_move_360m=b['move_360m']))
    t = pd.DataFrame(rows)
    t.to_csv(out / 'entry_quality.csv.gz', index=False)
    res = {'trades_total': len(d), 'trades_with_candles': len(t)}
    for src, g in [('all', t)] + list(t.groupby('src')):
        half = g.opened < g.opened.median()
        top = g.groupby('sym').fixed_net.sum().sort_values(ascending=False).index[:3]
        res[src] = dict(
            n=len(g),
            stop_pct_median=round(float(g.stop_pct.median()), 2),
            actual_r=round(float(g.actual_r.mean()), 3),
            **{k: round(float(g[k].mean()), 3) for k in ('move_30m', 'move_60m', 'move_120m', 'move_360m', 'mfe', 'mae')},
            t_move_60m=tstat(g.move_60m), t_move_360m=tstat(g.move_360m),
            share_mfe_ge_1r=round(float((g.mfe >= 1).mean()), 3),
            share_mfe_ge_2r=round(float((g.mfe >= 2).mean()), 3),
            share_mae_ge_1r=round(float((g.mae >= 1).mean()), 3),
            fixed_gross=round(float(g.fixed_gross.mean()), 3), fixed_net=round(float(g.fixed_net.mean()), 3),
            t_fixed_net=tstat(g.fixed_net),
            fixed_net_halves=[round(float(g.fixed_net[half].mean()), 3), round(float(g.fixed_net[~half].mean()), 3)],
            fixed_net_without_top3=round(float(g.fixed_net[~g.sym.isin(top)].mean()), 3),
            opposite_side_fixed_net=round(float(g.opp_fixed_net.mean()), 3),
            chosen_minus_opposite_move_360m=round(float((g.move_360m - g.opp_move_360m).mean() / 2), 3),
            corr_ev_vs_move_360m=round(float(g.ev.corr(g.move_360m, method='spearman')), 3),
            corr_ev_vs_mfe=round(float(g.ev.corr(g.mfe, method='spearman')), 3),
        )
    res['by_reason_real'] = (t[t.src == 'real'].groupby('reason')
                             .agg(n=('actual_r', 'size'), actual_r=('actual_r', 'mean'), fixed_net=('fixed_net', 'mean'),
                                  move_360m=('move_360m', 'mean'), mfe=('mfe', 'mean'))
                             .round(3).to_dict('index'))
    res['by_ev_quintile_all'] = (t.groupby(pd.qcut(t.ev, 5, labels=False, duplicates='drop'))
                                 .agg(ev=('ev', 'mean'), n=('ev', 'size'), move_360m=('move_360m', 'mean'),
                                      mfe=('mfe', 'mean'), fixed_net=('fixed_net', 'mean'))
                                 .round(3).to_dict('index'))
    (out / 'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf8')
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main(*sys.argv[1:4])
