"""Повторяется ли успех кошельков Hyperliquid? (24.10.2026)

Из daily.csv.gz (hl_daily.py). Только перпетуалы. Для каждого месяца M: отбор кошельков по прошлым 3 месяцам
(чистый результат на объём после НАШИХ издержек: 0.14 % круг для BTC/ETH/SOL/BNB/XRP, 0.24 % для остальных),
затем смотрим их результат в месяце M (вне выборки). Результат в б.п. (0.01 %) на закрытый объём — это то,
что получил бы копировщик на сделку в % цены, без задержки и без funding.
  python hl_persist.py daily.csv.gz wallets.csv out_dir
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MAJ = {'BTC', 'ETH', 'SOL', 'BNB', 'XRP'}
MIN_CLOSES, MIN_VOL, TOP_K, LOOK = 50, 1e5, 20, 3


def main(daily, wallets, out):
    d = pd.read_csv(daily)
    d = d[d.is_perp & (d.close_notional > 0)]
    w = pd.read_csv(wallets)
    more = Path(wallets).with_name('wallets_more.csv')   # доп. 500 случайных (Fetch-Hyperliquid-More.bat)
    if more.exists():
        w = pd.concat([w, pd.read_csv(more)], ignore_index=True)
    w = w.drop_duplicates('address').set_index('address')
    w['group'] = w.group.replace({'random2': 'random'})
    d['cost_rt'] = np.where(d.coin.isin(MAJ), 0.0014, 0.0024)
    d['net'] = d.closed_pnl - d.close_notional * d.cost_rt
    d['mo'] = pd.to_datetime(d.day, unit='D').dt.to_period('M')
    m = d.groupby(['address', 'mo']).agg(vol=('close_notional', 'sum'), pnl=('closed_pnl', 'sum'), net=('net', 'sum'),
                                         closes=('closes', 'sum'), days=('day', 'nunique')).reset_index()
    m['net_bps'] = m.net / m.vol * 1e4
    m['gross_bps'] = m.pnl / m.vol * 1e4
    m['group'] = m.address.map(w.group)
    months = sorted(m.mo.unique())
    rows, picks = [], []
    for i, mo in enumerate(months):
        past = m[(m.mo < mo) & (m.mo >= mo - LOOK)]
        if past.empty:
            continue
        p = past.groupby('address').agg(vol=('vol', 'sum'), net=('net', 'sum'), closes=('closes', 'sum'), mpos=('net', lambda x: (x > 0).mean()))
        p = p[(p.closes >= MIN_CLOSES) & (p.vol >= MIN_VOL)]
        p['bps'] = p.net / p.vol * 1e4
        cur = m[(m.mo == mo) & (m.closes >= 10)].set_index('address')
        both = p.join(cur[['net_bps', 'gross_bps', 'vol', 'group']], rsuffix='_next', how='inner')
        if len(both) < 30:
            continue
        for pool in ('all', 'random'):
            b = both if pool == 'all' else both[both.group == 'random']
            if len(b) < 15:
                continue
            k = max(5, min(TOP_K, len(b) // 5))
            top = b[b.bps > 0].sort_values('bps', ascending=False).head(k)
            steady = b[(b.bps > 0) & (b.mpos >= 0.99)].sort_values('bps', ascending=False).head(k)
            rows.append(dict(month=str(mo), pool=pool, n=len(b), k=len(top),
                             base=b.net_bps.clip(-500, 500).mean(), base_med=b.net_bps.median(),
                             top=top.net_bps.clip(-500, 500).mean(), top_med=top.net_bps.median(),
                             top_pos=(top.net_bps > 0).mean(),
                             steady=steady.net_bps.clip(-500, 500).mean() if len(steady) else np.nan, steady_k=len(steady),
                             corr=b.bps.corr(b.net_bps, method='spearman')))
            if pool == 'all':
                picks += [dict(month=str(mo), address=a, past_bps=r.bps, next_bps=r.net_bps) for a, r in top.iterrows()]
    r = pd.DataFrame(rows)
    res = {}
    for pool, g in r.groupby('pool'):
        def t(x):
            x = x.dropna()
            return round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2) if len(x) > 2 else None
        res[pool] = dict(months=len(g), from_=g.month.min(), to=g.month.max(),
                         base_bps=round(g.base.mean(), 1), top_bps=round(g.top.mean(), 1), top_med_bps=round(g.top_med.mean(), 1),
                         top_minus_base=round((g.top - g.base).mean(), 1), t_top_minus_base=t(g.top - g.base),
                         t_top=t(g.top), months_top_pos=f'{int((g.top > 0).sum())}/{len(g)}',
                         share_picks_pos=round(g.top_pos.mean(), 2),
                         steady_bps=round(g.steady.mean(), 1), t_steady=t(g.steady),
                         corr_past_next=round(g['corr'].mean(), 3), t_corr=t(g['corr']),
                         by_month=g.set_index('month')[['n', 'k', 'base', 'top', 'steady', 'corr']].round(1).to_dict('index'))
    pk = pd.DataFrame(picks)
    res['repeat_picks'] = int(pk.address.value_counts().gt(3).sum()) if len(pk) else 0
    out = Path(out)
    pk.to_csv(out / 'picks.csv.gz', index=False)
    (out / 'persist_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf8')
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, {a: b for a, b in v.items() if a != 'by_month'})
    print(r[r.pool == 'all'][['month', 'n', 'k', 'base', 'top', 'steady', 'corr']].round(1).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:4])
