# -*- coding: utf-8 -*-
"""Proverka zacepki P3: samye uverennye sdelki seti protiv prostyh pravil i sluchajnyh vhodov.
python zacepka.py <papka vyhod/potolok>
Odno sobytie = odna sdelka: na monete novaya sdelka ne otkryvaetsya, poka idyot tekushchaya."""
import sys, os
import pandas as pd
import numpy as np

P = sys.argv[1]
u = pd.read_csv(os.path.join(P, 'uverennye.csv'))
dv = pd.read_csv(os.path.join(P, 'dni_vse.csv'))
POZ = 500.0
SHTRAF = {15: 0.03, 60: 0.12}  # shtraf vremeni, % pozicii


def odno_sobytie(x, h, limit):
    x = x.sort_values(['moneta', 'minuta'])
    zamok = h + (15 if limit else 1)
    keep = []; last_m = None; do = -1
    for m, i, isp in zip(x.moneta.values, x.minuta.values, x.ispolnen.values):
        if m != last_m:
            last_m = m; do = -1
        if i >= do:
            keep.append(True); do = i + (zamok if isp else 15)
        else:
            keep.append(False)
    return x[np.array(keep)]


def metriki(x, otvet, h):
    s = x[x.ispolnen == 1]
    if len(s) == 0:
        return None
    dn = s.groupby('den').fakt.agg(['sum', 'count'])
    n_dnej = 14
    bez3 = s[~s.den.isin(dn['sum'].sort_values().index[-3:])]
    bez5 = s.sort_values('fakt').iloc[:-5] if len(s) > 5 else s.iloc[:0]
    mon = s.groupby('moneta').fakt.sum()
    plus = mon[mon > 0].sum()
    s2 = s.sort_values('minuta')
    kap = (s2.fakt * POZ / 100).cumsum().values
    pros = float((np.maximum.accumulate(np.concatenate([[0], kap])) - np.concatenate([[0], kap])).max())
    d = dv[dv.otvet == otvet].set_index('den').fakt_na_sdelku
    sluch = float((dn['count'] * d.reindex(dn.index)).sum() / dn['count'].sum())
    return dict(sdelok=len(s), zayavok=len(x), v_den=round(len(s) / n_dnej, 1), na_sdelku=round(s.fakt.mean(), 4), so_shtrafom=round(s.fakt.mean() - SHTRAF[h], 4),
                mediana=round(s.fakt.median(), 4), plusovyh=round(100 * (s.fakt > 0).mean(), 1), dnej_plus='%d iz %d' % ((dn['sum'] > 0).sum(), len(dn)),
                bez_3_dnej=round(bez3.fakt.mean(), 4) if len(bez3) else None, bez_5_sdelok=round(bez5.fakt.mean(), 4) if len(bez5) else None,
                monet_plus='%d iz %d' % ((mon > 0).sum(), len(mon)), dolya_2_monet=round(100 * mon.sort_values().iloc[-2:].sum() / plus, 1) if plus > 0 else None,
                sluchajnyj_te_zhe_dni=round(sluch, 4), mfe_med=round(s.mfe.median(), 3), mae_med=round(s.mae.median(), 3),
                summa_usd=round(float(kap[-1]), 1), prosadka_usd=round(pros, 1), hod60_med=round(s.hod60_pct.median(), 2))


rows = []
for otvet in u.otvet.unique():
    h = 15 if '15' in otvet else 60
    limit = 'лимит' in otvet
    long = otvet.startswith('лонг')
    a = u[u.otvet == otvet]
    seti = a[a.istochnik == 'set']
    for nm, vyb in [('сеть, самые уверенные 0,1 %', seti[seti.samye_01 == 1]), ('сеть, самые уверенные 1 %', seti)]:
        v = odno_sobytie(vyb, h, limit)
        m = metriki(v, otvet, h)
        if m:
            rows.append(dict(otvet=otvet, otbor=nm, **m))
        # kontrol: prostoe pravilo, stolko zhe zayavok posle "odno sobytie = odna sdelka"
        for ist, col in [('hod60', 'hod60_pct'), ('hod15', 'hod15_pct')]:
            b = a[a.istochnik == ist].sort_values(col, ascending=long)
            lo, hi = 1, len(b)
            while lo < hi:  # skolko samyh silnyh hodov vzyat, chtoby zayavok stalo stolko zhe
                mid = (lo + hi) // 2
                if len(odno_sobytie(b.iloc[:mid], h, limit)) < len(v):
                    lo = mid + 1
                else:
                    hi = mid
            w = odno_sobytie(b.iloc[:lo], h, limit)
            m2 = metriki(w, otvet, h)
            if m2:
                rows.append(dict(otvet=otvet, otbor='правило %s (%s), к «%s»' % ('падение' if long else 'рост', '60 мин' if ist == 'hod60' else '15 мин', nm[6:]), **m2))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(P, 'zacepka.csv'), index=False)
pd.set_option('display.width', 400); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 60)
for otvet, x in r.groupby('otvet', sort=False):
    print('\n===', otvet)
    print(x.drop(columns='otvet').to_string(index=False))
