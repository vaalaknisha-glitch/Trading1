# -*- coding: utf-8 -*-
"""P16: razbor sekundnogo "potolka". Odno sobytie = odna sdelka (na monete novaya sdelka ne otkryvaetsya, poka idyot tekushchaya).
python zacepka3.py <papka vyhod/sekundy>
Glavnaya cel (zapisana do zapuska): 5 minut, vhod po rynku, top 1 % po skolzyashchemu porogu, ceny = zapisannyj stakan, bez 3 luchshih dnej."""
import sys, os
import pandas as pd
import numpy as np

P = sys.argv[1]
u = pd.read_csv(os.path.join(P, 'uverennye.csv'))
dv = pd.read_csv(os.path.join(P, 'dni_vse.csv'))
POZ = 500.0
GOR = {'30с': 30, '5м': 300, '15м': 900, '60м': 3600}


def odno_sobytie(x, h):
    x = x.sort_values(['moneta', 'sek'])
    keep = []; last_m = None; do = -1
    for m, i, isp in zip(x.moneta.values, x.sek.values, x.ispolnen.values):
        if m != last_m:
            last_m = m; do = -1
        if i >= do:
            keep.append(True); do = i + (h + 2 if isp else 2)
        else:
            keep.append(False)
    return x[np.array(keep)]


def nezavisimyh(s, h):
    k = 0; do = -1
    for i in np.sort(s.sek.values):
        if i >= do:
            k += 1; do = i + h + 2
    return k


def metriki(x, otvet, h):
    s = x[x.ispolnen == 1]
    if len(s) == 0:
        return None
    dn = s.groupby('den').fakt.agg(['sum', 'count'])
    bez3 = s[~s.den.isin(dn['sum'].sort_values().index[-3:])]
    bez5 = s.sort_values('fakt').iloc[:-5] if len(s) > 5 else s.iloc[:0]
    mon = s.groupby('moneta').fakt.sum()
    s2 = s.sort_values('sek')
    kap = (s2.fakt * POZ / 100).cumsum().values
    pros = float((np.maximum.accumulate(np.concatenate([[0], kap])) - np.concatenate([[0], kap])).max())
    d = dv[dv.otvet == otvet].set_index('den').fakt_na_sdelku
    sluch = float((dn['count'] * d.reindex(dn.index)).sum() / dn['count'].sum())
    pobedy, porazh = s.fakt[s.fakt > 0], s.fakt[s.fakt <= 0]
    shtraf = h / 60 * 0.002
    valovoj = s.fakt.mean() + 0.2  # do komissij (2 x 0.1 %)
    return dict(sdelok=len(s), nezavisimyh=nezavisimyh(s, h), v_den=round(len(s) / max(len(dn), 1), 1), na_sdelku=round(s.fakt.mean(), 4), do_komissij=round(valovoj, 4),
                shtraf_vremeni=round(shtraf, 3), so_shtrafom=round(s.fakt.mean() - shtraf, 4), mediana=round(s.fakt.median(), 4), plusovyh=round(100 * (s.fakt > 0).mean(), 1),
                sr_plus=round(pobedy.mean(), 3) if len(pobedy) else None, sr_minus=round(porazh.mean(), 3) if len(porazh) else None,
                dnej_plus='%d iz %d' % ((dn['sum'] > 0).sum(), len(dn)), bez_3_dnej=round(bez3.fakt.mean(), 4) if len(bez3) else None,
                bez_5_sdelok=round(bez5.fakt.mean(), 4) if len(bez5) else None, monet_plus='%d iz %d' % ((mon > 0).sum(), len(mon)),
                vsegda_v_etu_storonu_te_zhe_dni=round(sluch, 4), sluchajnaya_moneta_ta_zhe_sekunda=round(s.fakt_rynok_sekunda.mean(), 4),
                mfe_med=round(s.mfe.median(), 3), mae_med=round(s.mae.median(), 3), summa_usd=round(float(kap[-1]), 1), prosadka_usd=round(pros, 1))


IST = [('set', None, 'сеть, топ 1 %'), ('set', 1, 'сеть, топ 0,1 %'), ('hod60', None, 'правило: против хода 60 с, 1 %'), ('hod60po', None, 'правило: по ходу 60 с, 1 %')]
rows = []
for otvet in u.otvet.unique():
    h = GOR[otvet.split()[-1]]
    a = u[u.otvet == otvet]
    for ist, s01, nm in IST:
        vyb = a[a.istochnik == ist]
        if s01:
            vyb = vyb[vyb.samye_01 == 1]
        if len(vyb) == 0:
            continue
        m = metriki(odno_sobytie(vyb, h), otvet, h)
        if m:
            rows.append(dict(otvet=otvet, otbor=nm, **m))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(P, 'zacepka.csv'), index=False)
pd.set_option('display.width', 500); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 40)
print('\n##### ГЛАВНАЯ ЦЕЛЬ: 5 минут, вход по рынку #####')
print(r[r.otvet.isin(['лонг рынок 5м', 'шорт рынок 5м'])].to_string(index=False))
print('\n##### ДИАГНОЗ: остальные ответы #####')
print(r[~r.otvet.isin(['лонг рынок 5м', 'шорт рынок 5м'])].to_string(index=False))
