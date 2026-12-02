# -*- coding: utf-8 -*-
"""P3b: razbor otborov seti "potolok2" i kontrolej. Odno sobytie = odna sdelka (na monete novaya sdelka ne otkryvaetsya, poka idyot tekushchaya).
python zacepka2.py <papka vyhod/potolok2_vN>
Glavnaya cel (zapisana do zapuska): 60 min, vhod po rynku, top 1 % po skolzyashchemu porogu, tiki A, bez 3 luchshih dnej. Ostalnoe = diagnoz."""
import sys, os
import pandas as pd
import numpy as np

P = sys.argv[1]
u = pd.read_csv(os.path.join(P, 'uverennye.csv'))
dv = pd.read_csv(os.path.join(P, 'dni_vse.csv'))
POZ = 500.0
GOR = {'15м': 15, '60м': 60, '4ч': 240, '24ч': 1440}
HEDZH_KOM = 0.25  # % pozicii hedzha: 2 komissii tejkera + proskalzyvanie


def gor(otvet):
    return GOR[otvet.split()[-1]]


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


def nezavisimyh(s, h):
    """Skolko sdelok ne perekryvayutsya po vremeni voobshche (po vsem monetam srazu): zhadno, sleduyushchee sobytie posle konca predydushchego."""
    k = 0; do = -1
    for i in np.sort(s.minuta.values):
        if i >= do:
            k += 1; do = i + h + 1
    return k


def metriki(x, otvet, h, long):
    s = x[x.ispolnen == 1]
    if len(s) == 0:
        return None
    st = 1.0 if long else -1.0
    dn = s.groupby('den').fakt.agg(['sum', 'count'])
    bez3 = s[~s.den.isin(dn['sum'].sort_values().index[-3:])]
    bez5 = s.sort_values('fakt').iloc[:-5] if len(s) > 5 else s.iloc[:0]
    mon = s.groupby('moneta').fakt.sum()
    plus = mon[mon > 0].sum()
    s2 = s.sort_values('minuta')
    kap = (s2.fakt * POZ / 100).cumsum().values
    pros = float((np.maximum.accumulate(np.concatenate([[0], kap])) - np.concatenate([[0], kap])).max())
    d = dv[dv.otvet == otvet].set_index('den').fakt_na_sdelku
    sluch = float((dn['count'] * d.reindex(dn.index)).sum() / dn['count'].sum())
    hedzh = s.fakt - st * s.beta * s.btc_hod_pct - HEDZH_KOM * s.beta.abs()
    pobedy, porazh = s.fakt[s.fakt > 0], s.fakt[s.fakt <= 0]
    shtraf = h * 0.002
    return dict(sdelok=len(s), zayavok=len(x), nezavisimyh=nezavisimyh(s, h), v_den=round(len(s) / max(len(dn), 1), 1), na_sdelku=round(s.fakt.mean(), 4), shtraf_vremeni=round(shtraf, 2),
                so_shtrafom=round(s.fakt.mean() - shtraf, 4), mediana=round(s.fakt.median(), 4), plusovyh=round(100 * (s.fakt > 0).mean(), 1),
                sr_plus=round(pobedy.mean(), 3) if len(pobedy) else None, sr_minus=round(porazh.mean(), 3) if len(porazh) else None,
                dnej_plus='%d iz %d' % ((dn['sum'] > 0).sum(), len(dn)), bez_3_dnej=round(bez3.fakt.mean(), 4) if len(bez3) else None,
                bez_5_sdelok=round(bez5.fakt.mean(), 4) if len(bez5) else None, monet_plus='%d iz %d' % ((mon > 0).sum(), len(mon)),
                dolya_2_monet=round(100 * mon.sort_values().iloc[-2:].sum() / plus, 1) if plus > 0 else None,
                vsegda_v_etu_storonu_te_zhe_dni=round(sluch, 4), sluchajnaya_moneta_te_zhe_minuty=round(s.fakt_rynok_minuta.mean(), 4),
                s_hedzhem_btc=round(hedzh.mean(), 4), likvidacij=int(s.likv.sum()), mfe_med=round(s.mfe.median(), 3), mae_med=round(s.mae.median(), 3),
                summa_usd=round(float(kap[-1]), 1), prosadka_usd=round(pros, 1))


IST = [('set', None, 'сеть, топ 1 %'), ('set', 1, 'сеть, топ 0,1 %'), ('hod60', None, 'правило: против хода 60 мин, 1 %'), ('hod60po', None, 'правило: по ходу 60 мин, 1 %'),
       ('hod15', None, 'правило: против хода 15 мин, 1 %')]
rows = []
for otvet in u.otvet.unique():
    h = gor(otvet); limit = 'лимит' in otvet; long = otvet.startswith('лонг')
    a = u[u.otvet == otvet]
    for ist, s01, nm in IST:
        vyb = a[a.istochnik == ist]
        if s01:
            vyb = vyb[vyb.samye_01 == 1]
        if len(vyb) == 0:
            continue
        m = metriki(odno_sobytie(vyb, h, limit), otvet, h, long)
        if m:
            rows.append(dict(otvet=otvet, otbor=nm, **m))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(P, 'zacepka.csv'), index=False)
pd.set_option('display.width', 500); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 40)
gl = r[r.otvet.isin(['лонг рынок 60м', 'шорт рынок 60м'])]
print('\n##### ГЛАВНАЯ ЦЕЛЬ: 60 мин, вход по рынку (минутки; вердикт по тикам А отдельно) #####')
print(gl.to_string(index=False))
print('\n##### ДИАГНОЗ: все ответы #####')
for otvet, x in r.groupby('otvet', sort=False):
    print('\n===', otvet)
    print(x.drop(columns='otvet').to_string(index=False))
