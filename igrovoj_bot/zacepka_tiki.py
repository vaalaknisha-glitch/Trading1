# -*- coding: utf-8 -*-
"""Proverka zacepki P3 po tikam A: te zhe pravila ispolneniya, chto v pereigrovka.py.
python zacepka_tiki.py <papka vyhod/potolok> <VivaBook root>"""
import sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pereigrovka as pg

P, B = sys.argv[1], sys.argv[2]
R = os.path.join(B, 'research', 'igrovoj_bot')
u = pd.read_csv(os.path.join(P, 'uverennye.csv'))
tk, kn, fu = pg.Tiki(os.path.join(R, 'tiki')), pg.Kniga(os.path.join(B, 'book')), pg.Funding(os.path.join(B, 'history', 'funding'))
POZ = 500.0
SHTRAF = {15: 0.03, 60: 0.12}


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


def svod(nm, s, col, h):
    s = s[s[col].notna()]
    if len(s) == 0:
        return None
    v = s[col]
    dn = s.groupby('den')[col].sum()
    bez3 = s[~s.den.isin(dn.sort_values().index[-3:])][col]
    bez5 = v.sort_values().iloc[:-5] if len(s) > 5 else v.iloc[:0]
    mon = s.groupby('moneta')[col].sum()
    s2 = s.sort_values('minuta')
    kap = (s2[col] * POZ / 100).cumsum().values
    pros = float((np.maximum.accumulate(np.concatenate([[0], kap])) - np.concatenate([[0], kap])).max())
    return dict(ocenka=nm, sdelok=len(s), na_sdelku=round(v.mean(), 4), so_shtrafom=round(v.mean() - SHTRAF[h], 4), mediana=round(v.median(), 4),
                plusovyh=round(100 * (v > 0).mean(), 1), dnej_plus='%d iz %d' % ((dn > 0).sum(), len(dn)), bez_3_dnej=round(bez3.mean(), 4) if len(bez3) else None,
                bez_5_sdelok=round(bez5.mean(), 4) if len(bez5) else None, monet_plus='%d iz %d' % ((mon > 0).sum(), len(mon)),
                summa_usd=round(float(kap[-1]), 1), prosadka_usd=round(pros, 1))


rows = []; vse = []
for otvet in u.otvet.unique():
    h = 15 if '15' in otvet else 60
    limit = 'лимит' in otvet
    st = 1 if otvet.startswith('лонг') else -1
    a = u[(u.otvet == otvet) & (u.istochnik == 'set') & (u.samye_01 == 1)]
    v = odno_sobytie(a, h, limit)
    s = v[v.ispolnen == 1].copy()
    ta, tb, stt, pr = [], [], [], []
    for r in s.itertuples():
        row = dict(moneta=r.moneta, storona=str(st), t_vhod=r.t_vhod, t_vyhod=r.t_vyhod, cena_vhod=str(r.cena_vhod), cena_vyhod=str(r.cena_vyhod),
                   vhod_limit='1' if r.mejker == 1 else '0', poziciya=str(POZ), prichina='Bot', shtraf='0', chistyj=str(r.fakt * POZ / 100))
        try:
            o = pg.sdelka(row, tk, kn, fu, 10.0)
        except Exception as e:
            o = dict(status='ошибка ' + str(e)[:60], chistyj_tik_a='', chistyj_tik_b='', prichina_rash='')
        ok = o['chistyj_tik_a'] != ''
        ta.append(float(o['chistyj_tik_a']) / POZ * 100 if ok else np.nan)
        tb.append(float(o['chistyj_tik_b']) / POZ * 100 if ok else np.nan)
        stt.append(o['status']); pr.append(o.get('prichina_rash', ''))
    s['tik_a'], s['tik_b'], s['status'], s['prichina_rash'] = ta, tb, stt, pr
    s['otvet'] = otvet
    vse.append(s)
    net_sd = int((s.status == 'расходится').sum() and (s.prichina_rash.str.contains('сделки не было')).sum())
    ispoln = s[~s.prichina_rash.str.contains('сделки не было', na=False)]
    print('\n===', otvet, ': заявок', len(v), ', сделок по минуткам', len(s), ', нет тиков', int(s.tik_a.isna().sum()), ', лимит на тиках не исполнился', net_sd)
    out = [svod('минутки (все сделки)', s, 'fakt', h), svod('тики А: неисполненные = 0', s, 'tik_a', h), svod('тики А: только исполненные на тиках', ispoln, 'tik_a', h),
           svod('тики Б: только исполненные на тиках', ispoln, 'tik_b', h), svod('минутки: те же, что исполнены на тиках', ispoln[ispoln.tik_a.notna()], 'fakt', h),
           svod('минутки: те, что на тиках НЕ исполнены', s[s.prichina_rash.str.contains('сделки не было', na=False)], 'fakt', h)]
    out = pd.DataFrame([x for x in out if x])
    out.insert(0, 'otvet', otvet)
    rows.append(out)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
    print(out.drop(columns='otvet').to_string(index=False))
pd.concat(rows).to_csv(os.path.join(P, 'zacepka_tiki.csv'), index=False)
pd.concat(vse).to_csv(os.path.join(P, 'zacepka_tiki_sdelki.csv'), index=False)
