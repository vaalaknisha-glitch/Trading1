# -*- coding: utf-8 -*-
"""P3b: proverka otbora po tikam A (te zhe pravila ispolneniya, chto v pereigrovka.py).
python zacepka_tiki2.py <papka vyhod/potolok2_vN> <VivaBook root> <otvety cherez ;> [samye_01 0/1] [maks sdelok na otvet]"""
import sys, os, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pereigrovka as pg

P, B = sys.argv[1], sys.argv[2]
OTV = ['лонг рынок 60м', 'шорт рынок 60м'] if sys.argv[3] == 'glavnaya' else sys.argv[3].split(';')
S01 = len(sys.argv) > 4 and sys.argv[4] == '1'
MAKS = int(sys.argv[5]) if len(sys.argv) > 5 else 0
R = os.path.join(B, 'research', 'igrovoj_bot')
u = pd.read_csv(os.path.join(P, 'uverennye.csv'))
tk, kn, fu = pg.Tiki(os.path.join(R, 'tiki')), pg.Kniga(os.path.join(B, 'book')), pg.Funding(os.path.join(B, 'history', 'funding'))
POZ = 500.0
GOR = {'15м': 15, '60м': 60, '4ч': 240, '24ч': 1440}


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
    pl, mi = v[v > 0], v[v <= 0]
    return dict(ocenka=nm, sdelok=len(s), na_sdelku=round(v.mean(), 4), so_shtrafom=round(v.mean() - h * 0.002, 4), mediana=round(v.median(), 4),
                plusovyh=round(100 * (v > 0).mean(), 1), sr_plus=round(pl.mean(), 3) if len(pl) else None, sr_minus=round(mi.mean(), 3) if len(mi) else None,
                dnej_plus='%d iz %d' % ((dn > 0).sum(), len(dn)), bez_3_dnej=round(bez3.mean(), 4) if len(bez3) else None,
                bez_5_sdelok=round(bez5.mean(), 4) if len(bez5) else None, monet_plus='%d iz %d' % ((mon > 0).sum(), len(mon)),
                summa_usd=round(float(kap[-1]), 1), prosadka_usd=round(pros, 1))


rows = []; vse = []
t0 = time.time()
for otvet in OTV:
    h = GOR[otvet.split()[-1]]
    limit = 'лимит' in otvet
    st = 1 if otvet.startswith('лонг') else -1
    a = u[(u.otvet == otvet) & (u.istochnik == 'set')]
    if S01:
        a = a[a.samye_01 == 1]
    v = odno_sobytie(a, h, limit)
    s = v[v.ispolnen == 1].copy()
    if MAKS and len(s) > MAKS:
        s = s.sample(MAKS, random_state=1).sort_values(['moneta', 'minuta'])
    ta, tb, stt, pr = [], [], [], []
    posl = None
    for r in s.itertuples():
        if r.moneta != posl:
            tk.k.clear(); posl = r.moneta  # tiki odnoj monety za raz: pamyat
        row = dict(moneta=r.moneta, storona=str(st), t_vhod=r.t_vhod, t_vyhod=r.t_vyhod, cena_vhod=str(r.cena_vhod), cena_vyhod=str(r.cena_vyhod),
                   vhod_limit='1' if r.mejker == 1 else '0', poziciya=str(POZ), prichina='Likvidaciya' if r.likv == 1 else 'Bot', shtraf='0', chistyj=str(r.fakt * POZ / 100))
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
    net = s.prichina_rash.str.contains('сделки не было', na=False)
    ispoln = s[~net]
    print('\n===', otvet, ': заявок', len(v), ', сделок по минуткам', len(s), ', нет тиков', int(s.tik_a.isna().sum()), ', лимит на тиках не исполнился', int(net.sum()), ', %.0f с' % (time.time() - t0), flush=True)
    out = [svod('минутки (все сделки)', s, 'fakt', h), svod('минутки: те, для кого есть тики', s[s.tik_a.notna()], 'fakt', h), svod('ТИКИ А', ispoln, 'tik_a', h), svod('тики Б', ispoln, 'tik_b', h)]
    out = pd.DataFrame([x for x in out if x])
    out.insert(0, 'otvet', otvet)
    rows.append(out)
    pd.set_option('display.width', 400); pd.set_option('display.max_columns', 30)
    print(out.drop(columns='otvet').to_string(index=False), flush=True)
pd.concat(rows).to_csv(os.path.join(P, 'zacepka_tiki.csv'), index=False)
pd.concat(vse).to_csv(os.path.join(P, 'zacepka_tiki_sdelki.csv'), index=False)
