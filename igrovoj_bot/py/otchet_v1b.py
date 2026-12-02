# -*- coding: utf-8 -*-
"""Otchet glavnogo progona v1b 10x: Excel (stroka = sdelka) + prosmotrshchik + svodka json.
python otchet_v1b.py <VivaBook root>"""
import sys, os, json, calendar, time
import pandas as pd
import numpy as np

B = sys.argv[1]
R = os.path.join(B, 'research', 'igrovoj_bot')
PR = os.path.join(B, 'research', 'figury_programma', 'prosmotr')
OUTD = os.path.join(B, 'razbory_strategij', 'igrovoj_bot')
os.makedirs(OUTD, exist_ok=True)
XL = os.path.join(OUTD, 'razbor_igrovoj_bot_v1b_2026-12-02.xlsx')
D0, D1 = '2026-11-18', '2026-12-01'
NICH = -3.118


def chit(z):
    p = os.path.join(R, 'vyhod', 'v1b_10x_z%d' % z)
    s = pd.read_csv(os.path.join(p, 'tiki_sdelki.csv'))
    d = pd.read_csv(os.path.join(p, 'dni.csv'))
    t = pd.read_csv(os.path.join(p, 'tiki_dni.csv'))
    return s, d, t


def ts(x):
    return calendar.timegm(time.strptime(x, '%Y-%m-%d %H:%M'))


def podg(s):
    s = s[s.rezhim == 'veroyatnost'].copy()
    s['net'] = s['chistyj_tik_a'].fillna(s['chistyj'])
    s['min'] = [(ts(b) - ts(a)) // 60 for a, b in zip(s.t_vhod, s.t_vyhod)]
    s['okno'] = np.where((s.den >= D0) & (s.den <= D1), 'главное 18.11–01.12', 'до 18.11')
    return s


def formula(s):
    n = len(s)
    w = s[s.net > 0]; l = s[s.net <= 0]
    wr = len(w) / n
    aw = w.net.mean(); al = -l.net.mean()
    rr = aw / al
    be = 1 / (1 + rr)
    kom = s.komissiya.sum(); sht = s.shtraf.sum(); val = s.valovoj.sum(); fu = s.funding.sum()
    return [
        ('Сделок', n),
        ('Доля плюсовых сделок, %', round(100 * wr, 1)),
        ('Средний плюс, $', round(aw, 3)),
        ('Средний минус, $', round(-al, 3)),
        ('Отношение плюс/минус (R:R)', round(rr, 3)),
        ('Нужная доля плюсовых при таком R:R, %', round(100 * be, 1)),
        ('Не хватает до безубытка, п.п.', round(100 * (be - wr), 1)),
        ('Ожидание на сделку, $ (доля×плюс − доля×минус)', round(wr * aw - (1 - wr) * al, 3)),
        ('Чистый на сделку по тикам, $', round(s.net.mean(), 3)),
        ('Чистый на сделку, % позиции', round(100 * s.net.sum() / s.poziciya.sum(), 4)),
        ('Чистый на сделку, % маржи (10x)', round(1000 * s.net.sum() / s.poziciya.sum(), 3)),
        ('Валовой (до комиссии и штрафа) на сделку, $', round(val / n, 3)),
        ('Комиссия на сделку, $', round(-kom / n, 3)),
        ('Штраф времени на сделку, $', round(-sht / n, 3)),
        ('Фандинг на сделку, $', round(fu / n, 4)),
        ('Доля комиссии в минусе, %', round(100 * kom / (kom + sht - val - fu), 1)),
        ('Доля штрафа времени в минусе, %', round(100 * sht / (kom + sht - val - fu), 1)),
        ('Доля цены (валовой) в минусе, %', round(100 * (-val - fu) / (kom + sht - val - fu), 1)),
        ('MFE медиана, % цены (от входа до выхода, по минуткам)', round(s.mfe.median(), 3)),
        ('MAE медиана, % цены (от входа до выхода, по минуткам)', round(s.mae.median(), 3)),
        ('Удержание медиана, мин', float(s['min'].median())),
        ('Удержание среднее, мин', round(s['min'].mean(), 1)),
        ('Ликвидаций (выход «Likvidaciya»), шт', int(s.prichina.astype(str).str.lower().str.contains('likv').sum())),
    ]


def razrez(s, col, nm):
    g = s.groupby(col).agg(sdelok=('net', 'size'), chistyj_na_sdelku=('net', 'mean'), plusovyh=('net', lambda x: (x > 0).mean()),
                           valovoj=('valovoj', 'sum'), komissiya=('komissiya', 'sum'), shtraf=('shtraf', 'sum'), chistyj_summa=('net', 'sum'),
                           mfe_med=('mfe', 'median'), mae_med=('mae', 'median'), minut_med=('min', 'median')).reset_index()
    g.columns = [nm, 'Сделок', 'Чистый на сделку, $', 'Доля плюсовых', 'Валовой сумма, $', 'Комиссия сумма, $', 'Штраф времени сумма, $',
                 'Чистый сумма, $', 'MFE мед. %', 'MAE мед. %', 'Удержание мед., мин']
    return g.round(4)


def po_dnyam(d, t):
    d = d[d.rezhim == 'veroyatnost']
    a = d.groupby('den').agg(bot_minutki=('itog', 'mean'), sluchajnyj=('sluch_sr', 'mean'), nichego=('nichego', 'mean'), sdelok=('sdelok', 'mean'),
                             minut_v_sdelke=('minut_v_sdelke', 'mean'), valovoj=('valovoj', 'mean'), komissiya=('komissiya', 'mean'),
                             shtraf=('shtraf_sdelki', 'mean'), longov=('longov', 'mean'), likvidacij=('likvidacij', 'mean'),
                             prosadka=('prosadka_usd', 'mean'), prosadka_max=('prosadka_usd', 'max'), smertej=('smert', 'sum')).reset_index()
    t = t[t.rezhim == 'veroyatnost'][['den', 'itog_tiki_a_na_monetu']]
    a = a.merge(t, on='den', how='left')
    a['bot'] = a.itog_tiki_a_na_monetu.fillna(a.bot_minutki)
    a['bot_minus_sluch'] = a.bot - a.sluchajnyj
    a['bot_minus_nichego'] = a.bot - a.nichego
    a['okno'] = np.where((a.den >= D0) & (a.den <= D1), 'главное', 'до 18.11')
    o = a[['den', 'okno', 'bot', 'sluchajnyj', 'nichego', 'bot_minus_sluch', 'bot_minus_nichego', 'sdelok', 'minut_v_sdelke', 'valovoj', 'komissiya',
           'shtraf', 'longov', 'likvidacij', 'prosadka', 'prosadka_max', 'smertej']].round(4)
    o.columns = ['День', 'Окно', 'Бот, $ на монету (тики А)', 'Случайный вход, $', 'Ничего не делать, $', 'Бот минус случайный', 'Бот минус ничего',
                 'Сделок на монету', 'Минут в сделке', 'Валовой, $', 'Комиссия, $', 'Штраф времени, $', 'Доля лонгов', 'Ликвидаций на монету',
                 'Просадка дня средняя, $', 'Просадка дня макс., $', 'Смертей']
    return o


def list_sdelok(s):
    o = pd.DataFrame({
        'День игры': s.den, 'Окно': s.okno, 'Монета': s.moneta, 'Сторона': np.where(s.storona > 0, 'лонг', 'шорт'),
        'Вход, время UTC': s.t_vhod, 'Вход, цена': s.cena_vhod, 'Тип входа': np.where(s.vhod_limit > 0, 'лимит', 'рынок'),
        'Выход, время UTC': s.t_vyhod, 'Выход, цена': s.cena_vyhod, 'Причина выхода': s.prichina, 'Удержание, мин': s['min'],
        'MFE, % цены': s.mfe, 'MAE, % цены': s.mae, 'Позиция, $': s.poziciya, 'Валовой, $': s.valovoj, 'Комиссия, $': s.komissiya,
        'Фандинг, $': s.funding, 'Штраф времени, $': s.shtraf, 'Чистый по минуткам, $': s.chistyj, 'Чистый по тикам А, $': s.net,
        'Результат, % позиции': (100 * s.net / s.poziciya).round(4), 'Результат, % маржи (10x)': (1000 * s.net / s.poziciya).round(3),
        'Сверка с тиками': s.status})
    return o


s0, d0, t0 = chit(0)
s1, d1, t1 = chit(1)
a0 = podg(s0); a1 = podg(s1)
g0 = a0[a0.okno.str.startswith('главное')]
F = formula(g0)
pdn = po_dnyam(d0, t0)
gl = pdn[pdn['Окно'] == 'главное']
svod = dict(dnej=len(gl), bot=gl.iloc[:, 2].mean(), sluch=gl.iloc[:, 3].mean(), nich=gl.iloc[:, 4].mean(),
            luchshe_sluch=int((gl.iloc[:, 5] > 0).sum()), luchshe_nich=int((gl.iloc[:, 6] > 0).sum()),
            bez3=float(np.sort(gl.iloc[:, 5].values)[:-3].mean()), sdelok_mon_den=gl.iloc[:, 7].mean(), likv=gl.iloc[:, 13].mean(),
            pros=gl.iloc[:, 14].mean(), pros_max=gl.iloc[:, 15].max(), smertej=int(gl.iloc[:, 16].sum()), longov=gl.iloc[:, 12].mean(),
            sdelok=len(g0), monet=int(g0.moneta.nunique()), formula={k: v for k, v in F})
vyv = [
    ('Версия', 'Игровой бот v1б, плечо 10x, зерно 0 (PPO + GRU, Rust). Главный прогон 02.12.2026'),
    ('Окно проверки', 'главное 18.11–01.12.2026, по тикам (вариант А), выбор хода по вероятности'),
    ('Стоп', 'своего стопа нет: ликвидация при 10x (около −9.5 % цены); выход решает сеть (лимит или кнопка), в конце суток закрытие'),
    ('Тейк', 'фиксированного нет: сеть ставит лимит на выход сама'),
    ('Таймер', 'игра = 1 сутки, штраф времени в сделке'),
    ('Бот, $ на монету в сутки', round(svod['bot'], 2)),
    ('Случайный вход (те же монеты и дни), $', round(svod['sluch'], 2)),
    ('Ничего не делать, $', round(svod['nich'], 2)),
    ('Лучше случайного, дней из %d' % svod['dnej'], svod['luchshe_sluch']),
    ('Бот минус случайный без 3 лучших дней, $', round(svod['bez3'], 2)),
    ('Лучше «ничего», дней из %d' % svod['dnej'], svod['luchshe_nich']),
    ('Сделок на монету в день / в месяц', '%.1f / %.0f' % (svod['sdelok_mon_den'], 30 * svod['sdelok_mon_den'])),
    ('Сделок всего в день / в месяц (53 монеты)', '%.0f / %.0f' % (len(g0) / svod['dnej'], 30 * len(g0) / svod['dnej'])),
    ('Ликвидаций на монету в день', round(svod['likv'], 3)),
    ('Просадка внутри дня: средняя / максимальная, $', '%.1f / %.1f' % (svod['pros'], svod['pros_max'])),
    ('Минимальная просадка дня, $', round(float(gl.iloc[:, 14].min()), 1)),
    ('Смертей (депозит 500 $ потерян)', svod['smertej']),
    ('ВЕРДИКТ', 'НЕТ: бот лучше случайного входа, но хуже «ничего не делать» в каждом дне; минус = комиссия и штраф времени, входы не лучше случайных'),
    ('', ''), ('ФОРМУЛА НА СДЕЛКУ (главное окно)', '')] + F + [
    ('', ''),
    ('Чего в этом файле нет', 'лесенки −9 % с тейками +1…+15 %, калькулятора стоп/тейк и групп монет: у этого бота нет входа по сигналу, выход решает сеть; '
     'делается отдельно, если версия пройдёт «ничего не делать»'),
    ('Зерно 1', 'остановлено решением Ивана 02.12 10:19 ПК, дни 11–21.11 частично, только для справки (лист «Сделки зерно 1 (частично)»)')]

with pd.ExcelWriter(XL, engine='openpyxl') as w:
    pd.DataFrame(vyv, columns=['Показатель', 'Значение']).to_excel(w, 'Формула', index=False)
    pdn.to_excel(w, 'По дням', index=False)
    list_sdelok(a0).to_excel(w, 'Сделки зерно 0', index=False)
    list_sdelok(a1).to_excel(w, 'Сделки зерно 1 (частично)', index=False)
    po_dnyam(d1, t1).to_excel(w, 'По дням зерно 1 (частично)', index=False)
    razrez(g0, 'moneta', 'Монета').sort_values('Чистый сумма, $').to_excel(w, 'По монетам', index=False)
    g0 = g0.assign(st=np.where(g0.storona > 0, 'лонг', 'шорт'), vh=np.where(g0.vhod_limit > 0, 'вход лимитом', 'вход по рынку'),
                   ud=pd.cut(g0['min'], [-1, 2, 10, 60, 240, 99999], labels=['до 2 мин', '2–10 мин', '10–60 мин', '1–4 ч', 'дольше 4 ч']).astype(str),
                   chas=[int(x[11:13]) for x in g0.t_vhod])
    razrez(g0, 'st', 'Сторона').to_excel(w, 'Лонг и шорт', index=False)
    pd.concat([razrez(g0, 'vh', 'Разрез'), razrez(g0, 'prichina', 'Разрез')]).to_excel(w, 'Вход и выход', index=False)
    razrez(g0, 'ud', 'Удержание').to_excel(w, 'Удержание', index=False)
    razrez(g0, 'chas', 'Час входа UTC').to_excel(w, 'Час суток', index=False)
    for nm, ws in w.sheets.items():
        ws.freeze_panes = 'A2'
        for c in ws.columns:
            ws.column_dimensions[c[0].column_letter].width = min(60, max(12, len(str(c[0].value)) + 2))
print('excel', XL, os.path.getsize(XL))

# prosmotrshchik
k5 = set(os.listdir(os.path.join(PR, 'k5'))) if os.path.isdir(os.path.join(PR, 'k5')) else set()
WHY = {'limit': 'лимит сети', 'knopka': 'кнопка сети', 'konec': 'конец суток', 'likv': 'ликвидация'}
L = []; net_k5 = set()
for r in g0.itertuples():
    sym = r.moneta[:-4] if r.moneta.endswith('USDT') else r.moneta
    if k5 and sym not in k5:
        net_k5.add(sym)
    sd = 1 if r.storona > 0 else -1
    pr = str(r.prichina)
    p = 100 * r.net / r.poziciya
    L.append(dict(sym=sym, side=sd, t=ts(r.t_vhod), t_out=ts(r.t_vyhod), entry=float('%.8g' % r.cena_vhod), stop=float('%.8g' % (r.cena_vhod * (1 - sd * 0.095))),
                  take=float('%.8g' % r.cena_vyhod), p=round(p, 4), why=pr,
                  typ=('плюс' if r.net > 0 else 'минус') + ', ' + r.ud + ', ' + r.vh,
                  src='%s, выход: %s; удержание %d мин; валовой %+.2f $, комиссия −%.2f, штраф времени −%.2f, чистый %+.2f $ (%+.2f %% маржи)' % (
                      r.vh, pr, r.min, r.valovoj, r.komissiya, r.shtraf, r.net, 10 * p),
                  mfe=round(float(r.mfe), 3), mae=round(float(r.mae), 3),
                  fx=dict(en=None, us=round(float(r.net), 2), h=round(r.min / 60, 2), fee=round(float(r.komissiya), 3), rs=(
                      'плюс: короткая сделка, выход лимитом' if r.net > 0 and r.min <= 10 else 'плюс' if r.net > 0 else
                      'минус: ликвидация' if 'ikv' in pr else 'минус: держал дольше часа, штраф времени %.2f $' % r.shtraf if r.min > 60 else
                      'минус: цена не дала хода больше комиссии'), mfe=round(float(r.mfe), 3), mae=round(float(r.mae), 3))))
L.sort(key=lambda x: x['t'])
key = 'nn_igrovoj_v1b_10x_z0__all'
json.dump(L, open(os.path.join(PR, 'd', key + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
fm = dict(F)
dsc = ('Игровой бот v1б 10x, зерно 0, проверка 18.11–01.12 по тикам: бот %.2f $ на монету в сутки, случайный вход %.2f, ничего не делать %.2f. '
       'Лучше случайного в %d днях из %d, лучше «ничего» в %d. Плюсовых %.0f %%, средний плюс %.2f $, средний минус %.2f $, нужно %.0f %% плюсовых. '
       'Ликвидаций %.2f на монету в день, просадка дня %.0f $. Итог: НЕТ.') % (
    svod['bot'], svod['sluch'], svod['nich'], svod['luchshe_sluch'], svod['dnej'], svod['luchshe_nich'], fm['Доля плюсовых сделок, %'],
    fm['Средний плюс, $'], fm['Средний минус, $'], fm['Нужная доля плюсовых при таком R:R, %'], svod['likv'], svod['pros'])
json.dump(dict(t='Игровой бот v1б 10x, зерно 0 (18.11–01.12)', d=dsc, g='Нейросеть-игра', n=len(L)),
          open(os.path.join(PR, 'd', key + '.meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
open(os.path.join(PR, 'd', key + '.otchet.md'), 'w', encoding='utf-8').write(
    '# Игровой бот v1б 10x, зерно 0\n\n' + '\n'.join('- %s: %s' % (a, b) for a, b in vyv if a) + '\n')
print('viewer', key, len(L), 'net v k5:', sorted(net_k5))
json.dump(svod, open(os.path.join(R, 'vyhod', 'otchet_v1b_svod.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
for a, b in vyv:
    print(a, '|', b)
