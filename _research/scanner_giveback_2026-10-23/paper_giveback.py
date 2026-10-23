# «Отдала долю G после +A R» поверх фактического выхода PAPER-сделок сканера (с 12.10, state.sqlite только immutable=1).
# Правило проверяется по закрытию 1m свечи (кратной 5 мин — как решает ИИ выхода) от входа до свечи закрытия;
# если срабатывает раньше факта — выход по этому закрытию (проскальзывание 0.02 %), иначе факт. Издержки 0.07/0.12 за сторону.
import sys, os, json, sqlite3
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scanner_exit_limit_2026-10-21'))
from common import bars, BIG, SLIP, Rv
DB = os.path.expanduser('~/mnt/Trading/TradeGuard/data/multi_market/state.sqlite')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper_trades.csv.gz')
if not os.path.exists(OUT):
    c = sqlite3.connect('file:' + DB + '?immutable=1', uri=True)
    rows = []
    for i, s, o, cl, b in c.execute('select id,symbol,opened,closed,body from trades where opened>=? and closed is not null', (1791763200.0,)):
        b = json.loads(b)
        rows.append(dict(id=i, symbol=s, opened=o, closed=cl, side=b['side'], entry=b['entry'], atr=b['atr'], exit=b['exit'], reason=b['reason']))
    pd.DataFrame(rows).to_csv(OUT, index=False)
t = pd.read_csv(OUT).sort_values('opened').reset_index(drop=True)
V = [(a, g) for a in (0.5, 0.7, 1.0) for g in (0.3, 0.5, 0.7)]
res = []
for _, r in t.iterrows():
    try:
        m = bars(r.symbol)
    except Exception:
        continue
    d = 1 if r.side == 'LONG' else -1; a = r.atr
    raw = r.entry / (1 + d * SLIP); rawx = r.exit / (1 - d * SLIP); c = 0.0007 if r.symbol in BIG else 0.0012
    R1 = 2 * a + 2 * raw * c
    i0 = np.searchsorted(m[:, 0], np.ceil(r.opened / 60) * 60); ic = np.searchsorted(m[:, 0], np.floor(r.closed / 60) * 60)
    seg = m[i0:ic]
    o = dict(id=r.id, symbol=r.symbol, opened=r.opened, actual=Rv(raw, rawx, d, a, c))
    if len(seg):
        cl = seg[:, 4]; fav = d * ((np.maximum.accumulate(cl) if d == 1 else np.minimum.accumulate(cl)) - raw)
        chk = (seg[:, 0] + 60) % 300 == 0
        for A, G in V:
            hit = chk & (fav >= A * R1) & (d * (cl - raw) <= (1 - G) * fav)
            j = int(np.argmax(hit)) if hit.any() else -1
            o[f'a{A}_g{G}'] = Rv(raw, cl[j] * (1 - d * SLIP), d, a, c) if j >= 0 else o['actual']
            o[f'a{A}_g{G}_hit'] = j >= 0
    else:
        for A, G in V:
            o[f'a{A}_g{G}'] = o['actual']; o[f'a{A}_g{G}_hit'] = False
    res.append(o)
S = pd.DataFrame(res)
mid = S.opened.median(); out = []
for A, G in V:
    k = f'a{A}_g{G}'; dl = S[k] - S.actual
    top3 = dl.groupby(S.symbol).sum().nlargest(3).index
    out.append(dict(var=k, n=len(S), actual=round(S.actual.sum(), 1), new=round(S[k].sum(), 1), d=round(dl.sum(), 1),
                    t=round(dl.mean() / dl.std() * np.sqrt(len(dl)), 2), h1=round(dl[S.opened < mid].sum(), 1), h2=round(dl[S.opened >= mid].sum(), 1),
                    no_top3=round(dl[~S.symbol.isin(top3)].sum(), 1), fired=int(S[k + '_hit'].sum())))
R = pd.DataFrame(out); R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper_giveback_results.csv'), index=False)
print(pd.to_datetime(S.opened.min(), unit='s'), pd.to_datetime(S.opened.max(), unit='s')); print(R.to_string())
