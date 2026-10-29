"""Is the archive open interest from the future? Correlation of the 5-min OI change at bar T with the price move in
windows around T (bars: open time; a value at bar T is used by the bot from the close of T = T+1 min)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly.bars import BarStore, C
store = BarStore(Path('/home/user/ydata/bars'))
syms = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'DOGEUSDT', 'XRPUSDT', '1000PEPEUSDT', 'WIFUSDT', 'SUIUSDT', 'ADAUSDT', 'LINKUSDT']
for period in (('2026-03-01', '2026-03-15'), ('2026-10-01', '2026-10-15'), ('2026-10-20', '2026-10-27')):
    import calendar, time
    a, b = (calendar.timegm(time.strptime(p, '%Y-%m-%d')) for p in period)
    res = {}
    for sym in syms:
        t, raw = store.load(sym, a, b)
        if not len(t):
            continue
        oi, c = raw[:, C['oi_value']], raw[:, C['close']]
        k = np.flatnonzero(np.isfinite(oi))
        k = k[(k >= 20) & (k < len(t) - 20)]
        k5 = k[np.isin(k - 5, k)]
        doi = np.log(oi[k5] / oi[k5 - 5])
        for lag in range(-8, 9):
            # price move over the 5 minutes ending at close of bar k+lag
            r = np.log(c[k5 + lag] / c[k5 + lag - 5])
            ok = np.isfinite(doi) & np.isfinite(r)
            res.setdefault(lag, []).append(np.corrcoef(doi[ok], np.abs(r[ok]))[0, 1])
        res.setdefault('n', []).append(len(k5))
    print(period, 'coins', len(res['n']), 'median rows', int(np.median(res['n'])))
    print('  corr(dOI over 5 bars ending at bar T, |price move 5 min ending at close of bar T+lag|):')
    print('  ', {lag: round(float(np.mean(v)), 3) for lag, v in res.items() if lag != 'n'})
