"""Сделки кошельков Hyperliquid (raw/fills2) → дневные итоги по кошельку и монете (daily.csv.gz). Запуск на ПК (pandas)."""
import glob
import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent / 'raw'
OUT = RAW.parent / 'daily.csv.gz'
parts = []
for f in sorted(glob.glob(str(RAW / 'fills2' / '*.csv.gz'))):
    d = pd.read_csv(f, usecols=['time', 'coin', 'px', 'sz', 'dir', 'closedPnl', 'fee', 'feeToken'])
    if d.empty:
        continue
    d = d[d.feeToken.astype(str).eq('USDC') | d.fee.eq(0)]
    d['notional'] = d.px * d.sz
    d['is_close'] = d.dir.astype(str).str.startswith('Close') | d.dir.astype(str).str.contains('>')
    d['is_perp'] = ~d.coin.astype(str).str.startswith('@') & ~d.dir.astype(str).isin(['Buy', 'Sell'])
    d['day'] = (d.time // 86_400_000).astype(int)
    d['close_notional'] = d.notional.where(d.is_close, 0.0)
    d['open_notional'] = d.notional.where(~d.is_close, 0.0)
    g = d.groupby(['day', 'coin', 'is_perp']).agg(fills=('time', 'size'), closes=('is_close', 'sum'),
                                                  close_notional=('close_notional', 'sum'), open_notional=('open_notional', 'sum'),
                                                  closed_pnl=('closedPnl', 'sum'), fee=('fee', 'sum')).reset_index()
    g.insert(0, 'address', Path(f).name.split('.')[0])
    parts.append(g)
out = pd.concat(parts, ignore_index=True)
out.to_csv(OUT, index=False, compression='gzip')
print(len(out), out.address.nunique(), OUT.stat().st_size)
