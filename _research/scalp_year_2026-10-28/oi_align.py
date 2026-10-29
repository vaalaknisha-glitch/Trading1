"""Live REST OI snapshots (written into the minute they were observed in) vs the archive 5-minute rows: which archive
time stamp matches a live snapshot best? Offset 0 = archive row stamped at the 5-minute mark at or before the live minute."""
import sys, json, calendar, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/trading/TradeGuard')
from backend.vivaly.bars import BarStore, C
store = BarStore(Path('/home/user/ydata/bars'))
a = calendar.timegm(time.strptime('2026-10-24', '%Y-%m-%d'))
err = {o: [] for o in range(-15, 16, 5)}
n = 0
for s in store.symbols():
    t, raw = store.load(s, a, a + 4 * 86400)
    if not len(t):
        continue
    oi = raw[:, C['oi_value']]
    m = (t // 60) % 5
    arch = {int(tt): v for tt, v, mm in zip(t, oi, m) if mm == 0 and np.isfinite(v)}
    live = [(int(tt), v) for tt, v, mm in zip(t, oi, m) if mm != 0 and np.isfinite(v)]
    # live values repeat for up to 10 minutes: keep the first minute of each new value
    prev = None
    for tt, v in live:
        if v == prev:
            continue
        prev = v
        base = tt // 300 * 300
        row = {}
        for o in err:
            av = arch.get(base + o * 60)
            if av:
                row[o] = abs(v / av - 1)
        if len(row) == len(err):
            n += 1
            for o in err:
                err[o].append(row[o])
print('live snapshots compared', n)
for o, e in err.items():
    print(f'archive row stamped {o:+d} min from the 5-min mark at/before the live minute: median rel. diff {np.median(e):.6f}  '
          f'best match share {np.mean([min(err, key=lambda k: err[k][i]) == o for i in range(len(e))]):.3f}')
