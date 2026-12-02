# Независимый пересчёт входа игрового бота из сырых файлов (без кода на Rust и без его кэша).
# Запуск: python3 sverka_vhoda.py <audit_obrazcy.csv> <корень VivaBook> <папка bars Vivaly> <склейка> <куда отчёт>
import sys, os, gzip, glob, csv, datetime as dt
import numpy as np

obr, VB, BARS, SKL, OUT = sys.argv[1:6]
A, B = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 10**9)
T0 = int(dt.datetime(2026, 10, 17, tzinfo=dt.timezone.utc).timestamp())
T1 = int(dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc).timestamp()) + 86400 + 600
N = (T1 - T0) // 60
TFS = [1, 15, 60, 240, 480, 720]; SUT = 1440
den = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%d')
f32 = np.float32

def minutki(im):
    o = np.full(N, np.nan); h = o.copy(); l = o.copy(); c = o.copy(); q = np.zeros(N); tbq = np.zeros(N)
    z = np.load(os.path.join(SKL, im + '.npz'))
    t = z['t'].astype(np.int64); m = (t >= T0) & (t < T1)
    t = t[m]; zo, zh, zl, zc, zv, zq, ztb = [z[k][m].astype(np.float64) for k in 'o h l c v q tb'.split()]
    ok = zc > 0; i = (t - T0) // 60
    o[i[ok]] = zo[ok]; h[i[ok]] = zh[ok]; l[i[ok]] = zl[ok]; c[i[ok]] = zc[ok]; q[i[ok]] = zq[ok]
    tb = np.where(zv > 0, ztb / np.where(zv > 0, zv, 1) * zq, 0.0); tbq[i[ok]] = np.minimum(tb, zq)[ok]
    d = (int(t[-1]) // 86400) * 86400 if len(t) else T0
    while d < T1:
        f = os.path.join(BARS, im, den(d) + '.npy')
        if os.path.exists(f):
            a = np.load(f).astype(np.float64)
            for r in range(a.shape[0]):
                tt = d + r * 60
                if tt < T0 or tt >= T1: continue
                k = (tt - T0) // 60
                cc = a[r, 3]
                if not (np.isfinite(cc) and cc > 0) or not np.isnan(c[k]): continue
                o[k], h[k], l[k], c[k] = a[r, 0], a[r, 1], a[r, 2], cc
                q[k] = max(a[r, 5], 0.0); x = a[r, 8]; tbq[k] = min(max(x, 0.0) if np.isfinite(x) else 0.0, q[k])
        d += 86400
    first = int(np.argmax(~np.isnan(c))); pred = c[first]; dyr = 0
    for k in range(N):
        if np.isnan(c[k]):
            o[k] = h[k] = l[k] = c[k] = pred
            if k > first: dyr += 1
        pred = c[k]
    return o, h, l, c, q, tbq, dyr

_liq = {}
def liq_den(d):
    if d not in _liq:
        f = os.path.join(VB, 'liquidations', 'liquidations-%s.csv.gz' % den(d)); rows = []
        if os.path.exists(f):
            with gzip.open(f, 'rt') as fh:
                rd = csv.DictReader(fh)
                for r in rd:
                    try: rows.append((int(r['time']) // 60000, r['symbol'], r['side'], float(r['usdt'])))
                    except Exception: pass
            _liq[d] = rows
        else: _liq[d] = None
    return _liq[d]
LIQ_OT = min(d for d in range(T0, T1, 86400) if os.path.exists(os.path.join(VB, 'liquidations', 'liquidations-%s.csv.gz' % den(d))))

def liq_summa(im, t_s, k):
    # минуты (t−k, t], t в секундах начала минуты
    a, b = t_s // 60 - k + 1, t_s // 60; ll = ls = 0.0
    for d in range(((a * 60) // 86400) * 86400, b * 60 + 1, 86400):
        rows = liq_den(d)
        if not rows: continue
        for mi, s, side, u in rows:
            if s == im and a <= mi <= b:
                if side == 'SELL': ll += float(f32(u))
                else: ls += float(f32(u))
    return ll, ls

_kn = {}
def kniga_den(im, d):
    key = (im, d)
    if key not in _kn:
        fl = sorted(p for p in glob.glob(os.path.join(VB, 'book', im, den(d) + '*')) if '.f32' in os.path.basename(p))
        recs = []
        for p in fl:
            b = gzip.open(p, 'rb').read() if p.endswith('.gz') else open(p, 'rb').read()
            n = len(b) // 200
            a = np.frombuffer(b[:n * 200], dtype=np.dtype([('t', '<f8'), ('mid', '<f8'), ('lv', '<f4', 40), ('fl', '<f4', 3), ('last', '<f8'), ('age', '<f4')]))
            recs.append(a)
        if recs:
            a = np.concatenate(recs); a = a[(a['t'] > 1.7e9) & (a['t'] < 2e9)]
            a = a[np.argsort(a['t'], kind='stable')]
        else: a = None
        _kn.clear(); _kn[key] = a
    return _kn[key]

def snimok(im, t_s):
    a = kniga_den(im, (t_s // 86400) * 86400)
    if a is None: return None
    m = np.floor(a['t'] / 60.0).astype(np.int64) == t_s // 60
    if not m.any(): return None
    r = a[m]
    lv = r['lv'][-1].astype(np.float64); lv[~np.isfinite(lv)] = 0.0
    fl = r['fl'].astype(np.float32); fl[~np.isfinite(fl)] = 0.0
    s = np.zeros(3, dtype=np.float32)
    for row in fl: s = (s + row).astype(np.float32)
    return lv, s.astype(np.float64)

def vhod(im, t_s, dan):
    o, h, l, c, q, tbq, _ = dan
    i = (t_s - T0) // 60
    lo, lh, ll_, lc = [np.log(x).astype(f32).astype(np.float64) for x in (o, h, l, c)]
    r = np.zeros(N); r[1:] = np.log(c[1:] / c[:-1])
    w = r[i - SUT + 1:i + 1]; sig = max(np.sqrt(max((w * w).mean() - w.mean() ** 2, 0.0)), 1e-5)
    cc = lc[i]; q_min = max(q[i - SUT + 1:i + 1].sum() / SUT, 1e-9)
    out = []; og = lambda x, m: float(f32(min(max(x, -m), m)))
    for k in TFS:
        msh = sig * np.sqrt(k)
        for j in range(32):
            t = i - j * k; a = t + 1 - k; dl = np.sqrt(j + 1.0)
            out.append(og((lo[a] - cc) / msh / dl, 10)); out.append(og((lh[a:t + 1].max() - cc) / msh / dl, 10))
            out.append(og((ll_[a:t + 1].min() - cc) / msh / dl, 10)); out.append(og((lc[t] - cc) / msh / dl, 10))
            qq = q[a:t + 1].sum(); out.append(og(np.log(qq / (q_min * k) + 1e-3), 7))
            out.append(og((tbq[a:t + 1].sum() / qq - 0.5) * 4, 2) if qq > 0 else 0.0)
    ms = sig * np.sqrt(SUT)
    out.append(og((cc - lc[i - SUT]) / ms, 10)); out.append(og((lh[i - SUT + 1:i + 1].max() - cc) / ms, 10)); out.append(og((ll_[i - SUT + 1:i + 1].min() - cc) / ms, 10))
    q7 = q[i - 7 * SUT + 1:i + 1].sum() / 7; q1 = q[i - SUT + 1:i + 1].sum()
    out.append(og(np.log(q1 / max(q7, 1e-9) + 1e-3), 7)); out.append(og((tbq[i - SUT + 1:i + 1].sum() / q1 - 0.5) * 20, 5) if q1 > 0 else 0.0)
    out.append(og(np.log(sig / 1e-3), 5))
    for k in [1, 15, 60, 240]:
        a, b = liq_summa(im, t_s, k)
        out.append(og(np.log(1 + a / q_min * 10), 10)); out.append(og(np.log(1 + b / q_min * 10), 10))
    out.append(1.0 if t_s >= LIQ_OT else 0.0)
    kn = []
    s0 = snimok(im, t_s) if t_s >= T0 + 86400 else None
    if s0 is None: kn = [0.0] * (8 * 43 + 1)
    else:
        for j in range(8):
            tt = t_s - j * 60; s = snimok(im, tt) if tt >= T0 + 86400 else None
            if s is None: kn += [0.0] * 43; continue
            lv, fl = s; ii = (tt - T0) // 60
            qm = max(q[ii - SUT:ii].sum() / SUT, 1.0)   # сутки ДО этой минуты
            y = [0.0] * 43
            for u in range(10):
                y[u] = float(f32(min(max(abs(f32(lv[u])) / f32(20), 0), 10)))
                y[10 + u] = float(min(f32(np.log(1 + lv[10 + u] / qm)), 10))
                y[20 + u] = float(f32(min(max(f32(lv[20 + u]) / f32(20), 0), 10)))
                y[30 + u] = float(min(f32(np.log(1 + lv[30 + u] / qm)), 10))
            y[40] = float(min(f32(np.log(1 + fl[0] / qm)), 10)); y[41] = float(min(f32(np.log(1 + fl[1] / qm)), 10))
            y[42] = float(f32(np.log(1 + fl[2]) / 5))
            kn += y
        kn.append(1.0)
    return np.array(out + kn)

def fund(im, t_s):
    f = os.path.join(VB, 'history', 'funding', im + '.csv'); v = 0.0
    if os.path.exists(f):
        for ln in open(f).read().splitlines()[1:]:
            p = ln.split(',')
            try:
                if int(p[0]) // 1000 // 60 * 60 == t_s: v = float(p[1])
            except Exception: pass
    return v

bloki = [('свечи', 0, 1152), ('сутки', 1152, 1158), ('ликвидации', 1158, 1167), ('стакан', 1167, 1512)]
rep = [] if A > 0 else ['монета,время UTC,макс. расхождение,номер числа,свечи,сутки,ликвидации,стакан,флаг стакана,фандинг программа/файл,пропусков минут,итог']
sovp = 0; vsego = 0
for ln in open(obr).read().splitlines()[A:B]:
    p = ln.split(','); im = p[0]; t_s = int(p[1]); fp = float(p[2]); x = np.array([float(v) for v in p[3:]])
    dan = minutki(im); y = vhod(im, t_s, dan)
    d = np.abs(x - y); j = int(d.argmax()); ff = fund(im, t_s)
    ok = d.max() <= 1e-4 and abs(fp - ff) < 1e-12
    vsego += 1; sovp += ok
    rep.append('%s,%s,%.2e,%d,%s,%d,%s/%s,%d,%s' % (im, dt.datetime.fromtimestamp(t_s, dt.timezone.utc).strftime('%Y-%m-%d %H:%M'), d.max(), j,
               ','.join('%.2e' % d[a:b].max() for _, a, b in bloki), int(x[1511]), fp, ff, dan[6], 'совпало' if ok else 'РАСХОДИТСЯ'))
    if not ok:
        for jj in np.argsort(-d)[:8]: rep.append('   число %d: программа %.6f, пересчёт %.6f' % (jj, x[jj], y[jj]))
    print(rep[-1] if ok else '\n'.join(rep[-9:]), flush=True)
print('кусок: совпало %d из %d' % (sovp, vsego))
open(OUT, 'a' if A > 0 else 'w', encoding='utf-8').write('\n'.join(rep) + '\n')
