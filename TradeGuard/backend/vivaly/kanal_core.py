"""Owner 21.11.2026 (thread «Разработать стратегию канала»): the research code of «Канал: модель 20 %» (cloud kan/kanal16.py +
kanal5.py, channel v14 base), kept verbatim where it decides, so the bot draws the same channels and the same limits.

A channel (find2): a sloping line through >= 2 swing tails of one side and a parallel line through the farthest swing of the
other side, touches alternating border to border; width 0.5-4 daily ranges on 15m (1-8 on 1h). Each line is then shifted to
the offset with the most separate touches (fit). Inside the channel a limit stands for the next bar ON the fitted line when
price closed at least 0.25 W away from it; stop behind the line (deepest tail + 0.03 W, at least STMIN W, at most 0.35 W); the
first take = the nearest of the round numbers / the middle / 0.9 W, at least 0.12 W from the entry (ladder).

Owner 21.11 15:14 PC: on paper and real even though the strict 1-minute check found no edge (2025 -1.9, 2026 -1.2 USDT a trade
at 100 x 10x): «все равно поставь». The training labels here are strict: in the fill bar only the stop counts.
"""
from __future__ import annotations

import math
import numpy as np

W = 3                 # pivot half-width (bars)
LB = 360              # lookback of the anchor tails (bars)
STMIN = 0.18          # owner 21.11 v14: the stop at least 0.18 W behind the line
COST = 0.15
BASE = ['mv', 'dep', 'ln', 'wp', 'wa', 'nopp', 'bars_t', 'touch', 'slope', 'pos8', 'bigc', 'counter', 'long', 'stop_W',
        'stop_pct', 'tg1_pct']
MAJORS = frozenset(['BTC', 'ETH', 'SOL', 'XRP', 'BNB', 'DOGE', 'ADA', 'LINK', 'AVAX', 'LTC', 'BCH', 'TRX', 'DOT', 'SUI', 'HYPE'])


def wlim(tf):
    return (1.0, 8.0) if tf == 3600 else (0.5, 4.0)


def bars(B, tf):
    """5-minute rows (t, o, h, l, c, v) -> bars of tf seconds: T, O, H, L, C, V (as research kanal5.bars)."""
    t = B[:, 0].astype(np.int64)
    g = t // tf
    u, i = np.unique(g, return_index=True)
    O = B[i, 1]
    H = np.maximum.reduceat(B[:, 2], i)
    L = np.minimum.reduceat(B[:, 3], i)
    C = B[np.r_[i[1:] - 1, len(B) - 1], 4]
    V = np.add.reduceat(B[:, 5] * B[:, 4], i)
    return u * tf, O, H, L, C, V


def daily_ad(T, H, L, C):
    g = (T // 86400).astype(np.int64)
    u, i = np.unique(g, return_index=True)
    dh = np.maximum.reduceat(H, i)
    dl = np.minimum.reduceat(L, i)
    dc = C[np.r_[i[1:] - 1, len(C) - 1]]
    tr = np.maximum(dh - dl, np.maximum(abs(dh - np.r_[dc[0], dc[:-1]]), abs(dl - np.r_[dc[0], dc[:-1]])))
    atr = np.full(len(u), np.nan)
    for k in range(14, len(u)):
        atr[k] = tr[k - 14:k].mean()
    return atr[np.searchsorted(u, g)]


def piv(H, L):
    n = len(H)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    if n < 2 * W + 1:
        return np.where(ph)[0], np.where(pl)[0]
    from numpy.lib.stride_tricks import sliding_window_view as sw
    mh = sw(H, 2 * W + 1).max(1)
    ml = sw(L, 2 * W + 1).min(1)
    ph[W:n - W] = H[W:n - W] == mh
    pl[W:n - W] = L[W:n - W] == ml
    return np.where(ph)[0], np.where(pl)[0]


def lv(ch, k):
    return ch['v0'] + ch['s'] * (k - ch['i'])


def rlev(p):
    return 10 ** (math.floor(math.log10(p)) - 1)


def ladder(e, sd, cands, w, maxd):
    """sorted unique targets in direction sd, at least 0.12 W away, within maxd"""
    c = sorted(set(float(x) for x in cands if 0.12 * w <= sd * (x - e) <= maxd), key=lambda x: sd * (x - e))
    out = []
    for x in c:
        if not out or sd * (x - out[-1]) >= 0.1 * w:
            out.append(x)
    return out[:3]


def find2(n, H, L, C, PH, PL, a, up, tf):
    WMIN, WMAX = wlim(tf)
    P = PL if up == 1 else PH
    P = P[(P + W <= n) & (P >= n - LB)]
    if len(P) < 2:
        return None
    A = L if up == 1 else H
    Bx = H if up == 1 else L
    Q = PH if up == 1 else PL
    best = None
    cand = P[-8:]
    for x in range(len(cand) - 1):
        for y in range(len(cand) - 1, x, -1):
            i, j = cand[x], cand[y]
            if j - i < 6 or n - i < 24:
                continue
            s = (A[j] - A[i]) / (j - i)
            k = np.arange(i, n + 1)
            ln = A[i] + s * (k - i)
            off = (Bx[i:n + 1] - ln) * up
            w = off.max()
            if not (WMIN * a <= w <= WMAX * a):
                continue
            if up * s * (n - i) < 0.5 * w:
                continue                     # a real slope over the channel
            tol = 0.12 * w
            if up == 1:
                if (L[i:n + 1] < ln - tol).any() or (C[i:n] < ln[:-1]).sum() > 1:
                    continue
            else:
                if (H[i:n + 1] > ln + tol).any() or (C[i:n] > ln[:-1]).sum() > 1:
                    continue
            pa = P[P >= i]
            ta = [p for p in pa if abs(A[p] - (A[i] + s * (p - i))) <= tol]
            qb = Q[(Q >= i) & (Q + W <= n)]
            tb = [q for q in qb if abs((Bx[q] - (A[i] + s * (q - i))) * up - w) <= tol]
            if len(ta) < 2 or len(tb) < 1:
                continue
            ev = sorted([(p, 0) for p in ta] + [(q, 1) for q in tb])
            seq = [ev[0][1]]
            for _, z in ev[1:]:
                if z != seq[-1]:
                    seq.append(z)
            if len(seq) < 2:
                continue                     # border to border at least A-B-A
            sc = len(seq) * 10 + len(ev)
            if best is None or sc > best['sc']:
                best = dict(i=int(i), s=float(s), v0=float(A[i]), w=float(w), up=up, sc=sc, nt=len(ta), no=len(tb), sw=len(seq))
    return best


def fit(ch, n, sd, H, L, C):
    """line parallel to the border through the most touches; touches = separate bounces (price leaves >=0.5 W between)"""
    i = ch['i']
    k = np.arange(i, n + 1)
    w = ch['w']
    up = ch['up']
    base = ch['v0'] + ch['s'] * (k - i)
    if (sd == 1) != (up == 1):
        base = base + (w if up == 1 else -w)
    x = (L[i:n + 1] if sd == 1 else H[i:n + 1]) - base
    far = (H[i:n + 1] if sd == 1 else L[i:n + 1]) - base
    cl = C[i:n + 1] - base
    tol = 0.05 * w
    best = None
    for c in np.linspace(-0.3 * w, 0.3 * w, 25):
        if int(np.sum(sd * (cl - c) < -0.03 * w)) > 2:
            continue
        tz = []
        armed = True
        for z in range(len(x)):
            if sd * (far[z] - c) >= 0.5 * w:
                armed = True
            if armed and abs(x[z] - c) <= tol:
                tz.append(z)
                armed = False
        pr = float(max(0.0, np.max(-sd * (x - c))))      # deepest tail beyond the fitted line
        sc = (len(tz), -abs(c))
        if best is None or sc > best[0]:
            best = (sc, float(c), tz, pr)
    if best is None:
        return None
    return dict(c=best[1], tz=[int(i + z) for z in best[2]], pr=best[3])


class Scan:
    """The channels of one coin on one timeframe, bar by bar (research kanal16.run, the inside entries in_t*). The state
    (the current channel per direction) is reset at every pivot bar, so a replay of the last few hundred bars reproduces it."""

    def __init__(self, tf):
        self.tf = tf
        self.cur = {1: None, -1: None}

    def step(self, T, O, H, L, C, n, ad, isP):
        """Bar n closed: the limits for bar n+1 (list of dicts). T..C: the bars up to at least n; ad: daily_ad of them;
        isP: pivot-confirmed flags (index = bar)."""
        out = []
        a = ad[n]
        if not a == a:
            return out
        for up in (1, -1):
            ch = self.cur[up]
            if ch is not None:
                lo = lv(ch, n) if up == 1 else lv(ch, n) - ch['w']
                hi = lo + ch['w']
                w = ch['w']
                if C[n] < lo - 0.35 * w or C[n] > hi + 0.35 * w:
                    self.cur[up] = None
            if self.cur[up] is None or isP[n]:
                self.cur[up] = find2(n, H, L, C, self.PH, self.PL, a, up, self.tf)
            ch = self.cur[up]
            if ch is None:
                continue
            w = ch['w']
            fl = fit(ch, n, 1, H, L, C)
            fu = fit(ch, n, -1, H, L, C)
            if fl is None or fu is None:
                continue
            base = lambda kk: (lv(ch, kk) if up == 1 else lv(ch, kk) - w)
            lo0 = base(n) + fl['c']
            hi0 = (lv(ch, n) + (w if up == 1 else 0)) + fu['c']
            lo1 = lo0 + ch['s']
            hi1 = hi0 + ch['s']
            W2 = hi0 - lo0
            if W2 < 0.5 * w:
                continue
            nl, nu = len(fl['tz']), len(fu['tz'])
            if nl < 1 or nu < 1:
                continue
            mid1 = (lo1 + hi1) / 2
            slope = 1 if ch['s'] > 0 else -1
            k8 = np.arange(n - 8, n + 1)
            pos8 = float(((C[n - 8:n + 1] - (base(k8) + fl['c'])) / W2).mean())
            bigc = float((H[ch['i']:n + 1] - L[ch['i']:n + 1]).max() / W2)
            stpct = float(abs(ch['s']) * 96 / C[n] * 100)
            if C[n] > hi0 + 0.1 * W2 or C[n] < lo0 - 0.1 * W2:
                self.cur[up] = None
                continue
            for sd, lim, f, nn in ((1, lo1, fl, nl), (-1, hi1, fu, nu)):
                if sd * (C[n] - lim) < 0.25 * W2:
                    continue
                tk = min(nn + 1, 5)
                kind = 'in_t%d_%s' % (tk, 'slope' if sd == slope else 'counter')
                st = lim - sd * min(max(f['pr'] + 0.03 * W2, STMIN * W2), 0.35 * W2)
                la = f['tz'][-1] if f['tz'] else ch['i']
                dep = float(np.max(sd * ((H if sd == 1 else L)[la:n + 1] - (base(np.arange(la, n + 1)) + (f['c'] if sd == 1 else w + f['c']))))) / W2
                out.append(dict(kind=kind, sd=sd, lim=float(lim), st=float(st), W2=float(W2), w=float(w), mid1=float(mid1), n=int(n),
                                tn=int(T[n]) + self.tf, up=up, a=float(a), lo1=float(lo1), hi1=float(hi1),
                                f=dict(dep=dep, ln=int(n - ch['i']), wp=float(W2 / C[n] * 100), wa=float(W2 / a),
                                       nopp=(nu if sd == 1 else nl), bars_t=int(n - la), touch=nn + 1, slope=stpct, pos8=pos8,
                                       bigc=bigc, counter=0 if sd == slope else 1, long=1 if sd == 1 else 0)))
        return out

    def prepare(self, H, L):
        """Pivots of the bars (call after the bars changed, before step)."""
        self.PH, self.PL = piv(H, L)
        isP = np.zeros(len(H) + W + 1, bool)
        isP[self.PH + W] = True
        isP[self.PL + W] = True
        return isP


def ladder_targets(o, e):
    sd, lim, W2 = o['sd'], o['lim'], o['W2']
    r = rlev(e)
    rn = [round(e / r) * r + sd * r * z for z in range(0, 4)]
    return ladder(e, sd, rn + [o['mid1'], lim + sd * 0.9 * W2], W2, 0.9 * W2 + abs(e - lim))


def sim3_exit(h5, l5, c5, j, sd, e, st, tg, hold=288):
    """Research sim3 (ladder with break-even), only its exit bar: the research keeps a kind busy until then."""
    J = min(len(h5) - 1, j + hold)
    k = 0
    n = len(tg)
    for q in range(j, J + 1):
        if (l5[q] <= st) if sd == 1 else (h5[q] >= st):
            return q
        while k < n and ((h5[q] >= tg[k]) if sd == 1 else (l5[q] <= tg[k])):
            k += 1
            st = e if k == 1 else tg[k - 2]
        if k == n:
            return q
    return J


def take1(o, e):
    """The first take of an order filled at e (research ladder over the round numbers, the middle and 0.9 W)."""
    sd, lim, W2 = o['sd'], o['lim'], o['W2']
    r = rlev(e)
    rn = [round(e / r) * r + sd * r * z for z in range(0, 4)]
    tg = ladder(e, sd, rn + [o['mid1'], lim + sd * 0.9 * W2], W2, 0.9 * W2 + abs(e - lim))
    return tg[0] if tg else None


def features(o, e, tg, open6):
    """The 16 model features of order o filled at e (open6 = the open of the 5-minute bar 6 bars before the fill bar)."""
    sd, W2 = o['sd'], o['W2']
    f = o['f']          # stop_W in units of the raw channel width w, as the research model learned it
    mv = -sd * (e - open6) / W2
    return [mv, f['dep'], f['ln'], f['wp'], f['wa'], f['nopp'], f['bars_t'], f['touch'], f['slope'], f['pos8'], f['bigc'],
            f['counter'], f['long'], abs(o['st'] - e) / o['w'] if o['w'] else np.nan, abs(o['st'] - e) / e * 100, abs(tg - e) / e * 100]


def label(h5, l5, c5, q, sd, e, st, tg, hold=864):
    """Strict outcome (owner 21.11 after the 1-minute check): from the fill bar q, the stop counts in it, the take only from
    the next bar; 3 days. USDT per 100 x 10x after fees (stop 0.1 %, take 0.04 %, time 0.09 %). Returns (u, why, bar)."""
    J = min(len(h5), q + hold)
    hs, ls = h5[q:J], l5[q:J]
    sh = np.flatnonzero(ls <= st) if sd == 1 else np.flatnonzero(hs >= st)
    th = np.flatnonzero(hs >= tg) if sd == 1 else np.flatnonzero(ls <= tg)
    th = th[th >= 1]
    a = sh[0] if len(sh) else 10 ** 9
    b = th[0] if len(th) else 10 ** 9
    if a <= b and a < 10 ** 9:
        return ((st - e) / e * 100 * sd - 0.1) * 10, 'stop', q + a
    if b < 10 ** 9:
        return ((tg - e) / e * 100 * sd - 0.04) * 10, 'take', q + b
    return ((c5[J - 1] - e) / e * 100 * sd - 0.09) * 10, 'time', J - 1


def run_coin(sym, B, tf=900, t0=0, with_label=True):
    """Research replay of one coin (5-minute rows B): every inside fill from t0 with pen >= 0.05 % (the research set), its
    features, its strict label. Used by the trainer and by the tests (bot = research)."""
    t5 = B[:, 0].astype(np.int64)
    o5, h5, l5, c5 = B[:, 1], B[:, 2], B[:, 3], B[:, 4]
    T, O, H, L, C, V = bars(B, tf)
    ad = daily_ad(T, H, L, C)
    sc = Scan(tf)
    isP = sc.prepare(H, L)
    n0 = int(np.searchsorted(T, t0))
    out = []
    busy = {}
    for n in range(max(n0, 60), len(T) - 1):
        tn = T[n] + tf
        j0 = int(np.searchsorted(t5, tn))
        if j0 >= len(t5) - 1:
            break
        j1 = int(np.searchsorted(t5, tn + tf))
        for o in sc.step(T, O, H, L, C, n, ad, isP):
            k = o['kind'] + '_0'
            if busy.get(k, 0) > j0:
                continue
            sd, lim = o['sd'], o['lim']
            hit = np.where(l5[j0:j1] <= lim)[0] if sd == 1 else np.where(h5[j0:j1] >= lim)[0]
            if not len(hit):
                continue
            q = j0 + int(hit[0])
            e = lim if sd * (o5[q] - lim) >= 0 else o5[q]
            tgs = ladder_targets(o, e)
            if not tgs or sd * (e - o['st']) <= 0:
                continue
            tg = tgs[0]
            busy[k] = sim3_exit(h5, l5, c5, q, sd, e, o['st'], tgs)     # research: the kind is busy until its ladder exit
            pen = (e - l5[q]) / e * 100 if sd == 1 else (h5[q] - e) / e * 100
            r = dict(sym=sym, t=int(t5[q]), kind=o['kind'], sd=sd, e=float(e), st=o['st'], tg=float(tg), pen=float(pen),
                     x=features(o, e, tg, o5[max(0, q - 6)]))
            if with_label:
                r['u'], r['why'], qx = label(h5, l5, c5, q, sd, e, o['st'], tg)
                r['tx'] = int(t5[min(qx, len(t5) - 1)]) + 300
            out.append(r)
    return out
