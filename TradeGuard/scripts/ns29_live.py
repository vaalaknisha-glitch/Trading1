"""НС-29 live service (owner 27.11.2026 02:14 PC, thread «Запустить НС-29 в пульте на бумаге и реале»).

The step-96/97 neural net of thread «Найти идеальные быстрые сделки»: 5 starts (seeds 96/7/11/23/42) of the TabM ensemble +
candle encoder, trained on 2025 + 2026 up to 30.10.2026 (E:\\VivaBook\\research\\nejroset_samo\\y97s*\\net_2026-11.pt,
the November copy of НС-29). Every 15 minutes, for its 30 coins, this service builds the same 25 checklist numbers and the
same 4 x 32 candles the net learned on (feat97.py / prep97.py, only closed bars), runs the 5 nets (the mean over the 16
members x 5 starts, x 3 = the expected % of the price after the 0.14 % fee for each of the 18 actions), takes the best
action and writes it to <dir>\\signals.json. A signal = the best action's estimate above the top-3 % threshold of the nets'
own validation (live29\\norm.npz, the 97th percentile of the 16 validation days before November: 3.51 %).

The 18 actions: side long / short x stop 1 / 2 / 3 ATR(1h, capped at 9 % of the price) x exit E1 (all at the take 2 stops) /
E2 (half at 1 stop, BE, rest 3 stops) / E3 (half at 1 stop, BE, rest by time 24 h); every trade ends after 48 h.
The bot (backend/vivaly/ns29.py) trades only E1 (99.8 % of НС-29's top-3 % trades in Apr–Nov 2026); a best action
E2 / E3 is written but not traded, on paper and real alike.

Data: Binance USDT-M klines over REST (15m / 1h / 4h: the last 1000 bars once, then the last 99 bars every cycle = weight 1
a request; 1d: the whole history from the first day of the research archive, once per UTC day). Runs at below normal
priority on the CPU (30 rows, the GPU stays free for the research). The lock file service.lock is touched every 30 s.

  python ns29_live.py service            # the loop (the bot starts it when its lock is stale)
  python ns29_live.py once               # one cycle now, printed
  python ns29_live.py check              # parity: the live code on the research's own last test points (ref.npz)
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import urllib.request

import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings('ignore')
VERSION = 'ns29-1'
RESEARCH = os.environ.get('NS29_RESEARCH', r'E:\VivaBook\research\nejroset_samo')
OUT = os.environ.get('NS29_DIR', r'E:\VivaBook\ns29')
SEEDS = (96, 7, 11, 23, 42)
S = 'BTC ETH SOL XRP DOGE BNB ADA LINK AVAX SUI LTC BCH DOT TRX NEAR APT ARB OP WLD FIL TON UNI AAVE ENA 1000PEPE WIF ETC HBAR SEI TIA'.split()
NSEQ = 32
TFS = {'15m': '15min', '1h': '1h', '4h': '4h', '1d': '1D'}
API = {'15m': '15m', '1h': '1h', '4h': '4h', '1d': '1d'}
ACT = [(sd, k, e) for sd in (1, -1) for k in (1, 2, 3) for e in (1, 2, 3)]
FAPI = 'https://fapi.binance.com/fapi/v1/klines'
CYCLE_DELAY_S = 20        # the 15-minute bar is closed and on Binance a few seconds after the boundary


# ---------------------------------------------------------------------- data
def http(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read())
        except Exception as exc:
            code = getattr(exc, 'code', None)
            if code in (418, 429):
                time.sleep(int((getattr(exc, 'headers', None) or {}).get('Retry-After') or 60))
            elif i == tries - 1:
                raise
            else:
                time.sleep(2 + 3 * i)


def klines(sym, tf, limit, end_ms=None, start_ms=None):
    u = f'{FAPI}?symbol={sym}USDT&interval={API[tf]}&limit={limit}'
    if end_ms is not None:
        u += f'&endTime={int(end_ms)}'
    if start_ms is not None:
        u += f'&startTime={int(start_ms)}'
    return http(u)


def frame(rows):
    """Binance kline rows -> the research bar frame (o, h, l, c, qv, tbb, v) indexed by the bar's open time."""
    if not rows:
        return pd.DataFrame(columns=['o', 'h', 'l', 'c', 'qv', 'tbb', 'v'])
    a = np.array([[float(r[i]) for i in (1, 2, 3, 4, 7, 9, 5)] for r in rows])
    d = pd.DataFrame(a, index=pd.to_datetime(np.array([int(r[0]) for r in rows]) // 1000, unit='s'),
                     columns=['o', 'h', 'l', 'c', 'qv', 'tbb', 'v'])
    return d[~d.index.duplicated(keep='last')].sort_index()


M1_START_MS = int(pd.Timestamp('2026-06-01').value // 10**6)


def archive_days():
    """feat97.daily_hist: the research's daily bars = the Binance archive months it downloaded (ext97/d1, with the months the
    archive lacks left out) before its minute history starts (01.06.2026), then the days built from the minutes. days_listed
    and the all-time high count on exactly these rows, so the live service takes the same archive rows from the PC and the
    days from 01.06.2026 on from Binance."""
    out = {}
    for s in S:
        f = sorted(glob.glob(os.path.join(RESEARCH, 'ext97', 'd1', f'{s}_*.npy')))
        if f:
            x = np.concatenate([np.load(q) for q in f])
            a = pd.DataFrame(x[:, 1:6], index=pd.to_datetime((x[:, 0] // 1000).astype(np.int64), unit='ms'),
                             columns=['o', 'h', 'l', 'c', 'qv'])
            a['tbb'] = 0.5
            a['v'] = 1.0
            a = a[~a.index.duplicated()].sort_index()
            out[s] = a[a.index < pd.Timestamp(M1_START_MS, unit='ms')]
    return out


class Bars:
    """Bars of every coin and TF, kept in memory and topped up each cycle (the open bar is always re-read)."""

    def __init__(self):
        self.b = {}
        self.day_read = {}
        self.arch = archive_days()

    def daily(self, s, end_ms=None):
        t0 = M1_START_MS if s in self.arch else 0
        rows = []
        while True:
            k = klines(s, '1d', 1500, start_ms=t0, end_ms=end_ms)
            if not k:
                break
            rows += k
            t0 = int(k[-1][0]) + 86400000
            if len(k) < 1500:
                break
        b = frame(rows)
        a = self.arch.get(s)
        if a is not None and len(b):
            b = pd.concat([a[a.index < b.index[0]], b])
        return b[~b.index.duplicated()].sort_index()

    def update(self, s, end_ms=None):
        if end_ms is not None:      # the parity check: everything up to end_ms in one go
            for tf in ('15m', '1h', '4h'):
                self.b[(s, tf)] = frame(klines(s, tf, 1000, end_ms=end_ms))
            self.b[(s, '1d')] = self.daily(s, end_ms)
            return
        for tf in ('15m', '1h', '4h'):
            old = self.b.get((s, tf))
            new = frame(klines(s, tf, 1000 if old is None or len(old) < 900 else 99))
            b = new if old is None else pd.concat([old[old.index < new.index[0]], new]) if len(new) else old
            self.b[(s, tf)] = b.iloc[-1200:]
            time.sleep(0.05)
        day = time.strftime('%Y-%m-%d', time.gmtime())
        if self.day_read.get(s) != day or (s, '1d') not in self.b:
            self.b[(s, '1d')] = self.daily(s)
            self.day_read[s] = day


# ---------------------------------------------------------------------- the research's features (feat97.py, kept groups)
def atr(b, n=14):
    pc = b.c.shift(1)
    tr = np.maximum(b.h - b.l, np.maximum((b.h - pc).abs(), (b.l - pc).abs()))
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def asof_idx(bar_index, rule, t):
    close = bar_index + pd.Timedelta(rule)
    return np.searchsorted(close.values, t.values, side='right') - 1


def coin_feats(bars, t):
    """feat97.build for decision times t (DatetimeIndex) from the bar frames {tf: frame}: the 25 kept columns (+ the two the
    market columns need) and Q (len(t), 128, 5). Line for line the research code, restricted to the kept groups."""
    out, seqs = {}, []
    for nm, rule in TFS.items():
        b = bars[nm]
        A = atr(b)
        c = b.c
        ix = asof_idx(b.index, rule, t)
        out[nm + '_atr_pct'] = (A / c * 100).values[ix]
        e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
        out[nm + '_ema50'] = ((c - e50) / A).values[ix]
        la = np.log(1 + A / c).values
        vq = np.log(b.qv / b.qv.rolling(100, min_periods=20).mean()).values
        W = np.stack([np.clip(ix - NSEQ + 1 + j, 0, None) for j in range(NSEQ)], 1)
        cv = c.values
        cc = cv[ix][:, None]
        L = la[ix][:, None]
        o = np.log(b.o.values[W] / cc) / L
        h = np.log(b.h.values[W] / cc) / L
        lo = np.log(b.l.values[W] / cc) / L
        cl = np.log(cv[W] / cc) / L
        seqs.append(np.stack([o, h, lo, cl, vq[W]], 2))
        if nm == '1h':
            A1h = A.values[ix]
            b1h, ix1h = b, ix
        if nm == '1d':
            bd, ixd = b, ix
        if nm == '15m':
            b15, ix15 = b, ix
    # the close of the last closed minute before t = the close of the last closed 15-minute bar
    price = b15.c.values[ix15]
    athv = bd.h.cummax().values[ixd]
    out['hist_dd'] = np.log(price / athv)
    out['days_listed'] = np.log1p(ixd + 1)
    for D, n in ((7, 168), (30, 720)):
        ahi = b1h.h.rolling(n).apply(np.argmax, raw=True).values[ix1h]
        alo = b1h.l.rolling(n).apply(np.argmin, raw=True).values[ix1h]
        out['fib%d_dir' % D] = np.sign(ahi - alo)
    H, Lw = b1h.h.values, b1h.l.values
    n = len(H)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    for i in range(6, n - 6):
        ph[i] = H[i] == H[i - 6:i + 7].max()
        pl[i] = Lw[i] == Lw[i - 6:i + 7].min()
    cnt_h = np.zeros(len(t)); cnt_l = np.zeros(len(t)); up_d = np.full(len(t), 50.); dn_d = np.full(len(t), 50.)
    for k in range(len(t)):
        j = ix1h[k]; lo_ = max(0, j - 720); a = A1h[k]; p = price[k]
        hh = H[lo_:j - 5][ph[lo_:j - 5]]; ll = Lw[lo_:j - 5][pl[lo_:j - 5]]
        cnt_h[k] = (np.abs(hh - p) < 0.5 * a).sum(); cnt_l[k] = (np.abs(ll - p) < 0.5 * a).sum()
        lv = np.r_[hh, ll]; ab = lv[lv > p]; be = lv[lv < p]
        if len(ab):
            up_d[k] = min(50, (ab.min() - p) / a)
        if len(be):
            dn_d[k] = min(50, (p - be.max()) / a)
    out['lvl_hi_cnt'], out['lvl_lo_cnt'], out['lvl_up_dist'], out['lvl_dn_dist'] = cnt_h, cnt_l, up_d, dn_d
    U = 10 ** np.floor(np.log10(price) - 1)
    out['round_U'] = np.abs(price - np.round(price / U) * U) / A1h
    out['round_5U'] = np.abs(price - np.round(price / (5 * U)) * 5 * U) / A1h
    tp = ((b1h.h + b1h.l + b1h.c) / 3).values; qv = b1h.qv.values
    for D, nn_ in ((7, 168), (30, 720)):
        poc = np.zeros(len(t)); dens = np.zeros(len(t))
        for k in range(len(t)):
            j = ix1h[k]; s0 = max(0, j - nn_ + 1); x = tp[s0:j + 1]; w = qv[s0:j + 1]
            edges = np.linspace(x.min(), x.max() + 1e-12, 41); hcnt, _ = np.histogram(x, edges, weights=w)
            poc[k] = (edges[hcnt.argmax()] + edges[hcnt.argmax() + 1]) / 2
            bi = np.clip(np.searchsorted(edges, price[k]) - 1, 0, 39); dens[k] = hcnt[bi] / (hcnt.max() + 1e-12)
        out['poc%d_dist' % D] = (price - poc) / A1h; out['vp%d_dens' % D] = dens
    out['day_range14'] = ((bd.h - bd.l) / bd.c).rolling(14).mean().values[ixd] * 100
    tt = t.hour + t.minute / 60
    out['hour_sin'] = np.sin(2 * np.pi * tt / 24); out['hour_cos'] = np.cos(2 * np.pi * tt / 24); out['wday'] = t.weekday.values / 6
    X = {k: np.asarray(v, np.float32) for k, v in out.items()}
    Q = np.concatenate(seqs, 1).astype(np.float16)
    return X, Q, price, A1h


def market(feats):
    """prep97: the market columns over ALL 30 coins at the same moment (BTC's 4h EMA50, the share of coins above their 1h
    EMA50, the coin's 14-day range against the median coin)."""
    syms = [s for s in S if s in feats]
    btc = feats['BTC'][0]['4h_ema50'] if 'BTC' in feats else None
    above = np.nanmean(np.stack([(feats[s][0]['1h_ema50'] > 0).astype(float) for s in syms]), 0)
    med = np.nanmedian(np.stack([feats[s][0]['day_range14'] for s in syms]), 0)
    for s in syms:
        X = feats[s][0]
        X['btc_4h_ema50'] = btc
        X['mkt_above_ema50_1h'] = above.astype(np.float32)
        X['coin_vol_rel'] = (X['day_range14'] / med).astype(np.float32)


# ---------------------------------------------------------------------- the net (train_v97.py classes, inference only)
class TabM(nn.Module):
    def __init__(s, din, h, k, nl=3, p=0.2):
        super().__init__(); s.k = k; s.L = nn.ModuleList(); s.r = nn.ParameterList(); s.sv = nn.ParameterList(); s.b = nn.ParameterList(); d = din
        for _ in range(nl):
            s.L.append(nn.Linear(d, h, bias=False)); s.r.append(nn.Parameter(1 + 0.1 * torch.randn(k, d))); s.sv.append(nn.Parameter(1 + 0.1 * torch.randn(k, h))); s.b.append(nn.Parameter(torch.zeros(k, h))); d = h
        s.drop = nn.Dropout(p)

    def forward(s, x):
        x = x.unsqueeze(1).expand(-1, s.k, -1)
        for L, r, sv, b in zip(s.L, s.r, s.sv, s.b):
            x = s.drop(F.relu(L(x * r) * sv + b))
        return x


class SeqEnc(nn.Module):
    def __init__(s, d=64, ntf=4, nb=32, pl=4):
        super().__init__(); s.ntf, s.nb, s.pl = ntf, nb, pl; s.emb = nn.Linear(5 * pl, d); s.pos = nn.Parameter(0.02 * torch.randn(ntf * nb // pl, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True), 2); s.out = nn.Linear(d * ntf, 128)

    def forward(s, q):
        B = q.shape[0]; z = s.emb(q.reshape(B, s.ntf * s.nb // s.pl, s.pl * 5)) + s.pos; z = s.enc(z)
        z = z.reshape(B, s.ntf, s.nb // s.pl, -1).mean(2).reshape(B, -1); return F.relu(s.out(z))


class Net(nn.Module):
    def __init__(s, din, k=16):
        super().__init__(); s.tab = TabM(din, 256, k); s.seq = SeqEnc(); s.head = nn.Linear(256 + 128, 18); s.k = k

    def forward(s, x, q):
        h = s.tab(x)
        h = torch.cat([h, s.seq(q).unsqueeze(1).expand(-1, s.k, -1)], 2)
        return s.head(h)


class Model:
    def __init__(self):
        z = np.load(os.path.join(RESEARCH, 'live29', 'norm.npz'), allow_pickle=True)
        self.kept = [str(c) for c in z['kept']]
        self.mu, self.sd, self.thr = z['mu'], z['sd'], float(z['thr'])
        self.nets = []
        for sd in SEEDS:
            n = Net(len(self.kept))
            n.load_state_dict(torch.load(os.path.join(RESEARCH, f'y97s{sd}', 'net_2026-11.pt'), map_location='cpu'))
            n.eval()
            self.nets.append(n)

    @torch.no_grad()
    def predict(self, X, Q):
        """X (B, 25) raw, Q (B, 128, 5) raw -> (B, 18) expected % after the fee (the 5-start ensemble mean, x 3)."""
        x = np.clip(np.nan_to_num(X.astype(np.float32), nan=0, posinf=0, neginf=0), -1000, 1000)
        x = np.clip((x - self.mu) / self.sd, -5, 5).astype(np.float32).astype(np.float16).astype(np.float32)
        q = np.clip(np.nan_to_num(Q.astype(np.float32), nan=0, posinf=0, neginf=0) / 5, -4, 4).astype(np.float16).astype(np.float32)
        xt, qt = torch.tensor(x), torch.tensor(q)
        out = []
        for n in self.nets:
            with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
                out.append(n(xt, qt).float().mean(1).numpy())
        return np.mean(out, 0) * 3


# ---------------------------------------------------------------------- one cycle
def build(bars_by_sym, t):
    feats, errors = {}, {}
    for s, bars in bars_by_sym.items():
        try:
            feats[s] = coin_feats(bars, t)
        except Exception as exc:
            errors[s] = f'{type(exc).__name__}: {str(exc)[:120]}'
    market(feats)
    return feats, errors


def cycle(model, B, T, end_ms=None):
    """Signals for the decision time T (a 15-minute boundary, pandas Timestamp UTC-naive)."""
    t0 = time.time()
    t = pd.DatetimeIndex([T])
    errors = {}
    for s in S:
        try:
            B.update(s, end_ms)
        except Exception as exc:
            errors[s] = f'данные: {type(exc).__name__}: {str(exc)[:100]}'
    have = {s: {tf: B.b[(s, tf)] for tf in TFS} for s in S if s not in errors and all((s, tf) in B.b for tf in TFS)}
    feats, err2 = build(have, t)
    errors.update(err2)
    syms = [s for s in S if s in feats]
    X = np.stack([np.array([feats[s][0][c][0] for c in model.kept], np.float32) for s in syms])
    Q = np.stack([feats[s][1][0] for s in syms])
    P = model.predict(X, Q)
    rows = []
    for i, s in enumerate(syms):
        a = int(P[i].argmax()); sd, k, e = ACT[a]
        price, a1h = float(feats[s][2][0]), float(feats[s][3][0])
        R = min(k * a1h, 0.09 * price)
        rows.append(dict(sym=s + 'USDT', coin=s, act=a, side=sd, k=k, exit=e, bv=round(float(P[i, a]), 4),
                         passed=bool(P[i, a] > model.thr), price=price, atr1h=a1h, stop_pct=round(R / price * 100, 4),
                         take_pct=round(2 * R / price * 100, 4), pred=[round(float(v), 3) for v in P[i]]))
    T_s = int(T.value // 10**9)
    return dict(T=T_s, made=time.time(), version=VERSION, model='НС-29 (y97s96/7/11/23/42, ноябрь)', thr=model.thr,
                coins=len(syms), syms=[s + 'USDT' for s in S], rows=rows, errors={k + 'USDT': v for k, v in errors.items()},
                signals=sum(r['passed'] for r in rows), sec=round(time.time() - t0, 1))


def write(sig):
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, 'signals.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(sig, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(OUT, 'signals.json'))
    with open(os.path.join(OUT, 'history.jsonl'), 'a', encoding='utf-8') as f:     # every cycle, for the viewer / formula
        f.write(json.dumps(dict(sig, rows=[{k: v for k, v in r.items() if k != 'pred'} for r in sig['rows']]), ensure_ascii=False) + '\n')


def touch():
    p = os.path.join(OUT, 'service.lock')
    with open(p, 'w') as f:
        f.write(str(os.getpid()))


def service():
    os.makedirs(OUT, exist_ok=True)
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    torch.set_num_threads(2)
    model, B = Model(), Bars()
    done = None
    last_touch = 0
    print(time.strftime('%Y-%m-%d %H:%M:%S'), 'НС-29 service start, thr', model.thr, flush=True)
    while True:
        now = time.time()
        if now - last_touch >= 30:
            touch(); last_touch = now
        T = pd.Timestamp(int(now // 900 * 900), unit='s')
        if T != done and now - T.value / 1e9 >= CYCLE_DELAY_S:
            try:
                sig = cycle(model, B, T)
                write(sig)
                print(time.strftime('%H:%M:%S'), T, 'signals', sig['signals'], 'errors', len(sig['errors']), sig['sec'], 's', flush=True)
            except Exception as exc:
                print(time.strftime('%H:%M:%S'), 'cycle failed', type(exc).__name__, exc, flush=True)
            done = T
        time.sleep(2)


def check():
    """Parity: the live code on the research's own points (live29/ref.npz: X raw of all 139 columns, Q, the ensemble's pt),
    with the bars read from Binance up to each point."""
    z = np.load(os.path.join(RESEARCH, 'live29', 'ref.npz'), allow_pickle=True)
    nz = np.load(os.path.join(RESEARCH, 'live29', 'norm.npz'), allow_pickle=True)
    cols, keep, Sres = [str(c) for c in nz['cols']], list(nz['keep']), [str(s) for s in nz['S']]
    model = Model()
    rep = {}
    for T in np.unique(z['T']):
        Ts = pd.Timestamp(int(T), unit='s')
        B = Bars()
        sig = cycle(model, B, Ts, end_ms=int(T) * 1000 - 1)
        m = z['T'] == T
        bad, dp = [], []
        for r in sig['rows']:
            j = np.where(m & (z['sym'] == Sres.index(r['coin'])))[0]
            if not len(j):
                continue
            j = j[0]
            xr = z['X'][j][keep]
            feats = {c: v for c, v in zip(model.kept, xr)}
            # recompute this coin's live X for the comparison
            dp.append(float(np.abs(np.array(r['pred']) - z['pt'][j]).max()))
            if r['act'] != int(z['pt'][j].argmax()):
                bad.append(r['coin'])
        # feature-level diff
        have = {s: {tf: B.b[(s, tf)] for tf in TFS} for s in S}
        feats, _ = build(have, pd.DatetimeIndex([Ts]))
        diffs, per_coin = {}, {}
        for s in S:
            j = np.where(m & (z['sym'] == Sres.index(s)))[0]
            if len(j):
                xr = np.array([feats[s][0][c][0] for c in model.kept], np.float64)
                xx = z['X'][j[0]][[cols.index(c) for c in model.kept]].astype(np.float64)
                dd = np.abs(np.nan_to_num(xr) - np.nan_to_num(xx)) / model.sd
                per_coin[s] = dict(max_std=round(float(dd.max()), 4), worst=model.kept[int(dd.argmax())])
        for c in model.kept:
            a = np.array([feats[s][0][c][0] for s in S if Sres.index(s) in set(z['sym'][m])])
            b = np.array([z['X'][np.where(m & (z['sym'] == Sres.index(s)))[0][0]][cols.index(c)] for s in S if Sres.index(s) in set(z['sym'][m])])
            diffs[c] = round(float(np.nanmax(np.abs(a - b))), 5)
        qd = []
        for s in S:
            j = np.where(m & (z['sym'] == Sres.index(s)))[0]
            if len(j):
                qd.append(float(np.nanmax(np.abs(feats[s][1][0].astype(np.float32) - z['Q'][j[0]].astype(np.float32)))))
        rep[str(Ts)] = dict(per_coin=per_coin, pred_diff={r['coin']: round(float(np.abs(np.array(r['pred']) - z['pt'][np.where(m & (z['sym'] == Sres.index(r['coin'])))[0][0]]).max()), 3) for r in sig['rows']},
                            max_pred_diff=round(max(dp), 4) if dp else None, other_action=bad, feature_max_abs_diff=diffs,
                            q_max_abs_diff=round(max(qd), 4) if qd else None, signals=sig['signals'],
                            passed=[r['coin'] for r in sig['rows'] if r['passed']])
        print(json.dumps({str(Ts): rep[str(Ts)]}, ensure_ascii=False, indent=1), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, 'parity.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'once'
    if cmd == 'service':
        service()
    elif cmd == 'check':
        check()
    else:
        sig = cycle(Model(), Bars(), pd.Timestamp(int(time.time() // 900 * 900), unit='s'))
        write(sig)
        print(json.dumps({k: v for k, v in sig.items() if k != 'rows'}, ensure_ascii=False))
        for r in sorted(sig['rows'], key=lambda r: -r['bv'])[:8]:
            print(r['coin'], r['side'], r['k'], r['exit'], r['bv'], r['passed'])
