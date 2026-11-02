"""Raw neural network test «Q» (owner 2.11.2026, step A): research only, the bot is not touched.

The network sees raw candles of four timeframes (5m / 1h / 4h / 1d, no indicators) and learns, for LONG and SHORT:
  P = biggest move our way within 4 h (%), C = move against us before that peak (the stop it needed, %),
  T = hours to the peak, Q = (P - cost) / (max(C, 0.2) * sqrt(max(T, 5 min))) - more profit, smaller stop, less time.
Honest check: 12 times train on everything except one month (plus 1 day around it), test on that month: the bot side
= higher predicted Q, stop = 1.2 x predicted C, take = 0.8 x predicted P, timer = 2 x predicted T, minute bars, costs.

Data: the bot's own minute bars data/vivaly/bars and its daily coin lists data/vivaly/universe_history.json (read only).
Output: data/nn_q/report.json, data/nn_q/otchet.txt, predictions data/nn_q/preds/<month>.npz, cache data/nn_q/cache/*.npy. Run: NN-Train.bat.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('NNQ_ROOT') or Path(__file__).resolve().parents[1])
BARS = ROOT / 'data' / 'vivaly' / 'bars'
UNIV = ROOT / 'data' / 'vivaly' / 'universe_history.json'
OUT = ROOT / 'data' / 'nn_q'
CACHE = OUT / 'cache'
DAY = 86400
STEP = int(os.environ.get('NNQ_STEP_MIN', 30))     # a card every 30 minutes per coin of the day's list
HOLD = 240                                         # minutes ahead the target looks
COST = 0.15                                        # % of price per trade: fees + slippage, both sides
WIN = {5: 288, 60: 240, 240: 120, 1440: 30}       # bars per window: 1 day of 5m, 10 days of 1h, 20 of 4h, 30 of 1d
NEED = 30 * 1440                                   # minutes of history before the first card
EPOCHS = int(os.environ.get('NNQ_EPOCHS', 2))
BATCH = 1024
T0 = time.time()


def say(*a):
    m = int(time.time() - T0)
    print(f'[{m // 60:3d}:{m % 60:02d}]', *a, flush=True)


# ---------- data ----------
def load_symbol(sym):
    """1-minute open/high/low/close/quote volume on a full UTC-day grid, gaps filled from the last close."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f'{sym}.npy'
    files = sorted((BARS / sym).glob('????-??-??.npy'))
    if not files:
        return None
    first = int(np.datetime64(files[0].stem, 'D').astype(np.int64))
    last = int(np.datetime64(files[-1].stem, 'D').astype(np.int64))
    if cf.exists() and cf.stat().st_mtime >= max(f.stat().st_mtime for f in files[-3:]):
        a = np.load(cf)
        return first, a
    n = last - first + 1
    a = np.full((n * 1440, 5), np.nan, np.float32)
    for f in files:
        d = int(np.datetime64(f.stem, 'D').astype(np.int64)) - first
        try:
            x = np.load(f)
        except Exception:
            continue
        a[d * 1440:(d + 1) * 1440] = x[:, [0, 1, 2, 3, 5]]
    c = a[:, 3]
    ok = np.isfinite(c) & np.isfinite(a[:, 1]) & np.isfinite(a[:, 2]) & (c > 0)
    idx = np.where(ok, np.arange(len(c)), 0)
    np.maximum.accumulate(idx, out=idx)
    prev = c[idx]
    bad = ~ok
    a[bad, 0] = a[bad, 1] = a[bad, 2] = a[bad, 3] = prev[bad]
    a[bad, 4] = 0
    a[~np.isfinite(a[:, 4]), 4] = 0
    head = ~np.maximum.accumulate(ok)
    a[head] = np.nan
    np.save(cf, a)
    return first, a


def frames(a):
    """5m / 1h / 4h / 1d bars from the minute grid: log open, high, low, close, log1p(quote volume)."""
    out = {}
    for tf in WIN:
        n = len(a) // tf * tf
        b = a[:n].reshape(-1, tf, 5)
        o, h, l, c, v = b[:, 0, 0], np.nanmax(b[:, :, 1], 1), np.nanmin(b[:, :, 2], 1), b[:, -1, 3], np.nansum(b[:, :, 4], 1)
        x = np.stack([np.log(o), np.log(h), np.log(l), np.log(c), np.log1p(v)], 1).astype(np.float32)
        out[tf] = x
    return out


def targets(a, M):
    """P, C, T, Q for LONG and SHORT at decision minutes M (entry = close of minute M-1)."""
    ar = np.arange(HOLD)
    H = a[M[:, None] + ar, 1]
    L = a[M[:, None] + ar, 2]
    e = a[M - 1, 3][:, None]
    res = {}
    for side in ('L', 'S'):
        if side == 'L':
            fav, adv = H / e - 1, 1 - np.minimum.accumulate(L, 1) / e
        else:
            fav, adv = 1 - L / e, np.maximum.accumulate(H, 1) / e - 1
        k = np.argmax(fav, 1)
        r = np.arange(len(M))
        P = fav[r, k] * 100
        C = np.maximum(adv[r, k], 0) * 100
        T = (k + 1) / 60
        Q = (P - COST) / (np.maximum(C, 0.2) * np.sqrt(np.maximum(T, 5 / 60)))
        res[side] = np.stack([Q, P, C, T], 1).astype(np.float32)
    return res['L'], res['S']


def build():
    days = {int(k): set(v) for k, v in json.loads(UNIV.read_text(encoding='utf8'))['days'].items()}
    syms = sorted({s for v in days.values() for s in v})
    syms = [s for s in syms if (BARS / s).exists()]
    X = {tf: [] for tf in WIN}
    off = {tf: 0 for tf in WIN}
    cards, minute = [], []          # per card: symbol no, offsets of the last closed bar per tf, time
    YL, YS = [], []
    keep = {}                       # minute high/low/close for the trade simulation
    for si, s in enumerate(syms):
        got = load_symbol(s)
        if got is None:
            continue
        first, a = got
        n = len(a)
        M = np.arange(NEED, n - HOLD, STEP)
        dnum = first + M // 1440
        ok = np.array([s in days.get(int(d), ()) for d in dnum]) & np.isfinite(a[M - 1, 3])
        ok &= np.isfinite(a[M - NEED, 3])
        M = M[ok]
        fr = frames(a)
        if len(M):
            yl, ys = targets(a, M)
            good = np.isfinite(yl).all(1) & np.isfinite(ys).all(1)
            M, yl, ys = M[good], yl[good], ys[good]
        if len(M):
            row = np.stack([np.full(len(M), len(keep))] + [off[tf] + M // tf - 1 for tf in WIN]
                           + [first * 1440 + M, M], 1).astype(np.int64)
            cards.append(row)
            YL.append(yl)
            YS.append(ys)
            keep[len(keep)] = (s, a[:, 1:4].copy())
        for tf in WIN:
            X[tf].append(fr[tf])
            off[tf] += len(fr[tf])
        if si % 20 == 0:
            say(f'данные: {si + 1}/{len(syms)} монет, карточек {sum(len(c) for c in cards)}')
    X = {tf: np.concatenate(v) for tf, v in X.items()}
    cards = np.concatenate(cards)
    return X, cards, np.concatenate(YL), np.concatenate(YS), keep


# ---------- network ----------
def net(torch):
    nn = torch.nn

    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv1d(5, 32, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU(),
                                   nn.Conv1d(64, 64, 5, stride=2, padding=2), nn.GELU(),
                                   nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.GELU())

        def forward(self, x):
            y = self.c(x)
            return torch.cat([y.mean(2), y.amax(2), y[:, :, -1]], 1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = nn.ModuleList([Branch() for _ in WIN])
            self.h = nn.Sequential(nn.Linear(192 * len(WIN) + 4, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 8))

        def forward(self, xs, tfeat):
            return self.h(torch.cat([b(x) for b, x in zip(self.b, xs)] + [tfeat], 1))
    return Net()


def batch_x(torch, XG, cards_b, dev):
    """Windows of every timeframe for a batch of cards, prices relative to the last close, volume to its mean."""
    xs = []
    lc = None
    for j, tf in enumerate(WIN):
        w = WIN[tf]
        idx = cards_b[:, 1 + j]
        g = XG[tf][idx[:, None] - w + 1 + torch.arange(w, device=dev)]      # B, w, 5
        if lc is None:
            lc = XG[5][cards_b[:, 1], 3][:, None, None]
        p = g[:, :, :4] - lc
        v = g[:, :, 4:] - g[:, :, 4:].mean(1, keepdim=True)
        xs.append(torch.nan_to_num(torch.cat([p * 50, v], 2), 0.0).transpose(1, 2).contiguous())
    m = cards_b[:, 5]
    hr = (m % 1440).float() / 1440 * 2 * math.pi
    wd = ((m // 1440 + 3) % 7).float() / 7 * 2 * math.pi      # 1970-01-01 was a Thursday
    tfeat = torch.stack([torch.sin(hr), torch.cos(hr), torch.sin(wd), torch.cos(wd)], 1)
    return xs, tfeat


def ytrans(Y):
    """Q clipped and scaled, log P, log C, log T."""
    q = np.clip(Y[:, 0], -2, 20) / 5
    return np.stack([q, np.log(Y[:, 1].clip(0) + 0.05), np.log(Y[:, 2].clip(0) + 0.05), np.log(Y[:, 3])], 1)


def simulate(keep, cards, side, stop, take, timer):
    """Real trade per card on minute bars: stop / take / timer, same minute = stop. Returns net % after costs."""
    out = np.empty(len(cards), np.float32)
    ar = np.arange(HOLD)
    by = {}
    for i, k in enumerate(cards[:, 0]):
        by.setdefault(int(k), []).append(i)
    for k, ii in by.items():
        ii = np.array(ii)
        _, hlc = keep[k]
        M = cards[ii, 6]
        H = hlc[M[:, None] + ar, 0]
        L = hlc[M[:, None] + ar, 1]
        e = hlc[M - 1, 2]
        sd = side[ii]
        s, t, tm = stop[ii] / 100, take[ii] / 100, timer[ii].astype(int)
        lim = ar[None, :] < tm[:, None]
        hs = np.where(sd[:, None] == 1, L <= (e * (1 - s))[:, None], H >= (e * (1 + s))[:, None]) & lim
        ht = np.where(sd[:, None] == 1, H >= (e * (1 + t))[:, None], L <= (e * (1 - t))[:, None]) & lim
        fs = np.where(hs.any(1), hs.argmax(1), HOLD + 1)
        ft = np.where(ht.any(1), ht.argmax(1), HOLD + 1)
        last = hlc[M + tm - 1, 2]
        g = np.where(fs <= ft, np.where(fs <= HOLD, -s, np.nan), t) * 100
        tim = (fs > HOLD) & (ft > HOLD)
        g = np.where(tim, sd * (last / e - 1) * 100, g)
        out[ii] = g - COST
    return out


def main():
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    say('устройство:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '(видеокарта не найдена, будет медленно)')
    OUT.mkdir(parents=True, exist_ok=True)
    X, cards, YL, YS, keep = build()
    # cards columns: 0 coin (keep index), 1..4 last closed bar per tf, 5 absolute minute, 6 minute within the coin's grid
    say(f'карточек всего {len(cards)}, монет {len(keep)}')
    XG = {tf: torch.from_numpy(X[tf]).to(dev) for tf in WIN}
    Cg = torch.from_numpy(cards).to(dev)
    tmin = cards[:, 5] * 60
    months = np.array([time.strftime('%Y-%m', time.gmtime(int(t))) for t in tmin[::1]])
    ul = sorted(set(months))
    ul = [m for m in ul if (months == m).sum() >= 0.3 * len(cards) / max(1, len(ul))]
    say('месяцы проверки:', ', '.join(ul))
    YLt, YSt = ytrans(YL), ytrans(YS)
    Y = np.concatenate([YLt, YSt], 1).astype(np.float32)
    report = dict(started=time.strftime('%Y-%m-%d %H:%M'), cards=int(len(cards)), coins=len(keep), step_min=STEP,
                  cost=COST, windows={str(k): v for k, v in WIN.items()}, months={})
    allres = []
    for fi, mon in enumerate(ul):
        test = months == mon
        t_lo, t_hi = tmin[test].min() - DAY, tmin[test].max() + DAY + HOLD * 60
        train = ~((tmin >= t_lo) & (tmin <= t_hi))
        tr_idx = np.flatnonzero(train)
        mu, sd = Y[tr_idx].mean(0), Y[tr_idx].std(0) + 1e-6
        mu[[0, 4]], sd[[0, 4]] = 0, 1
        torch.manual_seed(fi)
        model = net(torch).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = EPOCHS * (len(tr_idx) // BATCH)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=max(steps, 1))
        Yg = torch.from_numpy((Y - mu) / sd).to(dev)
        w = torch.tensor([2, 1, 1, 1, 2, 1, 1, 1.0], device=dev)
        model.train()
        st = 0
        for ep in range(EPOCHS):
            perm = torch.from_numpy(np.random.default_rng(fi * 10 + ep).permutation(tr_idx)).to(dev)
            for b in range(len(tr_idx) // BATCH):
                ib = perm[b * BATCH:(b + 1) * BATCH]
                xs, tf = batch_x(torch, XG, Cg[ib], dev)
                out = model(xs, tf)
                loss = (torch.nn.functional.smooth_l1_loss(out, Yg[ib], reduction='none') * w).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
                st += 1
                if st % 500 == 0:
                    done = (fi + st / max(steps, 1)) / len(ul)
                    eta = (time.time() - T0) / max(done, 1e-6) * (1 - done)
                    say(f'месяц {mon} ({fi + 1}/{len(ul)}): шаг {st}/{steps}, ошибка {loss.item():.3f} · всего {done * 100:.0f} %, осталось ~{eta / 60:.0f} мин')
        model.eval()

        def predict(idx):
            res = []
            with torch.no_grad():
                for b in range(0, len(idx), 4096):
                    ib = torch.from_numpy(idx[b:b + 4096]).to(dev)
                    xs, tf = batch_x(torch, XG, Cg[ib], dev)
                    res.append(model(xs, tf).float().cpu().numpy())
            return np.concatenate(res) * sd + mu
        te = np.flatnonzero(test)
        pr = predict(te)
        ref = predict(np.random.default_rng(fi).choice(tr_idx, min(100000, len(tr_idx)), replace=False))
        allres.append(evaluate(mon, te, pr, ref, cards, YL, YS, keep, report))
        (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf8')
    summary(report)


def decide(pr):
    qL, qS = pr[:, 0] * 5, pr[:, 4] * 5
    side = np.where(qL >= qS, 1, -1)
    q = np.maximum(qL, qS)
    j = np.where(side == 1, 0, 4)
    r = np.arange(len(pr))
    P = np.exp(pr[r, j + 1]) - 0.05
    C = np.exp(pr[r, j + 2]) - 0.05
    T = np.exp(pr[r, j + 3])
    stop = np.clip(1.2 * C, 0.3, 8)
    take = np.clip(0.8 * P, 0.3, 20)
    timer = np.clip(np.round(2 * T * 60), 15, HOLD)
    return side, q, stop, take, timer


def evaluate(mon, te, pr, ref, cards, YL, YS, keep, report):
    side, q, stop, take, timer = decide(pr)
    _, qref, _, _, _ = decide(ref)
    cc = cards[te]
    net_ = simulate(keep, cc, side, stop, take, timer)
    trueQ = np.where(side == 1, YL[te, 0], YS[te, 0])
    o = np.argsort(q)
    n5 = len(o) // 5
    days = (cc[:, 5].max() - cc[:, 5].min()) / 1440 + 1
    r = dict(cards=int(len(te)), days=round(float(days), 1),
             sensor=dict(top20_net=round(float(net_[o[-n5:]].mean()), 3), bottom20_net=round(float(net_[o[:n5]].mean()), 3),
                         top20_Q=round(float(trueQ[o[-n5:]].mean()), 3), bottom20_Q=round(float(trueQ[o[:n5]].mean()), 3)),
             all_net=round(float(net_.mean()), 3), levels={})
    r['sensor']['ok'] = bool(r['sensor']['top20_net'] - r['sensor']['bottom20_net'] >= 0.1)
    for name, qq in (('1 %', 0.99), ('0.3 %', 0.997), ('0.1 %', 0.999)):
        thr = float(np.quantile(qref, qq))          # threshold from TRAIN predictions, not from this month
        sel = q >= thr
        if sel.sum():
            # one position at a time (the bot: 1 trade, whole deposit): take in time order, skip while one is open
            ii = np.flatnonzero(sel)
            ii = ii[np.argsort(cc[ii, 5])]
            free, pick = -1, []
            for i in ii:
                if cc[i, 5] >= free:
                    pick.append(i)
                    free = cc[i, 5] + timer[i]
            pick = np.array(pick)
            r['levels'][name] = dict(threshold=round(thr, 3), trades=int(sel.sum()), per_day=round(float(sel.sum() / days), 1),
                                     mean=round(float(net_[sel].mean()), 3), win=round(float((net_[sel] > 0).mean()), 3),
                                     stop=round(float(np.median(stop[sel])), 2), take=round(float(np.median(take[sel])), 2),
                                     timer=int(np.median(timer[sel])), long_share=round(float((side[sel] == 1).mean()), 2),
                                     one_pos_trades=int(len(pick)), one_pos_mean=round(float(net_[pick].mean()), 3),
                                     one_pos_sum=round(float(net_[pick].sum()), 2))
        else:
            r['levels'][name] = dict(threshold=round(thr, 3), trades=0)
    report['months'][mon] = r
    # owner 2.11 21:30 PC: every honest prediction of this month kept, to combine with the year model and look for filters
    (OUT / 'preds').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'preds' / f'{mon}.npz', symbol=np.array([keep[int(k)][0] for k in cc[:, 0]]),
                        t=cc[:, 5] * 60, side=side.astype(np.int8), q=q.astype(np.float32), pred=pr.astype(np.float32),
                        stop=stop.astype(np.float32), take=take.astype(np.float32), timer=timer.astype(np.int16),
                        net=net_.astype(np.float32), true_long=YL[te], true_short=YS[te])
    say(f'месяц {mon}: датчик лучшие 20 % {r["sensor"]["top20_net"]:+.3f} / худшие {r["sensor"]["bottom20_net"]:+.3f} %; '
        + '; '.join(f'топ {k}: {v.get("trades", 0)} сд., {v.get("mean", 0):+.3f} %/сд.' for k, v in r['levels'].items()))
    return r


def summary(report):
    M = report['months']
    lines = [f'Сырая нейросеть «Q» — честная проверка по месяцам ({report["started"]})',
             f'Карточек {report["cards"]}, монет {report["coins"]}, карточка каждые {report["step_min"]} мин, издержки {report["cost"]} % на сделку', '']
    lines.append(f'Датчик (лучшие 20 % минус худшие 20 %, итог сделки после издержек) прошёл в {sum(m["sensor"]["ok"] for m in M.values())} из {len(M)} месяцев')
    for lv in ('1 %', '0.3 %', '0.1 %'):
        tr = sum(m['levels'][lv].get('trades', 0) for m in M.values())
        s = sum(m['levels'][lv].get('trades', 0) * m['levels'][lv].get('mean', 0) for m in M.values())
        plus = sum(1 for m in M.values() if m['levels'][lv].get('mean', -1) > 0)
        op = sum(m['levels'][lv].get('one_pos_trades', 0) for m in M.values())
        ops = sum(m['levels'][lv].get('one_pos_sum', 0) for m in M.values())
        lines.append(f'Топ {lv} сигналов: {tr} сделок, в среднем {s / max(tr, 1):+.3f} % цены после издержек, плюс в {plus} из {len(M)} месяцев; '
                     f'по одной сделке за раз: {op} сделок, {ops / max(op, 1):+.3f} %/сделку (×10 плечо = {10 * ops / max(op, 1):+.2f} % маржи)')
    lines.append('')
    for k, m in M.items():
        lines.append(f'{k}: датчик {m["sensor"]["top20_net"]:+.3f} / {m["sensor"]["bottom20_net"]:+.3f}; '
                     + '; '.join(f'{lv}: {v.get("trades", 0)} сд. {v.get("mean", 0):+.3f}' for lv, v in m['levels'].items()))
    txt = '\n'.join(lines)
    (OUT / 'otchet.txt').write_text(txt, encoding='utf8')
    say('\n' + txt)
    say('Готово. Отчёт: data\\nn_q\\otchet.txt — напиши Claude «готово».')


if __name__ == '__main__':
    main()
