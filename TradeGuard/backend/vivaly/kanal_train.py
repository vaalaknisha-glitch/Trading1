"""Owner 21.11.2026 15:14 PC «Канал: модель 20 %»: the weekly training of the channel model (python -m backend.vivaly.kanal_train).

1. 5-minute klines of the research coins (148) and of the bot's list, the last KEEP_DAYS days, from data.binance.vision
   (monthly and daily archives, no API weight), cached under data/vivaly/kanal/k5/<SYM>/.
2. Every coin replayed by the research code (kanal_core.run_coin): every inside fill of the last TRAIN_DAYS days with
   pen >= 0.05 %, its 16 features and its STRICT label (fill bar: only the stop; take from the next bar; 3 days).
3. LightGBM (huber, as the research nn26.py) on the closed trades. The threshold of «20 %» = the 80th percentile of honest
   predictions: for each of the last 3 months a model trained only on the trades closed before that month predicts it
   (as the research walk-forward did).
Writes data/vivaly/kanal/model.txt + model.json; progress in data/vivaly/kanal/train.json. One run at a time (train.lock)."""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np

from . import kanal_core as KC
from .config import HOME

DIR = HOME / 'kanal'
K5 = DIR / 'k5'
MODEL = DIR / 'model.txt'
META = DIR / 'model.json'
STATE = DIR / 'train.json'
LOCK = DIR / 'train.lock'
COINS_FILE = DIR / 'coins.json'          # the bot's list, written by the live part (kanal.py)
TRAIN_DAYS = 365
KEEP_DAYS = TRAIN_DAYS + 20              # + warm-up of the daily range and of the channels
PEN_MIN = 0.05
ARCHIVE = 'https://data.binance.vision/data/futures/um'
RESEARCH = ('1000BONK 1000PEPE 1000SHIB AAVE ACE ADA AERO AGT AIN AKE ALGO ALT APR APT AR ARB ARC ARIA ARK ASTER ATOM AVA '
            'AVAX AXS BANK BAT BCH BEAMX BLESS BLUR BMT BNB BOME BR BTC BTR BULLA CFX CKB COMP CRV DASH DOGE DOOD DOT EIGEN ENA '
            'ERA ETC ETH ETHFI EVAA FARTCOIN FET FIL GALA GRASS GTC HBAR HUMA HYPE ICNT ICP IDOL IN INIT INJ IOST JTO JUP KAIA '
            'LAB LDO LINK LIT LSK LTC LUMIA LYN MAGIC MANA MET MINA MON MORPHO MOVR MUBARAK NEAR NIL NMR OGN ON ONDO ONE OP ORCA '
            'ORDER PARTI PAXG PENDLE PENGU PHA PLUME POL PROM PUMP PYTH Q QNT RAYSOL RENDER RIVER RLC RSR S SAND SEI SIREN SKY '
            'SOL SOON SOPH STRK STX SUI T TAO TIA TRUMP TRUTH TRX UNI USELESS VIRTUAL VVV W WAL WIF WLD WLFI XLM XMR XPL XRP ZEC '
            'ZEREBRO ZK ZRO').split()
PARAMS = dict(objective='huber', alpha=10.0, learning_rate=0.03, num_leaves=15, min_data_in_leaf=80, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=2, seed=1)
ROUNDS = 400
MIN_TRAIN = 500                          # closed trades before a test month, at least


def state(**kw):
    DIR.mkdir(parents=True, exist_ok=True)
    try:
        s = json.loads(STATE.read_text(encoding='utf8'))
    except (OSError, ValueError):
        s = {}
    s.update(kw, t=time.time())
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(s, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, STATE)


def parse(raw):
    """Binance archive CSV (with or without a header) -> rows t (s), o, h, l, c, v."""
    out = []
    for line in raw.decode('utf8', 'replace').splitlines():
        p = line.split(',')
        if len(p) < 6 or not p[0][:1].isdigit():
            continue
        out.append([int(p[0]) // 1000, float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])])
    return np.array(out, float).reshape(-1, 6)


def fetch(client, url):
    for attempt in range(3):
        try:
            r = client.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                return parse(z.read(z.namelist()[0]))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 + 3 * attempt)


def history(client, sym, now):
    """The coin's 5-minute rows of the last KEEP_DAYS days (cache: one .npy per month / per day of the running month)."""
    d = K5 / sym
    d.mkdir(parents=True, exist_ok=True)
    pair = sym + 'USDT'
    start = dt.datetime.fromtimestamp(now - KEEP_DAYS * 86400, dt.timezone.utc).replace(day=1)
    today = dt.datetime.fromtimestamp(now, dt.timezone.utc).date()
    parts = []
    m = start.date()
    while m <= today:
        last_day = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        if last_day < today - dt.timedelta(days=1):          # a whole month in the archive
            f = d / f'{m:%Y-%m}.npy'
            if not f.exists():
                a = fetch(client, f'{ARCHIVE}/monthly/klines/{pair}/5m/{pair}-5m-{m:%Y-%m}.zip')
                np.save(f, a if a is not None else np.zeros((0, 6)))
            parts.append(np.load(f))
        else:                                                # the running month: day by day (yesterday at the latest)
            day = m
            while day < today:
                f = d / f'{day:%Y-%m-%d}.npy'
                if not f.exists():
                    a = fetch(client, f'{ARCHIVE}/daily/klines/{pair}/5m/{pair}-5m-{day:%Y-%m-%d}.zip')
                    if a is None and day >= today - dt.timedelta(days=2):
                        day += dt.timedelta(days=1)         # not published yet: try again next time
                        continue
                    np.save(f, a if a is not None else np.zeros((0, 6)))
                parts.append(np.load(f))
                day += dt.timedelta(days=1)
        m = last_day + dt.timedelta(days=1)
    B = np.vstack([p for p in parts if len(p)]) if any(len(p) for p in parts) else np.zeros((0, 6))
    if len(B):
        _, i = np.unique(B[:, 0], return_index=True)
        B = B[i]
        B = B[B[:, 0] >= now - KEEP_DAYS * 86400]
    return B


def one(arg):
    sym, path, t0 = arg
    try:
        B = np.load(path)
        if len(B) < 288 * 30:
            return sym, []
        return sym, [r for r in KC.run_coin(sym, B, 900, t0, True) if r['pen'] >= PEN_MIN]
    except Exception as exc:
        return sym, f'{type(exc).__name__}: {exc}'


def train_model(X, y):
    import lightgbm as lgb
    return lgb.train(PARAMS, lgb.Dataset(X, np.clip(y, -30, 60)), ROUNDS)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        if time.time() - LOCK.stat().st_mtime < 6 * 3600:
            print('another training holds the lock')
            return 3
        LOCK.unlink(missing_ok=True)
        return main()
    try:
        return run()
    except Exception as exc:
        state(status='error', error=f'{type(exc).__name__}: {str(exc)[:300]}', finished=time.time())
        raise
    finally:
        LOCK.unlink(missing_ok=True)


def run():
    import httpx
    now = time.time()
    state(status='download', started=now, error=None, done=0)
    try:
        listed = json.loads(COINS_FILE.read_text(encoding='utf8'))
    except (OSError, ValueError):
        listed = []
    coins = sorted(set(RESEARCH) | {s.removesuffix('USDT') for s in listed})
    jobs = []
    with httpx.Client(follow_redirects=True) as client:
        for k, sym in enumerate(coins):
            try:
                B = history(client, sym, now)
            except Exception as exc:
                print(sym, 'history', type(exc).__name__, exc, flush=True)
                continue
            if len(B) >= 288 * 30:
                p = K5 / sym / 'all.npy'
                np.save(p, B)
                jobs.append((sym, str(p), now - TRAIN_DAYS * 86400))
            state(status='download', done=k + 1, total=len(coins))
    state(status='replay', done=0, total=len(jobs))
    from . import procs
    procs.one_blas_thread()
    trades, errors = [], {}
    with Pool(int(os.environ.get('KANAL_PROCS', '4'))) as pool:
        for k, (sym, r) in enumerate(pool.imap_unordered(one, jobs)):
            if isinstance(r, str):
                errors[sym] = r
            else:
                trades += r
            state(status='replay', done=k + 1, total=len(jobs))
    trades.sort(key=lambda r: r['t'])
    X = np.array([r['x'] for r in trades], float)
    u = np.array([r['u'] for r in trades], float)
    t = np.array([r['t'] for r in trades], float)
    tx = np.array([r['tx'] for r in trades], float)
    closed = tx < now
    state(status='train', trades=len(trades))
    # the threshold: honest predictions of the last 3 months, each by a model that saw only trades closed before it
    preds, rows = [], []
    first = dt.datetime.fromtimestamp(now, dt.timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    starts = []
    m = first
    for _ in range(3):
        m = (m - dt.timedelta(days=1)).replace(day=1)
        starts.append(m)
    for st in sorted(starts):
        nx = (st + dt.timedelta(days=32)).replace(day=1)
        a, b = st.timestamp(), nx.timestamp()
        tr = closed & (tx < a)
        te = (t >= a) & (t < b)
        if tr.sum() < MIN_TRAIN or te.sum() == 0:
            continue
        p = train_model(X[tr], u[tr]).predict(X[te])
        preds.append(p)
        rows.append(dict(month=f'{st:%Y-%m}', n=int(te.sum()), all=float(u[te].mean()),
                         top=float(u[te][p >= np.quantile(p, 0.8)].mean())))
    if not preds:
        raise RuntimeError('мало сделок для порога')
    thr = float(np.quantile(np.concatenate(preds), 0.8))
    model = train_model(X[closed], u[closed])
    tmp = MODEL.with_suffix('.tmp')
    model.save_model(str(tmp))
    os.replace(tmp, MODEL)
    meta = dict(trained=now, threshold=thr, trades=int(closed.sum()), coins=len(jobs), features=KC.BASE, months=rows,
                errors=errors, days=TRAIN_DAYS, label='strict: fill bar stop only, take from the next bar, 3 days')
    tmp = META.with_suffix('.tmp')
    tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, META)
    state(status='done', finished=time.time(), threshold=thr, trades=int(closed.sum()), months=rows)
    print('kanal model', thr, closed.sum(), rows, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
