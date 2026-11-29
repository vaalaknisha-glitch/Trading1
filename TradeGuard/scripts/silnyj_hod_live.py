# -*- coding: utf-8 -*-
"""«Сильные ходы» — live context page for ~100 liquid coins (owner 29.11.2026, card «Т25 Карточка полей панели
сильных ходов», answer 04:00 PC «Да, делай всё по рекомендации»).

NOT a bot: it never places orders and never touches the trading bot, its settings or the book recorders.
Every minute it computes, for every coin of coins_103.txt, the script part of the card (facts, no forecast):
  - push from the real start (T25 v3, no hindsight): % from the lowest low (highest high) of the last 4 h and of the
    last 24 h, start time, max since start, type «с рынком» (BTC or the index of the OTHER coins went the same way
    >= 2 % since that start) / «свой», and the honest 2026 base rate of that push, all three outcomes within 4 h
    (+5 % from start first / back to start first / neither, T25 v3_svodka.json; audit T30 29.11);
  - trend 1D / 4H / 1H: swing structure (higher highs and lows / lower) + price vs MA50 and MA200;
  - range 7 d and 30 d: position 0-100, midpoint, Fibonacci 0.382 / 0.5 / 0.618 of the 30-day range;
  - nearest level above / below: volume shelf (30 d of 1h bars), swing extreme (1h), book wall (REST depth, only for
    the hottest coins);
  - compression (24 h range vs the usual daily range), volume of the last hour vs the usual hour, volatility vs usual;
  - participants: open interest change 1 h / 24 h, funding, top-trader and crowd long/short (+ change 1 h),
    taker buy share of the last hour, liquidations of the last hour (longs / shorts);
  - market block: BTC, equal-weight index of the coins, breadth (how many coins moved >= 2 % in 4 h), liquidations;
  - indicators as facts: RSI 1H / 4H, MACD 1H / 4H histogram, MFI 1H;
  - flags of the threads (29.11), each with its reason and the hit rate of that thread's honest check: «скоро ход»
    (T33 4 h volume >= 3x / 10x, T39 MFI 4H > 72 and MFI 5m < 10 / > 90, T40 strong sellers z 1 h / 4 h and price-flow
    divergence), side context (T29 v3 BTC reversal), entry hooks still under the robustness check (T33 volume 10x by
    spike colour, T36 1D deviation from EMA20 > 2 sigma) marked «проверяется»; exit of the card = T42 (stop -9 %,
    breakeven after +2 % by close, trail 3 % from the best close);
  - «почему»: the notable facts of the coin as short sentences, strongest first;
  - signal card frame (owner 29.11 04:19 PC: entry point, % of the move, where and why to enter, all written out;
    the decision stays his): from the script only the push entry (touch of start ±2 %), target 5 %, emergency stop
    -9 % and the v3 base; entry zone, expected % / time, breakeven, trailing and the hit history of similar signals
    come from prognoz.json («signal» of a coin) when the forecast / strategy threads write it.
The neural-network forecast (chance of a >= 5 % move, start time, size, side, duration, reasons) is NOT computed
here: when the T25 network writes prognoz.json next to the output, it is merged per coin; until then the page shows
empty forecast columns.

Data: Binance USDT-M public REST (klines, premiumIndex, openInterest, openInterestHist, depth). Polite: own cap
OWN_WEIGHT_PER_MIN, and it waits when Binance reports more than WEIGHT_SOFT used this minute (the bot shares the IP).
Long/short ratios and liquidations are READ from the files the bot's recorder (backend/vivaly/liq_lsr.py) already
writes, so this script adds no requests to the shared futures/data limit for them.

Output (atomic writes) in --out (default E:\\VivaBook\\silnyj_hod):
  dannye.json, dannye.js (window.SH_DATA = ...; the page loads it, works from file:// and from the panel),
  silnyj_hod.html (copied from next to this script or backend/panel/), status.json, istoriya/<UTC day>.jsonl
  (one compact snapshot every 5 min, 30 days kept, for the hit-rate history later).

Run:  python silnyj_hod_live.py [--out DIR] [--coins coins_103.txt] [--zapisi E:\\VivaBook] [--baza v2_svodka.json]
      [--once]   one cycle and exit (check)
Standard library only (any Python 3.10+). Below Normal priority on Windows. One copy at a time (local port lock).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "1.0 (29.11.2026)"
API = "https://fapi.binance.com"
HERE = Path(__file__).resolve().parent
LOCK_PORT = 8797
CYCLE_S = 60
OWN_WEIGHT_PER_MIN = 700      # our own cap per minute (Binance allows 2400 per IP; the bot shares it)
WEIGHT_SOFT = 1500            # wait for the next minute when Binance reports more than this used
WORKERS = 8
TF_MS = {"1m": 60_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
KEEP = {"1m": 1500, "1h": 800, "4h": 300, "1d": 300}       # bars kept per coin
INIT = {"1m": 1500, "1h": 800, "4h": 300, "1d": 300}       # first load
EVERY = {"1m": 1, "1h": 1, "4h": 5, "1d": 5}              # refresh every N cycles
PUSH_WIN = (240, 1440)        # push windows N (T25 v3: start = lowest low / highest high of the last N minutes)
HOT_DEPTH = 12                # coins with the biggest push get a REST depth (walls) every 5 cycles
LIQ_KEEP_MS = 65 * 60_000
HIST_DAYS = 30
# T25 v3 «itog» (honest pushes of 2026 to 25.11, 103 coins, start known at the moment, 240 min after the touch) -
# fallback when v3_svodka.json is not found; (N, side, level %) -> (+5 % first %, back to start first %, neither %, n)
BAZA_FALLBACK = {(240, 1, 1): (7.79, 59.26, 32.95, 187904), (240, 1, 2): (22.28, 36.01, 41.71, 106646),
                 (240, -1, 1): (6.87, 57.98, 35.15, 190702), (240, -1, 2): (19.68, 36.27, 44.05, 112543),
                 (1440, 1, 1): (6.5, 56.06, 37.44, 84158), (1440, 1, 2): (16.27, 29.24, 54.49, 68917),
                 (1440, -1, 1): (6.9, 58.41, 34.69, 78767), (1440, -1, 2): (16.04, 32.14, 51.81, 68993)}


# T42 exit (Ivan 29.11): emergency stop -9 %, breakeven after +2 % by close (fees covered), trail 3 % from the best close
VYHOD_T42 = {"stop": 9.0, "be_trig": 2.0, "be_fee": 0.14, "trail": 3.0}


def kline_weight(limit: int) -> int:
    return 1 if limit < 100 else 2 if limit < 500 else 5 if limit <= 1000 else 10


def depth_weight(limit: int) -> int:
    return 2 if limit <= 50 else 5 if limit <= 100 else 10 if limit <= 500 else 20


# ---------------------------------------------------------------- Binance REST (polite)
class Api:
    def __init__(self, base: str = API, own_cap: int = OWN_WEIGHT_PER_MIN, soft: int = WEIGHT_SOFT):
        self.base, self.own_cap, self.soft = base, own_cap, soft
        self.lock = threading.Lock()
        self.minute, self.own, self.used = 0, 0, 0
        self.pause_until = 0.0
        self.errors = 0
        self.requests = 0

    def _reserve(self, w: int) -> None:
        while True:
            with self.lock:
                now = time.time()
                m = int(now // 60)
                if m != self.minute:
                    self.minute, self.own, self.used = m, 0, 0
                if now >= self.pause_until and self.own + w <= self.own_cap and self.used <= self.soft:
                    self.own += w
                    return
                wait = max(self.pause_until - now, (m + 1) * 60 - now + 0.5)
            time.sleep(min(wait, 5))

    def get(self, path: str, weight: int = 1, **params):
        self._reserve(weight)
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "vivaly-silnyj-hod/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    used = r.headers.get("X-MBX-USED-WEIGHT-1M")
                    if used and used.isdigit():
                        with self.lock:
                            self.used = max(self.used, int(used))
                    self.requests += 1
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code in (418, 429):
                    ra = e.headers.get("Retry-After")
                    with self.lock:
                        self.pause_until = time.time() + (int(ra) if ra and ra.isdigit() else 60)
                    self.errors += 1
                    self._reserve(weight)
                    continue
                self.errors += 1
                if e.code == 400:      # unknown / delisted symbol: no retry
                    return None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                self.errors += 1
            time.sleep(1 + attempt * 2)
        return None


# ---------------------------------------------------------------- small math helpers (pure, tested)
def pct(a, b):
    """a relative to b, in %."""
    return None if a is None or not b else (a / b - 1.0) * 100.0


def median(xs):
    xs = sorted(x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def sma(xs, n):
    return sum(xs[-n:]) / n if len(xs) >= n else None


def merge_bars(old: list, new: list, keep: int) -> list:
    """Bars are [open_ms, o, h, l, c, quote_vol, taker_buy_quote]; new ones replace same open time, sorted, last `keep`."""
    if not new:
        return old[-keep:]
    d = {b[0]: b for b in old[-keep - len(new):]}
    for b in new:
        d[b[0]] = b
    return [d[k] for k in sorted(d)][-keep:]


def parse_klines(rows) -> list:
    out = []
    for r in rows or []:
        try:
            out.append([int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7]), float(r[10])])
        except (IndexError, TypeError, ValueError):
            continue
    return out


def swings(bars, k=2):
    """Fractal swing highs / lows on CLOSED bars (the last bar is the forming one and is skipped): lists of (i, price)."""
    hs, ls = [], []
    n = len(bars) - 1
    for i in range(k, n - k):
        h, l = bars[i][2], bars[i][3]
        if all(h > bars[j][2] for j in range(i - k, i)) and all(h >= bars[j][2] for j in range(i + 1, i + k + 1)):
            hs.append((i, h))
        if all(l < bars[j][3] for j in range(i - k, i)) and all(l <= bars[j][3] for j in range(i + 1, i + k + 1)):
            ls.append((i, l))
    return hs, ls


def trend(bars):
    """Structure of the last two swing highs and lows + price vs MA50 / MA200 of closes. s: up / down / flat."""
    if len(bars) < 12:
        return None
    hs, ls = swings(bars, 2)
    s = "flat"
    if len(hs) >= 2 and len(ls) >= 2:
        if hs[-1][1] > hs[-2][1] and ls[-1][1] > ls[-2][1]:
            s = "up"
        elif hs[-1][1] < hs[-2][1] and ls[-1][1] < ls[-2][1]:
            s = "down"
    closes = [b[4] for b in bars]
    c = closes[-1]
    m50, m200 = sma(closes, 50), sma(closes, 200)
    return {"s": s, "ma50": r2(pct(c, m50)), "ma200": r2(pct(c, m200))}


def rng(bars, n):
    """Range of the last n bars (incl. the forming one): low, high, position 0-100, midpoint."""
    b = bars[-n:]
    if len(b) < max(3, n // 2):
        return None
    lo, hi = min(x[3] for x in b), max(x[2] for x in b)
    c = bars[-1][4]
    if hi <= lo:
        return None
    return {"lo": lo, "hi": hi, "pos": round((c - lo) / (hi - lo) * 100, 1), "mid": (lo + hi) / 2}


def push(m1, side, n=240):
    """Live analogue of T25 v3: start = lowest low (side 1) / highest high (side -1) of the last n minutes, known at
    the moment and unbroken by construction. Returns start time/price, % now, max % since start (from start)."""
    b = m1[-n:]
    if len(b) < min(30, n):
        return None
    if side == 1:
        i0 = min(range(len(b)), key=lambda i: (b[i][3], -i))
        p0 = b[i0][3]
        mx = max(x[2] for x in b[i0:]) / p0 - 1
        now = b[-1][4] / p0 - 1
    else:
        i0 = max(range(len(b)), key=lambda i: (b[i][2], i))
        p0 = b[i0][2]
        mx = 1 - min(x[3] for x in b[i0:]) / p0
        now = 1 - b[-1][4] / p0
    return {"side": side, "t0": b[i0][0], "p0": p0, "now": round(now * 100, 2), "max": round(mx * 100, 2),
            "min_ago": len(b) - 1 - i0}


def volume_shelves(h1, bin_pct=0.4, n=720):
    """Volume profile of the last n 1h bars on log-price bins; returns peak prices (shelves)."""
    b = h1[-n:]
    if len(b) < 48:
        return []
    lo, hi = min(x[3] for x in b), max(x[2] for x in b)
    if lo <= 0 or hi <= lo:
        return []
    step = math.log(1 + bin_pct / 100)
    nb = int(math.log(hi / lo) / step) + 1
    prof = [0.0] * nb
    for x in b:
        a, z = int(math.log(x[3] / lo) / step), int(math.log(x[2] / lo) / step)
        a, z = max(0, min(nb - 1, a)), max(0, min(nb - 1, z))
        share = x[5] / (z - a + 1)
        for k in range(a, z + 1):
            prof[k] += share
    sm = [(prof[max(0, i - 1)] + prof[i] + prof[min(nb - 1, i + 1)]) / 3 for i in range(nb)]
    med = median([v for v in sm if v > 0]) or 0
    peaks = []
    for i in range(nb):
        left = sm[i - 1] if i > 0 else -1
        right = sm[i + 1] if i < nb - 1 else -1
        if sm[i] > left and sm[i] >= right and sm[i] > 1.3 * med:
            peaks.append(lo * math.exp((i + 0.5) * step))
    return peaks


def nearest(levels, price, side):
    """Nearest level above (side 1) / below (side -1) the price, at least 0.2 % away."""
    if side == 1:
        c = [p for p in levels if p > price * 1.002]
        return min(c) if c else None
    c = [p for p in levels if p < price * 0.998]
    return max(c) if c else None


def walls(depth, mid, band=5.0):
    """Biggest resting orders within ±band % of mid: nearest of the 3 biggest per side, if >= 4x the median level."""
    out = {}
    for key, side, sign in (("asks", "up", 1), ("bids", "down", -1)):
        lv = []
        for p, q in (depth or {}).get(key, []):
            try:
                p, q = float(p), float(q)
            except (TypeError, ValueError):
                continue
            d = (p / mid - 1) * 100 * sign
            if 0 <= d <= band:
                lv.append((p, p * q, d))
        if len(lv) < 10:
            continue
        med = median([x[1] for x in lv]) or 0
        top = sorted(lv, key=lambda x: -x[1])[:3]
        big = [x for x in top if x[1] >= 4 * med]
        if big:
            p, usd, d = min(big, key=lambda x: x[2])
            out[side] = {"p": p, "usd": round(usd), "dist": round(d, 2)}
    return out


def atr_pct(bars, n=14):
    if len(bars) < n + 2:
        return None
    trs = []
    for i in range(len(bars) - n, len(bars)):
        h, l, pc = bars[i][2], bars[i][3], bars[i - 1][4]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)) / bars[i][4] * 100)
    return sum(trs) / n


def rsi(closes, n=14):
    """Wilder RSI of the closes (the last one may be the forming bar)."""
    if len(closes) < n * 3:
        return None
    g = l = 0.0
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        g, l = g + max(d, 0), l + max(-d, 0)
    g, l = g / n, l / n
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        g, l = (g * (n - 1) + max(d, 0)) / n, (l * (n - 1) + max(-d, 0)) / n
    return 100.0 if l == 0 else round(100 - 100 / (1 + g / l), 1)


def ema(xs, n):
    if len(xs) < n:
        return []
    k, e = 2 / (n + 1), sum(xs[:n]) / n
    out = [e]
    for x in xs[n:]:
        e = x * k + e * (1 - k)
        out.append(e)
    return out


def macd(closes):
    """MACD 12/26/9: histogram in % of price and its change over the last bar."""
    if len(closes) < 60:
        return None
    e12, e26 = ema(closes, 12), ema(closes, 26)
    line = [a - b for a, b in zip(e12[-len(e26):], e26)]
    sig = ema(line, 9)
    hist = [a - b for a, b in zip(line[-len(sig):], sig)]
    c = closes[-1]
    return {"hist": round(hist[-1] / c * 100, 3), "ch": round((hist[-1] - hist[-2]) / c * 100, 3)}


def mfi(bars, n=14):
    """Money Flow Index on typical price and quote volume."""
    if len(bars) < n + 2:
        return None
    pos = neg = 0.0
    for i in range(len(bars) - n, len(bars)):
        tp = (bars[i][2] + bars[i][3] + bars[i][4]) / 3
        tp0 = (bars[i - 1][2] + bars[i - 1][3] + bars[i - 1][4]) / 3
        if tp > tp0:
            pos += bars[i][5]
        elif tp < tp0:
            neg += bars[i][5]
    return 100.0 if neg == 0 else round(100 - 100 / (1 + pos / neg), 1)


def r2(x):
    return None if x is None else round(x, 2)


def fmt_pct(x, sign=True):
    if x is None:
        return "—"
    s = f"{x:+.1f}" if sign else f"{x:.1f}"
    return s.replace(".", ",") + " %"


def fmt_price(p):
    if p is None:
        return "—"
    if p >= 1000:
        return f"{p:,.0f}".replace(",", " ")
    if p >= 1:
        return f"{p:.4g}" if p < 10 else f"{p:.2f}"
    return f"{p:.4g}"


def fmt_usd(x):
    if x is None:
        return "—"
    if x >= 1e6:
        return f"{x / 1e6:.1f} млн $".replace(".", ",")
    if x >= 1e3:
        return f"{x / 1e3:.0f} тыс $"
    return f"{x:.0f} $"


def hhmm(ms):
    return time.strftime("%H:%M", time.localtime(ms / 1000))


# ---------------------------------------------------------------- recordings (read only)
def recordings_root(arg: str | None) -> Path | None:
    if arg:
        return Path(arg)
    for s in (HERE.parent / "data" / "vivaly" / "recordings.json", Path(r"C:\Trading\TradeGuard\data\vivaly\recordings.json")):
        try:
            d = json.loads(s.read_text(encoding="utf-8-sig")).get("dir")
            if d:
                return Path(d)
        except (OSError, ValueError, AttributeError):
            continue
    p = Path(r"E:\VivaBook")
    return p if p.exists() else None


def tail_lines(path: Path, nbytes=8192) -> list[str]:
    try:
        with path.open("rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - nbytes))
            data = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = data.splitlines()
    return lines[1:] if size > nbytes else lines


def read_lsr(root: Path | None, kind: str, sym: str, now_ms: int):
    """Newest long/short ratio of a series and its change over ~1 h; None when the recording is missing or stale."""
    if root is None:
        return None
    d = root / "long_short" / kind / sym
    rows = []
    for month in sorted({time.strftime("%Y-%m", time.gmtime(now_ms / 1000 - 86400 * k)) for k in (0, 2)}):
        for ln in tail_lines(d / f"{sym}-{kind}-{month}.csv"):
            p = ln.split(",")
            try:
                rows.append((int(p[0]), float(p[1])))
            except (IndexError, ValueError):
                continue
    if not rows:
        return None
    rows.sort()
    ts, v = rows[-1]
    if now_ms - ts > 3 * 3600_000:
        return None
    old = [r for r in rows if r[0] <= ts - 3600_000]
    ch = pct(v, old[-1][1]) if old else None
    return {"v": round(v, 3), "ch1h": r2(ch), "t": ts}


class Liqs:
    """Liquidations of the last hour from <recordings>/liquidations/liquidations-<UTC day>.csv (read incrementally)."""

    def __init__(self, root: Path | None):
        self.dir = root / "liquidations" if root else None
        self.ev = deque()           # (t_ms, symbol, side 'SELL' long liquidated / 'BUY' short liquidated, usdt)
        self.pos = {}               # file -> byte offset read

    def _read(self, path: Path, now_ms: int):
        try:
            if path.suffix == ".gz":
                if path in self.pos:
                    return
                text = gzip.open(path, "rt", encoding="utf-8").read()
                self.pos[path] = -1
            else:
                with path.open("rb") as f:
                    f.seek(self.pos.get(path, 0))
                    data = f.read()
                cut = data.rfind(b"\n") + 1
                self.pos[path] = self.pos.get(path, 0) + cut
                text = data[:cut].decode("utf-8", errors="replace")
        except OSError:
            return
        for ln in text.splitlines():
            p = ln.split(",")
            if len(p) < 13 or not p[0].isdigit():
                continue
            try:
                t, usd = int(p[0]), float(p[12])
            except ValueError:
                continue
            if t >= now_ms - LIQ_KEEP_MS:
                self.ev.append((t, p[2], p[3], usd))

    def update(self, now_ms: int):
        if self.dir is None or not self.dir.exists():
            return False
        days = sorted({time.strftime("%Y-%m-%d", time.gmtime((now_ms - k) / 1000)) for k in (0, LIQ_KEEP_MS)})
        for day in days:
            f = self.dir / f"liquidations-{day}.csv"
            if f.exists():
                self._read(f, now_ms)
            elif (self.dir / f"liquidations-{day}.csv.gz").exists():
                self._read(self.dir / f"liquidations-{day}.csv.gz", now_ms)
        ev = sorted(self.ev)
        self.ev = deque(e for e in ev if e[0] >= now_ms - LIQ_KEEP_MS)
        return True

    def hour(self, now_ms: int):
        per, tot = {}, {"long": 0.0, "short": 0.0}
        for t, s, side, usd in self.ev:
            if t < now_ms - 3600_000:
                continue
            k = "long" if side == "SELL" else "short"
            per.setdefault(s, {"long": 0.0, "short": 0.0})[k] += usd
            tot[k] += usd
        return per, tot


# ---------------------------------------------------------------- base rates (T25 v2)
def load_baza(path: Path | None):
    baza = dict(BAZA_FALLBACK)
    src = "встроенные числа T25 v3 (29.11)"
    if path and path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            for r in d.get("itog", []):
                baza[(int(r["N"]), int(r["side"]), int(r["lvl"]))] = (float(r["do5_pct"]), float(r["vozvrat_pct"]),
                                                                     float(r["nichego_pct"]), int(r["n"]))
            src = f"{path.name} (T25 v3, без подглядывания)"
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return baza, src


# ---------------------------------------------------------------- flags from the threads' results (29.11, Upravlenie SH 08:29 PC)
# Each flag = reason + hit rate on the thread's own honest check (2026, exam >= 26.11 never read). Text only, no entries.
FLAG_SRC = {
    "obem": "Т33 (вертикальный объём, случайные минуты 2026 до 25.11)",
    "mfi4": "Т39 (MFI, проверка сен–25.11)",
    "mfi5": "Т39 (MFI, сигналы S2, вся выборка 2026)",
    "prod": "Т40 (перевес потока, проверка сен–25.11)",
    "div": "Т40 (дивергенция цены и потока, 2026)",
    "btc": "Т29 v3 (разворот BTC, проверка сен–25.11)",
    "t33": "Т33 (объём 4 ч ≥10× по цвету всплеска)",
    "t36": "Т36 (1D отклонение от EMA20 > 2σ, продолжение)",
}
# T33 A3: next 4 h from a random minute: active move (>= 5 % one side) / chop (neither side 2 %), by 4 h volume ratio
OBEM_STAT = [(10, 75.7, 1.6), (5, 49.2, 9.6), (3, 32.3, 20.9)]
OBEM_BASE = (14.0, 44.5)
EXPECT_TXT = "если ход будет: размер обычно около 10 % (Т25), сторона ≈50/50 — направление эти флаги не дают"


def window_ratio(m1, h1, w=240):
    """T33 vertical volume: quote volume of the last w minutes / median of the same window over the previous 7 days
    (here from hourly bars: rolling w/60-hour sums over the 168 closed hours before the window)."""
    k = w // 60
    if len(m1) < w or len(h1) < 168 + k + 2:
        return None
    now = sum(b[5] for b in m1[-w:])
    hv = [b[5] for b in h1[:-1]]                 # closed hours
    hv = hv[-(168 + k + k):-k] if len(hv) >= 168 + 2 * k else hv[:-k]
    sums = [sum(hv[i:i + k]) for i in range(len(hv) - k + 1)]
    med = median(sums)
    return now / med if med else None


def bars5(m1):
    """5-minute bars from 1-minute bars (closed 5-minute bars only + the forming one)."""
    out = []
    for b in m1:
        t = b[0] - b[0] % 300_000
        if out and out[-1][0] == t:
            o = out[-1]
            o[2], o[3], o[4], o[5], o[6] = max(o[2], b[2]), min(o[3], b[3]), b[4], o[5] + b[5], o[6] + b[6]
        else:
            out.append([t, b[1], b[2], b[3], b[4], b[5], b[6]])
    return out


def imb_z(m1, h1, w):
    """T40: taker imbalance (buy - sell) / (buy + sell) of the last w minutes, z vs its own 30-day mean / std
    (norm from hourly bars: w/60-hour windows over the 720 closed hours before)."""
    k = w // 60
    if len(m1) < w or len(h1) < 200:
        return None
    q = sum(b[5] for b in m1[-w:])
    if q <= 0:
        return None
    imb = (2 * sum(b[6] for b in m1[-w:]) - q) / q
    hb = h1[:-1][-720:]
    xs = []
    for i in range(len(hb) - k + 1):
        qq = sum(b[5] for b in hb[i:i + k])
        if qq > 0:
            xs.append((2 * sum(b[6] for b in hb[i:i + k]) - qq) / qq)
    if len(xs) < 100:
        return None
    mu = sum(xs) / len(xs)
    sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
    return (imb - mu) / sd if sd > 0 else None


def ema_dev_z(d1, n=20, look=200):
    """T36: (close / EMA20 - 1) in sigmas of the previous `look` daily deviations; for the last closed day and now."""
    if len(d1) < n + 102:
        return None, None
    closes = [b[4] for b in d1]
    e = ema(closes, n)
    dev = [c / m - 1 for c, m in zip(closes[n - 1:], e)]

    def z(i):                                   # i indexes dev; std of dev[i-look:i] (past only)
        past = dev[max(0, i - look):i]
        if len(past) < 100:
            return None
        mu = sum(past) / len(past)
        sd = (sum((x - mu) ** 2 for x in past) / len(past)) ** 0.5
        return dev[i] / sd if sd > 0 else None
    return z(len(dev) - 2), z(len(dev) - 1)


def flagi(o, m1, h1, h4, d1, btc_m1):
    """Flags of the threads for one coin: list of dicts {k, gr (skoro / storona / vhod), side, txt, hit, src, status}."""
    F = []
    r = window_ratio(m1, h1, 240)
    o["obem4h"] = r2(r)
    if r is not None and r >= 3:
        k, hod, pila = next(x for x in OBEM_STAT if r >= x[0])
        F.append({"k": "obem", "gr": "skoro", "txt": f"Объём 4 ч ×{r:.1f} к норме 7 дней".replace(".", ","),
                  "hit": f"за 4 ч ход ≥5 % в {hod:.0f} %, пила {pila:.0f} % (у случайной минуты {OBEM_BASE[0]:.0f} % и "
                         f"{OBEM_BASE[1]:.0f} %)", "sila": hod, "status": "проверено"})
    m4 = mfi(h4[:-1])                          # closed 4H bars (T39: value known at the bar close)
    o["mfi_4h"] = m4
    if m4 is not None and m4 > 72:
        F.append({"k": "mfi4", "gr": "skoro", "txt": f"MFI 4H {m4:.0f} (выше 72)",
                  "hit": "активный ход ≥5 % за 4 ч в 33 % (обычно 19 %), сторона 50/50", "sila": 33, "status": "проверено"})
    m5 = mfi(bars5(m1)[:-1])                   # closed 5-minute bars
    o["mfi_5m"] = m5
    if m5 is not None and (m5 < 10 or m5 > 90):
        F.append({"k": "mfi5", "gr": "skoro", "txt": f"MFI 5м {m5:.0f} ({'ниже 10' if m5 < 10 else 'выше 90'})",
                  "hit": "старт хода ≥5 % в ближайший час в 13,5 % (у случайной минуты 5,6 %)", "sila": 13.5,
                  "status": "проверено"})
    z60, z240 = imb_z(m1, h1, 60), imb_z(m1, h1, 240)
    o["potok_z"] = {"60": r2(z60), "240": r2(z240)}
    if (z60 is not None and z60 <= -1.35) or (z240 is not None and z240 <= -1.44):
        F.append({"k": "prod", "gr": "skoro", "txt": f"Сильный перевес продавцов: z за 1 ч {fmt_z(z60)}, за 4 ч {fmt_z(z240)}",
                  "hit": "активный ход ≥5 % за 4 ч в 20 % (обычно 9 %), пила 15–18 % (обычно 35 %); сторона не задана",
                  "sila": 20, "status": "проверено"})
    ch60, ch240 = o["ch"].get("1h"), o["ch"].get("4h")
    for w, ch, z, thr in ((60, ch60, z60, 1.0), (240, ch240, z240, 2.0)):
        if ch is None or z is None:
            continue
        if (ch <= -thr and z >= 1.5) or (ch >= thr and z <= -1.5):
            who = "покупатели" if z > 0 else "продавцы"
            F.append({"k": "div", "gr": "skoro", "txt": f"Дивергенция {w} мин: цена {fmt_pct(ch)}, а перевешивают {who} (z {fmt_z(z)})",
                      "hit": "ход ≥5 % за 4 ч в 11–13 % (у случайной минуты 10–12 %) — слабо", "sila": 12,
                      "status": "проверено"})
            break
    # side context: T29 v3 BTC reversal for the coin's 4 h push
    p = o.get("push")
    if p and p["lvl"] == 2 and p["max"] < 5 and btc_m1 and o["sym"] != "BTCUSDT":
        t = {b[0]: b[4] for b in btc_m1}
        b0, bb = t.get(p["t0"]), t.get(p["t0"] - 240 * 60_000)
        if b0 and bb and p.get("btc") is not None:
            before = pct(b0, bb) * p["side"]          # BTC 4 h before the push, in the push's direction
            if before <= -1 and p["btc"] * p["side"] > 0.5:
                F.append({"k": "btc", "gr": "storona", "side": p["side"],
                          "txt": f"Разворот BTC в сторону толчка: за 4 ч до старта BTC {fmt_pct(before * p['side'])}, "
                                 f"с начала толчка {fmt_pct(p['btc'])}",
                          "hit": "до +5 % от старта 29 % (все толчки 22 %), назад к старту 33 % (39 %)", "sila": 29,
                          "status": "проверено"})
    # entry hooks under robustness check
    if r is not None and r >= 10:
        side = 1 if (m1[-1][4] >= m1[-240][1]) else -1
        F.append({"k": "t33", "gr": "vhod", "side": side,
                  "txt": f"Объём 4 ч ≥10×, всплеск {'зелёный → лонг' if side == 1 else 'красный → шорт'}",
                  "hit": "проверяется на устойчивость (итог ≈11:00)", "status": "проверяется"})
    zc, zn = ema_dev_z(d1)
    o["ema20_z"] = {"vchera": r2(zc), "sejchas": r2(zn)}
    if zc is not None and abs(zc) > 2:
        side = 1 if zc > 0 else -1
        F.append({"k": "t36", "gr": "vhod", "side": side,
                  "txt": f"1D: отклонение от EMA20 {zc:+.1f}σ на закрытии дня → {'лонг' if side == 1 else 'шорт'} по продолжению"
                         .replace(".", ","),
                  "hit": "проверяется на устойчивость (итог ≈11:00); на подборе и проверке ход ≥5 % за сутки у 57 % "
                         "против 40 % у случайного", "status": "проверяется"})
    for f in F:
        f["src"] = FLAG_SRC[f["k"]]
    return F


def fmt_z(z):
    return "—" if z is None else f"{z:+.1f}".replace(".", ",")



# ---------------------------------------------------------------- the coin card
MARKET_THR = {240: 2.0, 1440: 3.0}     # same rule as T25 v2 (T30 review 29.11): window 4 h 2 %, 24 h 3 %


def move_type(side, move, btc, idx, n):
    """«с рынком» when BTC or the other coins went the same way >= MARKET_THR[n] % since the start; «рынок + свой»
    when on top of that the coin's own move minus 1.5 x the market is still >= 5 %; else «свой»."""
    mk = max([x * side for x in (btc, idx) if x is not None], default=None)
    if mk is None or mk < MARKET_THR.get(n, 2.0):
        return "свой"
    return "рынок + свой" if move - 1.5 * mk >= 5 else "с рынком"


def push_ctx(sym, m1, n, btc_m1, idx_from, baza):
    """The stronger side's push in window n (minutes) with type and the T25 v3 base rate of its level."""
    pu, pd = push(m1, 1, n), push(m1, -1, n)
    if not (pu and pd):
        return None
    p = pu if (pu["now"], pu["max"]) >= (pd["now"], pd["max"]) else pd
    q = pd if p is pu else pu
    lvl = 2 if p["max"] >= 2 else 1 if p["max"] >= 1 else 0
    p["n"], p["lvl"] = n, lvl
    p["target5"] = p["p0"] * (1.05 if p["side"] == 1 else 0.95)
    p["vhod2"] = p["p0"] * (1.02 if p["side"] == 1 else 0.98)    # T25 v3 entry: touch of start ±2 % (stop order there)
    p["stop9"] = p["vhod2"] * (0.91 if p["side"] == 1 else 1.09)  # emergency stop -9 % (liquidation at 10x)
    sd = p["side"]                                                 # T42 exit on the push entry
    p["be_trig"] = p["vhod2"] * (1 + sd * VYHOD_T42["be_trig"] / 100)
    p["be"] = p["vhod2"] * (1 + sd * VYHOD_T42["be_fee"] / 100)
    if lvl and p["max"] < 5:
        r = baza.get((n, p["side"], lvl))
        if r:
            p["baza"] = {"reach5": r[0], "back": r[1], "neither": r[2], "n": r[3]}
    btc = None
    if btc_m1 and sym != "BTCUSDT":
        b0 = next((b[4] for b in btc_m1 if b[0] == p["t0"]), None)
        btc = pct(btc_m1[-1][4], b0)
    idx = idx_from(p["t0"], sym)         # index of the OTHER coins (T30 audit: a coin's own +500 % moved its index)
    p["btc"], p["idx"] = r2(btc), r2(idx)
    p["typ"] = move_type(p["side"], p["max"], btc, idx, n)
    p["other"] = {"side": q["side"], "now": q["now"], "max": q["max"]}
    return p


def coin_context(sym, bars, oi, fund, lsr_top, lsr_crowd, liq, wall, idx_from, btc_m1, baza):
    """Everything the page shows for one coin (facts only). `idx_from(t_ms, sym)` = % change from minute t to now of
    the equal-weight index of all coins except `sym`."""
    m1, h1, h4, d1 = bars.get("1m", []), bars.get("1h", []), bars.get("4h", []), bars.get("1d", [])
    if len(m1) < 30 or len(h1) < 48:
        return None
    c = m1[-1][4]
    now_ms = m1[-1][0] + 60_000
    out = {"sym": sym, "coin": sym.removesuffix("USDT"), "price": c, "t": m1[-1][0]}
    out["ch"] = {"1h": r2(pct(c, m1[-61][4] if len(m1) > 60 else None)),
                 "4h": r2(pct(c, m1[-241][4] if len(m1) > 240 else None)),
                 "24h": r2(pct(c, h1[-25][4] if len(h1) > 24 else None))}
    # push from the real start, windows 4 h and 24 h
    out["push"] = push_ctx(sym, m1, 240, btc_m1, idx_from, baza)
    out["push24"] = push_ctx(sym, m1, 1440, btc_m1, idx_from, baza) if len(m1) >= 1440 else None
    # trend
    out["trend"] = {"1d": trend(d1), "4h": trend(h4), "1h": trend(h1)}
    c1, c4 = [b[4] for b in h1], [b[4] for b in h4]
    out["ind"] = {"rsi_1h": rsi(c1[-200:]), "rsi_4h": rsi(c4[-200:]), "macd_1h": macd(c1[-300:]),
                  "macd_4h": macd(c4[-300:]), "mfi_1h": mfi(h1)}
    # ranges, Fibonacci of 30 d
    r7, r30 = rng(h1, 168), rng(h1, 720)
    out["r7"], out["r30"] = r7, r30
    if r30:
        lo, hi = r30["lo"], r30["hi"]
        out["fib"] = {k: lo + float(k) * (hi - lo) for k in ("0.382", "0.5", "0.618")}
    # levels
    shelves = volume_shelves(h1)
    hs, ls = swings(h1[-720:], 3)
    ext_hi = [x[1] for x in hs]
    ext_lo = [x[1] for x in ls]
    lev = {}
    for side, key in ((1, "up"), (-1, "down")):
        cand = []
        s = nearest(shelves, c, side)
        if s:
            cand.append(("полка объёма", s))
        e = nearest(ext_hi if side == 1 else ext_lo, c, side)
        if e:
            cand.append(("экстремум 1ч", e))
        w = (wall or {}).get(key)
        if w:
            cand.append(("стена стакана", w["p"]))
        if cand:
            src, lvp = min(cand, key=lambda x: abs(x[1] / c - 1))
            lev[key] = {"p": lvp, "dist": r2(abs(pct(lvp, c))), "src": src,
                        "all": {a: b for a, b in cand}}
    out["levels"] = lev
    out["wall"] = wall or None
    # compression, volume, volatility vs usual
    day_ranges = [(b[2] - b[3]) / b[4] * 100 for b in d1[-31:-1] if b[4] > 0]
    r24 = rng(h1, 24)
    usual = median(day_ranges)
    out["szhatie"] = r2((r24["hi"] / r24["lo"] - 1) * 100 / usual) if r24 and usual else None
    usual_h = median([b[5] for b in h1[-721:-1]])
    v60 = sum(b[5] for b in m1[-60:])
    out["obem"] = r2(v60 / usual_h) if usual_h else None
    q60 = sum(b[5] for b in m1[-60:])
    out["pokupki"] = r2(sum(b[6] for b in m1[-60:]) / q60 * 100) if q60 else None
    a_now = atr_pct(h1)
    a_usual = median([atr_pct(h1[: len(h1) - k]) for k in range(0, min(len(h1) - 20, 720), 24)])
    out["volat"] = r2(a_now / a_usual) if a_now and a_usual else None
    # participants
    out["oi"] = oi
    out["funding"] = fund
    out["lsr_top"], out["lsr_crowd"] = lsr_top, lsr_crowd
    out["liq"] = {k: round(v) for k, v in liq.items()} if liq else None
    out["flagi"] = flagi(out, m1, h1, h4, d1, btc_m1)
    out["skoro"] = sum(1 for f in out["flagi"] if f["gr"] == "skoro")
    out["pochemu"] = pochemu(out)
    return out


def pochemu(o):
    """Notable facts of a coin, strongest first: list of [strength 0-100, text]."""
    f = []
    for key, win in (("push", "4 ч"), ("push24", "сутки")):
        p = o.get(key)
        if not p or p["max"] < 1 or (key == "push24" and o.get("push") and o["push"]["t0"] == p["t0"]):
            continue
        side = "вверх" if p["side"] == 1 else "вниз"
        s = (f"Толчок {side} (окно {win}): {fmt_pct(p['now'] * p['side'])} от старта {hhmm(p['t0'])} "
             f"(цена {fmt_price(p['p0'])}), максимум {fmt_pct(p['max'] * p['side'])}; {p['typ']}")
        if p.get("btc") is not None or p.get("idx") is not None:
            s += f" (BTC {fmt_pct(p['btc'])}, остальные монеты {fmt_pct(p['idx'])})"
        if p.get("baza"):
            b = p["baza"]
            s += (f". В 2026 после толчка {p['lvl']} % за 4 ч: до 5 % от старта {b['reach5']:.0f} %, "
                  f"назад к старту {b['back']:.0f} %, ни то ни другое {b['neither']:.0f} %")
        if p["max"] >= 5:
            s += ". Ход 5 % уже есть"
        f.append([min(100, 40 + p["max"] * 10) - (5 if key == "push24" else 0), s])
    tr = o.get("trend") or {}
    ss = [tr.get(k, {}) and tr[k]["s"] for k in ("1d", "4h", "1h")]
    if ss and all(s == "up" for s in ss):
        f.append([55, "Тренд вверх на 1D, 4H и 1H"])
    elif ss and all(s == "down" for s in ss):
        f.append([55, "Тренд вниз на 1D, 4H и 1H"])
    ind = o.get("ind") or {}
    for k, tf in (("rsi_1h", "1H"), ("rsi_4h", "4H")):
        v = ind.get(k)
        if v is not None and (v >= 75 or v <= 25):
            f.append([45, f"RSI {tf} {v:.0f} ({'перекуплен' if v >= 75 else 'перепродан'})"])
    v = ind.get("mfi_1h")
    if v is not None and (v >= 80 or v <= 20):
        f.append([40, f"MFI 1H {v:.0f} ({'деньги заходят' if v >= 80 else 'деньги выходят'})"])
    sz = o.get("szhatie")
    if sz is not None and sz <= 0.6:
        f.append([70 - sz * 40, f"Сжатие: диапазон суток {sz:.2f} от обычного".replace(".", ",")])
    v = o.get("obem")
    if v is not None and v >= 2:
        f.append([min(90, 40 + v * 8), f"Объём за час ×{v:.1f} к обычному".replace(".", ",")])
    vo = o.get("volat")
    if vo is not None and vo >= 1.8:
        f.append([45, f"Волатильность ×{vo:.1f} к обычной".replace(".", ",")])
    oi = o.get("oi") or {}
    if oi.get("ch1h") is not None and abs(oi["ch1h"]) >= 3:
        f.append([min(85, 40 + abs(oi["ch1h"]) * 5), f"OI {fmt_pct(oi['ch1h'])} за час при цене {fmt_pct(o['ch']['1h'])}"])
    if oi.get("ch24h") is not None and abs(oi["ch24h"]) >= 15:
        f.append([45, f"OI {fmt_pct(oi['ch24h'])} за сутки при цене {fmt_pct(o['ch']['24h'])}"])
    fu = o.get("funding")
    if fu is not None and abs(fu) >= 0.05:
        who = "лонги платят шортам" if fu > 0 else "шорты платят лонгам"
        f.append([50, f"Фандинг {fu:+.3f} % ({who})".replace(".", ",")])
    lq = o.get("liq") or {}
    for k, name in (("long", "лонгов"), ("short", "шортов")):
        if lq.get(k, 0) >= 100_000:
            f.append([min(80, 40 + lq[k] / 50_000), f"За час ликвидировано {name} на {fmt_usd(lq[k])}"])
    lt = o.get("lsr_top") or {}
    if lt.get("ch1h") is not None and abs(lt["ch1h"]) >= 5:
        f.append([45, f"Крупные трейдеры L/S {lt['v']:.2f} ({fmt_pct(lt['ch1h'])} за час)".replace(".", ",", 1)])
    r30 = o.get("r30")
    if r30 and (r30["pos"] >= 90 or r30["pos"] <= 10):
        where = "верха" if r30["pos"] >= 90 else "низа"
        f.append([45, f"Цена у {where} 30-дневного диапазона ({r30['pos']:.0f} из 100)"])
    for key, name in (("up", "сверху"), ("down", "снизу")):
        lv = (o.get("levels") or {}).get(key)
        if lv and lv["dist"] is not None and lv["dist"] <= 1:
            f.append([40, f"Уровень {name} в {lv['dist']:.1f} % ({lv['src']}, {fmt_price(lv['p'])})".replace(".", ",", 1)])
    for fl in o.get("flagi") or []:
        if fl["gr"] != "vhod":
            f.append([60 if fl["gr"] == "skoro" else 55, f"{fl['txt']} — {fl['hit']} ({fl['src']})"])
    f.sort(key=lambda x: -x[0])
    return [[round(a), b] for a, b in f]


def market_block(ctx, btc, liq_tot, liq_all):
    coins = [c for c in ctx.values() if c]
    ch = lambda k: r2(sum(c["ch"][k] for c in coins if c["ch"][k] is not None) /
                      max(1, sum(1 for c in coins if c["ch"][k] is not None))) if coins else None
    up = sum(1 for c in coins if (c["ch"]["4h"] or 0) >= 2)
    dn = sum(1 for c in coins if (c["ch"]["4h"] or 0) <= -2)
    p5 = sum(1 for c in coins if c.get("push") and c["push"]["max"] >= 5)
    p2 = sum(1 for c in coins if c.get("push") and 2 <= c["push"]["max"] < 5)
    m = {"index": {"1h": ch("1h"), "4h": ch("4h"), "24h": ch("24h")}, "n": len(coins),
         "breadth": {"up2_4h": up, "down2_4h": dn, "push5": p5, "push2": p2},
         "liq_103": {k: round(v) for k, v in liq_tot.items()}, "liq_all": {k: round(v) for k, v in liq_all.items()}}
    if btc:
        m["btc"] = {k: btc.get(k) for k in ("price", "ch", "trend", "szhatie", "volat", "r7", "r30", "push", "oi",
                                              "funding")}
    facts = []
    if btc:
        tr = btc["trend"]
        facts.append(f"BTC: тренд 1D {arrow(tr['1d'])}, 4H {arrow(tr['4h'])}, 1H {arrow(tr['1h'])}; "
                     f"за 4 ч {fmt_pct(btc['ch']['4h'])}, за сутки {fmt_pct(btc['ch']['24h'])}")
        if btc.get("szhatie") is not None:
            facts.append(f"BTC: диапазон суток {btc['szhatie']:.2f} от обычного, волатильность ×{btc['volat'] or 0:.1f}"
                         .replace(".", ","))
    facts.append(f"Индекс {len(coins)} монет: за час {fmt_pct(m['index']['1h'])}, за 4 ч {fmt_pct(m['index']['4h'])}, "
                 f"за сутки {fmt_pct(m['index']['24h'])}")
    facts.append(f"За 4 ч выросли на 2 % и больше {up} монет, упали на 2 % и больше {dn}; толчок ≥5 % идёт у {p5}, "
                 f"толчок 2–5 % у {p2}")
    facts.append(f"Ликвидации за час (все монеты Binance): лонгов {fmt_usd(liq_all.get('long'))}, "
                 f"шортов {fmt_usd(liq_all.get('short'))}")
    sk = sorted((c for c in coins if c.get("skoro")), key=lambda c: -c["skoro"])
    m["skoro"] = [[c["coin"], c["skoro"]] for c in sk[:15]]
    m["expect"] = EXPECT_TXT
    if sk:
        facts.append(f"Флаги «скоро ход» у {len(sk)} монет: " + ", ".join(f"{c['coin']} ({c['skoro']})" for c in sk[:8]))
    m["facts"] = facts
    return m


def arrow(t):
    return "—" if not t else {"up": "↑", "down": "↓", "flat": "→"}[t["s"]]


# ---------------------------------------------------------------- the service
class Service:
    def __init__(self, coins, out: Path, rec_root: Path | None, baza_path: Path | None, api: Api | None = None):
        self.coins = list(dict.fromkeys(coins))
        self.out = out
        self.api = api or Api()
        self.rec = rec_root
        self.bars = {s: {tf: [] for tf in TF_MS} for s in coins}
        self.oi_hist = {}            # sym -> [(ts, oi)] hourly from openInterestHist
        self.oi_hist_at = {}         # sym -> fetch time
        self.oi_now = {}             # sym -> (ts, oi)
        self.fund = {}
        self.depth = {}              # sym -> walls
        self.bad = set()
        self.liqs = Liqs(rec_root)
        self.baza_path = baza_path
        self.baza, self.baza_src = load_baza(baza_path)
        self.baza_mtime = self._mtime(baza_path)
        self.cycle = 0
        self.last_hist = 0
        self.prognoz_path = out / "prognoz.json"

    @staticmethod
    def _mtime(p):
        try:
            return p.stat().st_mtime if p else None
        except OSError:
            return None

    def reload_baza(self):
        """T25 recomputes v3_svodka.json from time to time: a new file is taken without a restart."""
        m = self._mtime(self.baza_path)
        if m != self.baza_mtime:
            self.baza, self.baza_src = load_baza(self.baza_path)
            self.baza_mtime = m
            log(self.out, f"baza reloaded: {self.baza_src}")

    # ---- fetching
    def _klines(self, sym, tf):
        old = self.bars[sym][tf]
        if old and self.cycle % EVERY[tf] and len(old) >= 20:
            return
        if old:
            missing = int((time.time() * 1000 - old[-1][0]) // TF_MS[tf]) + 2
            limit = min(INIT[tf], max(3, missing))
        else:
            limit = INIT[tf]
        rows = self.api.get("/fapi/v1/klines", kline_weight(limit), symbol=sym, interval=tf, limit=limit)
        if rows is None and not old:
            self.bad.add(sym)
            return
        self.bars[sym][tf] = merge_bars(old, parse_klines(rows), KEEP[tf])

    def _oi(self, sym):
        if self.cycle % 5 == 0 or sym not in self.oi_now:
            r = self.api.get("/fapi/v1/openInterest", 1, symbol=sym)
            try:
                self.oi_now[sym] = (int(r["time"]), float(r["openInterest"]))
            except (TypeError, KeyError, ValueError):
                pass
        if time.time() - self.oi_hist_at.get(sym, 0) >= 3600:
            rows = self.api.get("/futures/data/openInterestHist", 1, symbol=sym, period="1h", limit=26)
            if rows:
                h = []
                for r in rows:
                    try:
                        h.append((int(r["timestamp"]), float(r["sumOpenInterest"])))
                    except (KeyError, TypeError, ValueError):
                        continue
                self.oi_hist[sym] = sorted(h)
                self.oi_hist_at[sym] = time.time()

    def _oi_ctx(self, sym):
        now = self.oi_now.get(sym)
        h = self.oi_hist.get(sym) or []
        if not now:
            return None
        ts, v = now

        def back(ms):
            c = [x for x in h if x[0] <= ts - ms]
            return c[-1][1] if c else None
        return {"v": v, "ch1h": r2(pct(v, back(3600_000))), "ch24h": r2(pct(v, back(86400_000)))}

    def _depth(self, sym):
        d = self.api.get("/fapi/v1/depth", depth_weight(500), symbol=sym, limit=500)
        m1 = self.bars[sym]["1m"]
        if d and m1:
            self.depth[sym] = walls(d, m1[-1][4])

    def fetch(self):
        live = [s for s in self.coins if s not in self.bad]
        jobs = [(s, tf) for s in live for tf in TF_MS]
        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(lambda j: self._klines(*j), jobs))
            list(ex.map(self._oi, live))
        r = self.api.get("/fapi/v1/premiumIndex", 10)
        for x in r or []:
            try:
                self.fund[x["symbol"]] = round(float(x["lastFundingRate"]) * 100, 4)
            except (KeyError, TypeError, ValueError):
                continue

    def hot(self, ctx):
        ranked = sorted((c for c in ctx.values() if c and c.get("push")), key=lambda c: -c["push"]["max"])
        return [c["sym"] for c in ranked[:HOT_DEPTH]]

    # ---- computing
    def index_from(self):
        """(t_ms, sym) -> mean % change of all coins except sym from the close of minute t to the last close."""
        closes = {}
        for s in self.coins:
            m1 = self.bars[s]["1m"]
            if m1:
                closes[s] = ({b[0]: b[4] for b in m1[-max(PUSH_WIN) - 5:]}, m1[-1][4])
        cache = {}

        def per_t(t):
            if t not in cache:
                v = {s: pct(last, d[t]) for s, (d, last) in closes.items() if t in d}
                cache[t] = (sum(v.values()), len(v), v)
            return cache[t]

        def f(t, sym=None):
            tot, n, v = per_t(t)
            if sym in v:
                tot, n = tot - v[sym], n - 1
            return tot / n if n >= 10 else None
        return f

    def compute(self):
        now_ms = int(time.time() * 1000)
        liq_ok = self.liqs.update(now_ms)
        per, tot_all = self.liqs.hour(now_ms)
        idx = self.index_from()
        btc_m1 = self.bars.get("BTCUSDT", {}).get("1m", [])
        ctx = {}
        for s in self.coins:
            if s in self.bad:
                continue
            try:
                ctx[s] = coin_context(s, self.bars[s], self._oi_ctx(s), self.fund.get(s),
                                      read_lsr(self.rec, "top_position", s, now_ms),
                                      read_lsr(self.rec, "global_account", s, now_ms),
                                      per.get(s, {"long": 0.0, "short": 0.0}) if liq_ok else None,
                                      self.depth.get(s), idx, btc_m1, self.baza)
            except Exception as e:      # one broken coin must not stop the page
                ctx[s] = None
                log(self.out, f"{s}: {type(e).__name__}: {e}")
        tot103 = {"long": sum(per.get(s, {}).get("long", 0) for s in self.coins),
                  "short": sum(per.get(s, {}).get("short", 0) for s in self.coins)}
        mk = market_block(ctx, ctx.get("BTCUSDT"), tot103, tot_all)
        return ctx, mk, liq_ok

    def prognoz(self):
        """Forecast of the T25 network (prognoz.json, written by it); None when missing or older than 15 min."""
        try:
            d = json.loads(self.prognoz_path.read_text(encoding="utf-8"))
            if time.time() - float(d.get("time", 0)) <= 900:
                return d
        except (OSError, ValueError, TypeError):
            pass
        return None

    def write(self, ctx, mk, liq_ok, took):
        pr = self.prognoz()
        coins = []
        for s in self.coins:
            c = ctx.get(s)
            if c:
                c["prognoz"] = (pr or {}).get("coins", {}).get(s)
                coins.append(c)
        data = {"version": VERSION, "time": int(time.time() * 1000), "cycle_s": round(took, 1), "coins": coins,
                "market": mk, "vyhod_t42": VYHOD_T42, "prognoz": {"est": bool(pr), "time": pr.get("time") if pr else None,
                                          "market": pr.get("market") if pr else None,
                                          "model": pr.get("model") if pr else None},
                "sources": {"baza": self.baza_src, "liq": liq_ok, "lsr": bool(self.rec),
                            "zapisi": str(self.rec) if self.rec else None},
                "bad": sorted(self.bad), "api": {"requests": self.api.requests, "errors": self.api.errors}}
        js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        atomic(self.out / "dannye.json", js)
        atomic(self.out / "dannye.js", "window.SH_DATA=" + js + ";\n")
        atomic(self.out / "status.json", json.dumps({"time": data["time"], "coins": len(coins), "bad": data["bad"],
                                                     "cycle_s": data["cycle_s"], "api": data["api"],
                                                     "version": VERSION}, ensure_ascii=False))
        if self.cycle % 5 == 0:
            self.history(data)

    def history(self, data):
        d = self.out / "istoriya"
        d.mkdir(exist_ok=True)
        day = time.strftime("%Y-%m-%d", time.gmtime(data["time"] / 1000))
        snap = {"t": data["time"], "m": {"idx": data["market"]["index"], "br": data["market"]["breadth"]},
                "c": {c["sym"]: [c["price"], c["push"] and [c["push"]["side"], c["push"]["now"], c["push"]["max"],
                                                            c["push"]["t0"], c["push"].get("typ")],
                                 [arrow(c["trend"][k]) for k in ("1d", "4h", "1h")],
                                 c["r7"] and c["r7"]["pos"], c["r30"] and c["r30"]["pos"], c["szhatie"], c["obem"],
                                 (c["oi"] or {}).get("ch1h"), c["funding"]] for c in data["coins"]}}
        with (d / f"{day}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(snap, ensure_ascii=False, separators=(",", ":")) + "\n")
        old = time.strftime("%Y-%m-%d", time.gmtime(data["time"] / 1000 - HIST_DAYS * 86400))
        for p in d.glob("*.jsonl"):
            if p.stem < old:
                try:
                    p.unlink()
                except OSError:
                    pass

    def run_once(self):
        t0 = time.time()
        self.reload_baza()
        self.fetch()
        ctx, mk, liq_ok = self.compute()
        if self.cycle % 5 == 0:      # walls of the hottest coins (used from the next cycle)
            for s in self.hot(ctx):
                self._depth(s)
        self.write(ctx, mk, liq_ok, time.time() - t0)
        self.cycle += 1
        return ctx


def atomic(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:      # the page may be reading it on Windows
            time.sleep(0.2)


def log(out: Path, msg: str):
    try:
        with (out / "log.txt").open("a", encoding="utf-8") as f:
            f.write(time.strftime("%d.%m %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def below_normal():
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def copy_page(out: Path):
    for src in (HERE / "silnyj_hod.html", HERE.parent / "backend" / "panel" / "silnyj_hod.html"):
        if src.exists():
            try:
                shutil.copyfile(src, out / "silnyj_hod.html")
            except OSError:
                pass
            return


def read_coins(path: Path):
    return [ln.strip().upper() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#") and ln.strip().upper() != "PAXGUSDT"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"E:\VivaBook\silnyj_hod")
    ap.add_argument("--coins", default=str(HERE / "coins_103.txt"))
    ap.add_argument("--zapisi", default=None, help="recordings folder (long_short, liquidations)")
    ap.add_argument("--baza", default=None, help="T25 v2_svodka.json")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        lock = socket.socket()
        lock.bind(("127.0.0.1", LOCK_PORT))
    except OSError:
        print("already running")
        return 0
    below_normal()
    coins = read_coins(Path(a.coins))
    if "BTCUSDT" not in coins:
        coins.insert(0, "BTCUSDT")
    baza = Path(a.baza) if a.baza else next((p for p in (out / "v2_svodka.json", HERE / "v2_svodka.json",
                                                        Path(r"E:\VivaBook\research\t25_analitika\rezultaty\v2_svodka.json"))
                                             if p.exists()), None)
    rec = recordings_root(a.zapisi)
    copy_page(out)
    sv = Service(coins, out, rec, baza)
    log(out, f"start {VERSION}: {len(coins)} coins, zapisi={rec}, baza={sv.baza_src}")
    while True:
        t0 = time.time()
        try:
            sv.run_once()
        except Exception as e:
            log(out, f"cycle: {type(e).__name__}: {e}")
        if a.once:
            print(json.dumps({"coins": len(sv.coins) - len(sv.bad), "bad": sorted(sv.bad), "s": round(time.time() - t0, 1)}))
            return 0
        time.sleep(max(1.0, CYCLE_S - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
