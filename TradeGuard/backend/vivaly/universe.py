"""Which coins the bot trades on a day, the same rule for today and for every past day (owner 26.10: by volatility).

A coin is in the list of day d when, over the vol_days whole days before d, its median daily turnover is at least
min_turnover_usdt (slippage stays honest) and it was listed min_listing_days before d; of those, the universe_size
coins with the largest mean daily range (high - low) / close. BTC and ETH are always in (every coin's features use them).
Training uses a coin only on the days it was in the list, so the AI does not learn only on today's survivors.
History file: data/vivaly/universe_history.json {"days": {"<day number>": [symbols]}, "t": time}.
"""
import json
import time
import numpy as np
from .config import HOME

PATH = HOME / 'universe_history.json'
ALWAYS = ('BTCUSDT', 'ETHUSDT')
DAY = 86400


def daily(rows):
    """Binance 1d klines -> (day numbers, range fraction, quote turnover)."""
    if not rows:
        return np.empty(0, np.int64), np.empty(0), np.empty(0)
    a = np.array([[r[0] // 86400000, float(r[2]), float(r[3]), float(r[4]), float(r[7])] for r in rows])
    close = np.where(a[:, 3] > 0, a[:, 3], np.nan)
    return a[:, 0].astype(np.int64), (a[:, 1] - a[:, 2]) / close, a[:, 4]


def lists(stats, listed, days, size, min_turnover, vol_days=14, min_listing_days=7):
    """Coin list for every day in `days`. stats: symbol -> daily() arrays; listed: symbol -> listing day number.
    Only whole days before d count (the list of today is known at 00:00 UTC)."""
    out = {}
    for d in days:
        score = {}
        for sym, (day, rng, turn) in stats.items():
            if listed.get(sym, 0) > d - min_listing_days:
                continue
            w = (day >= d - vol_days) & (day < d)
            if w.sum() < vol_days // 2 or not np.isfinite(rng[w]).any():
                continue
            if np.median(turn[w]) < min_turnover:
                continue
            score[sym] = float(np.nanmean(rng[w]))
        picked = sorted(score, key=lambda s: -score[s])[:size]
        out[int(d)] = picked + [s for s in ALWAYS if s not in picked]
    return out


def save(history):
    tmp = PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(days={str(k): v for k, v in sorted(history.items())}, t=time.time())),
                   encoding='utf8')
    tmp.replace(PATH)


def load():
    """Day number -> symbols; {} when not computed yet."""
    try:
        return {int(k): v for k, v in json.loads(PATH.read_text(encoding='utf8'))['days'].items()}
    except (OSError, ValueError, KeyError):
        return {}


def members(history, first_day, last_day):
    """Symbol -> set of day numbers in [first_day, last_day] when the coin was in the list."""
    out = {}
    for d, syms in history.items():
        if first_day <= d <= last_day:
            for s in syms:
                out.setdefault(s, set()).add(d)
    return out
