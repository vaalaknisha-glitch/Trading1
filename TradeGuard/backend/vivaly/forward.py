"""Forward check of the working AI for the pages (owner 26.10: a "thermometer", it never stops trading by itself).

Every hour training scores each recipe's working model on the hours after its training, which it has not seen
(ledger.json, train.update_ledger). Here: the chosen recipe's record over the last 24 / 72 scored hours in plain
numbers (trades, % per trade after costs, longs / shorts) and a warning flag when it clearly loses money. The record
ends about 6 h before now (a decision is scored only when its whole trade is in the data).
"""
from . import train

WINDOWS = (24, 72)          # hours back from the last scored hour
MIN_HOURS = 12              # less than this in a window: "collecting", no verdict
MIN_TRADES = 30             # same for trades
ALERT_MEAN_PCT = -0.10      # mean result per trade after costs (% of price) at or below this over 24 h = warning
_cache = dict(key=None, ledger={})


def ledger():
    """ledger.json, re-read only when it changed (training rewrites it once an hour)."""
    try:
        st = train.LEDGER.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return _cache['ledger']      # training rewrites the file: keep the last read while it is being replaced
    if key != _cache['key']:
        _cache.update(key=key, ledger=train.read_ledger())
    return _cache['ledger']


def window(entries, start):
    """Sum of the scored hours that end after `start`."""
    es = [e for e in entries if e['hi'] > start and e.get('total') is not None]
    hours = sum(e['hi'] - e['lo'] for e in es) / 3600
    out = dict(hours=round(hours, 1), trades=sum(int(e.get('trades') or 0) for e in es))
    for k in ('total', 'long_total', 'short_total'):
        out[k] = round(sum(float(e.get(k) or 0) for e in es), 3)
    out['long'] = sum(int(e.get('long') or 0) for e in es)
    out['short'] = sum(int(e.get('short') or 0) for e in es)
    out['mean'] = round(out['total'] / out['trades'], 4) if out['trades'] else None
    out['per_day'] = round(out['total'] / hours * 24, 3) if hours else None
    if hours < MIN_HOURS or out['trades'] < MIN_TRADES:
        out['state'] = 'collecting'
    elif out['mean'] <= ALERT_MEAN_PCT:
        out['state'] = 'bad'
    else:
        out['state'] = 'ok'
    return out


def summary(book=None, recipe=None):
    """{recipe, until, windows: {24: {...}, 72: {...}}, alert} for the working recipe."""
    if recipe is None:
        recipe = (train.champion_info() or {}).get('recipe')
    if book is None:
        book = ledger().get(recipe) if recipe else None
    entries = (book or {}).get('entries') or []
    until = max((e['hi'] for e in entries), default=None)
    wins = {h: window(entries, until - h * 3600) for h in WINDOWS} if until else {}
    return dict(recipe=recipe, until=until, windows=wins, alert=bool(wins) and wins[WINDOWS[0]]['state'] == 'bad',
                limits=dict(min_hours=MIN_HOURS, min_trades=MIN_TRADES, alert_mean_pct=ALERT_MEAN_PCT))
