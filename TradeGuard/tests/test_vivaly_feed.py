"""27.10: Binance stream drops — streams over several connections, drop log, REST fallback for lost minutes / quotes,
no silent skip of an entry round."""
import asyncio
import json
import time
import numpy as np
import pytest
from types import SimpleNamespace
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close
from backend.vivaly import engine as engine_mod
from backend.vivaly import feed as feed_mod
from backend.vivaly.bars import COLS, C
from backend.vivaly.config import Settings
from backend.vivaly.engine import Ring
from backend.vivaly.feed import CONNECTIONS, Feed

SYMS = [f'C{i}USDT' for i in range(100)]


def test_streams_spread_over_connections_and_stable():
    f = Feed()
    for route, n in CONNECTIONS.items():
        parts = [f.streams(route, SYMS, i) for i in range(n)]
        flat = [s for p in parts for s in p]
        assert sorted(flat) == sorted(f.streams(route, SYMS, 0) + [s for i in range(1, n) for s in parts[i]])
        assert len(flat) == len(set(flat)) == len(SYMS) * (2 if route == 'public' else 3)
        assert all(len(p) < len(flat) for p in parts)               # no connection carries everything
        # a coin leaving the list does not move any other coin to another connection
        fewer = [f.streams(route, SYMS[1:], i) for i in range(n)]
        for a, b in zip(parts, fewer):
            assert set(b) <= set(a)
    assert set(f.ws_state) == {'public0', 'public1', 'public2', 'public3', 'market0', 'market1'}


def test_close_info_names_who_closed():
    ours = ConnectionClosedError(None, Close(1011, 'keepalive ping timeout'))
    assert Feed.close_info(ours) == {'sent': '1011 keepalive ping timeout'}
    theirs = ConnectionClosedError(Close(1008, 'too slow'), None)
    assert Feed.close_info(theirs) == {'rcvd': '1008 too slow'}
    assert Feed.close_info(TimeoutError()) == {}


def test_last_minutes_parses_rest_and_skips_the_open_candle(monkeypatch):
    f = Feed()
    now = 1_790_000_000 // 60 * 60 + 30
    monkeypatch.setattr(f, 'now', lambda: now)
    def k(t, close):
        return [t * 1000, '1', '2', '0.5', str(close), '10', t * 1000 + 59999, '15', 7, '4', '6', '0']
    async def get(path, weight=1, **params):
        assert path == '/fapi/v1/klines' and params['limit'] < 100 and weight == 1
        return [k(now - 150, 1.1), k(now - 90, 1.2), k(now - 30, 1.3)]      # the last one is still open
    monkeypatch.setattr(f, 'get', get)
    rows = asyncio.run(f.last_minutes('XUSDT', now - 150, now))
    assert [t for t, _ in rows] == [now - 150, now - 90]
    t, row = rows[1]
    assert row[C['close']] == 1.2 and row[C['quote_volume']] == 15 and row[C['taker_buy_quote']] == 6
    assert np.isnan(row[C['spread_bps']])


def test_rest_quotes_only_for_stale_coins(monkeypatch):
    f = Feed()
    now = 1_790_000_000.0
    monkeypatch.setattr(f, 'now', lambda: now)
    f.quotes = {'AUSDT': dict(bid=1, ask=1.1, t=now - 2), 'BUSDT': dict(bid=5, ask=5.1, t=now - 60)}
    seen = []
    f.on_quote = lambda s, b, a, t: seen.append(s)
    async def get(path, weight=1, **params):
        assert path == '/fapi/v1/ticker/bookTicker' and weight == 5
        return [dict(symbol=s, bidPrice='2', askPrice='2.1') for s in ('AUSDT', 'BUSDT', 'CUSDT', 'DUSDT')]
    monkeypatch.setattr(f, 'get', get)
    got = asyncio.run(f.rest_quotes(['AUSDT', 'BUSDT', 'CUSDT']))
    assert got == 2 and seen == ['BUSDT', 'CUSDT']
    assert f.quotes['AUSDT']['bid'] == 1 and f.quotes['BUSDT']['bid'] == 2 and 'DUSDT' not in f.quotes


def test_health_and_drop_log(tmp_path, monkeypatch):
    monkeypatch.setattr(feed_mod, 'WS_LOG', tmp_path / 'ws.log')
    f = Feed()
    now = time.time()
    monkeypatch.setattr(f, 'now', lambda: now)
    f.quotes = {s: dict(bid=1, ask=1, t=now - (1 if i < 70 else 60)) for i, s in enumerate(SYMS)}
    f.down_since = {'public1': now - 40}
    f.drops.extend([dict(t=now - 10, conn='public1', error='x'), dict(t=now - 7200, conn='market0', error='y')])
    f.lags.extend([(now - 5, 0.3), (now - 600, 4.0)])
    h = f.health(SYMS)
    assert h['quotes_fresh'] == 70 and h['coins'] == 100 and h['down_s'] >= 40 and h['drops_1h'] == 1
    assert h['drops_1h_by_conn']['public1'] == 1 and h['loop_lag_1m'] == 0.3 and h['loop_lag_1h'] == 4.0
    f.log(dict(kind='DROP', conn='public1'))
    row = json.loads((tmp_path / 'ws.log').read_text(encoding='utf8'))
    assert row['kind'] == 'DROP' and 'utc' in row and 'pc' in row


def ring_with_hole(t0, n=1500, hole=()):
    t = t0 + 60 * np.arange(n)
    x = np.full((n, len(COLS)), np.nan)
    x[:, C['close']] = 1.0
    for h in hole:
        x[h, C['close']] = np.nan
    return Ring(1440 * 3, t, x), t


def engine_stub(rings, feed):
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.rings, e.feed, e.buffer, e.errors = rings, feed, {}, {}
    class P:
        positions = {}
        def bar(self, *a):
            return []
    e.paper = P()
    e.settings = Settings(entry_mode='scalp15')   # the AI round: «Контр-пробой» (1.11) has its own round
    e.real = SimpleNamespace(state=dict(positions={}), armed=False, client=None)
    return e


def test_repair_fills_only_lost_minutes():
    t0 = 1_790_000_000 // 60 * 60
    ring, t = ring_with_hole(t0, hole=(1490, 1495))
    asked = []
    class F:
        def now(self):
            return float(t[-1] + 90)
        async def last_minutes(self, sym, start, end):
            asked.append((sym, start, end))
            rows = []
            for m in range(start, end, 60):
                row = np.full(len(COLS), np.nan)
                row[C['close']] = 2.0
                rows.append((m, row))
            return rows
    e = engine_stub({'XUSDT': ring}, F())
    filled = asyncio.run(e.repair(['XUSDT'], int(t[1480]), int(t[-1]) + 120))
    assert filled == 1
    _, x = ring.view()
    assert np.isfinite(x[:, C['close']]).all()
    assert x[-11, C['close']] == 2.0 and x[-6, C['close']] == 2.0      # the two holes
    assert x[-1, C['close']] == 2.0 and ring.last == t[-1] + 60        # the minute after the stream's last
    assert x[-3, C['close']] == 1.0                                    # known minutes untouched
    assert len(e.buffer['XUSDT']) == 3                                 # only new minutes go to the bar files


def test_round_without_candles_is_not_silent(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, 'HOME', tmp_path)
    t0 = 1_790_000_000 // 300 * 300
    ring, t = ring_with_hole(t0)
    boundary = int(t[-1]) + 5 * 60                                      # 4 closed minutes missing
    class F:
        quotes = {}
        def now(self):
            return float(boundary + 4)
        async def last_minutes(self, sym, start, end):
            return []                                                   # REST does not have them either
        async def rest_quotes(self, syms):
            return 0
    e = engine_stub({'XUSDT': ring}, F())
    e.universe, e.ready, e.model = ['XUSDT'], {'XUSDT'}, {'id': 'm'}
    e.load_model = lambda: None
    async def no_sleep(_s):
        return None
    monkeypatch.setattr(engine_mod.asyncio, 'sleep', no_sleep)
    asyncio.run(e.decide(boundary))
    assert e.last_round['t'] == boundary and 'пропущен' in e.last_round['note'] and e.last_round['late_candles'] == 1
    row = json.loads((tmp_path / 'rounds.log').read_text(encoding='utf8'))
    assert row['skipped'] and row['coins'] == 0 and row['late_candles'] == 1


def test_feed_waits_for_next_minute_when_the_ip_weight_is_high_22_11():
    """Owner 22.11 19:01 PC: Binance -1003 refused real's key while the bot, the recorders and the «Стакан v3» service
    together pushed the IP towards 2400. The feed reads Binance's IP-wide counter and holds its calls to the next minute."""
    import time as _t
    from backend.vivaly import feed as feed_mod
    f = feed_mod.Feed.__new__(feed_mod.Feed)
    f.note_ip_weight({'x-mbx-used-weight-1m': '900'})
    assert getattr(f, 'ip_hold_until', 0.0) == 0.0
    f.note_ip_weight({'x-mbx-used-weight-1m': str(feed_mod.IP_WEIGHT_SOFT + 1)})
    now = _t.time()
    assert now < f.ip_hold_until <= now - now % 60 + 61.5
    f.ip_hold_until = 0.0
    f.note_ip_weight({})                       # no header: nothing changes
    assert f.ip_hold_until == 0.0
