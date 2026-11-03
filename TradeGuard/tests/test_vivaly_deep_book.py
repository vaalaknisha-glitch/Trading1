"""Full order book recorder (owner 3.11.2026): local book sync, rows with the biggest levels, coin list."""
import json
import numpy as np
import pytest
from backend.vivaly import deep_book as db


def ev(U, u, pu, b=(), a=(), s='XUSDT'):
    return dict(e='depthUpdate', s=s, U=U, u=u, pu=pu, b=[[str(p), str(q)] for p, q in b], a=[[str(p), str(q)] for p, q in a])


def snap(lid, bids, asks):
    return dict(lastUpdateId=lid, bids=[[str(p), str(q)] for p, q in bids], asks=[[str(p), str(q)] for p, q in asks])


def test_sync_drops_old_events_and_applies_the_rest():
    b = db.Book()
    assert b.on_event(ev(1, 5, 0, b=[(99, 1)]), 1.0) == 'wait'
    assert b.on_event(ev(6, 12, 5, b=[(99, 3)]), 1.0) == 'wait'
    assert b.on_event(ev(13, 15, 12, a=[(101, 0)], b=[(98, 7)]), 1.0) == 'wait'
    assert b.on_snapshot(snap(10, [(99, 2), (90, 1)], [(101, 1), (110, 4)]), 2.0)
    # event 1..5 is older than the snapshot, 6..12 covers it, 13..15 follows
    assert b.bids == {99.0: 3.0, 90.0: 1.0, 98.0: 7.0} and b.asks == {110.0: 4.0}
    assert b.last_u == 15 and b.cover_bid == 90.0 and b.cover_ask == 110.0
    assert b.on_event(ev(16, 18, 15, a=[(105, 2)]), 3.0) == 'ok' and b.asks[105.0] == 2.0


def test_gap_resets_and_snapshot_older_than_events_waits():
    b = db.Book()
    b.on_event(ev(20, 25, 19), 1.0)
    assert not b.on_snapshot(snap(10, [(99, 1)], [(101, 1)]), 2.0)     # first event starts after the snapshot
    assert not b.synced and len(b.buffer) == 1
    assert b.on_snapshot(snap(22, [(99, 1)], [(101, 1)]), 3.0)
    assert b.last_u == 25
    assert b.on_event(ev(30, 31, 29), 4.0) == 'gap' and not b.synced and b.bids == {}
    # crossed book after an update -> dropped
    b2 = db.Book()
    b2.on_snapshot(snap(1, [(99, 1)], [(101, 1)]), 1.0)
    assert b2.on_event(ev(1, 2, 0, b=[(102, 1)]), 1.0) == 'gap'


def test_row_keeps_biggest_levels_bands_and_trade_range():
    s = db.Sampler()
    b = s.book('XUSDT')
    bids = [(100 - 0.1 * i, 1.0) for i in range(1, 40)] + [(98.0, 500.0), (95.0, 1000.0)]   # walls at -2 % and -5 %
    asks = [(100 + 0.1 * i, 1.0) for i in range(1, 40)] + [(101.5, 300.0)]
    b.on_snapshot(snap(1, bids, asks), 100.0)
    s.on_trade('XUSDT', dict(p='100.05', q='2', m=False))
    s.on_trade('XUSDT', dict(p='99.90', q='1', m=True))
    s.on_trade('XUSDT', dict(p='100.00', q='1', m=False))
    r = s.row('XUSDT', 100.5)
    assert r['mid'] == pytest.approx(100.0)
    assert r['bid_usdt'][0] == pytest.approx(98.0 * 500, rel=1e-5) and r['bid_bps'][0] == pytest.approx(-200, abs=0.1)
    assert r['ask_usdt'][0] == pytest.approx(101.5 * 300, rel=1e-5) and r['ask_bps'][0] == pytest.approx(150, abs=0.1)
    assert not np.any(np.isclose(r['bid_bps'], -500, atol=1))          # the -5 % wall is outside ±3 %
    assert r['bid_band'][8] == pytest.approx(98.0 * 500 + 2 * 98, rel=1e-3)   # 2.00..2.25 % band: wall + 2 small levels
    assert r['cover_bid_bps'] == pytest.approx(-500, abs=0.1)
    assert (r['high'], r['low'], r['last'], r['trades']) == (pytest.approx(100.05), pytest.approx(99.9), pytest.approx(100.0), 3)
    assert r['levels'] == len(b.bids) + len(b.asks) == 79      # 98.0 and 101.5 are both a small level and a wall
    r2 = s.row('XUSDT', 101.5)
    assert r2['trades'] == 0 and r2['high'] == pytest.approx(100.0)
    assert s.row('XUSDT', 100.0 + db.BOOK_STALE_S + 2) is None and s.row('YUSDT', 100.0) is None


def test_writer_file_reader_and_compress(tmp_path):
    s = db.Sampler()
    s.book('XUSDT').on_snapshot(snap(1, [(99, 1)], [(101, 1)]), 1_800_000_000.0)
    w = db.Writer(out=tmp_path)
    for k in range(3):
        w.add('XUSDT', s.row('XUSDT', 1_800_000_000.0 + k))
    assert w.flush(force=True) == 3
    day = db.day_of(1_800_000_000.0)
    f = tmp_path / 'XUSDT' / f'{day}.f32'
    assert len(db.read(f)) == 3 and db.DTYPE.itemsize < 600
    assert db.compress_day(day, out=tmp_path) == 1 and len(db.read(f.with_suffix('.f32.gz'))) == 3


def test_coin_list_fixed_at_first_start(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'universe', lambda: ['XRPUSDT', 'AAAUSDT', 'BBBUSDT'])
    path = tmp_path / 'coins.json'
    got = db.coins(path)
    assert got == ['BTCUSDT', 'ETHUSDT', 'XRPUSDT', 'SOLUSDT', 'AAAUSDT', 'BBBUSDT']
    monkeypatch.setattr(db, 'universe', lambda: ['CCCUSDT'])
    assert db.coins(path) == got and json.loads(path.read_text())['symbols'] == got
    assert len(db.pick_coins([f'C{i}USDT' for i in range(100)])) == db.N_COINS
