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
    bids = [(100 - 0.1 * i, 1.0) for i in range(1, 40)] + [(98.0, 500.0), (95.0, 1000.0), (80.0, 9999.0)]   # -2, -5, -20 %
    asks = [(100 + 0.1 * i, 1.0) for i in range(1, 40)] + [(101.5, 300.0)]
    b.on_snapshot(snap(1, bids, asks), 100.0)
    s.on_trade('XUSDT', dict(p='100.05', q='2', m=False))
    s.on_trade('XUSDT', dict(p='99.90', q='1', m=True))
    s.on_trade('XUSDT', dict(p='100.00', q='1', m=False))
    r = s.row('XUSDT', 100.5)
    assert r['mid'] == pytest.approx(100.0)
    # 4.11 ±15 %: the -5 % wall is the biggest, the -20 % one is outside; within ±3 % (near_*) the -2 % wall leads
    assert r['bid_usdt'][0] == pytest.approx(95.0 * 1000, rel=1e-5) and r['bid_bps'][0] == pytest.approx(-500, abs=0.1)
    assert r['bid_usdt'][1] == pytest.approx(98.0 * 500, rel=1e-5)
    assert not np.any(np.isclose(r['bid_bps'], -2000, atol=1))
    assert r['near_bid_usdt'][0] == pytest.approx(98.0 * 500, rel=1e-5) and r['near_bid_bps'][0] == pytest.approx(-200, abs=0.1)
    assert not np.any(np.isclose(r['near_bid_bps'], -500, atol=1))
    assert r['ask_usdt'][0] == pytest.approx(101.5 * 300, rel=1e-5) and r['ask_bps'][0] == pytest.approx(150, abs=0.1)
    assert db.NB == 24 and db.BAND_EDGES[12] == 3.0 and db.BAND_EDGES[-1] == 15.0
    assert r['bid_band'][8] == pytest.approx(98.0 * 500 + 2 * 98, rel=1e-3)   # 2.00..2.25 % band: wall + 2 small levels
    assert r['bid_band'][14] == pytest.approx(95.0 * 1000, rel=1e-3)          # 5..6 % band
    assert r['cover_bid_bps'] == pytest.approx(-2000, abs=0.1)
    assert (r['high'], r['low'], r['last'], r['trades']) == (pytest.approx(100.05), pytest.approx(99.9), pytest.approx(100.0), 3)
    assert r['levels'] == len(b.bids) + len(b.asks) == 80      # 98.0 and 101.5 are both a small level and a wall
    r2 = s.row('XUSDT', 101.5)
    assert r2['trades'] == 0 and r2['high'] == pytest.approx(100.0)
    assert s.row('XUSDT', 100.0 + db.BOOK_STALE_S + 2) is None and s.row('YUSDT', 100.0) is None


def test_writer_file_reader_and_compress(tmp_path):
    s = db.Sampler()
    s.book('XUSDT').on_snapshot(snap(1, [(99, 1)], [(101, 1)]), 1_800_000_000.0)
    out = tmp_path / db.DATA_NAME
    w = db.Writer(out)
    for k in range(3):
        w.add('XUSDT', s.row('XUSDT', 1_800_000_000.0 + k))
    assert w.flush(force=True) == 3
    day = db.day_of(1_800_000_000.0)
    f = out / 'XUSDT' / f'{day}.f32'
    assert len(db.read(f)) == 3 and db.DTYPE.itemsize < 800
    assert db.compress_day(day, out=out) == 1 and len(db.read(f.with_suffix('.f32.gz'))) == 3


def test_old_3pct_files_stay_readable(tmp_path):
    """The 3–4.11 files in deep_book/ have the ±3 % layout."""
    f = tmp_path / 'deep_book' / 'XUSDT' / '2026-11-03.f32'
    f.parent.mkdir(parents=True)
    rows = np.zeros(4, db.DTYPE_3)
    rows['mid'] = 7.0
    f.write_bytes(rows.tobytes())
    got = db.read(f)
    assert got.dtype == db.DTYPE_3 and len(got) == 4 and got['mid'][3] == 7.0


def tick(s, c, q):
    return dict(e='24hrMiniTicker', s=s, c=str(c), q=str(q))


def test_fixed_pool_is_the_owners_37():
    assert len(db.FIXED) == len(set(db.FIXED)) == 37 and db.N_DYNAMIC == 13
    assert db.FIXED[:7] == ['BTCUSDT', 'ETHUSDT', 'XRPUSDT', 'ADAUSDT', 'LTCUSDT', 'TRXUSDT', 'XLMUSDT']
    assert 'IOTAUSDT' not in db.FIXED


def test_dynamic_slots_pick_events_and_hold_them_two_hours():
    m = db.Movers(fixed=['BTCUSDT'], n=2, hold_s=7200)
    t0 = 1_800_000_000.0 - 1_800_000_000.0 % 60
    for k in range(31 * 60):                              # 31 minutes, a tick a second
        t = t0 + k
        wave = 1 + (0.02 if (k // 30) % 2 else -0.02)       # ±2 % swings inside every minute: «буря»
        m.on_ticker([tick('STORMUSDT', 10 * wave, 1e8), tick('PUMPXUSDT', 1 + 0.1 * k / 1860, 1e8),
                     tick('CALMUSDT', 5.0 + 0.001 * (k % 2), 1e8), tick('TINYUSDT', 10 * wave, 1e5),
                     tick('BTCUSDT', 100 * wave, 1e10)], t)
    now = t0 + 31 * 60
    sc, why = m.score('STORMUSDT', now)
    assert sc >= 1 and 'буря' in why
    sc, why = m.score('PUMPXUSDT', now)
    assert sc >= 1 and 'памп' in why
    assert m.score('CALMUSDT', now)[0] < 1 and m.score('TINYUSDT', now)[0] == 0      # too small turnover
    assert 'BTCUSDT' not in m.bars                         # fixed coins are never dynamic
    assert set(m.pick(now)) == {'STORMUSDT', 'PUMPXUSDT'}
    # an hour later both are calm, a new one fills nothing: the event coins keep their slots for 2 h
    m.bars['STORMUSDT'] = {}
    m.bars['PUMPXUSDT'] = {}
    assert set(m.pick(now + 3600)) == {'STORMUSDT', 'PUMPXUSDT'}
    assert m.pick(now + 7300) == []                     # 2 h later the slots are free again


def test_dynamic_slots_survive_a_restart(tmp_path):
    m = db.Movers(fixed=[], n=13)
    m.held, m.why, m.slots = {'AUSDT': 1000.0, 'BUSDT': 50.0}, {'AUSDT': 'буря'}, ['AUSDT', 'BUSDT']
    p = tmp_path / 'dynamic.json'
    m.save(p)
    m2 = db.Movers(fixed=[], n=13, hold_s=7200)
    m2.load(p, 1000.0 + 7000)
    assert m2.slots == ['AUSDT'] and m2.why == {'AUSDT': 'буря'}      # BUSDT's event is older than 2 h


def test_recorder_connections_fixed_then_dynamic(monkeypatch, tmp_path):
    monkeypatch.setattr(db, 'OUT', tmp_path / 'deep_book')
    monkeypatch.setattr(db, 'data_root', lambda: tmp_path / 'E')
    rec = db.Recorder()
    rec.fixed = list(db.FIXED)
    rec.movers.slots = ['AUSDT', 'BTCUSDT', 'CUSDT']
    last = rec.parts() - 1                     # 22.11: FIXED_MAX places in groups of 13, then the dynamic connection
    assert last * db.STREAMS_PER_CONNECTION >= db.FIXED_MAX and len(rec.group(0)) == 13 and len(rec.group(2)) == 11
    assert rec.group(3) == [] and rec.group(last) == ['AUSDT', 'CUSDT'] and rec.symbols[-2:] == ['AUSDT', 'CUSDT'] and len(rec.symbols) == 39
    assert rec.data == tmp_path / 'E' / db.DATA_NAME and rec.disk_low()           # E folder missing: paused


def test_free_slots_are_filled_only_with_listed_perps():
    """4.11 on the PC: 9 event coins + 4 fillers that exchangeInfo does not list as perpetuals -> 4 slots stayed empty."""
    m = db.Movers(fixed=[], n=3)
    m.allowed = {'AUSDT', 'BUSDT', 'CUSDT'}
    t0 = 1_800_000_000.0
    for k in range(31 * 60):
        m.on_ticker([tick('AUSDT', 5 + 0.01 * (k % 2), 1e8), tick('XSTOCKUSDT', 5 + 0.03 * (k % 2), 1e8),
                     tick('BUSDT', 5 + 0.02 * (k % 2), 1e8)], t0 + k)
    assert m.pick(t0 + 31 * 60) == ['BUSDT', 'AUSDT']


def test_non_latin_symbols_are_never_dynamic(tmp_path):
    """4.11 night on the PC: 龙虾USDT took a slot and its snapshot request failed every 10 s (UnicodeEncodeError)."""
    m = db.Movers(fixed=[], n=3)
    t0 = 1_800_000_000.0
    for k in range(31 * 60):
        w = 1 + (0.02 if (k // 30) % 2 else -0.02)
        m.on_ticker([tick('龙虾USDT', 10 * w, 1e8), tick('AUSDT', 10 * w, 1e8)], t0 + k)
    assert m.pick(t0 + 31 * 60) == ['AUSDT']
    p = tmp_path / 'dynamic.json'
    p.write_text('{"held": {"龙虾USDT": %f, "AUSDT": %f}}' % (t0, t0), encoding='utf8')
    m2 = db.Movers(fixed=[], n=3)
    m2.load(p, t0 + 60)
    assert m2.slots == ['AUSDT']


def test_rest_guard_holds_snapshots_after_429_418_and_high_weight():
    """22.11 18:45–19:02 PC: 429 then 418 (IP ban); the recorder asked again every 10 s. Now it waits Retry-After."""
    g = db.RestGuard()
    now = 1_800_000_000.0
    assert g.wait_s(now) == 0
    assert g.refused(429, {'Retry-After': '30'}, now) == 60          # at least 60 s
    assert g.wait_s(now + 1) == 59
    assert g.refused(418, {'Retry-After': '120'}, now + 61) == 240    # repeated: doubled
    assert g.bans == 1 and g.wait_s(now + 300) > 0
    g.ok({'X-MBX-USED-WEIGHT-1M': '2000'}, now + 400)
    assert g.strikes == 0 and g.wait_s(now + 401) > 0                 # the IP's weight this minute is high
    assert g.wait_s(now + 400 + 61) == 0                              # next minute: counter starts again
