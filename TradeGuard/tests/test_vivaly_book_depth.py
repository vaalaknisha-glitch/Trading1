"""Book depth ±0.2…5 % every 30 s in the Binance archive bookDepth format (owner 6.11.2026)."""
import calendar
import gzip
import json
import time
import pytest
from backend.vivaly import book_depth as bd
from backend.vivaly.deep_book import Book


def snap(lid, bids, asks):
    return dict(lastUpdateId=lid, bids=[[str(p), str(q)] for p, q in bids], asks=[[str(p), str(q)] for p, q in asks])


def ev(U, u, pu, b=(), a=(), s='XUSDT'):
    return dict(e='depthUpdate', s=s, U=U, u=u, pu=pu, b=[[str(p), str(q)] for p, q in b], a=[[str(p), str(q)] for p, q in a])


T = float(calendar.timegm((2026, 11, 6, 13, 0, 30, 0, 0, 0)))


def book_100():
    """Mid 100: a bid every 0.1 from 99.95 (1 coin), asks at 100.05 (1), 100.5 (2), 101.5 (10), 104 (5); a far bid at 90."""
    b = Book()
    bids = [(round(99.95 - 0.1 * i, 2), 1.0) for i in range(59)] + [(90.0, 50.0)]
    asks = [(100.05, 1.0), (100.5, 2.0), (101.5, 10.0), (104.0, 5.0)]
    bd.start_book(b, snap(1, bids, asks), T)
    return b


def test_lines_match_the_archive_format_and_are_cumulative():
    b = book_100()
    lines = bd.depth_lines(b, T)
    assert len(lines) == 12
    rows = [ln.strip().split(',') for ln in lines]
    assert [r[1] for r in rows] == ['-5.00', '-4.00', '-3.00', '-2.00', '-1.00', '-0.20', '0.20', '1.00', '2.00', '3.00', '4.00', '5.00']
    assert all(r[0] == '2026-11-06 13:00:30' for r in rows)
    v = {float(r[1]): (float(r[2]), float(r[3]), r[4]) for r in rows}
    # mid = 100; +0.2 % reaches 100.2 -> only 100.05; +1 % (101) -> 100.05 + 100.5; +2 % -> + 101.5; +5 % -> + 104
    assert v[0.2][0] == pytest.approx(1) and v[0.2][1] == pytest.approx(100.05)
    assert v[1.0][0] == pytest.approx(3) and v[1.0][1] == pytest.approx(100.05 + 201)
    assert v[2.0][0] == pytest.approx(13) and v[5.0][0] == pytest.approx(18)
    # bids: -0.2 % (99.8) -> 99.95, 99.85; -1 % (99) -> 99.95 … 99.05 = 10 levels; -5 % (95) -> 99.95 … 95.05 = 50, not 90
    assert v[-0.2][0] == pytest.approx(2) and v[-1.0][0] == pytest.approx(10)
    assert v[-5.0][0] == pytest.approx(50)
    # fewer than 1000 levels in the snapshot: the whole side is known
    assert all(x[2] == '1' for x in v.values())


def test_full_flag_is_0_beyond_a_snapshot_with_1000_levels():
    b = Book()
    bids = [(100 - 0.001 * i, 1.0) for i in range(1, 1001)]     # 1000 levels down to 99.0 (-1 %)
    asks = [(100 + 0.001 * i, 1.0) for i in range(1, 1001)]
    bd.start_book(b, snap(1, bids, asks), T)
    v = {float(ln.split(',')[1]): ln.strip().split(',')[4] for ln in bd.depth_lines(b, T)}
    assert v[-0.2] == '1' and v[0.2] == '1'
    assert v[-2.0] == '0' and v[2.0] == '0' and v[-5.0] == '0'


def test_unsynced_book_gives_nothing():
    b = Book()
    b.on_event(ev(1, 2, 0, b=[(99, 1)]), T)
    assert bd.depth_lines(b, T) == []


def test_recorder_writes_csv_that_read_and_recent_understand(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, 'OUT', tmp_path / 'c')
    monkeypatch.setattr(bd, 'data_root', lambda setting=None: tmp_path)
    monkeypatch.setattr(bd, 'universe', lambda: ['XUSDT', 'YUSDT'])
    rec = bd.Recorder()
    rec.refresh_symbols(force=True)
    rec.books['XUSDT'] = book_100()
    assert rec.write(T) == 1                       # YUSDT has no book yet
    rec.books['XUSDT'].got = T + 30
    assert rec.write(T + 30) == 1
    f = tmp_path / 'book_depth' / 'XUSDT' / 'XUSDT-bookDepth-2026-11-06.csv'
    text = f.read_text(encoding='utf8')
    assert text.startswith('timestamp,percentage,depth,notional,full\n') and text.count('timestamp') == 1
    assert text.count('\n') == 1 + 24
    d = bd.read(f)
    assert len(d['t']) == 24 and d['t'][0] == T and d['t'][-1] == T + 30
    r = bd.recent('XUSDT', seconds=600, now=T + 31, out=tmp_path / 'book_depth')
    t, notional, full = r[1.0]
    assert list(t) == [T, T + 30] and notional[0] == pytest.approx(301.05) and list(full) == [1, 1]
    # pandas readers of the archive: same column names
    pd = pytest.importorskip('pandas')
    x = pd.read_csv(f)
    assert list(x.columns[:4]) == ['timestamp', 'percentage', 'depth', 'notional']
    assert sorted(x.percentage.unique()) == sorted(bd.PCTS)
    # stale book (connection gap) is skipped
    assert rec.write(T + 200) == 0


def test_half_written_line_is_cut_and_day_is_gzipped(tmp_path):
    f = tmp_path / 'XUSDT' / 'XUSDT-bookDepth-2026-11-05.csv'
    f.parent.mkdir()
    f.write_text(bd.HEADER + '2026-11-05 00:00:00,1.00,3,301.1,1\n2026-11-05 00:00:30,1.0', encoding='utf8')
    assert bd.whole_lines(f) == len('2026-11-05 00:00:30,1.0')
    assert f.read_text(encoding='utf8').endswith('301.1,1\n')
    assert bd.compress_day('2026-11-05', tmp_path) == 1
    gz = f.with_name(f.name + '.gz')
    assert gz.exists() and not f.exists()
    assert len(bd.read(gz)['t']) == 1


def test_weight_guard_waits_for_the_next_minute_and_after_429():
    s = bd.Snapshots()
    now = 1_800_000_010.0                          # 10 s into a minute
    s.note({'X-MBX-USED-WEIGHT-1M': '500'}, now)
    assert s.wait_s(now) == 0
    s.note({'X-MBX-USED-WEIGHT-1M': str(bd.WEIGHT_SOFT + 1)}, now)
    assert 40 < s.wait_s(now + 10) <= 51
    assert s.wait_s(now + 60) == 0                 # a new minute: Binance's counter starts again
    s.hold_until = now + 120
    assert s.wait_s(now) == pytest.approx(120)


def test_only_changed_connections_reconnect(tmp_path, monkeypatch):
    import asyncio
    monkeypatch.setattr(bd, 'OUT', tmp_path / 'c')
    monkeypatch.setattr(bd, 'data_root', lambda setting=None: tmp_path)
    coins = [f'C{i}USDT' for i in range(30)]
    monkeypatch.setattr(bd, 'universe', lambda: coins)
    rec = bd.Recorder()
    rec.refresh_symbols(force=True)
    assert rec.parts() == 3 and rec.group(0) == coins[:25] and rec.group(1) == coins[25:]
    rec.changed = {f'depth{p}': asyncio.Event() for p in range(3)}
    rec.groups = {p: rec.group(p) for p in range(3)}
    coins = coins + ['NEWUSDT']
    rec.refresh_symbols(force=True)
    assert not rec.changed['depth0'].is_set() and rec.changed['depth1'].is_set()


def test_a_coin_leaving_does_not_move_the_others(tmp_path, monkeypatch):
    """Owner 8.11: 96 -> 94 coins shifted the list, all 4 connections resynced every book (a 4-min hole)."""
    import asyncio
    monkeypatch.setattr(bd, 'OUT', tmp_path / 'c')
    monkeypatch.setattr(bd, 'data_root', lambda setting=None: tmp_path)
    coins = [f'C{i:02d}USDT' for i in range(60)]
    monkeypatch.setattr(bd, 'universe', lambda: coins)
    rec = bd.Recorder()
    rec.refresh_symbols(force=True)
    rec.n_parts = rec.parts()
    assert rec.n_parts == 4 and rec.group(0) == coins[:25] and rec.group(2) == coins[50:]
    rec.changed = {f'depth{p}': asyncio.Event() for p in range(4)}
    rec.groups = {p: rec.group(p) for p in range(4)}
    for s in coins:
        rec.books[s] = book_100()
    before = {p: rec.group(p) for p in range(4)}
    coins = [s for s in coins if s not in ('C03USDT', 'C04USDT')] + ['NEWUSDT', 'NEW2USDT']
    rec.refresh_symbols(force=True)
    assert rec.group(1) == before[1] and rec.group(2) == before[2]
    assert rec.group(0) == [s for s in before[0] if s not in ('C03USDT', 'C04USDT')] + ['NEWUSDT', 'NEW2USDT']
    assert rec.changed['depth0'].is_set() and not rec.changed['depth1'].is_set() and not rec.changed['depth2'].is_set()
    assert 'C03USDT' not in rec.books and rec.books['C05USDT'].synced     # kept books are not reset
    rec.on_depth(ev(1, 2, 0, b=[(99, 1)], s='C03USDT'))                     # a late event of a coin that left
    assert 'C03USDT' not in rec.books and 'C03USDT' not in rec.need


def test_snapshots_go_faster_while_the_weight_is_low():
    s = bd.Snapshots()
    now = 1_800_000_010.0
    s.note({'X-MBX-USED-WEIGHT-1M': '300'}, now)
    assert s.gap_s(now) == bd.FAST_GAP_S
    s.note({'X-MBX-USED-WEIGHT-1M': str(bd.WEIGHT_FAST)}, now)
    assert s.gap_s(now + 5) == bd.SNAPSHOT_GAP_S
    assert s.gap_s(now + 60) == bd.FAST_GAP_S                # a new minute: the counter starts again


def test_watchdog_knows_the_depth_recorder(tmp_path):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'restart_helper.py'
    spec = importlib.util.spec_from_file_location('rh_depth', path)
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)
    assert rh.SERVICES['depth'][1:] == ('TradeGuard-Book-Depth', 'backend.vivaly.book_depth')
    st = tmp_path / 's.json'
    now = 1_800_000_000.0
    st.write_text(json.dumps(dict(t=now - 5, last_write=now - 20, coins=97, fresh_books=95)), encoding='utf-8')
    assert rh.book_state(now, st) == 'ok'
