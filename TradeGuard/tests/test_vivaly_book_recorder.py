"""Per-second order book recorder (owner 1.11.2026): rows, files, reader, day compression, coin list."""
import gzip
import json
import time
import numpy as np
import pytest
from backend.vivaly import book_recorder as br


def depth(sym, mid=100.0, n=10):
    return dict(e='depthUpdate', s=sym, b=[[str(mid - 0.1 * (i + 1)), str(1.0 + i)] for i in range(n)],
                a=[[str(mid + 0.1 * (i + 1)), str(2.0 + i)] for i in range(n)])


def test_row_has_levels_flow_and_age():
    s = br.Sampler()
    t0 = 1_800_000_000.0
    s.on_depth('XUSDT', depth('XUSDT'), t0 - 0.3)
    s.on_trade('XUSDT', dict(e='aggTrade', s='XUSDT', p='100.05', q='2', m=False))   # market buy 200.1 USDT
    s.on_trade('XUSDT', dict(e='aggTrade', s='XUSDT', p='99.95', q='1', m=True))     # market sell 99.95 USDT
    r = s.row('XUSDT', t0)
    assert r is not None and r['mid'] == pytest.approx(100.0) and r['trades'] == 2
    assert r['buy_usdt'] == pytest.approx(200.1, rel=1e-5) and r['sell_usdt'] == pytest.approx(99.95, rel=1e-5)
    assert r['last'] == pytest.approx(99.95)
    assert r['bid_bps'][0] == pytest.approx(-10.0, abs=0.01) and r['ask_bps'][0] == pytest.approx(10.0, abs=0.01)
    assert r['bid_usdt'][0] == pytest.approx(99.9, rel=1e-5) and r['ask_usdt'][9] == pytest.approx(101.0 * 11, rel=1e-5)
    assert 250 < r['book_age_ms'] < 350
    # the trade second was consumed, the next second has no trades but the same book
    r2 = s.row('XUSDT', t0 + 1)
    assert r2['trades'] == 0 and r2['buy_usdt'] == 0 and r2['last'] == pytest.approx(100.0)


def test_stale_or_missing_book_gives_no_row():
    s = br.Sampler()
    assert s.row('YUSDT', 10.0) is None
    s.on_depth('YUSDT', depth('YUSDT'), 10.0)
    assert s.row('YUSDT', 10.0 + br.BOOK_STALE_S + 1) is None and s.counts['dropped'] == 2
    s.on_depth('ZUSDT', dict(e='depthUpdate', s='ZUSDT', b=[], a=[]), 10.0)      # empty book is ignored
    assert 'ZUSDT' not in s.book


def test_writer_appends_and_reader_reads_plain_and_gz(tmp_path, monkeypatch):
    monkeypatch.setattr(br, 'OUT', tmp_path)
    monkeypatch.setattr(br, 'data_root', lambda setting=None: br.HOME)   # 22.11: never the real recordings folder (on the PC it wrote E:\\VivaBook\\book\\AUSDT)
    w = br.Writer(tmp_path)
    s = br.Sampler()
    t0 = float(int(time.mktime(time.strptime('2026-11-01 12:00:00', '%Y-%m-%d %H:%M:%S'))))
    for i in range(5):
        s.on_depth('AUSDT', depth('AUSDT', 50.0 + i), t0 + i)
        w.add('AUSDT', s.row('AUSDT', t0 + i))
    assert w.flush() == 0                  # too early
    assert w.flush(force=True) == 5
    day = br.day_of(t0)
    rows = br.read(br.path_of('AUSDT', day))
    assert len(rows) == 5 and rows['t'][0] == t0 and rows['mid'][4] == pytest.approx(54.0)
    assert rows['bid_usdt'].shape == (5, br.LEVELS)
    # a second flush appends, a day change compresses yesterday
    s.on_depth('AUSDT', depth('AUSDT'), t0 + 5)
    w.add('AUSDT', s.row('AUSDT', t0 + 5))
    w.flush(force=True)
    assert len(br.read(br.path_of('AUSDT', day))) == 6
    assert br.compress_day(day) == 1
    gz = br.path_of('AUSDT', day).with_suffix('.f32.gz')
    assert gz.exists() and not br.path_of('AUSDT', day).exists()
    again = br.read(gz)
    assert len(again) == 6 and again['mid'][5] == pytest.approx(100.0)
    # a truncated file (crash mid-write) loses only the partial row
    raw = gz.read_bytes()
    plain = tmp_path / 'AUSDT' / 'x.f32'
    plain.write_bytes(gzip.decompress(raw)[:-7])
    assert len(br.read(plain)) == 5


def test_universe_and_streams_follow_the_bot_list(tmp_path, monkeypatch):
    monkeypatch.setattr(br, 'HOME', tmp_path)
    monkeypatch.setattr(br, 'OUT', tmp_path / 'book')
    assert br.universe() == []
    (tmp_path / 'universe.json').write_text(json.dumps(dict(symbols=['BTCUSDT', 'ETHUSDT'], t=1)), encoding='utf8')
    assert br.universe() == ['BTCUSDT', 'ETHUSDT']
    rec = br.Recorder()
    rec.refresh_symbols()
    assert rec.streams('depth', 0) == ['btcusdt@depth10@500ms', 'ethusdt@depth10@500ms']
    assert rec.streams('trades', 0) == ['btcusdt@aggTrade', 'ethusdt@aggTrade'] and rec.streams('trades', 1) == []
    rec.handle(depth('BTCUSDT'))
    rec.handle(dict(e='aggTrade', s='BTCUSDT', p='100', q='1', m=False))
    assert rec.sampler.counts == dict(depth=1, trades=1, rows=0, dropped=0)


def test_lock_is_reentrant_free_on_linux(tmp_path):
    with br.Lock(tmp_path / 'recorder.lock'):
        assert (tmp_path / 'recorder.lock').stat().st_size == 1


def _rows(n, t0=1_800_000_000.0):
    s = br.Sampler()
    out = []
    for i in range(n):
        s.on_depth('AUSDT', depth('AUSDT', 50.0 + i), t0 + i)
        out.append(s.row('AUSDT', t0 + i))
    return out


def test_half_written_row_is_cut_before_the_next_append(tmp_path, monkeypatch):
    """1.11 evening: a power cut in the middle of a write left part of a row; rows appended after it were read shifted."""
    monkeypatch.setattr(br, 'OUT', tmp_path)
    monkeypatch.setattr(br, 'data_root', lambda setting=None: br.HOME)   # 22.11: never the real recordings folder (on the PC it wrote E:\\VivaBook\\book\\AUSDT)
    rows = _rows(4)
    day = br.day_of(rows[0]['t'])
    path = br.path_of('AUSDT', day)
    path.parent.mkdir(parents=True)
    path.write_bytes(np.array(rows[:2], br.DTYPE).tobytes() + b'\x01' * 37)    # 2 rows + a broken piece
    logged = []
    w = br.Writer(tmp_path, log=logged.append)
    for r in rows[2:]:
        w.add('AUSDT', r)
    w.flush(force=True)
    got = br.read(path)
    assert len(got) == 4 and list(got['t']) == [r['t'] for r in rows]
    assert got['mid'][3] == pytest.approx(53.0) and logged and 'cut 37 bytes' in logged[0]
    w.add('AUSDT', _rows(1, rows[3]['t'] + 1)[0])     # later flushes do not check again and stay whole
    w.flush(force=True)
    assert len(br.read(path)) == 5 and path.stat().st_size % br.DTYPE.itemsize == 0


def test_old_days_are_compressed_at_start_and_gz_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(br, 'OUT', tmp_path)
    rows = _rows(3)
    for sym, day in (('AUSDT', '2026-10-30'), ('AUSDT', '2026-10-31'), ('BUSDT', '2026-10-31'), ('AUSDT', '2026-11-01')):
        (tmp_path / sym).mkdir(exist_ok=True)
        (tmp_path / sym / f'{day}.f32').write_bytes(np.array(rows, br.DTYPE).tobytes())
    first = tmp_path / 'AUSDT' / '2026-10-31.f32.gz'
    first.write_bytes(gzip.compress(np.array(rows[:1], br.DTYPE).tobytes()))     # an earlier part of that day
    assert br.compress_old('2026-11-01') == {'2026-10-30': 1, '2026-10-31': 2}
    assert len(br.read(first)) == 1                                              # kept as it was
    assert len(br.read(tmp_path / 'AUSDT' / '2026-10-31.2.f32.gz')) == 3         # the rest under its own name
    assert (tmp_path / 'AUSDT' / '2026-11-01.f32').exists()                      # today stays plain
    assert not list(tmp_path.glob('*/2026-10-3?.f32'))


def test_trades_start_on_market_address():
    """1.11 22:45 PC: aggTrade is silent on /stream, it comes on /market/stream; the book on /stream."""
    assert br.WS_URLS[br.FIRST_URL['trades']].endswith('/market/stream')
    assert br.WS_URLS[br.FIRST_URL['depth']].endswith('fstream.binance.com/stream')


def test_recordings_folder_setting_and_pause_when_missing(tmp_path, monkeypatch):
    """Owner 4.11: the day files go to recordings.json `dir` (E:\\VivaBook); a missing folder pauses, never falls back to C."""
    home = tmp_path / 'home'
    home.mkdir()
    setting = home / 'recordings.json'
    monkeypatch.setattr(br, 'HOME', home)
    monkeypatch.setattr(br, 'SETTING', setting)
    monkeypatch.setattr(br, 'OUT', home / 'book')
    assert br.data_root() == home and br.storage_problem(home, 0) is None          # no file: the old place
    other = tmp_path / 'E' / 'VivaBook'
    setting.write_text('{"dir": "%s"}' % str(other).replace('\\', '/'), encoding='utf8')
    assert br.data_root() == other
    assert 'нет папки' in br.storage_problem(other, 0) and not other.exists()        # never created by itself
    rec = br.Recorder()
    assert rec.data == other / 'book' and rec.disk_low() and 'нет папки' in rec.pause_reason
    other.mkdir(parents=True)
    assert not rec.disk_low() and rec.paused is None
    assert br.path_of('XUSDT', '2026-11-04') == other / 'book' / 'XUSDT' / '2026-11-04.f32'
    setting.write_text('{broken', encoding='utf8')
    assert br.data_root() is None and 'recordings.json' in br.storage_problem(None, 0)
    setting.write_text('\ufeff{"dir": "%s"}' % str(other).replace('\\', '/'), encoding='utf8')   # Notepad BOM
    assert br.data_root() == other
