import gzip
import importlib.util
import json
from pathlib import Path

from backend.vivaly import liq_lsr as ll

EVENT = {"e": "forceOrder", "E": 1793997902102, "o": {"s": "XRPUSDT", "S": "SELL", "o": "LIMIT", "f": "IOC",
         "q": "6622.3", "p": "1.1684", "ap": "1.1735", "X": "FILLED", "l": "240.1", "z": "6622.3", "T": 1793997901095}}


def row(ts, ratio=1.5):
    return {"symbol": "XUSDT", "longShortRatio": str(ratio), "longAccount": "0.6", "shortAccount": "0.4", "timestamp": ts}


def make(tmp_path, monkeypatch):
    monkeypatch.setattr(ll, 'OUT', tmp_path / 'c')
    monkeypatch.setattr(ll, 'data_root', lambda setting=None: tmp_path)
    monkeypatch.setattr(ll, 'storage_problem', lambda root, gb=None: None)
    return ll.Recorder()


def test_liq_line_keeps_every_field():
    line = ll.liq_line(EVENT)
    assert line == '1793997901095,1793997902102,XRPUSDT,SELL,LIMIT,IOC,6622.3,1.1684,1.1735,FILLED,240.1,6622.3,7771.26905\n'
    assert line.count(',') == ll.LIQ_HEADER.count(',')
    assert ll.liq_line({"e": "kline"}) is None and ll.liq_line({"e": "forceOrder", "o": {}}) is None


def test_liquidations_written_and_compressed(tmp_path, monkeypatch):
    rec = make(tmp_path, monkeypatch)
    rec.liq_buf = [ll.liq_line(EVENT), ll.liq_line(EVENT)]
    now = 1793997903.0
    assert rec.flush_liq(now) == 2 and rec.flush_liq(now) == 0
    f = tmp_path / 'liquidations' / 'liquidations-2026-11-06.csv'
    rows = ll.read_liq(f)
    assert len(rows) == 2 and rows[0]['symbol'] == 'XRPUSDT' and rows[0]['side'] == 'SELL'
    assert ll.compress_day('2026-11-06', tmp_path / 'liquidations') == 1
    gz = f.with_name(f.name + '.gz')
    assert not f.exists() and gz.exists() and len(ll.read_liq(gz)) == 2


def test_half_written_line_is_cut(tmp_path, monkeypatch):
    rec = make(tmp_path, monkeypatch)
    f = tmp_path / 'liquidations' / 'liquidations-2026-11-06.csv'
    f.parent.mkdir(parents=True)
    f.write_text(ll.LIQ_HEADER + ll.liq_line(EVENT) + '17939979', encoding='utf8')
    rec.liq_buf = [ll.liq_line(EVENT)]
    rec.flush_liq(1793997903.0)
    assert len(ll.read_liq(f)) == 2


def test_window_backfills_29_days_then_continues():
    now = 1_800_000_000_000
    s, e = ll.window(None, now)
    assert s == now - 29 * 86_400_000 and e == s + 500 * 300_000 - 1
    s, e = ll.window(now - 600_000, now)
    assert s == now - 600_000 + 1 and e == now


def test_rows_appended_without_duplicates_and_by_month(tmp_path, monkeypatch):
    rec = make(tmp_path, monkeypatch)
    t0 = 1793750400000            # a 5-minute stamp in November 2026
    rows = [row(t0 + i * 300_000) for i in range(3)]
    assert rec.on_rows('top_position', 'XUSDT', rows[::-1], t0, t0 + 900_000, t0 / 1000 + 3600) == 3
    assert rec.on_rows('top_position', 'XUSDT', rows, t0, t0 + 900_000, t0 / 1000 + 3600) == 0   # same rows again
    got = ll.read_lsr('top_position', 'XUSDT', tmp_path / 'long_short')
    assert [r[0] for r in got] == [r['timestamp'] for r in rows] and got[0][1:] == (1.5, 0.6, 0.4)
    assert ll.last_ts('top_position', 'XUSDT', tmp_path / 'long_short') == rows[-1]['timestamp']
    # month change: rows land in two files
    oct31 = 1793490900000         # 2026-10-31 23:55 UTC
    rec.cursor[('global_account', 'XUSDT')] = None
    rec.on_rows('global_account', 'XUSDT', [row(oct31), row(oct31 + 300_000)], oct31, oct31 + 600_000, oct31 / 1000 + 3600)
    names = sorted(p.name for p in (tmp_path / 'long_short' / 'global_account' / 'XUSDT').iterdir())
    assert names == ['XUSDT-global_account-2026-10.csv', 'XUSDT-global_account-2026-11.csv']


def test_empty_window_moves_on_only_when_old(tmp_path, monkeypatch):
    rec = make(tmp_path, monkeypatch)
    now = 1_800_000_000.0
    old_end = int(now * 1000) - 86_400_000
    rec.on_rows('top_account', 'NEWUSDT', [], old_end - 1000, old_end, now)
    assert rec.cursor[('top_account', 'NEWUSDT')] == old_end
    rec.on_rows('top_account', 'NEWUSDT', [], int(now * 1000) - 1000, int(now * 1000), now)
    assert rec.cursor[('top_account', 'NEWUSDT')] == old_end and rec.next_at[('top_account', 'NEWUSDT')] == now + 300


def test_pick_furthest_behind_bot_coins_first(tmp_path, monkeypatch):
    rec = make(tmp_path, monkeypatch)
    now = 1_800_000_000.0
    ms = now * 1000
    rec.symbols = ['AUSDT', 'BUSDT', 'CUSDT']
    rec.bot = {'BUSDT'}
    rec.cursor = {('top_position', 'AUSDT'): ms - 3000_000, ('top_position', 'BUSDT'): ms - 1200_000,
                  ('top_position', 'CUSDT'): ms - 60_000, ('top_position', 'GONEUSDT'): None}
    assert rec.pick(now) == ('top_position', 'BUSDT')          # 20 min × 3 beats 50 min
    rec.bot = set()
    assert rec.pick(now) == ('top_position', 'AUSDT')
    rec.next_at[('top_position', 'AUSDT')] = now + 10
    assert rec.pick(now) == ('top_position', 'BUSDT')
    rec.cursor = {('top_position', 'CUSDT'): ms - 60_000}      # fresh: nothing due
    assert rec.pick(now) is None


def test_rest_pacing_and_hold():
    r = ll.Rest()
    now = 1_800_000_000.0
    r.sent = [now - 10] * ll.REQ_PER_5MIN
    assert 289 < r.wait_s(now) < 291
    r.sent = []
    assert r.wait_s(now) == 0
    r.hold_until = now + 50
    assert r.wait_s(now) == 50


def test_perpetuals_only_trading_usdt():
    info = {"symbols": [
        {"symbol": "BTCUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "TRADING"},
        {"symbol": "BTCUSDT_261225", "contractType": "CURRENT_QUARTER", "quoteAsset": "USDT", "status": "TRADING"},
        {"symbol": "ETHUSDC", "contractType": "PERPETUAL", "quoteAsset": "USDC", "status": "TRADING"},
        {"symbol": "OLDUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "SETTLING"},
        {"symbol": "龙虾USDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "TRADING"}]}
    assert ll.perpetuals(info) == ['BTCUSDT']


def test_status_fields(tmp_path, monkeypatch):
    rec = make(tmp_path, monkeypatch)
    now = 1_800_000_000.0
    rec.symbols = ['AUSDT']
    rec.cursor = {('top_position', 'AUSDT'): now * 1000 - 600_000, ('top_account', 'AUSDT'): None}
    st = rec.status(now)
    assert st['lsr_series'] == 2 and st['lsr_fresh_1h'] == 1 and st['lsr_max_behind_h'] == 29 * 24
    json.dumps(st)


def test_watchdog_knows_the_liq_recorder(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'restart_helper.py'
    spec = importlib.util.spec_from_file_location('rh_liq', path)
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)
    assert rh.SERVICES['liq'][1:] == ('TradeGuard-Liq-LSR', 'backend.vivaly.liq_lsr')
    assert rh.STATUS_OF['liq'] == 'LIQ_STATUS'
    st = tmp_path / 's.json'
    now = 1_800_000_000.0
    base = dict(t=now - 5, last_write=now - 20, liq_ws='LIVE', liq_ws_since=now - 3600)
    st.write_text(json.dumps(base), encoding='utf-8')
    assert rh.liq_state(now, st) == 'ok'
    st.write_text(json.dumps(dict(base, liq_ws='DOWN', liq_ws_since=now - 400)), encoding='utf-8')
    assert 'поток ликвидаций' in rh.liq_state(now, st)
    st.write_text(json.dumps(dict(base, last_write=now - 900)), encoding='utf-8')
    assert 'ничего не пишет' in rh.liq_state(now, st)
    assert 'нет её отчёта' in rh.liq_state(now, tmp_path / 'none.json')
