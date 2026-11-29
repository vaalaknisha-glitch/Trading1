"""«Сильные ходы» (scripts/silnyj_hod_live.py): context of every coin on synthetic Binance data, no network."""
import importlib.util
import json
import math
import random
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("silnyj_hod_live", ROOT / "scripts" / "silnyj_hod_live.py")
sh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sh)

NOW = (int(time.time() * 1000) // 60_000) * 60_000   # open time of the forming minute


def walk(n, step_ms, start, vol, seed, plant=None):
    """Binance kline rows of a random walk; plant = (bars from the end, % move per bar) for a push at the end."""
    rnd = random.Random(seed)
    rows, p = [], start
    t0 = NOW - (n - 1) * step_ms
    for i in range(n):
        o = p
        drift = plant[1] / 100 if plant and i >= n - plant[0] else 0
        c = o * (1 + drift + rnd.gauss(0, vol))
        h, l = max(o, c) * (1 + abs(rnd.gauss(0, vol / 2))), min(o, c) * (1 - abs(rnd.gauss(0, vol / 2)))
        q = 1e6 * (1 + rnd.random()) * (4 if drift else 1)
        rows.append([t0 + i * step_ms, f"{o}", f"{h}", f"{l}", f"{c}", "0", t0 + (i + 1) * step_ms - 1, f"{q}", 10,
                     "0", f"{q * (0.7 if drift > 0 else 0.5)}", "0"])
        p = c
    return rows


class FakeApi:
    def __init__(self):
        self.requests = self.errors = 0
        self.calls = []

    def get(self, path, weight=1, **p):
        self.calls.append((path, p))
        s = p.get("symbol")
        if path == "/fapi/v1/klines":
            if s == "BADUSDT":
                return None
            step = sh.TF_MS[p["interval"]]
            vol = {"1m": 0.0008, "1h": 0.006, "4h": 0.012, "1d": 0.03}[p["interval"]]
            plant = (40, 0.08) if s == "PUMPUSDT" and p["interval"] == "1m" else None
            rows = walk(1500 if p["interval"] == "1m" else 900, step, 100.0, vol, zlib.crc32(f"{s}{p['interval']}".encode()) % 1000, plant)
            return rows[-p["limit"]:]
        if path == "/fapi/v1/openInterest":
            return {"time": NOW, "openInterest": "1100"}
        if path == "/futures/data/openInterestHist":
            return [{"timestamp": NOW - k * 3600_000, "sumOpenInterest": "1000"} for k in range(26, 0, -1)]
        if path == "/fapi/v1/premiumIndex":
            return [{"symbol": "PUMPUSDT", "lastFundingRate": "-0.0008"}, {"symbol": "BTCUSDT", "lastFundingRate": "0.0001"}]
        if path == "/fapi/v1/depth":
            asks = [[f"{100 * (1 + i / 1000)}", "10"] for i in range(1, 60)]
            asks[9][1] = "500"
            bids = [[f"{100 * (1 - i / 1000)}", "10"] for i in range(1, 60)]
            return {"asks": asks, "bids": bids}
        return None


def recordings(tmp):
    rec = tmp / "rec"
    month = time.strftime("%Y-%m", time.gmtime(NOW / 1000))
    for kind, v in (("top_position", 1.5), ("global_account", 2.0)):
        d = rec / "long_short" / kind / "PUMPUSDT"
        d.mkdir(parents=True)
        rows = [f"{NOW - k * 300_000},{v * (1.1 if k < 12 else 1.0)},0.6,0.4" for k in range(30, 0, -1)]
        (d / f"PUMPUSDT-{kind}-{month}.csv").write_text("timestamp,long_short_ratio,long,short\n" + "\n".join(rows) + "\n")
    ld = rec / "liquidations"
    ld.mkdir(parents=True)
    day = time.strftime("%Y-%m-%d", time.gmtime(NOW / 1000))
    (ld / f"liquidations-{day}.csv").write_text(
        "time,event_time,symbol,side,order_type,tif,qty,price,avg_price,status,last_qty,filled_qty,usdt\n"
        f"{NOW - 600_000},0,PUMPUSDT,BUY,LIMIT,IOC,1,1,1,FILLED,1,1,250000\n"
        f"{NOW - 7200_000},0,PUMPUSDT,SELL,LIMIT,IOC,1,1,1,FILLED,1,1,999999\n"
        f"{NOW - 300_000},0,XYZUSDT,SELL,LIMIT,IOC,1,1,1,FILLED,1,1,50000\n")
    return rec


def run(tmp, coins=("BTCUSDT", "ETHUSDT", "PUMPUSDT", "BADUSDT") + tuple(f"C{i}USDT" for i in range(10))):
    out = tmp / "out"
    out.mkdir()
    sv = sh.Service(list(coins), out, recordings(tmp), None, api=FakeApi())
    sv.run_once()
    return sv, json.loads((out / "dannye.json").read_text(encoding="utf-8")), out


def test_page_data_for_every_coin(tmp_path):
    sv, d, out = run(tmp_path)
    assert d["bad"] == ["BADUSDT"]
    assert len(d["coins"]) == 13
    js = (out / "dannye.js").read_text(encoding="utf-8")
    assert js.startswith("window.SH_DATA=") and json.loads(js[len("window.SH_DATA="):-2])["time"] == d["time"]
    c = d["coins"][0]
    for k in ("push", "trend", "r7", "r30", "fib", "levels", "szhatie", "obem", "pokupki", "volat", "oi", "pochemu"):
        assert k in c
    assert set(c["trend"]) == {"1d", "4h", "1h"}
    assert 0 <= c["r30"]["pos"] <= 100 and c["r30"]["lo"] < c["r30"]["mid"] < c["r30"]["hi"]
    assert c["prognoz"] is None and d["prognoz"]["est"] is False       # forecast space left empty
    assert (out / "istoriya").exists() and (out / "status.json").exists()


def test_planted_push_is_found_with_base_rate(tmp_path):
    _, d, _ = run(tmp_path)
    p = next(c for c in d["coins"] if c["sym"] == "PUMPUSDT")["push"]
    assert p["side"] == 1 and p["max"] >= 2 and p["now"] > 1
    assert p["min_ago"] <= 120 and p["n"] == 240
    if p["max"] < 5:
        assert p["baza"] == {"reach5": 22.28, "back": 36.01, "neither": 41.71, "n": 106646}   # T25 v3, N 240, up, +2 %
    assert p["typ"] == "свой"                     # BTC and the index did not move 2 % with it
    assert abs(p["target5"] / p["p0"] - 1.05) < 1e-9
    assert abs(p["vhod2"] / p["p0"] - 1.02) < 1e-9 and abs(p["stop9"] / p["vhod2"] - 0.91) < 1e-9   # signal card frame


def test_participants_from_recordings_and_api(tmp_path):
    _, d, _ = run(tmp_path)
    c = next(c for c in d["coins"] if c["sym"] == "PUMPUSDT")
    assert c["liq"] == {"long": 0, "short": 250000}           # the 2 h old long liquidation is outside the hour
    assert c["lsr_top"]["v"] == 1.65 and abs(c["lsr_top"]["ch1h"] - 10) < 0.01
    assert c["oi"]["ch1h"] == 10.0 and c["oi"]["ch24h"] == 10.0
    assert c["funding"] == -0.08
    assert d["market"]["liq_all"]["long"] == 50000           # all coins of the file count in the market total
    texts = " ".join(x[1] for x in c["pochemu"])
    assert "Толчок вверх" in texts and "шортов" in texts and "Фандинг" in texts


def test_index_excludes_the_coin_itself(tmp_path):
    sv, d, _ = run(tmp_path)
    f = sv.index_from()
    t0 = next(c for c in d["coins"] if c["sym"] == "PUMPUSDT")["push"]["t0"]
    assert f(t0, "PUMPUSDT") < f(t0)                      # the pumping coin lifts the index only with itself inside
    assert next(c for c in d["coins"] if c["sym"] == "PUMPUSDT")["push24"]["n"] == 1440


def test_market_block(tmp_path):
    _, d, _ = run(tmp_path)
    m = d["market"]
    assert m["n"] == 13 and m["btc"]["price"] > 0
    assert m["breadth"]["push2"] + m["breadth"]["push5"] >= 1
    assert any("BTC" in f for f in m["facts"])


def test_forecast_file_is_merged_when_fresh(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "prognoz.json").write_text(json.dumps({"time": time.time(), "model": "T25 test",
                                                  "coins": {"ETHUSDT": {"p5": 12, "p5_obychno": 5, "up": 61,
                                                                        "signal": {"side": 1, "vhod": 101, "stop9": 91.9}}},
                                                  "market": {"p5": 20}}))
    sv = sh.Service(["BTCUSDT", "ETHUSDT"] + [f"C{i}USDT" for i in range(10)], out, None, None, api=FakeApi())
    sv.run_once()
    d = json.loads((out / "dannye.json").read_text(encoding="utf-8"))
    eth = next(c for c in d["coins"] if c["sym"] == "ETHUSDT")
    assert eth["prognoz"]["signal"]["vhod"] == 101 and "rsi_1h" in eth["ind"]
    assert eth["prognoz"]["p5"] == 12 and d["prognoz"]["est"] and d["prognoz"]["market"]["p5"] == 20
    assert d["sources"]["liq"] is False and eth["liq"] is None and eth["lsr_top"] is None   # no recordings: honest «нет»


def test_walls_and_hot_depth(tmp_path):
    sv, d, _ = run(tmp_path)
    assert any(c[0] == "/fapi/v1/depth" for c in sv.api.calls)
    w = sh.walls(FakeApi().get("/fapi/v1/depth"), 100.0)
    assert w["up"]["dist"] == 1.0 and w["up"]["usd"] == 50500 and "down" not in w


def test_helpers():
    bars = [[i, 0, 10 + math.sin(i / 3) + i * 0.1, 9 + math.sin(i / 3) + i * 0.1, 9.5 + i * 0.1, 1, 0.5] for i in range(80)]
    assert sh.trend(bars)["s"] == "up"
    down = [[i, 0, 100 - b[2], 100 - b[3] - 2, 100 - b[4], 1, 0.5] for i, b in enumerate(bars)]
    assert sh.trend(down)["s"] == "down"
    assert sh.merge_bars([[1, 0, 0, 0, 1, 0, 0], [2, 0, 0, 0, 2, 0, 0]], [[2, 0, 0, 0, 3, 0, 0], [3, 0, 0, 0, 4, 0, 0]], 2) == \
        [[2, 0, 0, 0, 3, 0, 0], [3, 0, 0, 0, 4, 0, 0]]
    assert sh.kline_weight(499) == 2 and sh.kline_weight(800) == 5 and sh.kline_weight(3) == 1
    assert sh.nearest([90, 99.9, 105, 110], 100, 1) == 105 and sh.nearest([90, 99.9, 105], 100, -1) == 90
    baza, src = sh.load_baza(None)
    assert baza[(240, 1, 2)][0] == 22.28 and baza[(1440, -1, 2)][1] == 32.14 and "встроенные" in src
    v3 = Path("/mnt/project-files/t25_analitika/pc/rezultat/v3_svodka.json")
    if v3.exists():
        assert sh.load_baza(v3)[0][(240, 1, 2)] == baza[(240, 1, 2)]


def test_move_type_as_t25_v2():
    assert sh.move_type(1, 6, 2.5, 0.1, 240) == "с рынком"
    assert sh.move_type(1, 6, 2.5, 0.1, 1440) == "свой"            # 24 h window needs 3 %
    assert sh.move_type(1, 12, 3.0, 1.0, 240) == "рынок + свой"     # 12 - 1.5 x 3 >= 5
    assert sh.move_type(-1, 6, None, -2.2, 240) == "с рынком" and sh.move_type(-1, 6, 2.5, None, 240) == "свой"


def test_baza_file_is_reloaded_when_changed(tmp_path):
    f = tmp_path / "v3_svodka.json"
    f.write_text(json.dumps({"itog": [{"N": 240, "side": 1, "lvl": 2, "do5_pct": 20.0, "vozvrat_pct": 40.0,
                                       "nichego_pct": 40.0, "n": 5}]}))
    sv = sh.Service(["BTCUSDT"], tmp_path, None, f, api=FakeApi())
    assert sv.baza[(240, 1, 2)][0] == 20.0
    import os
    f.write_text(json.dumps({"itog": [{"N": 240, "side": 1, "lvl": 2, "do5_pct": 18.0, "vozvrat_pct": 45.0,
                                       "nichego_pct": 37.0, "n": 6}]}))
    os.utime(f, (time.time() + 5, time.time() + 5))
    sv.reload_baza()
    assert sv.baza[(240, 1, 2)][:2] == (18.0, 45.0)


def test_indicators():
    up = [100 + i for i in range(80)]
    assert sh.rsi(up) == 100.0 and sh.rsi([100 - i * 0.5 for i in range(80)]) < 5
    assert sh.macd(up)["hist"] >= 0
    bars = [[i, 0, c + 1, c - 1, c, 1e6, 5e5] for i, c in enumerate(up)]
    assert sh.mfi(bars) == 100.0


def test_page_html_reads_dannye_js():
    html = (ROOT / "backend" / "panel" / "silnyj_hod.html").read_text(encoding="utf-8")
    assert "dannye.js" in html and "SH_DATA" in html and "Прогноз сети" in html
    for k in ("Карточка сигнала", "Аварийный стоп −9 %", "Безубыток", "Трейлинг", "История похожих"):
        assert k in html


def test_panel_tab_serves_page_and_data(tmp_path, monkeypatch):
    import threading
    import urllib.error
    import urllib.request
    from backend.panel import __main__ as panel
    monkeypatch.setattr(panel, "SH_DIR", tmp_path)
    srv = panel.Server(("127.0.0.1", 0), panel.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/sh/") as r:
            assert "Сильные ходы" in r.read().decode("utf-8")
        try:
            urllib.request.urlopen(base + "/sh/dannye.js")
            raise AssertionError("no data file must be 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
        (tmp_path / "dannye.js").write_text("window.SH_DATA={};\n", encoding="utf-8")
        with urllib.request.urlopen(base + "/sh/dannye.js") as r:
            assert r.read() == b"window.SH_DATA={};\n"
        html = (ROOT / "backend" / "panel" / "panel.html").read_text(encoding="utf-8")
        assert 'data-tab="sh"' in html and 'data-src="/sh/"' in html
    finally:
        srv.shutdown()


def _flat(n, step, q=1e6, tb=0.5, price=100.0, t_end=NOW):
    return [[t_end - (n - 1 - i) * step, price, price * 1.001, price * 0.999, price, q, q * tb] for i in range(n)]


def test_flag_volume_and_sellers():
    h1 = _flat(800, 3_600_000, q=60e6)
    m1 = _flat(1500, 60_000, q=1e6)
    assert abs(sh.window_ratio(m1, h1) - 1.0) < 1e-9                 # same volume as the 7-day norm
    hot = m1[:-240] + [b[:5] + [12e6, 12e6 * 0.2] for b in m1[-240:]]  # 4 h at 12x, sellers dominate
    assert sh.window_ratio(hot, h1) == 12.0
    rnd = random.Random(1)
    h1n = [b[:6] + [b[5] * (0.5 + rnd.gauss(0, 0.03))] for b in h1]
    assert sh.imb_z(hot, h1n, 60) < -5 and sh.imb_z(hot, h1n, 240) < -5
    o = {"sym": "XUSDT", "ch": {"1h": 0.1, "4h": 0.2, "24h": 0.0}, "push": None}
    F = sh.flagi(o, hot, h1n, _flat(300, 14_400_000), _flat(300, 86_400_000), None)
    ks = {f["k"]: f for f in F}
    assert "76 %" in ks["obem"]["hit"] and ks["obem"]["status"] == "проверено"
    assert ks["prod"]["gr"] == "skoro" and ks["t33"]["status"] == "проверяется"
    assert all(f["src"] for f in F)


def test_flag_ema_dev_and_btc_reversal():
    rnd = random.Random(2)
    closes = [100 * (1 + rnd.gauss(0, 0.01)) for _ in range(298)] + [130, 131]
    d1 = [[i, c, c * 1.01, c * 0.99, c, 1e6, 5e5] for i, c in enumerate(closes)]
    zc, zn = sh.ema_dev_z(d1)
    assert zc > 2 and zn > 2
    t0 = NOW - 60 * 60_000
    btc = [[NOW - (300 - i) * 60_000, 0, 0, 0, 100.0, 1, 0] for i in range(300)]
    btc = [b[:4] + [102.0 if b[0] <= t0 - 240 * 60_000 else 100.0 if b[0] <= t0 else 101.0] + b[5:] for b in btc]
    o = {"sym": "XUSDT", "ch": {"1h": 0.0, "4h": 0.0, "24h": 0.0},
         "push": {"lvl": 2, "max": 3.0, "side": 1, "t0": t0, "btc": 1.0}}
    F = sh.flagi(o, _flat(1500, 60_000), _flat(800, 3_600_000, q=60e6), _flat(300, 14_400_000), d1, btc)
    ks = {f["k"]: f for f in F}
    assert ks["btc"]["gr"] == "storona" and ks["btc"]["side"] == 1 and "29 %" in ks["btc"]["hit"]
    assert ks["t36"]["side"] == 1 and ks["t36"]["status"] == "проверяется"


def test_t42_exit_on_push_card(tmp_path):
    _, d, _ = run(tmp_path)
    p = next(c for c in d["coins"] if c["sym"] == "PUMPUSDT")["push"]
    assert abs(p["be_trig"] / p["vhod2"] - 1.02) < 1e-9 and abs(p["be"] / p["vhod2"] - 1.0014) < 1e-9
    assert d["vyhod_t42"] == {"stop": 9.0, "be_trig": 2.0, "be_fee": 0.14, "trail": 3.0}
    assert all("flagi" in c and "skoro" in c for c in d["coins"])
