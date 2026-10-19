import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from backend.capitulation.config import BotConfig
from backend.capitulation.engine import Bot, BAR_MS
from backend.capitulation.features import FEATURES, book_depth, compute, quick_trigger
from backend.capitulation.ledger import Ledger


def bars(n=2400, start_ms=1_700_000_000_000 // BAR_MS * BAR_MS, dump_at_end=0.0, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    if dump_at_end:
        c[-12:] = c[-13] * np.linspace(1, 1 + dump_at_end, 13)[1:]
    q = rng.uniform(1e6, 2e6, n)
    if dump_at_end:
        q[-12:] *= 4
    t = start_ms + np.arange(n) * BAR_MS
    return np.column_stack([t, c, c * 1.001, c * 0.999, c, q / c, q, rng.integers(100, 200, n), q * 0.5]).astype(float)


def test_book_depth_within_pct():
    bids = np.array([[99.95, 10], [99.5, 10], [98.0, 100]]); asks = np.array([[100.05, 5], [100.9, 5], [102, 100]])
    bm, bp = book_depth(bids, asks, 0.01)
    assert bm == pytest.approx(99.95 * 10 + 99.5 * 10) and bp == pytest.approx(100.05 * 5 + 100.9 * 5)


def test_quick_trigger_detects_dump_and_volume():
    a = bars(dump_at_end=-0.06)
    r1h, vr = quick_trigger(a[:, 4], a[:, 6])
    assert r1h == pytest.approx(-0.06, abs=1e-9) and vr > 3


def test_compute_returns_all_features_and_nan_safe():
    a = bars()
    k = dict(close=a[:, 4], qvol=a[:, 6], trades=a[:, 7], taker_buy_q=a[:, 8])
    m = {x: np.full(len(a), np.nan) for x in ("oi", "oi_value", "ls_acc", "top_pos", "taker_ratio")}
    f = compute(k, m, a[:, 4], math.nan, {})
    assert list(f) == FEATURES
    assert np.isfinite(f["r1h"]) and np.isfinite(f["z1h"]) and np.isnan(f["oi_chg_1h"]) and np.isnan(f["book_thin_1"])
    assert f["taker_buy_1h"] == pytest.approx(0.5)


class Fake:
    """Minimal Binance stand-in: fixed bars, a thin book for DUMP, prices for exits."""
    weight_used = 0

    def __init__(self, data, thin=True):
        self.data, self.thin = data, thin

    def map(self, fn, items):
        return [fn(x) for x in items]

    def history(self, s, n, now_ms=None):
        a = self.data[s]; return a[a[:, 0] + BAR_MS <= now_ms][-n:]

    def klines(self, s, limit=3, end_ms=None, now_ms=None):
        return self.history(s, limit, now_ms)

    def depth(self, s):
        p = self.data[s][-1, 4]
        n = 10_000 if self.thin else 10_000_000
        return np.array([[p * 0.9995, n / p]]), np.array([[p * 1.0005, n / p]])

    def book_ticker(self, s):
        p = self.data[s][-1, 4] * 1.02; return p * 0.9999, p * 1.0001

    def funding(self, s):
        return 0.0001

    def metrics(self, s, bars=301):
        return {}


def make(thin=True, model=None):
    d = {"BTCUSDT": bars(seed=1), "DUMPUSDT": bars(seed=2, dump_at_end=-0.07)}
    cfg = BotConfig(symbols=("BTCUSDT", "DUMPUSDT"), data_dir=Path(tempfile.mkdtemp()))
    led = Ledger(cfg.data_dir / "t.sqlite")
    now = int(d["BTCUSDT"][-1, 0]) + BAR_MS + 8000
    bot = Bot(cfg, Fake(d, thin), led, model)
    bot.warmup(now)
    return bot, led, now


def test_rule_opens_long_on_thin_book_dump_and_closes_after_4h():
    bot, led, now = make(thin=True)
    r = bot.cycle(now)
    assert "DUMPUSDT" in r["candidates"]
    t = led.open_trades("RULE")
    assert len(t) == 1 and t[0]["side"] == 1 and t[0]["notional"] == pytest.approx(100.0)
    assert bot.close_due(now + 4 * 3600 * 1000 + 1) == 1
    tr = led.db.execute("SELECT * FROM trades").fetchone()
    assert tr["ret"] > 0 and tr["pnl"] == pytest.approx(tr["ret"] * 100)


def test_rule_skips_thick_book_and_cooldown_blocks_repeat():
    bot, led, now = make(thin=False)
    bot.cycle(now)
    assert led.open_trades("RULE") == []
    s = led.db.execute("SELECT rule, rule_action FROM signals WHERE symbol='DUMPUSDT'").fetchone()
    assert s["rule"] == 0 and s["rule_action"] == "NO_SIGNAL"
    r2 = bot.cycle(now + BAR_MS)          # same bars -> not up to date / cooldown -> no new candidate
    assert r2["candidates"] == []


class StubModel:
    def __init__(self, v): self.v = v
    def predict(self, x): return np.array([self.v])


@pytest.mark.parametrize("pred,side", [(0.05, 1), (-0.05, -1), (0.001, 0)])
def test_ai_brain_direction_and_hurdle(pred, side):
    bot, led, now = make(thin=False, model=dict(model=StubModel(pred), features=FEATURES))
    bot.cycle(now)
    t = led.open_trades("AI")
    assert (len(t) == 1 and t[0]["side"] == side) if side else t == []


def test_cost_applied_on_entry_and_exit():
    bot, led, now = make(thin=True)
    bot.cycle(now)
    t = led.open_trades("RULE")[0]
    ask = bot.client.data["DUMPUSDT"][-1, 4] * 1.0005
    assert t["entry"] == pytest.approx(ask * (1 + bot.cfg.fee + bot.cfg.extra_slippage))


def test_model_file_matches_feature_list():
    import joblib
    b = joblib.load(BotConfig().model_path)
    assert list(b["features"]) == FEATURES and not hasattr(b["model"], "feature_names_in_")


def test_history_loads_more_than_one_page():
    """Regression: the forming bar is dropped, so a full page has 1499 closed bars — must still fetch older pages."""
    import backend.capitulation.data as D

    class C(D.BinanceClient):
        def __init__(self):
            self.calls = 0
        def get(self, path, **p):
            self.calls += 1
            end = p.get("endTime", 10**13)
            last_open = min(end, 2_000_000 * BAR_MS) // BAR_MS * BAR_MS
            opens = [last_open - k * BAR_MS for k in range(p["limit"])][::-1]
            return [[o, "1", "1", "1", "1", "1", o + BAR_MS - 1, "1", 1, "1", "1", "0"] for o in opens]
    c = C()
    now = 2_000_000 * BAR_MS + 1000          # last returned bar is still forming
    a = c.history("X", 2400, now)
    assert len(a) == 2400 and c.calls >= 2 and np.all(np.diff(a[:, 0]) == BAR_MS)


def test_rule_checks_dump_bar_even_after_earlier_weaker_candidate():
    # Bar n-8 is about -4 % (candidate, no dump); bar n-5 crosses -5 %: the rule must still be checked there.
    d = {"BTCUSDT": bars(seed=1), "DUMPUSDT": bars(seed=2, dump_at_end=-0.07)}
    cfg = BotConfig(symbols=("BTCUSDT", "DUMPUSDT"), data_dir=Path(tempfile.mkdtemp()))
    led = Ledger(cfg.data_dir / "t.sqlite")
    now = int(d["BTCUSDT"][-1, 0]) + BAR_MS + 8000
    bot = Bot(cfg, Fake(d, True), led, None)
    bot.warmup(now - 7 * BAR_MS)
    first = bot.cycle(now - 7 * BAR_MS)
    assert "DUMPUSDT" in first["candidates"] and led.open_trades("RULE") == []
    assert bot.cycle(now - 6 * BAR_MS)["candidates"] == []
    assert bot.cycle(now - 5 * BAR_MS)["candidates"] == []
    second = bot.cycle(now - 4 * BAR_MS)
    assert "DUMPUSDT" in second["candidates"] and len(led.open_trades("RULE")) == 1
    s = led.db.execute("SELECT ai_action FROM signals ORDER BY id DESC").fetchone()
    assert s["ai_action"] == "SKIP_COOLDOWN"


def test_rule_candidates_evaluated_first_with_prefetched_book():
    # AAAUSDT jumps +7 % (AI candidate only) and comes first in the config; the dump coin must still go first.
    d = {"AAAUSDT": bars(seed=3, dump_at_end=0.07), "BTCUSDT": bars(seed=1), "DUMPUSDT": bars(seed=2, dump_at_end=-0.07)}
    cfg = BotConfig(symbols=("AAAUSDT", "BTCUSDT", "DUMPUSDT"), data_dir=Path(tempfile.mkdtemp()))
    led = Ledger(cfg.data_dir / "t.sqlite")
    now = int(d["BTCUSDT"][-1, 0]) + BAR_MS + 8000
    calls = []

    class F(Fake):
        def depth(self, s):
            calls.append(s); return super().depth(s)
    bot = Bot(cfg, F(d, True), led, None)
    bot.warmup(now)
    r = bot.cycle(now)
    assert r["candidates"] == ["DUMPUSDT", "AAAUSDT"] and calls == ["DUMPUSDT", "AAAUSDT"]
    assert len(led.open_trades("RULE")) == 1
    s = led.db.execute("SELECT rule_action FROM signals WHERE symbol='AAAUSDT'").fetchone()
    assert s["rule_action"] == "NO_SIGNAL"          # no dump -> no signal, not "cooldown"


def test_rate_limit_honors_retry_after_and_418_does_not_retry(monkeypatch):
    import httpx
    import backend.capitulation.data as D
    seq = []

    def handler(req):
        st, h = seq.pop(0)
        return httpx.Response(st, headers=h, json={"ok": 1})
    c = D.BinanceClient(transport=httpx.MockTransport(handler))
    slept = []
    monkeypatch.setattr(D.time, "sleep", slept.append)
    seq[:] = [(429, {"Retry-After": "30"}), (200, {})]
    assert c.get("/x") == {"ok": 1} and slept == [30.0]
    seq[:] = [(429, {"Retry-After": "999"}), (200, {})]; slept.clear()
    c.get("/x"); assert slept == [120]
    seq[:] = [(418, {"Retry-After": "600"}), (200, {})]; slept.clear()
    with pytest.raises(RuntimeError, match="418"):
        c.get("/x")
    assert slept == [] and len(seq) == 1
    c.close()
