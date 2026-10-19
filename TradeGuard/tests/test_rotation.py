import asyncio
import math

import numpy as np
import pytest

from backend.rotation.config import RotationConfig
from backend.rotation.engine import DAY_MS, MarketData, PaperState, process_day
from backend.rotation.ledger import Ledger
from backend.rotation.strategy import pct_rank, tranche_weights
from backend.rotation import data as rdata

CFG = RotationConfig(min_trade_usdt=0.0, band_frac=0.0)


def market(n_days=80, n_sym=10, seed=1, funding=None, d0=20000):
    rng = np.random.default_rng(seed)
    drift = np.linspace(-0.01, 0.01, n_sym)
    r = rng.normal(drift, 0.03, size=(n_days, n_sym))
    closes = 100 * np.exp(np.cumsum(r, axis=0))
    syms = [f"C{i}USDT" for i in range(n_sym - 1)] + ["BTCUSDT"]
    return MarketData(syms, np.arange(d0, d0 + n_days), closes, np.ones(n_sym, bool),
                      np.full(n_sym, d0 - 100), funding or {})


def test_pct_rank_matches_pandas_average_ties():
    v = np.array([3.0, 1.0, np.nan, 3.0, 2.0])
    assert np.allclose(pct_rank(v)[[0, 1, 3, 4]], [0.875, 0.25, 0.875, 0.5])
    assert math.isnan(pct_rank(v)[2])


def test_tranche_weights_gross_one_and_long_strong_short_weak():
    md = market()
    cfg = RotationConfig(lookbacks=(14,))
    w = tranche_weights(md.closes, 60, md.universe, md.first_idx, cfg)
    assert abs(np.abs(w).sum() - 1) < 1e-9
    assert (w > 0).sum() == 3 and (w < 0).sum() == 2   # pct >= 0.8 includes rank 8 of 10, as in research
    mom = np.log(md.closes[60] / md.closes[60 - 14])
    assert mom[w > 0].min() > mom[w < 0].max()


def test_weights_are_causal():
    md = market()
    w1 = tranche_weights(md.closes, 50, md.universe, md.first_idx, CFG)
    closes2 = md.closes.copy(); closes2[51:] *= np.random.default_rng(9).uniform(0.5, 2, closes2[51:].shape)
    w2 = tranche_weights(closes2, 50, md.universe, md.first_idx, CFG)
    assert np.allclose(w1, w2)


def test_young_and_out_of_universe_symbols_are_excluded():
    md = market()
    md.universe[0] = False
    md.first_idx[1] = 55            # listed 5 days before t=60
    w = tranche_weights(md.closes, 60, md.universe, md.first_idx, CFG)
    assert w[0] == 0 and w[1] == 0


def run_days(md, cfg=CFG, start=40, end=None):
    st = PaperState(equity=1000.0, last_day=int(md.day_numbers[start]) - 1)
    out = []
    for d in range(int(md.day_numbers[start]), int(md.day_numbers[end or -1]) + 1):
        out.append(process_day(md, d, st, cfg))
    return st, out


def test_accounting_identity_and_exposure():
    md = market()
    st, res = run_days(md)
    for r in res:
        assert abs(r.equity - (r.equity_before + r.price_pnl + r.funding_pnl - r.costs)) < 1e-9
        assert abs(r.gross_exposure - 1) < 0.02
    assert all(len(st.tranches[o]) > 0 for o in range(7))


def test_funding_long_pays_positive_rate():
    md0 = market()
    _, base = run_days(md0, end=45)
    sym_long = max(base[-1].positions, key=lambda s: base[-1].positions[s][0])
    day = int(md0.day_numbers[45])
    fund = {sym_long: [(day * DAY_MS + 8 * 3_600_000, 0.001)]}
    md1 = market(funding=fund)
    _, res = run_days(md1, end=45)
    q, p = res[-2].positions[sym_long]
    assert res[-1].funding_pnl == pytest.approx(-q * md1.closes[45, md1.index[sym_long]] * 0.001)
    assert res[-1].funding_pnl < 0


def test_costs_charged_per_side():
    md = market()
    st = PaperState(equity=1000.0, last_day=int(md.day_numbers[40]) - 1)
    r = process_day(md, int(md.day_numbers[40]), st, CFG)
    expect = sum(abs(t.notional) * CFG.cost_rate(t.symbol) for t in r.trades)
    assert r.costs == pytest.approx(expect)


def test_days_must_be_sequential():
    md = market()
    st = PaperState(equity=1000.0, last_day=int(md.day_numbers[40]) - 1)
    with pytest.raises(ValueError):
        process_day(md, int(md.day_numbers[42]), st, CFG)


def test_missing_price_force_closes_position():
    md = market()
    st, res = run_days(md, end=45)
    sym = next(iter(st.qty))
    md.closes[46, md.index[sym]] = np.nan
    r = process_day(md, int(md.day_numbers[46]), st, CFG)
    assert sym not in st.qty
    assert any(t.reason == "NO_PRICE_CLOSE" and t.symbol == sym for t in r.trades)


def test_band_reduces_turnover():
    md = market()
    _, tight = run_days(md)
    _, banded = run_days(market(), cfg=RotationConfig())
    assert sum(r.costs for r in banded) < sum(r.costs for r in tight)


def test_ledger_roundtrip(tmp_path):
    md = market()
    led = Ledger(tmp_path / "p.sqlite")
    st = PaperState(equity=1000.0, last_day=int(md.day_numbers[40]) - 1)
    led.init_state(st, int(md.day_numbers[40]))
    r = process_day(md, int(md.day_numbers[40]), st, CFG)
    led.record(r, st, mode="LIVE", btc_close=1.0, observed={t.symbol: t.price for t in r.trades})
    st2 = led.load_state()
    assert st2.equity == pytest.approx(st.equity) and st2.qty == pytest.approx(st.qty)
    assert set(st2.tranches) == set(range(7))
    assert len(led.days()) == 1 and len(led.trades()) == len(r.trades)
    from backend.rotation.report import build_report
    assert build_report(led, tmp_path / "r.html").read_text(encoding="utf-8").startswith("<!doctype html>")


def test_report_drawdown_counts_from_initial_capital(tmp_path):
    import dataclasses
    from backend.rotation.report import build_report
    md = market()
    led = Ledger(tmp_path / "p.sqlite")
    st = PaperState(equity=1000.0, last_day=int(md.day_numbers[40]) - 1)
    led.init_state(st, int(md.day_numbers[40]))
    r = process_day(md, int(md.day_numbers[40]), st, CFG)
    st.equity = 900.0
    led.record(dataclasses.replace(r, equity=900.0), st, mode="LIVE", btc_close=1.0, observed={})
    assert "−10,00 %" in build_report(led, tmp_path / "r.html").read_text(encoding="utf-8")


class FakeClient:
    """Mimics Bybit v5 public responses (newest kline first, unfinished day included)."""
    def __init__(self, today):
        self.today = today

    async def request(self, endpoint, params):
        if endpoint == "/v5/market/instruments-info":
            return {"list": [dict(symbol=s, status="Trading", contractType="LinearPerpetual", quoteCoin="USDT",
                                  launchTime=str((self.today - 400) * DAY_MS)) for s in ("BTCUSDT", "ETHUSDT", "NVDAUSDT")]}
        if endpoint == "/v5/market/tickers":
            return {"list": [dict(symbol=s, lastPrice="10", turnover24h=str(t)) for s, t in
                             (("BTCUSDT", 9e9), ("ETHUSDT", 5e9), ("NVDAUSDT", 8e9))]}
        if endpoint == "/v5/market/kline":
            lo, hi = params["start"] // DAY_MS, min(params["end"] // DAY_MS, self.today)
            return {"list": [[str(d * DAY_MS), "1", "1", "1", str(d), "1", "100"] for d in range(hi, lo - 1, -1)]}
        if endpoint == "/v5/market/funding/history":
            return {"list": [dict(fundingRateTimestamp=str(params["startTime"] + 8 * 3_600_000), fundingRate="0.0001")]}
        raise AssertionError(endpoint)


def test_fetch_live_excludes_unfinished_day_and_stock_tokens():
    today = 20500
    md, obs, info = asyncio.run(rdata.fetch_live(RotationConfig(), today - 60, today - 1, set(), client=FakeClient(today)))
    assert int(md.day_numbers[-1]) == today - 1
    assert md.closes[-1, md.index["BTCUSDT"]] == today - 1
    assert "NVDAUSDT" not in md.symbols and info["universe"] == ["BTCUSDT", "ETHUSDT"]
    assert md.funding["BTCUSDT"] and obs["BTCUSDT"] == 10.0


def test_compact_selects_n_per_side_and_rebalances_weekly():
    from backend.rotation.config import COMPACT
    from backend.rotation.strategy import rebalances_today
    md = market(n_sym=20)
    w = tranche_weights(md.closes, 60, md.universe, md.first_idx, COMPACT)
    assert (w > 0).sum() == 8 and (w < 0).sum() == 8 and abs(np.abs(w).sum() - 1) < 1e-9
    assert sum(rebalances_today(d, 0, COMPACT) for d in range(20000, 20014)) == 2
    st, res = run_days(md, cfg=COMPACT)
    assert abs(res[-1].gross_exposure - 2.0) < 0.3          # 2x gross, drifting between weekly rebalances
    assert sum(1 for r in res if r.refreshed_tranches) <= len(res) // 7 + 2


def test_default_schedule_unchanged_one_tranche_per_day():
    from backend.rotation.strategy import rebalances_today
    for d in range(20000, 20014):
        assert sum(rebalances_today(d, o, RotationConfig()) for o in range(7)) == 1


def test_looks_tradfi_weekend_turnover():
    from backend.rotation.data import looks_tradfi
    days = np.arange(20500, 20620)
    weekend = ((days + 3) % 7) >= 5
    crypto = np.where(weekend, 80.0, 100.0)
    stock = np.where(weekend, 10.0, 100.0)
    assert not looks_tradfi(days, crypto, 20450)
    assert looks_tradfi(days, stock, 20450)
    assert not looks_tradfi(days, stock, 20000)      # listed before TradFi perpetuals existed
