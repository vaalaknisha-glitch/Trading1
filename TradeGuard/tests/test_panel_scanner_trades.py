from backend.panel import scanner_trades


def _one(reason):
    return [dict(id=1, symbol="XUSDT", side="LONG", entry=1.0, exit=1.02, qty=1, opened=1, closed=2, reason=reason,
                 gapped=False, pnl=0, fees=0, adverse=0.0, ret=0.02, stop_dist=0.02)]


def test_target_exit_pays_maker_fee_other_exits_pay_taker(monkeypatch):
    monkeypatch.setattr(scanner_trades, "_load", lambda: _one("TARGET"))
    taker_only = scanner_trades.report(margin=20, leverage=10)["trades"][0]["fees"]
    with_maker = scanner_trades.report(margin=20, leverage=10, fee_maker=0.02)["trades"][0]["fees"]
    assert round(taker_only, 4) == round(200 * 0.00055 + 204 * 0.00055, 4)
    assert round(with_maker, 4) == round(200 * 0.00055 + 204 * 0.0002, 4)
    monkeypatch.setattr(scanner_trades, "_load", lambda: _one("STOP"))
    assert scanner_trades.report(margin=20, leverage=10, fee_maker=0.02)["trades"][0]["fees"] == taker_only


def test_entry_values_from_the_entry_decision():
    t = {"decision": {"entry_values_r": {"LONG": -0.05, "SHORT": 0.21}, "mode": "LEARNED_ENTRY"}}
    assert scanner_trades._entry_values(t) == {"LONG": -0.05, "SHORT": 0.21}
    assert scanner_trades._entry_values({"decision": {"entry_values_r": {"LONG": None, "SHORT": None}}}) is None  # no model
    assert scanner_trades._entry_values({}) is None  # old trade without a decision
