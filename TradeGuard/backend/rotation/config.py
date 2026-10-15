"""Fixed configuration of the rotation PAPER strategy.

Parameters are taken unchanged from the research blend (section 5 of FINDINGS).
They are intentionally NOT tuned: walk-forward selection did not beat the plain blend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

MAJORS = frozenset({"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"})

# Tokenised stocks / ETFs / commodities and stablecoins are not crypto momentum candidates.
EXCLUDED_BASES = frozenset({
    "NVDA", "SOXL", "TSLA", "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "NFLX", "COIN", "MSTR",
    "HOOD", "CRCL", "SPY", "QQQ", "TQQQ", "AMD", "INTC", "PLTR", "BABA", "XAU", "XAUT", "PAXG", "XAG",
    "USDC", "USDE", "FDUSD", "DAI", "TUSD", "USDD", "PYUSD", "USD1", "RLUSD", "EUR", "GBP",
})


@dataclass(frozen=True)
class RotationConfig:
    initial_capital: float = 1000.0          # virtual USDT
    gross_leverage: float = 1.0              # sum(|weights|) of the portfolio
    universe_size: int = 40                  # top by 30-day average daily turnover
    universe_prefilter: int = 80             # candidates by current 24h turnover
    lookbacks: tuple[int, ...] = (7, 14, 30)  # momentum windows, days
    quantile: float = 0.2                    # long top 20 %, short bottom 20 %
    vol_window: int = 30                     # inverse-volatility weights
    tranches: int = 7                        # one tranche rebalances each day
    min_age_days: int = 30                   # listed at least this long
    history_days: int = 120                  # daily candles fetched per symbol
    cost_major: float = 0.0007               # per side: taker fee + slippage estimate
    cost_other: float = 0.0012
    min_trade_usdt: float = 2.0              # ignore smaller re-balancing trades
    band_frac: float = 0.10                  # ignore re-balancing below 10 % of target size
    selection: str = "quantile"              # "quantile": top/bottom 20 % per window; "count": n_per_side by blended rank
    n_per_side: int = 8
    rebalance_days: int = 7                  # each tranche is held this many days
    excluded_bases: frozenset[str] = field(default_factory=lambda: EXCLUDED_BASES)
    data_dir: Path = Path("data/rotation")
    name: str = "paper"

    def cost_rate(self, symbol: str) -> float:
        return self.cost_major if symbol in MAJORS else self.cost_other

    @property
    def max_lookback(self) -> int:
        return max(max(self.lookbacks), self.vol_window)


# Small-deposit variant (research: _research/small.py). 20 most liquid coins, 8 long / 8 short by blended
# 7/14/30-day rank, one weekly rebalance, gross exposure 2x of equity, Bybit-like 5 USDT minimum trade.
COMPACT = RotationConfig(
    name="compact", universe_size=20, universe_prefilter=60, selection="count", n_per_side=8,
    tranches=1, rebalance_days=7, gross_leverage=2.0, min_trade_usdt=5.0,
)
# Replacement for COMPACT (FINDINGS §17): 30 coins, the same 7-tranche blend as `paper`, 25 % no-trade band.
# On the survivorship-free sample 2021–2026: +29 %/yr, Sharpe 1.0, max DD −25 %, every year positive.
# Fewer positions than `paper` (~30 vs ~40) — closer to Bybit's 5 USDT minimum order for a small deposit.
COMPACT30 = RotationConfig(name="compact30", universe_size=30, universe_prefilter=70, band_frac=0.25, min_trade_usdt=5.0)
PROFILES = {"paper": RotationConfig(), "compact": COMPACT, "compact30": COMPACT30}
