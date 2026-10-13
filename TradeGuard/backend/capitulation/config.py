from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

PKG = Path(__file__).resolve().parent

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ENAUSDT", "HYPEUSDT", "NEARUSDT", "SUIUSDT", "WLDUSDT",
    "ZECUSDT", "ADAUSDT", "AAVEUSDT", "APTUSDT", "ARBUSDT", "AVAXUSDT", "INJUSDT", "LINKUSDT", "ONDOUSDT", "TIAUSDT",
    "UNIUSDT", "1000PEPEUSDT", "ATOMUSDT", "BNBUSDT", "DOTUSDT", "FILUSDT", "LTCUSDT", "OPUSDT", "SEIUSDT",
    "STRKUSDT", "WIFUSDT",
]
LIQUID = frozenset({"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT"})


def _frozen() -> dict:
    return json.loads((PKG / "rule_frozen.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class BotConfig:
    symbols: tuple[str, ...] = tuple(SYMBOLS)
    bar_seconds: int = 300
    history_bars: int = 2400              # 7d normalisation (2016) + 24h lookback (300) + margin
    hold_seconds: int = 4 * 3600
    # rule brain
    dump_threshold: float = -0.05
    book_thin_threshold: float = field(default_factory=lambda: _frozen()["book_thin_1_threshold"])
    rule_capital: float = 1000.0
    rule_size: float = 0.10               # fraction of rule equity per trade
    rule_max_open: int = 5
    # AI brain
    cand_move: float = 0.03
    cand_vol_ratio: float = 3.0
    cooldown_bars: int = 12
    ai_k: float = 3.0                     # trade if |prediction| > k * round-trip cost
    ai_capital: float = 1000.0
    ai_size: float = 0.05
    ai_max_open: int = 10
    # execution model: executable bid/ask from the live book + fee + extra slippage, per side
    fee: float = 0.00055
    extra_slippage: float = 0.0005
    data_dir: Path = Path("data/capitulation")
    model_path: Path = PKG / "ai_model.joblib"

    def model_cost(self, symbol: str) -> float:
        """Round-trip cost used in research/training (AI hurdle), not the simulated execution cost."""
        return 2 * ((0.0007 if symbol in LIQUID else 0.0012) + 0.0005)
