"""Settings of the new AI bot (owner's decisions 25.10.2026).

No fixed ATR stop, take, time limit, trailing, spread filter or per-coin loss pause: the entry AI picks side and
stop, the exit AI decides when to close. Kept: break-even at +1R, 1 h pause on a coin after a losing stop,
one trade per coin, honest fees/slippage/funding.
"""
from pathlib import Path
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / 'data' / 'vivaly'
PORT = 8800

# Stop distances (% of entry price) the entry AI chooses from. Not a rule: the AI scores every level for every
# candidate and takes the one with the best expected result after costs.
STOP_GRID_PCT = (0.4, 0.6, 0.9, 1.3, 2.0, 3.0, 4.5, 7.0)
TIMEFRAMES = (1, 5, 15, 60, 240)


class Account(BaseModel):
    name: str
    margin: float = Field(gt=0)          # USDT per trade
    leverage: float = Field(ge=1, le=50)
    max_positions: int = Field(10, ge=1, le=10)


class Settings(BaseModel):
    universe_size: int = Field(100, ge=10, le=150)
    min_listing_days: int = Field(7, ge=0)
    accounts: list[Account] = [
        Account(name='A', margin=100, leverage=1),
        Account(name='B', margin=10, leverage=5),
    ]
    # Bybit fees agreed by the owner 25.10 (Binance is cheaper: 0.05/0.02), plus slippage on market orders.
    taker_fee: float = 0.00055
    maker_fee: float = 0.0002
    slippage: float = 0.0002
    maintenance_margin: float = 0.005    # liquidation estimate for isolated margin
    # Middle selectivity (owner 25.10): enter when the AI expects at least this net result after costs.
    min_edge_pct: float = 0.10
    be_at_r: float = 1.0                  # break-even after +1R (R = distance to the AI stop)
    pause_after_stop_s: int = 3600       # coin pause after a losing stop
    decision_every_s: int = 300          # entry decisions on closed 5m boundaries
    exit_every_s: int = 60               # exit loop every minute; the exit AI decides every train.EXIT_STEP minutes
    exit_margin_pct: float = 0.3         # closing threshold until training has picked one (champion.json exit_threshold)
    label_horizon_min: int = 360         # entry labels: hold with stop/BE up to 6 h (labelling only, not a trade limit)
    exit_horizon_min: int = 240          # exit labels: value of holding 4 h more
    train_every_s: int = 3600
    train_days: int = 30
    test_hours: int = 6                  # champion vs challenger on the last 6 h the challenger did not see
    history_days: int = 21               # minutes kept in memory per coin (4h indicators need ~9 days)
    # Owner 26.10: also train on long history (other market regimes): a year is downloaded in the background in
    # 30-day steps after the normal history; variants 60 ... 360 days join as their history arrives, retrain once a
    # day (and after every new 30 days) and compete with 7/14/30 every hour.
    long_days: int = 365
    long_every_s: int = 86400

    def round_trip_cost(self) -> float:
        return 2 * (self.taker_fee + self.slippage)


def liquidation_distance(leverage: float, maintenance: float) -> float:
    """Adverse move (fraction of entry) that liquidates an isolated position; inf at 1x for longs is capped."""
    return max(0.0, 1.0 / leverage - maintenance)
