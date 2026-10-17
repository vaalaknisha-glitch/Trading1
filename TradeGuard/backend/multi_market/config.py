from pathlib import Path
from pydantic import BaseModel,Field

HOME=Path(__file__).resolve().parents[2]/'data/multi_market'
PORT=8780

class Settings(BaseModel):
    watch_count:int=Field(8,ge=2,le=60)
    min_turnover:float=Field(10_000_000,ge=0)
    capital:float=Field(1000,gt=0)
    risk_usdt:float=Field(1,gt=0,le=10)
    daily_loss:float=Field(10,gt=0)
    paper_daily_loss_enabled:bool=False
    max_positions:int=Field(3,ge=1,le=10)
    max_notional:float=Field(100,gt=0)
    fee:float=Field(.0005,ge=0,le=.01)
    slippage:float=Field(.0002,ge=0,le=.01)
    max_spread_bps:float=Field(12,gt=0)
    initial_atr:float=Field(2,ge=.5)
    # 17.10: AGTUSDT doubled in a day, its 2-ATR stop was 11-24 % away and 10x isolated got liquidated before the stop.
    max_stop_pct:float=Field(.08,gt=0,le=1)
    max_stops_per_symbol_day:int=Field(5,ge=1,le=1000)  # losing stops on one coin in 24 h before it is paused
    trail_atr:float=Field(2,ge=.5)
    reward_r:float=Field(2,ge=1)
    max_hold_hours:float=Field(6,gt=0,le=24)
    entry_probability:float=Field(.45,ge=0,le=1)
    exploration_fraction:float=Field(.2,ge=0,le=1)
    exit_advantage_margin_r:float=Field(.05,ge=0)

