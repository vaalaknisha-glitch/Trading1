from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class AccountConnectionStatus(BaseModel):
    model_config=ConfigDict(extra='forbid', frozen=True)
    enabled: bool = False
    environment: Literal['MAINNET','TESTNET','UNKNOWN'] = 'MAINNET'
    status: Literal['DISABLED','CONNECTING','AUTHENTICATED','LIVE',
                    'INVALID_CREDENTIALS','MISSING_PERMISSIONS','UNSAFE_PERMISSIONS','ERROR'] = 'DISABLED'
    read_only_verified: bool = False
    masked_api_key: str | None = None
    last_successful_check: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None


class AccountSummary(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    environment: str
    status: str = 'DISABLED'
    synced_at: datetime | None = None
    total_equity_usd: float | None = None
    total_wallet_balance_usd: float | None = None
    total_available_balance_usd: float | None = None
    total_perp_unrealized_pnl: float | None = None
    total_initial_margin: float | None = None
    total_maintenance_margin: float | None = None
    error_code: str | None = None
    error_message: str | None = None


class AccountPosition(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    source: Literal['BYBIT_READ_ONLY'] = 'BYBIT_READ_ONLY'
    symbol: str
    side: Literal['LONG','SHORT']
    size: float = Field(gt=0)
    avg_entry_price: float | None = None
    mark_price: float | None = None
    position_value: float | None = None
    leverage: float | None = None
    liquidation_price: float | None = None
    unrealized_pnl: float | None = None
    cumulative_realized_pnl: float | None = None
    take_profit: float | None = None
    stop_loss: float | None = None
    position_idx: int
    seq: int | None = None
    trade_mode: int | None = None
    updated_at: datetime | None = None
    synced_at: datetime


class AccountPositions(BaseModel):
    environment: str
    status: str = 'DISABLED'
    synced_at: datetime | None = None
    positions: list[AccountPosition] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


class PositionObservation(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    identity: str
    source: Literal['BYBIT_POSITION'] = 'BYBIT_POSITION'
    scope: Literal['OBSERVED SESSION ONLY'] = 'OBSERVED SESSION ONLY'
    first_observed_at: datetime
    excursions_since: datetime
    last_observed_at: datetime
    samples: int = 0
    observation_gap: bool = False
    highest_mark: float | None = None
    lowest_mark: float | None = None
    mfe_absolute: float | None = None
    mae_absolute: float | None = None
    mfe_percent: float | None = None
    mae_percent: float | None = None


class ExchangeAdvisory(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    interval: str = '15'
    original_thesis: Literal['UNKNOWN'] = 'UNKNOWN'
    thesis_basis: str = 'Current confirmed structure since observation; original entry thesis unknown'
    structure: Literal['BULLISH','BEARISH','RANGE','UNKNOWN'] = 'UNKNOWN'
    thesis: Literal['INTACT','WEAKENING','INVALIDATED','UNKNOWN'] = 'UNKNOWN'
    early_exit_risk: Literal['LOW','MEDIUM','HIGH','UNKNOWN'] = 'UNKNOWN'
    exit_advisory: Literal['HOLD','WATCH','EXIT_BASIS','UNKNOWN'] = 'UNKNOWN'
    phase6_exit_state: str | None = None
    opposite_structure_warning: bool | None = None
    current_R: float | None = None
    invalidation_level: float | None = None
    invalidation_source: Literal['BYBIT_SL','CONFIRMED_STRUCTURE'] | None = None
    distance_to_invalidation_percent: float | None = None
    important_levels: tuple[float, ...] = ()
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class ExchangeObservedPosition(BaseModel):
    exchange_position: AccountPosition
    observation: PositionObservation
    advisory: ExchangeAdvisory
    data_quality: dict[str, str]


class ObservedPositions(BaseModel):
    status: str
    private_position_stream_status: str = 'DISABLED'
    last_private_position_message: datetime | None = None
    last_reconciliation: datetime | None = None
    reconnect_count: int = 0
    synced_at: datetime | None = None
    positions: list[ExchangeObservedPosition] = Field(default_factory=list)


class ExchangeExecution(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)
    exec_id: str = Field(min_length=1)
    order_id: str | None = None
    order_link_id: str | None = None
    symbol: str
    side: Literal['BUY','SELL'] | None = None
    exec_price: float | None = Field(None, ge=0)
    exec_qty: float | None = Field(None, ge=0)
    exec_value: float | None = None
    exec_fee: float | None = None
    fee_currency: str | None = None
    is_maker: bool | None = None
    exec_type: str | None = None
    exec_time: datetime | None = None
    closed_size: float | None = Field(None, ge=0)
    seq: int | None = None
    source: Literal['BYBIT_EXECUTION'] = 'BYBIT_EXECUTION'
    received_at: datetime


class AccountExecutions(BaseModel):
    status: str
    reconciliation_status: str
    last_reconciliation: datetime | None = None
    window_start: datetime | None = None
    last_execution_message: datetime | None = None
    coverage: str = 'RECENT_WINDOW_ONLY'
    capacity: int
    duplicates_suppressed: int = 0
    executions: list[ExchangeExecution] = Field(default_factory=list)


class ExchangeOrder(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)
    order_id: str = Field(min_length=1)
    order_link_id: str | None = None
    parent_order_link_id: str | None = None
    symbol: str
    side: Literal['BUY','SELL'] | None = None
    position_idx: int | None = None
    order_type: str | None = None
    order_status: str | None = None
    price: float | None = None
    qty: float | None = Field(None, ge=0)
    avg_price: float | None = None
    cum_exec_qty: float | None = Field(None, ge=0)
    leaves_qty: float | None = Field(None, ge=0)
    trigger_price: float | None = None
    trigger_by: str | None = None
    trigger_direction: int | None = None
    take_profit: float | None = None
    stop_loss: float | None = None
    tp_trigger_by: str | None = None
    sl_trigger_by: str | None = None
    tpsl_mode: str | None = None
    reduce_only: bool | None = None
    close_on_trigger: bool | None = None
    stop_order_type: str | None = None
    time_in_force: str | None = None
    created_time: datetime | None = None
    updated_time: datetime | None = None
    reject_reason: str | None = None
    cancel_type: str | None = None
    source: Literal['BYBIT_ORDER'] = 'BYBIT_ORDER'
    received_at: datetime
    observation_status: str = 'OBSERVED'


class AccountOrders(BaseModel):
    status: str
    reconciliation_status: str
    last_reconciliation: datetime | None = None
    last_order_message: datetime | None = None
    coverage: str
    capacity: int
    active_count: int | None
    orders: list[ExchangeOrder] = Field(default_factory=list)
