"""Explicit normalized position state and per-fill cost accounting."""
from dataclasses import dataclass, field, asdict
from datetime import datetime
from ..evaluator import trade_costs


@dataclass
class Event:
    timestamp: str
    kind: str
    price: float | None
    remaining_qty: float
    reason: str
    current_stop: float | None
    realized_R: float | None = None
    fees_R: float = 0
    slippage_R: float = 0


@dataclass
class Position:
    signal_at: str
    direction: str
    status: str = 'PENDING_ENTRY'
    initial_entry: float | None = None
    initial_stop: float | None = None
    initial_risk: float | None = None
    initial_risk_percent: float | None = None
    initial_risk_atr_ratio: float | None = None
    entry_at: str | None = None
    entry_atr: float | None = None
    remaining_quantity: float = 0
    current_stop: float | None = None
    hard_target: float | None = None
    break_even_armed: bool = False
    break_even_active: bool = False
    trailing_armed: bool = False
    trailing_active: bool = False
    partial_rules_triggered: list[int] = field(default_factory=list)
    partial_prices: list[float] = field(default_factory=list)
    bars_held: int = 0
    time_exit_pending: bool = False
    mfe_R: float = 0
    mae_R: float = 0
    max_favorable_price: float | None = None
    max_adverse_price: float | None = None
    realized_gross_R: float = 0
    realized_net_R: float = 0
    fees_R: float = 0
    slippage_R: float = 0
    exit_events: list[Event] = field(default_factory=list)

    @property
    def side(self):
        return 1 if self.direction == 'LONG' else -1

    def event(self, at, kind, price, reason, realized=None, fees=0, slip=0):
        self.exit_events.append(Event(at.isoformat(), kind, price, self.remaining_quantity, reason,
                                      self.current_stop, realized, fees, slip))

    def observe(self, *prices):
        for price in prices:
            value = self.side*(price-self.initial_entry)/self.initial_risk
            if value > self.mfe_R:
                self.mfe_R, self.max_favorable_price = value, price
            if -value > self.mae_R:
                self.mae_R, self.max_adverse_price = -value, price

    def charge_entry(self, costs, at):
        # Additivity of the existing cost function: X=0 isolates the entry leg.
        leg = trade_costs(self.initial_entry, 0, self.initial_risk, self.direction, costs)
        self.fees_R, self.slippage_R = leg['fees_R'], leg['slippage_R']
        self.realized_net_R = -self.fees_R-self.slippage_R
        self.event(at, 'ENTRY', self.initial_entry, 'NEXT_EXECUTION_OPEN', fees=self.fees_R, slip=self.slippage_R)

    def fill(self, qty, price, at, kind, reason, costs):
        qty = min(qty, self.remaining_quantity)
        full = trade_costs(self.initial_entry, price, self.initial_risk, self.direction, costs)
        entry = trade_costs(self.initial_entry, 0, self.initial_risk, self.direction, costs)
        fees = qty*(full['fees_R']-entry['fees_R'])
        slip = qty*(full['slippage_R']-entry['slippage_R'])
        gross = qty*full['gross_R']
        self.remaining_quantity = max(0, self.remaining_quantity-qty)
        if self.remaining_quantity < 1e-12:
            self.remaining_quantity = 0
        self.realized_gross_R += gross
        self.fees_R += fees; self.slippage_R += slip
        self.realized_net_R = self.realized_gross_R-self.fees_R-self.slippage_R
        self.observe(price)
        self.status = 'CLOSED' if self.remaining_quantity == 0 else 'PARTIALLY_CLOSED'
        self.event(at, kind, price, reason, gross-fees-slip, fees, slip)
        if self.status == 'CLOSED':
            self.event(at, 'FINAL_EXIT', price, reason, self.realized_net_R)

    def tighten(self, price, at, reason):
        if price is not None and price > 0 and self.side*(price-self.current_stop) > 0:
            self.current_stop = price
            self.event(at, 'STOP_MOVED', price, reason)
            return True
        return False

    def record(self):
        return asdict(self)
