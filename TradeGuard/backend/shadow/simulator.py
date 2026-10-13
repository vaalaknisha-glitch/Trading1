"""Forward-observed unit positions. No account, sizing, journal or order APIs."""
import asyncio
from datetime import datetime, timedelta, timezone
from math import isfinite
from threading import RLock
from typing import Literal

from pydantic import BaseModel, ConfigDict
from .recorder import ShadowSignal

PositionStatus = Literal['PENDING_ENTRY', 'OPEN', 'CLOSED', 'CANCELLED', 'EXPIRED']


def utcnow():
    return datetime.now(timezone.utc)


class ShadowPosition(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)
    id: str
    signal_id: str
    symbol: str
    direction: Literal['LONG', 'SHORT']
    status: PositionStatus
    created_at: datetime
    opened_at: datetime | None = None
    closed_at: datetime | None = None
    planned_entry: float | None
    entry_zone: tuple[float, float] | None
    actual_virtual_entry: float | None = None
    stop_price: float
    tp1: float | None = None
    tp2: float | None = None
    tp3: float | None = None
    current_price: float | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    quantity_mode: Literal['NORMALIZED_1_UNIT'] = 'NORMALIZED_1_UNIT'
    risk_per_unit: float | None = None
    gross_pnl: float | None = None
    pnl_r: float | None = None
    mfe: float = 0
    mae: float = 0
    mfe_price: float = 0
    mae_price: float = 0
    bars_observed: int = 0
    price_observations: int = 0
    last_updated_at: datetime
    last_observed_at: datetime | None = None
    expires_at: datetime
    observation_gap: bool = False
    source: Literal['SHADOW_SIMULATOR'] = 'SHADOW_SIMULATOR'


class ShadowSimulator:
    def __init__(self, recorder, *, now=None):
        self.recorder = recorder
        self.started_at = now or utcnow()
        self.lock = RLock()
        self.failed = False
        self.active_symbols = set()
        try:
            with self.recorder.connect() as db:
                db.execute('CREATE TABLE IF NOT EXISTS shadow_positions (id TEXT PRIMARY KEY, signal_id TEXT NOT NULL UNIQUE, symbol TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL)')
                db.execute('CREATE INDEX IF NOT EXISTS shadow_position_status ON shadow_positions(status,symbol)')
                # Preserve positions, never replay candles or scan historical signals.
                for p in self._active(db):
                    self._save(db, p.model_copy(update={'observation_gap': True}))
                db.commit()
                self._symbols(db)
        except Exception:
            self.failed = True

    @property
    def enabled(self):
        return self.recorder.config.enabled and self.recorder.config.simulator_enabled

    def _active(self, db, symbol=None):
        query = "SELECT payload FROM shadow_positions WHERE status IN ('OPEN','PENDING_ENTRY')"
        return [ShadowPosition.model_validate_json(r[0]) for r in db.execute(
            query + (' AND symbol=?' if symbol else ''), (symbol,) if symbol else ()).fetchall()]

    def _symbols(self, db):
        self.active_symbols = {r[0] for r in db.execute("SELECT DISTINCT symbol FROM shadow_positions WHERE status IN ('OPEN','PENDING_ENTRY')")}

    @staticmethod
    def _save(db, p):
        db.execute('UPDATE shadow_positions SET status=?,payload=? WHERE id=?', (p.status, p.model_dump_json(), p.id))

    @staticmethod
    def _side(p):
        return 1 if p.direction == 'LONG' else -1

    @staticmethod
    def _price(value):
        return value is not None and isfinite(value) and value > 0

    def _valid_entry(self, p, price):
        side = self._side(p)
        return self._price(price) and (price-p.stop_price)*side > 0 and all(
            target is None or (self._price(target) and (target-price)*side > 0)
            for target in (p.tp1, p.tp2, p.tp3))

    def _open(self, p, price, at):
        if not self._valid_entry(p, price):
            return p.model_copy(update={'status':'CANCELLED', 'exit_reason':'INVALID_GEOMETRY', 'closed_at':at, 'last_updated_at':at})
        return p.model_copy(update={'status':'OPEN', 'opened_at':at, 'actual_virtual_entry':price,
            'current_price':price, 'risk_per_unit':abs(price-p.stop_price), 'gross_pnl':0.0, 'pnl_r':0.0,
            'last_updated_at':at, 'last_observed_at':at})

    def accept(self, signal: ShadowSignal, *, now=None, plan=None):
        if not self.enabled:
            return None
        if plan is not None:
            if (plan.geometry_quality != 'VALID' or plan.signal_id != signal.id
                or plan.symbol != signal.symbol or plan.direction != signal.direction):return None
            # Local geometry adapter only; the persisted immutable signal is untouched.
            signal = signal.model_copy(update={'entry_price':plan.entry_price,
                'entry_zone':(plan.entry_zone_low,plan.entry_zone_high) if plan.entry_zone_low is not None and plan.entry_zone_high is not None else None,
                'stop':plan.stop_price,'take_profit_levels':(plan.tp1,)})
        at = now or utcnow()
        # Only newly recorded runtime signals. Old stored signals are never enrolled.
        if signal.created_at < self.started_at or signal.created_at > at:
            return None
        stop = signal.stop if signal.stop is not None else signal.structural_invalidation
        exact, zone = signal.entry_price, signal.entry_zone
        if not self._price(stop) or (exact is None and zone is None):
            return None
        if exact is not None and not self._price(exact):
            return None
        if zone is not None and (not all(self._price(v) for v in zone) or zone[0] > zone[1]):
            return None
        try:
            expires = signal.created_at + timedelta(minutes=int(signal.entry_timeframe)*self.recorder.config.pending_expiry_bars)
            if at >= expires:
                return None
            targets = list((signal.take_profit_levels or ())[:3])
            p = ShadowPosition(id='shadow:'+signal.id, signal_id=signal.id, symbol=signal.symbol,
                direction=signal.direction, status='PENDING_ENTRY', created_at=signal.created_at,
                planned_entry=exact, entry_zone=zone, stop_price=stop, last_updated_at=at, expires_at=expires,
                **{f'tp{i+1}':v for i,v in enumerate(targets)})
            # Entire zone must lie on the valid side of the mandatory stop.
            if exact is not None:
                if not self._valid_entry(p, exact):return None
                p = self._open(p, exact, at)
            else:
                if not all(self._valid_entry(p,v) for v in zone):return None
                ref = signal.reference_price
                if self._price(ref) and zone[0] <= ref <= zone[1]:
                    p = self._open(p, ref, at)
            with self.lock, self.recorder.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                cursor = db.execute('INSERT OR IGNORE INTO shadow_positions VALUES(?,?,?,?,?)',
                    (p.id, p.signal_id, p.symbol, p.status, p.model_dump_json()))
                inserted = cursor.rowcount == 1
                db.commit(); self._symbols(db)
            self.failed = False
            return p if inserted else None
        except Exception:
            self.failed = True
            return None

    def _mark(self, p, price, at, *, reason=None, bars=0):
        change = (price-p.actual_virtual_entry)*self._side(p)
        favorable, adverse = max(p.mfe_price, change, 0), max(p.mae_price, -change, 0)
        updates = dict(current_price=price, gross_pnl=change, pnl_r=change/p.risk_per_unit,
            mfe=favorable/p.risk_per_unit, mae=adverse/p.risk_per_unit, mfe_price=favorable, mae_price=adverse,
            last_updated_at=at, last_observed_at=at, price_observations=p.price_observations+1,
            bars_observed=p.bars_observed+bars)
        if reason:updates.update(status='CLOSED', exit_price=price, exit_reason=reason, closed_at=at)
        return p.model_copy(update=updates)

    def _expiry(self, p, at):
        return p.model_copy(update={'status':'EXPIRED','closed_at':at,'last_updated_at':at,'exit_reason':'PENDING_EXPIRED'})

    def observe_price(self, symbol, price, at):
        if not self.enabled or symbol not in self.active_symbols or not self._price(price) or at <= self.started_at:
            return
        try:
            with self.lock, self.recorder.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                for p in self._active(db, symbol):
                    if at <= (p.last_observed_at or p.created_at):continue
                    if p.status == 'PENDING_ENTRY':
                        if at >= p.expires_at:p = self._expiry(p, at)
                        elif p.entry_zone[0] <= price <= p.entry_zone[1]:p = self._open(p,price,at)
                        else:p = p.model_copy(update={'current_price':price,'last_observed_at':at,'last_updated_at':at})
                    else:
                        side = self._side(p)
                        # Deterministic ideal threshold fill; no fees/slippage in 8B-A.
                        if (price-p.stop_price)*side <= 0:p = self._mark(p,p.stop_price,at,reason='STOP')
                        elif p.tp1 is not None and (price-p.tp1)*side >= 0:p = self._mark(p,p.tp1,at,reason='TP1')
                        else:p = self._mark(p,price,at)
                    self._save(db,p)
                db.commit(); self._symbols(db)
            self.failed = False
        except Exception:
            self.failed = True

    def observe_candle(self, symbol, start, end, low, high, close):
        """Optional closed-bar adapter; live integration uses ticks only.

        Never enter zones from OHLC. Reject bars overlapping entry, prior observations
        or downtime. Both thresholds touched -> STOP_AMBIGUOUS; do not credit that
        bar's favorable extreme. Stop-only/TP-only also stop excursion tracking at exit.
        """
        if not self.enabled or symbol not in self.active_symbols or start < self.started_at or end <= start:
            return
        if not all(self._price(v) for v in (low,high,close)) or not low <= close <= high:return
        try:
            with self.lock, self.recorder.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                for p in self._active(db,symbol):
                    if p.status != 'OPEN' or start < p.opened_at or start < p.last_observed_at or end <= p.last_observed_at:continue
                    side = self._side(p)
                    stop = low <= p.stop_price if side==1 else high >= p.stop_price
                    tp = p.tp1 is not None and (high >= p.tp1 if side==1 else low <= p.tp1)
                    if stop:p = self._mark(p,p.stop_price,end,reason='STOP_AMBIGUOUS' if tp else 'STOP',bars=1)
                    elif tp:p = self._mark(p,p.tp1,end,reason='TP1',bars=1)
                    else:
                        favorable = high if side==1 else low
                        adverse = low if side==1 else high
                        p = self._mark(self._mark(self._mark(p,favorable,end),adverse,end),close,end,bars=1)
                    self._save(db,p)
                db.commit(); self._symbols(db)
        except Exception:
            self.failed = True

    def expire(self, at=None):
        if not self.enabled or not self.active_symbols:return
        at = at or utcnow()
        try:
            with self.lock, self.recorder.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                for p in self._active(db):
                    if p.status=='PENDING_ENTRY' and at>=p.expires_at:self._save(db,self._expiry(p,at))
                db.commit(); self._symbols(db)
        except Exception:
            self.failed = True

    async def run(self):
        while True:
            await asyncio.to_thread(self.expire)
            await asyncio.sleep(1)

    def positions(self, symbol=None, status=None, limit=50):
        clauses, params = [], []
        for key,value in [('symbol',symbol),('status',status)]:
            if value is not None:clauses.append(key+'=?');params.append(value.upper())
        where = ' WHERE '+' AND '.join(clauses) if clauses else ''
        with self.recorder.connect() as db:
            rows = db.execute('SELECT payload FROM shadow_positions'+where+' ORDER BY rowid DESC LIMIT ?',
                              (*params,max(1,min(limit,200)))).fetchall()
        return [ShadowPosition.model_validate_json(r[0]) for r in rows]

    def status(self):
        try:
            with self.recorder.connect() as db:
                counts = dict(db.execute('SELECT status,COUNT(*) FROM shadow_positions GROUP BY status'))
                latest = db.execute("SELECT MAX(json_extract(payload,'$.last_updated_at')) FROM shadow_positions").fetchone()[0]
            return dict(simulator_enabled=self.enabled, simulator_status='ERROR' if self.failed else 'ACTIVE' if self.enabled else 'DISABLED',
                open_positions=counts.get('OPEN',0),pending_entries=counts.get('PENDING_ENTRY',0),closed_positions=counts.get('CLOSED',0),last_update=latest)
        except Exception:
            self.failed = True
            return dict(simulator_enabled=self.enabled,simulator_status='ERROR',open_positions=None,pending_entries=None,closed_positions=None,last_update=None)
