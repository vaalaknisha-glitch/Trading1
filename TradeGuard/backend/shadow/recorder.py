from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Literal
import json
import sqlite3

from pydantic import BaseModel, ConfigDict, Field
from backend.patterns.models import DecisionSnapshot
from backend.scoring.engine import CONTEXT_ONLY


class ShadowWatchTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    symbol: str = Field(pattern=r'^[A-Z0-9]+USDT$')
    setup_timeframe: Literal['1','5','15','60','240'] = '15'
    entry_timeframe: Literal['1','5','15','60','240'] = '5'


class ShadowConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    enabled: bool = False
    simulator_enabled: bool = False
    pending_expiry_bars: int = Field(3, ge=1, le=100)
    watcher_enabled: bool = False
    watch_interval_seconds: int = Field(10, ge=1, le=3600)
    watch: tuple[ShadowWatchTarget, ...] = Field(default=(), max_length=1)

    @classmethod
    def load(cls):
        path = Path('config/shadow.json')
        return cls.model_validate_json(path.read_text(encoding='utf-8')) if path.exists() else cls()


class ShadowSignal(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)
    id: str
    created_at: datetime
    decision_at: datetime
    symbol: str
    direction: Literal['LONG', 'SHORT']
    setup_timeframe: str
    entry_timeframe: str
    market_score: float | None
    setup_score: float | None
    entry_score: float | None
    decision_state: Literal['VALID_SETUP', 'STRONG_SETUP']
    entry_state: str
    reference_price: float | None
    entry_price: float | None = None
    entry_zone: tuple[float, float] | None = None
    stop: float | None = None
    structural_invalidation: float | None
    take_profit_levels: tuple[float, ...] | None = None
    # Existing engine's opposing reference level is not an explicit TP order.
    opposing_level: float | None
    risk_reward: float | None
    setup_id: str
    pattern_type: str
    confirmed_at: datetime | None
    evidence_for: tuple[str, ...]
    evidence_against: tuple[str, ...]
    waiting_for: tuple[str, ...]
    quality_state: str
    quality_coverage: float
    quality_sources: tuple[tuple[str, str], ...]
    quality_disabled: tuple[tuple[str, str], ...]
    quality_reasons: tuple[str, ...]
    market_regime: str
    source: Literal['TRADEGUARD_DECISION'] = 'TRADEGUARD_DECISION'


def public_quality(values):
    # Only public market quality metadata; never persist arbitrary account fields.
    forbidden = {'apikey', 'apisecret', 'secret', 'uid', 'accountuid', 'accountid', 'userid', 'credentials', 'token'}
    return tuple(sorted((k, v) for k, v in values.items()
                        if ''.join(c for c in k.lower() if c.isalnum()) not in forbidden))


def signal_from_decision(decision: DecisionSnapshot, created_at: datetime):
    """Pure signal projection; caller owns eligibility, clock and isolated persistence."""
    # These are the final engine states AFTER hard gates. No new thresholds.
    if decision.opportunity_state not in {'VALID_SETUP', 'STRONG_SETUP'}:
        return None
    if decision.direction not in {'BULLISH', 'BEARISH'}:
        return None
    candidate = max((p for p in decision.detected_patterns
                     if p.pattern_type not in CONTEXT_ONLY and p.state not in {'INVALIDATED', 'WEAKENING'}),
                    key=lambda p: (p.state == 'CONFIRMED', p.quality or 0, p.timestamp), default=None)
    if candidate is None or candidate.state != 'CONFIRMED':
        return None
    identity = [decision.symbol, decision.direction, decision.setup_interval, decision.entry_interval, candidate.id]
    signal_id = sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()
    signal = ShadowSignal(
        id=signal_id, created_at=created_at, decision_at=decision.timestamp,
        symbol=decision.symbol, direction='LONG' if decision.direction == 'BULLISH' else 'SHORT',
        setup_timeframe=decision.setup_interval, entry_timeframe=decision.entry_interval,
        market_score=decision.market_score, setup_score=decision.setup_score, entry_score=decision.entry_score,
        decision_state=decision.opportunity_state, entry_state=decision.entry_state,
        reference_price=decision.geometry.get('price'), structural_invalidation=decision.invalidation_level,
        opposing_level=decision.geometry.get('target'), risk_reward=decision.geometry.get('reward_risk'),
        setup_id=candidate.id, pattern_type=candidate.pattern_type, confirmed_at=candidate.confirmed_at,
        evidence_for=decision.evidence_for, evidence_against=decision.evidence_against,
        waiting_for=decision.waiting_for, quality_state=decision.data_quality.state,
        quality_coverage=decision.data_quality.coverage,
        quality_sources=public_quality(decision.data_quality.sources),
        quality_disabled=public_quality(decision.data_quality.disabled),
        quality_reasons=decision.data_quality.reasons, market_regime=decision.market_regime)
    return signal


class ShadowRecorder:
    def __init__(self, path, config=None):
        self.path = Path(path)
        self.config = config or ShadowConfig.load()
        self.failed = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.connect() as db:
                db.execute('CREATE TABLE IF NOT EXISTS shadow_signals (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, symbol TEXT NOT NULL, direction TEXT NOT NULL, payload TEXT NOT NULL)')
                db.execute('CREATE INDEX IF NOT EXISTS shadow_created ON shadow_signals(created_at)')
        except (OSError, sqlite3.Error):
            self.failed = True

    def connect(self):
        # Each operation owns and closes its connection (including failed writes).
        from contextlib import closing
        return closing(sqlite3.connect(self.path, timeout=10))

    def observe(self, decision: DecisionSnapshot, *, source='API'):
        if not self.config.enabled or source != 'SHADOW_WATCHER':
            return None
        try:
            signal = signal_from_decision(decision, datetime.now(timezone.utc))
            if signal is None:return None
            with self.connect() as db:
                cursor = db.execute('INSERT OR IGNORE INTO shadow_signals VALUES(?,?,?,?,?)',
                                    (signal.id, signal.created_at.isoformat(), signal.symbol, signal.direction, signal.model_dump_json()))
                db.commit()
                inserted = cursor.rowcount == 1
            self.failed = False
            return signal if inserted else None
        except Exception:
            # Recorder/storage faults never disable the existing Decision response.
            self.failed = True
            return None

    def signals(self, symbol=None, direction=None, limit=50):
        clauses, params = [], []
        for key, value in [('symbol', symbol), ('direction', direction)]:
            if value is not None:
                clauses.append(key + '=?'); params.append(value.upper())
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        try:
            with self.connect() as db:
                rows = db.execute('SELECT payload FROM shadow_signals' + where + ' ORDER BY created_at DESC,id DESC LIMIT ?',
                                  (*params, max(1, min(limit, 200)))).fetchall()
            return [ShadowSignal.model_validate_json(row[0]) for row in rows]
        except (OSError, sqlite3.Error):
            self.failed = True
            raise

    def status(self):
        try:
            today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
            with self.connect() as db:
                count = db.execute('SELECT COUNT(*) FROM shadow_signals WHERE created_at>=?', (today,)).fetchone()[0]
                last = db.execute('SELECT created_at,symbol,direction FROM shadow_signals ORDER BY created_at DESC,id DESC LIMIT 1').fetchone()
        except (OSError, sqlite3.Error):
            self.failed = True
            count, last = None, None
        return dict(enabled=self.config.enabled, status='ERROR' if self.failed else 'ACTIVE' if self.config.enabled else 'DISABLED',
                    signals_today=count, last_signal_at=last[0] if last else None,
                    last_signal_symbol=last[1] if last else None, last_signal_direction=last[2] if last else None)
