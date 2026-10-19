"""Session-only exchange observations. Never calls local position/journal/risk writers."""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone

from backend.position.exit_engine import evaluate
from backend.patterns.quality import assess
from backend.patterns.config import Phase5Config
from backend.risk.models import Phase6Config
from .models import (AccountPosition, AccountPositions, PositionObservation,
                     ExchangeAdvisory, ExchangeObservedPosition, ObservedPositions)


@dataclass
class PositionContext:
    """Calculation-only view; deliberately not a local ACTIVE PositionState."""
    id: str
    symbol: str
    direction: str
    current_price: float | None
    current_R: float | None
    stop_price: float | None
    opened_at: datetime
    observation_gap: bool
    targets: tuple[float, ...] = ()
    MFE: float | None = None
    MAE: float | None = None


@dataclass
class ThesisContext:
    stop_loss: float | None
    invalidation_level: float | None = None
    market_snapshot: dict = field(default_factory=dict)


def positive(value):
    return value if value is not None and value > 0 else None


def analyze(p, observation, frame, now, exchange_live=True, config=None):
    advisory = ExchangeAdvisory()
    quality = {'exchange_position': 'LIVE' if exchange_live else 'STALE',
               'market_analysis': 'UNAVAILABLE', 'original_thesis': 'UNKNOWN',
               'observation': 'GAPPED' if observation.observation_gap else 'OBSERVED_SESSION_ONLY'}
    entry, mark = positive(p.avg_entry_price), positive(p.mark_price)
    if not exchange_live:
        return advisory.model_copy(update={'warnings': ('Exchange snapshot stale; last known position is not confirmed open.',)}), quality
    side = 1 if p.side == 'LONG' else -1
    stop = positive(p.stop_loss)
    source = 'BYBIT_SL' if stop else None
    market_quality = assess(frame, Phase5Config()) if frame else None
    usable = bool(frame and market_quality.state != 'UNUSABLE' and
                  'structure' not in market_quality.disabled and
                  0 <= (now-frame.timestamp).total_seconds() < 60)
    if stop is None and usable:
        protected = frame.market.structure.protected_low if side == 1 else frame.market.structure.protected_high
        if protected and protected.confirmation_timestamp <= frame.timestamp:
            stop = positive(protected.price)
            source = 'CONFIRMED_STRUCTURE' if stop else None
    # A stop on the profitable side of entry has no positive initial-risk distance.
    risk = (entry-stop)*side if entry and stop else None
    risk = risk if risk is not None and risk > 0 else None
    current_r = (mark-entry)*side/risk if mark and entry and risk else None
    advisory = advisory.model_copy(update={
        'current_R': current_r, 'invalidation_level': stop, 'invalidation_source': source,
        'distance_to_invalidation_percent': (mark-stop)*side/mark*100 if mark and stop else None})
    if market_quality:
        quality.update(market_quality.sources)
        quality['market_analysis'] = market_quality.state if usable else 'UNAVAILABLE'
    if not usable or not mark or not entry:
        return advisory.model_copy(update={'warnings': ('Fresh confirmed market context, entry or mark unavailable.',)}), quality
    context = PositionContext(observation.identity, p.symbol, p.side, mark, current_r,
                              stop, observation.first_observed_at, observation.observation_gap,
                              (p.take_profit,) if positive(p.take_profit) else (),
                              observation.mfe_absolute/risk if risk and observation.mfe_absolute is not None else None,
                              observation.mae_absolute/risk if risk and observation.mae_absolute is not None else None)
    # Use the explicitly selected observation boundary, not an unrelated current
    # swing substituted by the local-plan fallback. This is not an entry thesis.
    thesis = ThesisContext(stop, market_snapshot={'position_reference': {'protected_level': stop}})
    result = evaluate(context, thesis, frame, config or Phase6Config(), now, full_exit=True)
    trend = str(frame.market.structure.trend_state)
    structure = 'BULLISH' if 'BULLISH' in trend else 'BEARISH' if 'BEARISH' in trend else 'RANGE' if trend == 'RANGE' else 'UNKNOWN'
    opposing = any(e.confirmed and observation.first_observed_at < e.confirmation_timestamp <= frame.timestamp
                   and e.direction == ('BEARISH' if side == 1 else 'BULLISH') and e.type in {'CHOCH','BOS'}
                   for e in frame.market.structure.recent_events)
    return advisory.model_copy(update={
        'structure': structure,
        'thesis': {'THESIS_VALID':'INTACT','THESIS_WEAKENING':'WEAKENING','THESIS_INVALIDATED':'INVALIDATED'}.get(result.thesis_state,'UNKNOWN'),
        'early_exit_risk': {'NONE':'LOW','ELEVATED':'MEDIUM','HIGH':'HIGH'}.get(result.early_exit_risk,'UNKNOWN'),
        'exit_advisory': 'UNKNOWN' if result.thesis_state == 'UNAVAILABLE' else 'EXIT_BASIS' if result.exit_state in {'EXIT_CONFIRMATION','THESIS_BROKEN'} else 'HOLD' if result.exit_state == 'HOLD' else 'WATCH',
        'phase6_exit_state': result.exit_state, 'opposite_structure_warning': opposing,
        'important_levels': result.important_levels,
        'reasons': result.evidence_to_hold + result.evidence_to_exit,
        'warnings': result.warnings + ('Original entry thesis unknown; assessment uses current structure, not the original trade plan.',)
    }), quality


class ExchangeObserver:
    def __init__(self):
        self.rows: dict[str, tuple[AccountPosition, PositionObservation]] = {}
        self.status = 'DISABLED'
        self.synced_at = None
        self.version = 0
        self.lock = asyncio.Lock()
        self.cached = None
        self.cached_version = -1

    def sync(self, snapshot: AccountPositions):
        self.status, self.synced_at = snapshot.status, snapshot.synced_at
        self.version += 1
        if snapshot.status != 'LIVE':
            # Failed observation is not proof of a close or zero excursion.
            self.rows = {key:(p, o.model_copy(update={'observation_gap':True})) for key,(p,o) in self.rows.items()}
            return
        current = {}
        for p in snapshot.positions:
            key = f'{p.symbol}:{p.position_idx}:{p.side}'
            previous = self.rows.get(key)
            o = previous[1].model_copy(deep=True) if previous else PositionObservation(
                identity=key, first_observed_at=p.synced_at, excursions_since=p.synced_at,
                last_observed_at=p.synced_at)
            if previous and p.synced_at <= o.last_observed_at:
                current[key] = previous
                continue
            if previous and previous[0].avg_entry_price != p.avg_entry_price:
                # Rebased average entry must not reinterpret marks observed before the change.
                o = PositionObservation(identity=key, first_observed_at=o.first_observed_at,
                    excursions_since=p.synced_at, last_observed_at=o.last_observed_at,
                    observation_gap=o.observation_gap)
            o.observation_gap |= (p.synced_at-o.last_observed_at).total_seconds() > 15
            o.last_observed_at = p.synced_at
            mark, entry = positive(p.mark_price), positive(p.avg_entry_price)
            if mark is not None:
                o.samples += 1
                o.highest_mark = max(mark, o.highest_mark) if o.highest_mark is not None else mark
                o.lowest_mark = min(mark, o.lowest_mark) if o.lowest_mark is not None else mark
                if entry:
                    favorable = o.highest_mark-entry if p.side == 'LONG' else entry-o.lowest_mark
                    adverse = entry-o.lowest_mark if p.side == 'LONG' else o.highest_mark-entry
                    o.mfe_absolute, o.mae_absolute = max(0., favorable), max(0., adverse)
                    o.mfe_percent, o.mae_percent = o.mfe_absolute/entry*100, o.mae_absolute/entry*100
            else:
                o.observation_gap = True
            current[key] = (p, o)
        # Only a successful complete REST snapshot can remove a disappeared identity.
        self.rows = current

    async def frame(self, market, symbol):
        try:
            await market.patterns.get(symbol, '15', '5', source='REAL_POSITION_ADVISORY')
            engine = market.patterns.engines.get((symbol, '15'))
            if not engine or not engine.history:
                return None
            base = engine.history[-1]
            flow, derivatives = await asyncio.gather(
                market.evidence.snapshot(symbol, '5'),
                market.evidence.derivative_snapshot(symbol, '15'), return_exceptions=True)
            now = datetime.now(timezone.utc)
            return base.model_copy(update={'timestamp':now, 'live_book_as_of':now,
                'flow':None if isinstance(flow, Exception) else flow,
                'derivatives':None if isinstance(derivatives, Exception) else derivatives,
                'history_contiguous':engine.contiguous and 0 <= (now-base.timestamp).total_seconds() < 1800})
        except Exception:
            return None

    async def snapshot(self, market):
        async with self.lock:
            now = datetime.now(timezone.utc)
            fresh = self.status == 'LIVE' and self.synced_at is not None and (now-self.synced_at).total_seconds() < 15
            if fresh and self.cached_version == self.version and self.cached:
                return self.cached
            frames = {}
            if fresh:
                async def load(symbol):
                    try:
                        frames[symbol] = await asyncio.wait_for(self.frame(market, symbol), timeout=12)
                    except TimeoutError:
                        frames[symbol] = None
                await asyncio.gather(*(load(symbol) for symbol in {p.symbol for p,o in self.rows.values()}))
            now = datetime.now(timezone.utc)
            fresh = self.status == 'LIVE' and self.synced_at is not None and (now-self.synced_at).total_seconds() < 15
            result = ObservedPositions(status=self.status if self.status != 'LIVE' or fresh else 'STALE', synced_at=self.synced_at)
            for p, o in self.rows.values():
                advisory, quality = analyze(p, o, frames.get(p.symbol), now, fresh,
                                            getattr(getattr(market, 'positions', None), 'config', None))
                result.positions.append(ExchangeObservedPosition(exchange_position=p, observation=o.model_copy(deep=True),
                                        advisory=advisory, data_quality=quality))
            self.cached, self.cached_version = result, self.version
            return result
