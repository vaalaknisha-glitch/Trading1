"""Single configured background observer; reuses public feeds and Decision Engine."""
import asyncio
from datetime import datetime, timezone


class ShadowWatcher:
    def __init__(self, market):
        self.market=market
        self.running=False
        self.state='DISABLED'
        self.last_cycle_at=None
        self.last_success_at=None
        self.last_decision_state=None
        self.last_decision_symbol=None

    @property
    def config(self):return self.market.shadow.config

    @property
    def enabled(self):return self.config.enabled and self.config.watcher_enabled and bool(self.config.watch)

    def status(self):
        return dict(watcher_status=self.state if self.enabled else 'DISABLED',
            watcher_enabled=self.config.watcher_enabled,last_cycle_at=self.last_cycle_at,
            last_success_at=self.last_success_at,last_decision_state=self.last_decision_state,
            last_decision_symbol=self.last_decision_symbol,watch=[t.model_dump() for t in self.config.watch])

    async def cycle(self):
        if not self.enabled:return
        self.last_cycle_at=datetime.now(timezone.utc)
        try:
            for target in self.config.watch:
                # Instrument and fresh quote are populated by the existing public market service.
                if target.symbol not in {i.symbol for i in self.market.instruments}:
                    raise ValueError('Instrument unavailable')
                result=await self.market.patterns.get(target.symbol,target.setup_timeframe,
                    target.entry_timeframe,source='SHADOW_WATCHER')
                self.last_decision_state=result.opportunity_state
                self.last_decision_symbol=result.symbol
            self.last_success_at=datetime.now(timezone.utc)
            self.state='ACTIVE'
        except Exception:
            self.state='ERROR'
            self.last_decision_state=None
            self.last_decision_symbol=None

    async def run(self):
        if self.running:return
        self.running=True
        keys=[]
        try:
            if self.enabled:
                self.state='INITIALIZING'
                for target in self.config.watch:
                    for interval in {target.setup_timeframe,target.entry_timeframe}:
                        key=f'shadow:{target.symbol}:{interval}'
                        self.market.watchers[key]=(target.symbol,interval);keys.append(key)
                self.market.topics()
            while True:
                await self.cycle()
                await asyncio.sleep(self.config.watch_interval_seconds)
        finally:
            for key in keys:self.market.watchers.pop(key,None)
            if keys:self.market.topics()
            self.running=False
            self.state='STOPPED' if self.enabled else 'DISABLED'
