from .models import Phase6Config,RiskProfile,utcnow
from .engine import check_trade
from backend.market.logging import get_logger

log=get_logger('tradeguard.risk')
from . import anti_tilt,revenge,overtrading,fomo
from backend.journal.models import PlanInput

class RiskService:
    def __init__(self,market,journal,config=None):
        self.market=market;self.journal=journal;self.config=config or Phase6Config.load()

    def profile(self):
        row=self.journal.store.get('profile','default')
        return RiskProfile.model_validate(row['profile']) if row else self.config.profile

    def set_profile(self,profile):
        self.journal.store.save('profile',{'id':'default','profile':profile.model_dump(mode='json')});return profile

    def session(self):
        now=utcnow();profile=self.profile();session=self.journal.session(profile,now,self.config)
        from .models import BehaviorResult
        o=overtrading.detect(session,profile,self.config)
        score=anti_tilt.evaluate(session,profile,BehaviorResult(),o,BehaviorResult())
        return session.model_copy(update={'trader_risk_score':score.score,'trader_risk_state':score.state})

    async def check(self,plan):
        decision=None
        try:decision=await self.market.patterns.get(plan.symbol,plan.interval,'5')
        except Exception as exc:log.warning(f'risk_market_unavailable: {type(exc).__name__}')
        # Extra FOMO measurements remain absent when the corresponding history is unavailable.
        if decision:
            engine=self.market.patterns.engines.get((plan.symbol,plan.interval))
            if engine and engine.history:
                frame=engine.history[-1];atr=frame.indicators.volatility.atr;vwap=frame.indicators.volume.vwap
                price=decision.geometry.get('price')
                confirmed=[p.confirmed_at for p in decision.detected_patterns if p.confirmed_at and p.state=='CONFIRMED' and p.confirmed_at<=decision.timestamp]
                bars=(decision.timestamp-max(confirmed)).total_seconds()/(int(plan.interval)*60) if confirmed else None
                recent=list(engine.history)[-5:]
                impulse=abs(recent[-1].candle.close-recent[0].candle.open)/atr if atr and len(recent)==5 else None
                decision=decision.model_copy(update={'geometry':{**decision.geometry,'distance_from_vwap_atr':abs(price-vwap)/atr if price and vwap and atr else None,'bars_since_confirmation':bars,'recent_impulse_atr':impulse}})
            protected=decision.multi_timeframe_context.frames.get('240')
            if protected and protected.direction not in {'NEUTRAL','BULLISH' if plan.direction=='LONG' else 'BEARISH'}:plan=plan.model_copy(update={'countertrend':True})
        profile=self.profile();now=utcnow()
        result=check_trade(plan,profile,self.journal.session(profile,now,self.config),self.journal.trades(),decision,self.config,now)
        return result,decision,plan

    async def review_plan(self,id):
        old=self.journal.plan(id)
        if old.state not in {'DRAFT','READY'}:raise ValueError('Only unused plans can be reviewed again')
        plan=PlanInput.model_validate({k:getattr(old,k) for k in PlanInput.model_fields})
        return await self.save_plan(plan,existing_id=id)

    async def save_plan(self,plan,existing_id=None):
        review,decision,plan=await self.check(plan)
        if decision:
            engine=self.market.patterns.engines.get((plan.symbol,plan.interval))
            reference=None
            if engine and engine.history:
                s=engine.history[-1].market.structure
                pivot=s.protected_low if plan.direction=='LONG' else s.protected_high
                reference=pivot.price if pivot else None
            return self.journal.save_plan(plan,review,decision,{'protected_level':reference},existing_id)
        return self.journal.save_plan(plan,review,decision,existing_id=existing_id)
