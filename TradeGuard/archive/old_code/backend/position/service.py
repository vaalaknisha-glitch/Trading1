import asyncio
from uuid import uuid4
from backend.market.logging import get_logger

log=get_logger('tradeguard.position')
from backend.risk.models import utcnow
from backend.risk.position_size import calculate
from backend.journal.models import JournalTrade,TradePlan
from .models import PositionState
from .manager import observe,realize
from .exit_engine import evaluate

class PositionService:
    def __init__(self,market,risk,journal):
        self.market=market;self.risk=risk;self.journal=journal;self.store=journal.store;self.config=risk.config
        # An application restart is an explicit gap, not continuous observation.
        for p in self.list(active=True):self.store.save('position',p.model_copy(update={'observation_gap':True,'current_price':None,'current_R':None,'unrealized_R':None}))

    def list(self,active=False):
        values=[PositionState.model_validate(v) for v in self.store.list('position')]
        return [p for p in values if p.state=='ACTIVE'] if active else values

    def get(self,id):
        row=self.store.get('position',id)
        if row is None:raise KeyError(id)
        return PositionState.model_validate(row)

    def open(self,request,simulated=True):
        plan=self.journal.plan(request.trade_plan_id);profile=self.risk.profile()
        entry=request.actual_entry or plan.planned_entry
        if profile.account_equity is None:raise ValueError('Set account equity before recording a position')
        sizing=calculate(profile.account_equity,entry,plan.stop_loss,plan.risk_pct,plan.target_1,plan.direction)
        quantity=request.quantity or sizing.quantity;initial_risk=abs(entry-plan.stop_loss)*quantity
        now=utcnow();id=str(uuid4())
        p=PositionState(id=id,symbol=plan.symbol,direction=plan.direction,interval=plan.interval,entry_price=entry,current_price=entry,stop_price=plan.stop_loss,initial_stop=plan.stop_loss,targets=tuple(x for x in [plan.target_1,plan.target_2,plan.target_3] if x is not None),quantity=quantity,initial_quantity=quantity,initial_risk_R=initial_risk,current_R=0,unrealized_R=0,highest_price_since_entry=entry,lowest_price_since_entry=entry,opened_at=now,last_update=now,setup_id=plan.setup_id,trade_plan_id=plan.id,simulated=simulated)
        t=JournalTrade(id=id,position_id=id,trade_plan_id=plan.id,symbol=plan.symbol,direction=plan.direction,opened_at=now,actual_entry=entry,initial_quantity=quantity,planned_stop=plan.stop_loss,risk_amount=initial_risk,risk_pct=initial_risk/profile.account_equity*100,simulated=simulated,countertrend=plan.countertrend,setup_type=plan.setup_type,scores_at_entry={'setup':plan.setup_score,'entry':plan.entry_score,'review':plan.review},market_regime=plan.market_snapshot.get('market_regime'),trader_risk_score=plan.review.get('trader_risk',{}).get('score'),notes=plan.notes)
        def write(db):
            raw=TradePlan.model_validate(self.store.read(db,'plan',plan.id))
            if raw.state not in {'DRAFT','READY'}:raise ValueError('Plan already used or terminal; create a new plan')
            count=sum(PositionState.model_validate(v).state=='ACTIVE' for v in self.store.list('position'))
            if count>=self.config.max_active_positions:raise ValueError('Active position limit reached')
            self.store.put(db,'position',p);self.store.put(db,'trade',t);self.store.put(db,'plan',raw.model_copy(update={'state':'ACTIVE'}))
            return p
        return self.store.transaction(write)

    async def decision(self,id,full_exit=False,mode='STRUCTURE',manual=None):
        original=self.get(id);plan=self.journal.plan(original.trade_plan_id)
        frame=None
        try:
            await self.market.patterns.get(original.symbol,original.interval,'5',source='POSITION_ADVISORY')
            engine=self.market.patterns.engines.get((original.symbol,original.interval))
            if engine and engine.history:
                frame=engine.history[-1]
                flow=await self.market.evidence.snapshot(original.symbol,'5')
                derivatives=await self.market.evidence.derivative_snapshot(original.symbol,'5' if original.interval=='1' else original.interval)
                now=utcnow()
                frame=frame.model_copy(update={'timestamp':now,'flow':flow,'derivatives':derivatives,'history_contiguous':engine.contiguous and (now-frame.timestamp).total_seconds()<int(original.interval)*120})
        except Exception as exc:
            log.warning(f'position_market_unavailable: {type(exc).__name__}')
            frame=None
        now=utcnow();ticker=self.market.tickers.get(original.symbol,{})
        received=self.market.raw_tickers.get(original.symbol,{}).get('_received_at',0)
        price=ticker.get('last_price') if now.timestamp()-received<60 else None
        def write(db):
            p=PositionState.model_validate(self.store.read(db,'position',id))
            if p.state=='ACTIVE':
                p=observe(p,price,now) if price is not None else p.model_copy(update={'current_price':None,'current_R':None,'unrealized_R':None,'observation_gap':True})
            result=evaluate(p,plan,frame,self.config,now,full_exit=full_exit,mode=mode,manual=manual)
            p=p.model_copy(update={'decision':result.model_dump(mode='json')});self.store.put(db,'position',p)
            t=JournalTrade.model_validate(self.store.read(db,'trade',id))
            self.store.put(db,'trade',t.model_copy(update={'mfe_r':p.MFE,'mae_r':p.MAE}))
            return result
        return self.store.transaction(write)

    def close(self,id,request):
        now=utcnow()
        def write(db):
            p=PositionState.model_validate(self.store.read(db,'position',id));t=JournalTrade.model_validate(self.store.read(db,'trade',id))
            if any(e['request_id']==request.request_id for e in t.executions):return p
            if p.version!=request.expected_version:raise ValueError('Position changed; refresh before recording another exit')
            p,pnl,quantity=realize(p,request.price,request.fraction,now)
            execution={'request_id':request.request_id,'timestamp':now.isoformat(),'price':request.price,'quantity':quantity,'pnl':pnl,'r':pnl/p.initial_risk_R,'reason':request.reason}
            t=t.model_copy(update={'actual_exit':request.price,'closed_at':p.closed_at,'pnl':p.realized_pnl,'r_result':p.realized_R,'result':'OPEN' if p.state=='ACTIVE' else 'WIN' if p.realized_pnl>0 else 'LOSS' if p.realized_pnl<0 else 'BREAKEVEN','mfe_r':p.MFE,'mae_r':p.MAE,'exit_score':(p.decision or {}).get('exit_score'),'exit_reason':request.reason,'notes':request.notes or t.notes,'executions':t.executions+(execution,)})
            self.store.put(db,'position',p);self.store.put(db,'trade',t)
            if p.state=='CLOSED':
                plan=TradePlan.model_validate(self.store.read(db,'plan',p.trade_plan_id))
                self.store.put(db,'plan',plan.model_copy(update={'state':'CLOSED'}))
            return p
        return self.store.transaction(write)

    async def run(self):
        while True:
            for p in self.list(active=True):
                try:await self.decision(p.id)
                except Exception as exc:log.warning(f'position_review_failed: {type(exc).__name__}')
            await asyncio.sleep(5)
