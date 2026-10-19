from datetime import timedelta
from .models import TradePlan,JournalTrade
from backend.risk.models import DailySession

class JournalService:
    def __init__(self,store):self.store=store
    def plans(self):return [TradePlan.model_validate(p) for p in self.store.list('plan')]
    def trades(self):return [JournalTrade.model_validate(t) for t in self.store.list('trade')]
    def plan(self,id):
        raw=self.store.get('plan',id)
        if raw is None:raise KeyError(id)
        return TradePlan.model_validate(raw)

    def save_plan(self,plan_input,review,decision,position_reference=None,existing_id=None):
        s=review.sizing
        plan=TradePlan(**plan_input.model_dump(),state='READY' if review.state in {'ALLOWED','ALLOWED_WITH_WARNING'} else 'DRAFT',setup_score=review.market_setup_score,entry_score=review.market_entry_score,risk_amount=s.risk_amount if s else None,planned_RR=s.planned_rr if s else None,reasons_for=decision.evidence_for if decision else (),reasons_against=decision.evidence_against if decision else (),review=review.model_dump(mode='json'),market_snapshot=decision.model_dump(mode='json') if decision else {})
        if position_reference is not None:
            plan=plan.model_copy(update={'market_snapshot':{**plan.market_snapshot,'position_reference':position_reference}})
        if existing_id is not None:
            def replace(db):
                old=TradePlan.model_validate(self.store.read(db,'plan',existing_id))
                if old.state not in {'DRAFT','READY'}:raise ValueError('Only unused plans can be reviewed again')
                updated=plan.model_copy(update={'id':old.id,'created_at':old.created_at})
                self.store.put(db,'plan',updated)
                return updated
            return self.store.transaction(replace)
        self.store.save('plan',plan);return plan

    def session(self,profile,now,config):
        trades=sorted((t for t in self.trades() if not t.simulated and t.opened_at<=now),key=lambda t:t.opened_at)
        today=[t for t in trades if t.opened_at.date()==now.date()]
        closed=sorted((t for t in trades if t.closed_at and t.closed_at<=now),key=lambda t:t.closed_at)
        today_closed=[t for t in closed if t.closed_at.date()==now.date()]
        executions=[e for t in trades for e in t.executions if e['timestamp'][:10]==now.date().isoformat()]
        pnl=sum(e['pnl'] for e in executions);r=sum(e['r'] for e in executions)
        wins=losses=0
        for t in reversed(today_closed):
            if t.pnl>0 and not losses:wins+=1
            elif t.pnl<0 and not wins:losses+=1
            else:break
        until=closed[-1].closed_at+timedelta(minutes=profile.cooldown_after_losses_minutes) if losses>=profile.max_consecutive_losses and closed else None
        if until and until<=now:until=None
        used=sum(t.risk_amount for t in today)
        hourly=[t for t in trades if (now-t.opened_at).total_seconds()<=3600]
        after_loss=after_win=0
        for t in today:
            previous=next((x for x in reversed(closed) if x.closed_at<=t.opened_at and (t.opened_at-x.closed_at).total_seconds()<=config.revenge_window_minutes*60),None)
            if previous:
                after_loss+=previous.pnl<0;after_win+=previous.pnl>0
        return DailySession(date=now.date().isoformat(),pnl_today=pnl,r_today=r,trades_today=len(today),wins=sum(t.pnl>0 for t in today_closed),losses=sum(t.pnl<0 for t in today_closed),consecutive_wins=wins,consecutive_losses=losses,cooldown_until=until,daily_risk_used=used,daily_risk_pct=used/profile.account_equity*100 if profile.account_equity else None,daily_loss_pct=max(0,-pnl)/profile.account_equity*100 if profile.account_equity else None,trades_per_hour=len(hourly),minutes_since_last_trade=(now-trades[-1].opened_at).total_seconds()/60 if trades else None,frequency_after_losses=after_loss,frequency_after_wins=after_win)
