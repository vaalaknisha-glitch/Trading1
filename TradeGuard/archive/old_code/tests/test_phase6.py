from datetime import timedelta
from types import SimpleNamespace
import pytest
from backend.risk.models import RiskProfile,Phase6Config,DailySession,BehaviorResult
from backend.risk.position_size import calculate
from backend.risk.engine import check_trade
from backend.risk import revenge,overtrading,fomo
from backend.journal.models import PlanInput,TradePlan,JournalTrade
from backend.journal.storage import JournalStore
from backend.journal.service import JournalService
from backend.position.models import PositionState,OpenPositionRequest,ExitRequest
from backend.position.manager import observe,realize
from backend.position.exit_engine import evaluate
from backend.position.trailing import reference
from backend.position.service import PositionService
from test_patterns import frame as market_frame,CONFIG as P5,BASE,event,with_events
from backend.scoring.engine import decide

CONFIG=Phase6Config();PROFILE=RiskProfile(account_equity=2000)

def plan(**changes):
    return TradePlan(symbol='TESTUSDT',direction='LONG',planned_entry=100,stop_loss=98,target_1=110,risk_pct=.5,thesis='Known level holds',invalidation_level=98,market_snapshot={'position_reference':{'protected_level':98}},**changes)

def position(now=BASE,**changes):
    values=dict(id='position',symbol='TESTUSDT',direction='LONG',entry_price=100,current_price=102,stop_price=98,initial_stop=98,targets=(110,),quantity=5,initial_quantity=5,initial_risk_R=10,current_R=1,unrealized_R=1,highest_price_since_entry=102,lowest_price_since_entry=100,opened_at=now,trade_plan_id='plan')
    values.update(changes);return PositionState(**values)

def trade(id,now,pnl=-10,**changes):
    values=dict(id=id,position_id=id,trade_plan_id='plan',symbol='TESTUSDT',direction='LONG',opened_at=now-timedelta(minutes=2),closed_at=now,actual_entry=100,actual_exit=98,initial_quantity=5,planned_stop=98,risk_amount=10,risk_pct=.5,pnl=pnl,r_result=pnl/10,simulated=False,setup_type='BREAKOUT_RETEST',executions=({'timestamp':now.isoformat(),'pnl':pnl,'r':pnl/10,'request_id':id},))
    values.update(changes);return JournalTrade(**values)

def decision(frame,setup=92,entry=90):
    return decide(frame,[],[],P5).model_copy(update={'setup_score':setup,'entry_score':entry,'hard_gates':(),'data_quality':decide(frame,[],[],P5).data_quality.model_copy(update={'state':'COMPLETE'})})

def session(now):return DailySession(date=now.date().isoformat(),daily_risk_pct=0,daily_loss_pct=0)

def test_position_size_example():
    s=calculate(2000,100,98,.5,110,'LONG')
    assert s.risk_amount==10 and s.quantity==5 and s.position_notional==500 and s.stop_distance_percent==2 and s.planned_rr==5

@pytest.mark.parametrize('entry,stop,side',[(100,100,'LONG'),(100,101,'LONG'),(100,99,'SHORT'),(0,98,'LONG'),(float('nan'),98,'LONG')])
def test_invalid_stops_and_numbers(entry,stop,side):
    with pytest.raises(ValueError):calculate(2000,entry,stop,.5,110,side)

def test_short_sizing_and_percentage():
    s=calculate(2000,100,102,1,94,'SHORT')
    assert s.risk_amount==20 and s.quantity==10 and s.planned_rr==3

def test_cooldown_does_not_change_strong_setup(market_frame):
    now=market_frame.timestamp;s=session(now).model_copy(update={'consecutive_losses':2,'cooldown_until':now+timedelta(minutes=20)})
    d=decision(market_frame)
    result=check_trade(plan(),PROFILE,s,[],d,CONFIG,now)
    assert result.state=='BLOCKED' and 'COOLDOWN_ACTIVE' in result.blocks and result.market_setup_score==92 and d.setup_score==92

def test_fomo_high_and_wait(market_frame):
    d=decision(market_frame,92,27)
    result=check_trade(plan(),PROFILE,session(market_frame.timestamp),[],d,CONFIG,market_frame.timestamp)
    assert result.fomo.state=='HIGH' and result.state=='WAIT'

@pytest.mark.parametrize('changes,code',[({'daily_loss_pct':2},'DAILY_LOSS_LIMIT'),({'daily_risk_pct':2.8},'DAILY_RISK_LIMIT'),({'trades_today':5},'MAX_TRADES_EXCEEDED'),({'consecutive_losses':2},'MAX_CONSECUTIVE_LOSSES')])
def test_limits(market_frame,changes,code):
    result=check_trade(plan(),PROFILE,session(market_frame.timestamp).model_copy(update=changes),[],decision(market_frame),CONFIG,market_frame.timestamp)
    assert result.state=='BLOCKED' and code in result.blocks

def test_minimum_rr_and_risk_too_large(market_frame):
    p=plan().model_copy(update={'target_1':101,'risk_pct':1})
    r=check_trade(p,PROFILE,session(market_frame.timestamp),[],decision(market_frame),CONFIG,market_frame.timestamp)
    assert {'MINIMUM_RR_VIOLATED','RISK_TOO_LARGE'}<=set(r.blocks)

def test_revenge_requires_multiple_independent_proxies():
    now=BASE+timedelta(hours=1);losses=[trade('one',now-timedelta(minutes=12)),trade('two',now-timedelta(minutes=4))]
    size=calculate(2000,100,98,.8,110,'LONG')
    r=revenge.detect(losses,plan(),size,now,CONFIG)
    assert r.state=='REVENGE_RISK_HIGH' and 'RISK_SIZE_INCREASE_AFTER_LOSS' in r.evidence
    assert revenge.detect(losses[:1],plan(),None,now,CONFIG).state=='NORMAL'

def test_overtrading_and_critical_trader_risk(market_frame):
    s=session(market_frame.timestamp).model_copy(update={'trades_today':5,'trades_per_hour':4,'minutes_since_last_trade':1,'consecutive_losses':3,'daily_loss_pct':2,'cooldown_until':market_frame.timestamp+timedelta(minutes=10)})
    r=check_trade(plan(),PROFILE,s,[],decision(market_frame,92,27),CONFIG,market_frame.timestamp)
    assert r.overtrading.state=='OVERTRADING' and r.trader_risk.state=='CRITICAL' and r.state=='BLOCKED'

def test_mfe_mae_both_sides_and_partial_r():
    p=position();p=observe(p,105,BASE+timedelta(seconds=1),high=106,low=99)
    assert p.MFE==3 and p.MAE==.5 and p.mfe_percent==6 and p.mae_absolute==1
    p,pnl,qty=realize(p,104,.5,BASE+timedelta(seconds=2))
    assert pnl==10 and qty==2.5 and p.realized_R==1 and p.current_R==2
    p,pnl,qty=realize(p,102,1,BASE+timedelta(seconds=3))
    assert p.realized_R==1.5 and p.quantity==0 and p.state=='CLOSED' and p.MFE==3
    short=position(direction='SHORT',initial_stop=102,stop_price=102,highest_price_since_entry=100)
    short=observe(short,95,BASE+timedelta(seconds=1),high=101,low=94)
    assert short.MFE==3 and short.MAE==.5 and short.current_R==2.5

def test_early_profitable_exit_and_high_rsi_are_not_exit(market_frame):
    f=market_frame.model_copy(update={'indicators':market_frame.indicators.model_copy(update={'momentum':market_frame.indicators.momentum.model_copy(update={'rsi':95})})})
    d=evaluate(position(),plan(),f,CONFIG,f.timestamp,full_exit=True)
    assert d.early_exit_risk=='HIGH' and d.exit_score<25 and d.thesis_state=='THESIS_VALID'
    assert d.exit_state not in {'EXIT_CONFIRMATION','THESIS_BROKEN'}

def test_opposite_choch_bos_and_protected_loss(market_frame):
    f=with_events(market_frame,event(market_frame,'CHOCH','BEARISH',age=3),event(market_frame,'BOS','BEARISH',age=1))
    f=f.model_copy(update={'candle':f.candle.model_copy(update={'close':97}),'flow':f.flow.model_copy(update={'cvd_change_5m':-10,'bucket':f.flow.bucket.model_copy(update={'delta_percent':-90})})})
    p=plan().model_copy(update={'market_snapshot':{'position_reference':{'protected_level':99}}})
    d=evaluate(position(current_price=97,current_R=-1.5),p,f,CONFIG,f.timestamp,full_exit=True)
    assert d.exit_state=='EXIT_CONFIRMATION' and d.exit_score>=65 and d.thesis_state=='THESIS_INVALIDATED' and d.early_exit_risk=='NONE'

def test_missing_sources_never_force_exit_or_early_exit():
    d=evaluate(position(current_price=None,current_R=None),plan(),None,CONFIG,BASE,full_exit=True)
    assert d.exit_score is None and d.position_health_score is None and d.early_exit_risk=='UNAVAILABLE'
    assert d.exit_state=='HOLD_WITH_CAUTION'

def test_partial_profit_and_trailing(market_frame):
    from backend.structure.models import Distance
    f=market_frame.model_copy(update={'market':market_frame.market.model_copy(update={'volatility_state':'EXTREME','price_position':market_frame.market.price_position.model_copy(update={'ema20':Distance(atr=3)})})})
    d=evaluate(position(current_price=110,current_R=5),plan(),f,CONFIG,f.timestamp)
    assert d.exit_state=='TAKE_PARTIAL_PROFIT' and d.suggested_partial_fraction==.25
    assert reference(position(current_price=110),f,'ATR',CONFIG)==106
    assert reference(position(current_price=110),f,'MANUAL',CONFIG,97) is None
    assert reference(position(current_price=110),f,'MANUAL',CONFIG,105)==105

def test_session_persistence_simulations_excluded_and_utc_day(tmp_path):
    store=JournalStore(tmp_path/'journal.sqlite');journal=JournalService(store);now=BASE+timedelta(hours=1)
    for t in [trade('loss1',now-timedelta(minutes=12)),trade('loss2',now-timedelta(minutes=2)),trade('sim',now,simulated=True)]:store.save('trade',t)
    s=journal.session(PROFILE,now,CONFIG)
    assert s.trades_today==2 and s.pnl_today==-20 and s.r_today==-2 and s.consecutive_losses==2 and s.cooldown_until>now
    assert s.daily_risk_pct==1 and JournalService(JournalStore(store.path)).session(PROFILE,now,CONFIG)==s
    tomorrow=journal.session(PROFILE,now+timedelta(days=1),CONFIG)
    assert tomorrow.trades_today==0 and tomorrow.pnl_today==0 and tomorrow.cooldown_until is None

def test_atomic_manual_record_partial_exit_and_dedup(tmp_path):
    store=JournalStore(tmp_path/'journal.sqlite');journal=JournalService(store)
    p=plan();store.save('plan',p)
    risk=SimpleNamespace(config=CONFIG,profile=lambda:PROFILE)
    service=PositionService(None,risk,journal)
    pos=service.open(OpenPositionRequest(trade_plan_id=p.id),False)
    req=ExitRequest(fraction=.5,price=104,reason='manual partial',request_id='request-one',expected_version=0)
    first=service.close(pos.id,req);second=service.close(pos.id,req)
    assert first==second and first.quantity==2.5 and len(journal.trades()[0].executions)==1
    with pytest.raises(ValueError):service.close(pos.id,req.model_copy(update={'request_id':'request-two'}))
    closed=service.close(pos.id,req.model_copy(update={'fraction':1,'expected_version':1,'request_id':'request-two'}))
    assert closed.state=='CLOSED' and journal.plan(p.id).state=='CLOSED'
    assert journal.trades()[0].pnl==20
    with pytest.raises(ValueError):service.open(OpenPositionRequest(trade_plan_id=p.id),False)

def test_no_lookahead_exit_events(market_frame):
    future=event(market_frame,'BOS','BEARISH',age=-1)
    d=evaluate(position(),plan(),with_events(market_frame,future),CONFIG,market_frame.timestamp,full_exit=True)
    assert d.early_exit_risk=='HIGH'


def test_pre_entry_closed_candle_cannot_invalidate_new_position(market_frame):
    from backend.position.thesis import evaluate as thesis
    f=market_frame.model_copy(update={'candle':market_frame.candle.model_copy(update={'close':97})})
    opened=f.candle.timestamp+timedelta(minutes=int(f.candle.interval),seconds=1)
    f=f.model_copy(update={'timestamp':opened+timedelta(seconds=10)})
    state,choch,bos,lost=thesis(position(now=opened),plan(),f)
    assert state=='THESIS_VALID' and not lost and not choch and not bos


def test_active_restart_marks_observation_gap(tmp_path):
    store=JournalStore(tmp_path/'journal.sqlite');journal=JournalService(store)
    store.save('position',position())
    restored=PositionService(None,SimpleNamespace(config=CONFIG),journal).get('position')
    assert restored.observation_gap and restored.current_R is None and restored.current_price is None
    assert restored.MFE==position().MFE


def test_multiple_partials_full_exit_and_restart_idempotency(tmp_path,market_frame):
    from backend.risk.models import utcnow
    store=JournalStore(tmp_path/'journal.sqlite');journal=JournalService(store)
    p=plan();store.save('plan',p)
    risk=SimpleNamespace(config=CONFIG,profile=lambda:PROFILE)
    service=PositionService(None,risk,journal)
    opened=service.open(OpenPositionRequest(trade_plan_id=p.id,actual_entry=100.5,quantity=4),False)
    assert opened.initial_risk_R==10 and opened.initial_quantity==4 and opened.current_R==0
    assert opened.initial_stop==98 and opened.targets==(110,)
    assert journal.plan(p.id).planned_entry==100 and journal.trades()[0].actual_entry==100.5
    observed=observe(opened,105.5,utcnow(),high=106.5,low=99.5)
    store.save('position',observed)
    d=evaluate(observed,p,market_frame,CONFIG,utcnow(),full_exit=True)
    assert d.thesis_state=='THESIS_VALID' and d.position_health_score is not None and d.exit_score<25 and d.early_exit_risk=='HIGH'
    a=service.close(opened.id,ExitRequest(price=104.5,fraction=.25,reason='partial one',request_id='partial-1',expected_version=0))
    assert a.state=='ACTIVE' and a.quantity==3 and a.realized_R==.4 and a.unrealized_R==1.2
    b=service.close(opened.id,ExitRequest(price=102.5,fraction=1/3,reason='partial two',request_id='partial-2',expected_version=1))
    assert b.state=='ACTIVE' and b.quantity==2 and b.realized_R==.6 and b.unrealized_R==.4
    assert journal.trades()[0].result=='OPEN'
    final=ExitRequest(price=99.5,fraction=1,reason='final',request_id='final-exit',expected_version=2)
    c=service.close(opened.id,final)
    assert c.state=='CLOSED' and c.quantity==0 and c.realized_pnl==4 and c.current_R==.4 and c.unrealized_R==0
    assert c.MFE==2.4 and c.MAE==.4 and c.mfe_absolute==6 and c.mae_percent==pytest.approx(1/100.5*100)
    assert service.close(opened.id,final)==c
    restored=PositionService(None,risk,JournalService(JournalStore(store.path)))
    assert restored.close(opened.id,final)==c
    t=restored.journal.trades()[0]
    assert len(t.executions)==3 and t.pnl==4 and t.r_result==.4 and t.result=='WIN'
    assert restored.journal.plan(p.id).state=='CLOSED'
    with pytest.raises(ValueError):restored.close(opened.id,final.model_copy(update={'request_id':'another-full','expected_version':3}))


def test_repeated_invalidation_and_critical_risk_preserve_market_scores(market_frame):
    now=market_frame.timestamp
    trades=[trade('a',now-timedelta(minutes=10),exit_reason='THESIS_INVALIDATED'),trade('b',now-timedelta(minutes=2),exit_reason='THESIS_INVALIDATED')]
    s=session(now).model_copy(update={'consecutive_losses':2,'trades_today':5,'trades_per_hour':5,'minutes_since_last_trade':1,'daily_loss_pct':1.9,'cooldown_until':now+timedelta(minutes=28)})
    result=check_trade(plan(),PROFILE,s,trades,decision(market_frame,92,80),CONFIG,now)
    assert 'REPEATED_THESIS_AFTER_INVALIDATION' in result.revenge.evidence
    assert result.trader_risk.state=='CRITICAL' and result.state=='BLOCKED'
    assert result.market_setup_score==92 and result.market_entry_score==80


@pytest.mark.parametrize('mode,expected',[('STRUCTURE',101),('ATR',106),('EMA',100),('VWAP',100),('MANUAL',105)])
def test_all_protection_modes(market_frame,mode,expected):
    from backend.structure.models import Swing
    swing=Swing(id='held-hl',side='LOW',price=101,pivot_timestamp=BASE,confirmation_timestamp=BASE+timedelta(minutes=5),strength=3,pivot_left=3,pivot_right=3,classification='HL')
    f=market_frame.model_copy(update={'market':market_frame.market.model_copy(update={'structure':market_frame.market.structure.model_copy(update={'last_hl':swing})})})
    assert reference(position(current_price=110),f,mode,CONFIG,105)==expected


def test_gapped_flow_and_unavailable_book_are_not_zero_evidence(market_frame):
    flow=market_frame.flow.model_copy(update={'data_continuity':'GAPPED','book':market_frame.flow.book.model_copy(update={'valid':False,'data_quality':'UNAVAILABLE'})})
    f=market_frame.model_copy(update={'flow':flow})
    d=evaluate(position(),plan(),f,CONFIG,f.timestamp,full_exit=True)
    assert d.groups['ORDER_FLOW'] is None and d.data_quality['order_flow']=='GAPPED'
    assert d.evidence_coverage<1 and not any('Continuous Delta/CVD' in r for r in d.evidence_to_hold)


def test_extension_alone_is_not_full_exit(market_frame):
    from backend.structure.models import Distance
    f=market_frame.model_copy(update={'market':market_frame.market.model_copy(update={'price_position':market_frame.market.price_position.model_copy(update={'ema20':Distance(atr=5)})})})
    d=evaluate(position(current_price=110,current_R=5),plan(),f,CONFIG,f.timestamp,full_exit=True)
    assert d.exit_state=='TIGHTEN_PROTECTION' and d.suggested_partial_fraction is None
