from datetime import datetime,timedelta,timezone
from math import sin
import pytest
from backend.market.models import Candle
from backend.structure.models import StructureEvent,Swing,Zone,Distance,ProfileSummary
from backend.patterns.engine import PatternEngine,calculate_batch,DETECTORS
from backend.patterns.config import Phase5Config
from backend.patterns.models import MultiTimeframeContext,TimeframeState,Group,GroupEvidence
from backend.patterns.common import Context
from backend.patterns.quality import assess
from backend.patterns.multitimeframe import context as mtf_context
from backend.scoring.engine import decide
from backend.scoring.scores import setup_score,entry_score,weighted
from backend.orderflow.models import OrderFlowSnapshot,BookSnapshot,DepthWindow,FlowBucket,Divergence
from backend.derivatives.models import DerivativesSnapshot,Statistics,LiquidationSnapshot,LiquidationCluster

BASE=datetime(2026,1,1,tzinfo=timezone.utc)
CONFIG=Phase5Config()

def candles(count=240):
    return [Candle(symbol='TESTUSDT',interval='5',timestamp=BASE+timedelta(minutes=i*5),open=100+i*.1+sin(i/4)*2,high=102+i*.1+sin(i/4)*2,low=99+i*.1+sin(i/4)*2,close=101+i*.1+sin(i/4)*2,volume=100+i%10,confirmed=True) for i in range(count)]

@pytest.fixture
def frame():
    engine=PatternEngine()
    for c in candles():engine.update(c)
    f=engine.history[-1];stamp=f.timestamp
    c=f.candle.model_copy(update={'open':100.5,'low':99.9,'high':102,'close':101})
    position=f.market.price_position.model_copy(update={'ema20':Distance(reference=100,absolute=1,atr=.5)})
    structure=f.market.structure.model_copy(update={'trend_state':'BULLISH','structure_state':'BULLISH','recent_events':(),'recent_liquidity_events':(),'price_position':position,'support_zones':(),'resistance_zones':()})
    market=f.market.model_copy(update={'trend_state':'BULLISH','structure_state':'BULLISH','structure':structure,'price_position':position,'regime':'TRANSITION','volatility_state':'NORMAL','volume_profile':ProfileSummary(poc=100,vah=110,val=95)})
    ind=f.indicators.model_copy(update={'trend':f.indicators.trend.model_copy(update={'ema_20':100,'ema_50':99,'ema_200':95}),'volatility':f.indicators.volatility.model_copy(update={'atr':2}),'volume':f.indicators.volume.model_copy(update={'relative_volume':2,'volume_zscore':3,'vwap':100}),'momentum':f.indicators.momentum.model_copy(update={'rsi':65})})
    book=BookSnapshot(symbol=c.symbol,valid=True,data_quality='LIVE',timestamp=stamp,best_bid=100.99,best_ask=101.01,spread=.02,spread_percent=.02,windows=[DepthWindow(percent=.1,bid_depth=100,ask_depth=80,imbalance=20/180,complete=True)])
    flow=OrderFlowSnapshot(symbol=c.symbol,interval='5',timestamp=stamp,status='LIVE',data_quality='LIVE',data_continuity='COMPLETE',session_complete=True,bucket=FlowBucket(timestamp=c.timestamp,buy_volume=10,sell_volume=2,delta=8,delta_percent=66,complete=True),cvd_change_5m=8,book=book)
    der=DerivativesSnapshot(symbol=c.symbol,interval='5',timestamp=stamp,oi_timestamp=stamp,oi=Statistics(value=200,change_percent=1),funding=Statistics(value=.0001,state='POSITIVE'),long_short_ratio=1,price_oi_state='PRICE_UP_OI_UP',data_quality={'oi':'LIVE','funding':'LIVE','ratio':'LIVE','current_ticker':'LIVE'},liquidations=LiquidationSnapshot(data_quality='LIVE',complete=True))
    frames={i:TimeframeState(interval=i,timestamp=stamp,direction='BULLISH',regime='TRENDING') for i in ['240','60','15','5','1']}
    return f.model_copy(update={'candle':c,'market':market,'indicators':ind,'flow':flow,'derivatives':der,'mtf':MultiTimeframeContext(frames=frames,alignment='ALIGNED',dominant_timeframe='240',entry_timeframe_state='BULLISH')})

def with_events(f,*events):
    s=f.market.structure.model_copy(update={'recent_events':events})
    return f.model_copy(update={'market':f.market.model_copy(update={'structure':s})})

def event(f,kind='BOS',d='BULLISH',age=2,**kw):
    stamp=f.timestamp-timedelta(minutes=age*5)
    return StructureEvent(id=f'{kind}:{age}',type=kind,direction=d,level=100,timestamp=stamp-timedelta(minutes=5),confirmation_timestamp=stamp,**kw)

def ctx(f,history=()):return Context(f,list(history),CONFIG,assess(f,CONFIG))
def detector(kind):return next(m for m in DETECTORS if m.__name__.split('.')[-1]==kind)

def test_breakout_retest_requires_later_hold(frame):
    f=with_events(frame,event(frame))
    p=detector('breakout_retest').detect(ctx(f))[0]
    assert p.state=='CONFIRMED' and p.invalidation_level==100
    same=with_events(frame,event(frame,age=0))
    assert detector('breakout_retest').detect(ctx(same))[0].state=='CONFIRMING'
    wrong=f.model_copy(update={'candle':f.candle.model_copy(update={'close':99})})
    assert detector('breakout_retest').detect(ctx(wrong))[0].state=='INVALIDATED'

@pytest.mark.parametrize('module,kind,d',[('liquidity_sweep','LIQUIDITY_SWEEP',None),('false_breakout','FALSE_BREAKOUT','BEARISH')])
def test_sweep_and_false_break_need_later_structure(frame,module,kind,d):
    e=event(frame,kind,d,age=3,side='LOW',wick_extreme=99)
    f=with_events(frame,e)
    assert detector(module).detect(ctx(f))[0].state=='DEVELOPING'
    f=with_events(frame,e,event(frame,'BOS','BULLISH',age=1))
    assert detector(module).detect(ctx(f))[0].state=='CONFIRMED'

def test_range_breakout(frame):
    f=with_events(frame,event(frame,'RANGE_BREAK'))
    assert detector('range_breakout').detect(ctx(f))[0].pattern_type=='RANGE_BREAKOUT'

def test_mtf_pullback_and_conflicting_entry(frame):
    result=detector('trend_pullback').detect(ctx(frame))[0]
    assert result.direction=='BULLISH' and result.state=='CONFIRMED'
    f=frame.model_copy(update={'mtf':frame.mtf.model_copy(update={'entry_timeframe_state':'BEARISH'})})
    assert detector('trend_pullback').detect(ctx(f))[0].state=='DEVELOPING'

def test_volume_and_oi_expansion_are_context(frame):
    for module in ['volume_expansion','oi_expansion']:
        p=detector(module).detect(ctx(frame))[0]
        assert p.state=='CONFIRMED' and p.required_missing_confirmations
    bad=frame.model_copy(update={'derivatives':frame.derivatives.model_copy(update={'data_quality':{'oi':'STALE'}})})
    assert detector('oi_expansion').detect(ctx(bad))==[]

def test_cvd_divergence_and_gap_disables_confirmation(frame):
    div=Divergence(direction='BEARISH',timestamp=frame.timestamp,price_pivots=(100,102),pivot_timestamps=(BASE,BASE+timedelta(minutes=5)),cvd_pivots=(10,5),strength=5)
    f=frame.model_copy(update={'flow':frame.flow.model_copy(update={'latest_cvd_divergence':div})})
    assert detector('cvd_divergence').detect(ctx(f))[0].direction=='BEARISH'
    gapped=f.model_copy(update={'flow':f.flow.model_copy(update={'data_continuity':'GAPPED'})})
    assert detector('cvd_divergence').detect(ctx(gapped))==[]
    result=decide(gapped,[],[],CONFIG)
    assert not next(g for g in result.groups if g.group==Group.ORDER_FLOW).available
    assert any(g.code=='CVD_GAPPED' for g in result.hard_gates)

def test_liquidation_reversal_needs_reclaim_and_structure(frame):
    cluster=LiquidationCluster(lower=99,upper=100,start=frame.timestamp-timedelta(minutes=20),end=frame.timestamp-timedelta(minutes=15),side='LONG',size=20,notional=2000,count=5,classification='LIQUIDATION_CLUSTER_LONGS',notional_zscore=4)
    f=frame.model_copy(update={'derivatives':frame.derivatives.model_copy(update={'liquidations':frame.derivatives.liquidations.model_copy(update={'clusters':[cluster]})})})
    assert detector('liquidation_reversal').detect(ctx(f))[0].state=='DEVELOPING'
    f=with_events(f,event(f,age=1))
    assert detector('liquidation_reversal').detect(ctx(f))[0].state=='CONFIRMED'

def test_sr_rejection_uses_preexisting_zone(frame):
    zone=Zone(id='support',lower_bound=99.5,upper_bound=100,center=99.75,touches=3,first_seen=BASE,last_seen=BASE,role='SUPPORT',strength=3)
    previous=frame.model_copy(update={'market':frame.market.model_copy(update={'structure':frame.market.structure.model_copy(update={'support_zones':(zone,)})})})
    assert detector('support_resistance_rejection').detect(ctx(frame,[previous]))[0].state=='CONFIRMED'
    assert detector('support_resistance_rejection').detect(ctx(frame))==[]

def test_volatility_breakout_requires_prior_compression(frame):
    f=with_events(frame,event(frame,'RANGE_BREAK',age=0))
    f=f.model_copy(update={'market':f.market.model_copy(update={'volatility_state':'HIGH'})})
    past=frame.model_copy(update={'market':frame.market.model_copy(update={'regime':'COMPRESSION'})})
    assert detector('volatility_breakout').detect(ctx(f,[past]))[0].state=='CONFIRMED'
    assert detector('volatility_breakout').detect(ctx(f))==[]

def test_continuation_sequence(frame):
    impulse=frame.model_copy(update={'timestamp':frame.timestamp-timedelta(minutes=25),'market':frame.market.model_copy(update={'regime':'IMPULSE'})})
    pullback=frame.model_copy(update={'timestamp':frame.timestamp-timedelta(minutes=20),'market':frame.market.model_copy(update={'regime':'PULLBACK'})})
    swing=Swing(id='hl',side='LOW',price=99,pivot_timestamp=pullback.timestamp,confirmation_timestamp=frame.timestamp-timedelta(minutes=10),strength=3,pivot_left=3,pivot_right=3,classification='HL')
    f=with_events(frame,event(frame,age=1));f=f.model_copy(update={'market':f.market.model_copy(update={'structure':f.market.structure.model_copy(update={'last_hl':swing})})})
    p=detector('continuation').detect(ctx(f,[impulse,pullback]))[0]
    assert p.stage=='CONTINUATION_CONFIRMED'

def test_rsi_overbought_is_not_reversal(frame):
    f=frame.model_copy(update={'indicators':frame.indicators.model_copy(update={'momentum':frame.indicators.momentum.model_copy(update={'rsi':85})})})
    result=decide(f,[],[frame],CONFIG)
    assert result.direction=='BULLISH' and result.reversal_confirmation_score==0
    assert detector('reversal').detect(ctx(f,[frame]))==[]

def test_reversal_watch_and_confirmation_are_separate(frame):
    stretched=frame.market.price_position.model_copy(update={'ema20':Distance(reference=90,atr=5)})
    f=frame.model_copy(update={'market':frame.market.model_copy(update={'price_position':stretched,'regime':'CLIMAX'})})
    result=decide(f,[],[frame],CONFIG)
    assert result.reversal_watch_score>=60 and result.reversal_confirmation_score==0
    choch=event(f,'CHOCH','BEARISH',age=3);bos=event(f,'BOS','BEARISH',age=1)
    f=with_events(f,choch,bos).model_copy(update={'candle':f.candle.model_copy(update={'close':99.9})})
    result=decide(f,[],[frame],CONFIG)
    assert result.reversal_confirmation_score==100 and result.reversal_stage=='REVERSAL_CONFIRMED'

def test_strong_setup_bad_entry_and_gates_do_not_change_setup(frame):
    p=detector('breakout_retest').detect(ctx(with_events(frame,event(frame))))[0]
    normal=decide(frame,[p],[frame],CONFIG,price=101)
    stretched=frame.model_copy(update={'market':frame.market.model_copy(update={'regime':'PARABOLIC'})})
    chase=decide(stretched,[p],[frame],CONFIG,price=109)
    assert normal.setup_score==chase.setup_score and normal.setup_score>=80
    assert chase.entry_score<normal.entry_score and chase.entry_state=='CHASE'
    assert any(g.code=='PARABOLIC_MARKET' for g in chase.hard_gates)
    assert chase.opportunity_state not in {'VALID_SETUP','STRONG_SETUP'}

def test_missing_book_never_zero_imbalance_and_null_entry(frame):
    p=detector('breakout_retest').detect(ctx(with_events(frame,event(frame))))[0]
    f=frame.model_copy(update={'flow':frame.flow.model_copy(update={'book':BookSnapshot(symbol='TESTUSDT',valid=False)})})
    d=decide(f,[p],[],CONFIG)
    assert d.entry_score is None and d.opportunity_state=='NO_ENTRY'
    assert 'orderbook' in d.data_quality.disabled

def test_correlated_members_do_not_add_group_votes(frame):
    p=detector('breakout_retest').detect(ctx(with_events(frame,event(frame))))[0]
    first=decide(frame,[p],[],CONFIG)
    changed=frame.model_copy(update={'indicators':frame.indicators.model_copy(update={'momentum':frame.indicators.momentum.model_copy(update={'cci':999,'williams_r':-1,'stoch_rsi_k':100,'stoch_rsi_d':100})})})
    second=decide(changed,[p],[],CONFIG)
    assert first.market_score==second.market_score and len(first.groups)==10
    assert max(first.score_details['market'].contributions.values())<=20

def test_missing_groups_are_explicit_and_not_neutral():
    groups=[GroupEvidence(group=g) for g in Group]
    result=weighted(groups,CONFIG.group_weights,'BULLISH',CONFIG)
    assert result.value is None and result.coverage==0 and len(result.missing_groups)==10

def test_future_source_and_mtf_are_not_usable(frame):
    future=frame.model_copy(update={'flow':frame.flow.model_copy(update={'timestamp':frame.timestamp+timedelta(seconds=1)}),'derivatives':frame.derivatives.model_copy(update={'timestamp':frame.timestamp+timedelta(seconds=1)})})
    q=assess(future,CONFIG)
    assert {'order_flow','orderbook','oi','funding','ratio','liquidations'}<=q.disabled.keys()
    mtf=mtf_context({'5':[frame]},frame.timestamp-timedelta(seconds=1),'5',CONFIG)
    assert mtf.frames=={}

def test_batch_and_sequential_replay_and_prefix_causality():
    rows=candles(350);batch=calculate_batch(rows);engine=PatternEngine()
    prefixes=[]
    for c in rows:
        engine.update(c);prefixes.append(tuple(engine.events))
    assert batch==tuple(engine.events)
    for index in [199,250,310]:
        assert calculate_batch(rows[:index+1])==prefixes[index]
    for p in batch:
        assert p.timestamp<=rows[-1].timestamp+timedelta(minutes=5)
    before=tuple(engine.events)
    engine.update(rows[-1].model_copy(update={'confirmed':False,'high':9999}))
    assert tuple(engine.events)==before

def test_invalid_configuration():
    with pytest.raises(ValueError):Phase5Config(group_weights={Group.STRUCTURE:100})
    with pytest.raises(ValueError):Phase5Config(chase_atr=5,extreme_atr=4)


@pytest.mark.parametrize('changes',[{'cvd_change_5m':None},{'data_quality':'STALE'},{'data_quality':'INITIALIZING'},{'data_quality':'UNAVAILABLE'},{'data_continuity':'GAPPED'}])
def test_unusable_flow_has_no_neutral_vote(frame,changes):
    f=frame.model_copy(update={'flow':frame.flow.model_copy(update=changes)})
    result=decide(f,[],[],CONFIG)
    group=next(g for g in result.groups if g.group==Group.ORDER_FLOW)
    assert group.value is None and not group.available
    assert 'order_flow' in result.data_quality.disabled


def test_observed_zero_flow_is_valid_but_null_delta_is_not(frame):
    flow=frame.flow.model_copy(update={'cvd_change_5m':0,'bucket':frame.flow.bucket.model_copy(update={'delta_percent':0})})
    f=frame.model_copy(update={'flow':flow})
    group=next(g for g in decide(f,[],[],CONFIG).groups if g.group==Group.ORDER_FLOW)
    assert group.available and group.value==0
    f=f.model_copy(update={'flow':flow.model_copy(update={'bucket':flow.bucket.model_copy(update={'delta_percent':None})})})
    assert assess(f,CONFIG).disabled['order_flow']=='PARTIAL'


def test_stale_snapshot_and_missing_ema_disable_entry(frame):
    stale=frame.model_copy(update={'timestamp':frame.timestamp+timedelta(minutes=3)})
    assert {'order_flow','orderbook','oi','funding','ratio','liquidations'}<=assess(stale,CONFIG).disabled.keys()
    p=detector('breakout_retest').detect(ctx(with_events(frame,event(frame))))[0]
    f=frame.model_copy(update={'indicators':frame.indicators.model_copy(update={'trend':frame.indicators.trend.model_copy(update={'ema_20':None})})})
    assert decide(f,[p],[],CONFIG).entry_score is None


def test_all_nine_opportunity_states(frame):
    p=detector('breakout_retest').detect(ctx(with_events(frame,event(frame))))[0]
    found={decide(frame,[],[],CONFIG).opportunity_state}
    found.add(decide(frame,[p],[],CONFIG).opportunity_state)
    # The same complete setup with unavailable OI has lower coverage, not an extra neutral vote.
    partial=frame.model_copy(update={'derivatives':None,'indicators':frame.indicators.model_copy(update={'volume':frame.indicators.volume.model_copy(update={'relative_volume':.1})})})
    found.add(decide(partial,[p],[],CONFIG).opportunity_state)
    found.add(decide(frame,[p.model_copy(update={'state':'CONFIRMING'})],[],CONFIG).opportunity_state)
    found.add(decide(frame,[p.model_copy(update={'state':'DEVELOPING','pattern_type':'LIQUIDITY_SWEEP'})],[],CONFIG).opportunity_state)
    found.add(decide(frame,[p.model_copy(update={'state':'DEVELOPING','pattern_type':'REVERSAL_WATCH','invalidation_level':None})],[],CONFIG).opportunity_state)
    found.add(decide(frame,[p],[],CONFIG,price=104).opportunity_state)
    found.add(decide(frame,[p],[],CONFIG,price=109).opportunity_state)
    found.add(decide(frame.model_copy(update={'flow':None}),[p],[],CONFIG).opportunity_state)
    assert found=={'STRONG_SETUP','VALID_SETUP','WATCH','WAIT_FOR_CONFIRMATION','WAIT_FOR_RETEST','WAIT_FOR_BETTER_ENTRY','REVERSAL_WATCH','SKIP','NO_ENTRY'}


def test_reversal_retest_remains_confirmed_after_leaving_level(frame):
    choch=event(frame,'CHOCH','BEARISH',age=3);bos=event(frame,'BOS','BEARISH',age=1)
    held=with_events(frame,choch,bos).model_copy(update={'candle':frame.candle.model_copy(update={'close':99.9})})
    later=held.model_copy(update={'timestamp':held.timestamp+timedelta(minutes=5),'candle':held.candle.model_copy(update={'timestamp':held.candle.timestamp+timedelta(minutes=5),'high':99,'low':97,'open':98.8,'close':98})})
    assert detector('reversal').progression(ctx(later,[frame,held]))[3]=='REVERSAL_CONFIRMED'


def test_invalidated_breakout_cannot_resurrect(frame):
    f=with_events(frame,event(frame));engine=PatternEngine();engine.advance(f)
    key=detector('breakout_retest').detect(ctx(f))[0].id
    broken=f.model_copy(update={'timestamp':f.timestamp+timedelta(minutes=5),'candle':f.candle.model_copy(update={'close':99})})
    engine.advance(broken)
    recovered=f.model_copy(update={'timestamp':f.timestamp+timedelta(minutes=10)})
    engine.advance(recovered)
    assert key not in engine.active
    assert any(p.id==key and p.state=='INVALIDATED' for p in engine.events)


def test_entry_timeframe_geometry_is_separate_from_setup(frame):
    p=detector('breakout_retest').detect(ctx(with_events(frame,event(frame))))[0]
    micro=frame.model_copy(update={'indicators':frame.indicators.model_copy(update={'volatility':frame.indicators.volatility.model_copy(update={'atr':.5})})})
    first=decide(frame,[p],[],CONFIG,entry_frame=frame)
    second=decide(frame,[p],[],CONFIG,entry_frame=micro)
    assert first.setup_score==second.setup_score
    assert first.entry_score!=second.entry_score
    assert second.geometry['extension_atr']==2


def test_missing_derivative_values_and_future_observations(frame):
    d=frame.derivatives.model_copy(update={'long_short_ratio':None,'oi_timestamp':frame.timestamp+timedelta(seconds=1),'funding':Statistics()})
    q=assess(frame.model_copy(update={'derivatives':d}),CONFIG)
    assert q.disabled['ratio']=='PARTIAL' and q.disabled['funding']=='PARTIAL' and q.disabled['oi']=='FUTURE'
    unavailable=decide(frame.model_copy(update={'history_contiguous':False}),[],[],CONFIG)
    assert unavailable.reversal_stage=='UNAVAILABLE' and unavailable.reversal_confirmation_score is None


@pytest.mark.parametrize('regime,code',[('CLIMAX','CLIMAX_ACTIVE'),('PARABOLIC','PARABOLIC_MARKET')])
def test_regime_gate_preserves_setup_and_blocks_entry(frame,regime,code):
    p=detector('breakout_retest').detect(ctx(with_events(frame,event(frame))))[0]
    normal=decide(frame,[p],[],CONFIG)
    gated=decide(frame.model_copy(update={'market':frame.market.model_copy(update={'regime':regime})}),[p],[],CONFIG)
    assert normal.setup_score==gated.setup_score
    assert gated.opportunity_state=='WAIT_FOR_BETTER_ENTRY'
    assert any(g.code==code for g in gated.hard_gates)
