import inspect
import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from backend.patterns.models import DecisionSnapshot, PatternResult
from backend.patterns.config import Phase5Config
from backend.scoring.engine import decide
from backend.scoring.scores import entry_score, weighted
from backend.patterns.quality import assess
from backend.shadow.recorder import signal_from_decision
from backend.shadow.planner import build_plan
from backend.shadow.replay.engine import ReplayConfig, EvidenceAt, fidelity_at
from backend.shadow.research.profile import PROFILE, REQUIRED, decide_core, sanitize, core_entry
from backend.shadow.research.engine import ResearchReplay
from backend.shadow.research.analytics import analytics, metrics
from test_patterns import frame, CONFIG
from test_shadow_replay import data, BASE


def pattern(f):
    return PatternResult(id='core-setup',symbol=f.candle.symbol,interval=f.candle.interval,timestamp=f.timestamp,
        confirmed_at=f.timestamp,direction='BULLISH',pattern_type='TREND_PULLBACK',state='CONFIRMED',
        reference_price=f.candle.close,invalidation_level=99,important_levels=(100,),data_quality=assess(f,CONFIG))


def result(f):return decide_core(f,[pattern(f)],CONFIG)


def test_live_cannot_select_profile(frame):
    assert 'profile' not in inspect.signature(decide).parameters
    with pytest.raises(TypeError):decide(frame,[],[],CONFIG,profile=PROFILE)
    with pytest.raises(ValidationError):Phase5Config.model_validate({**CONFIG.model_dump(),'profile':PROFILE})
    with pytest.raises(ValidationError):DecisionSnapshot.model_validate(result(frame).model_dump())


def test_strict_still_insufficient_without_book(frame):
    flow,derivatives=sanitize(frame.flow,frame.derivatives)
    f=frame.model_copy(update={'flow':flow,'derivatives':derivatives})
    d=decide(f,[pattern(f)],[],CONFIG)
    assert d.opportunity_state=='NO_ENTRY'
    assert fidelity_at(f,f,CONFIG)[0]=='INSUFFICIENT'
    assert any(g.code=='ORDERBOOK_UNAVAILABLE' for g in d.hard_gates)


def test_book_and_liquidations_never_become_numeric(frame):
    flow,d=sanitize(frame.flow,frame.derivatives)
    assert not flow.book.valid and flow.book.spread_percent is None and flow.book.windows==[]
    assert d.liquidations.data_quality=='UNAVAILABLE' and d.liquidations.windows=={}
    altered=frame.model_copy(update={'flow':frame.flow.model_copy(update={'book':object()}),
        'derivatives':frame.derivatives.model_copy(update={'liquidations':object(),'current_funding':999})})
    assert decide_core(altered,[pattern(frame)],CONFIG)==result(frame)
    assert result(frame).coverage_flags['orderbook']=='UNAVAILABLE_FOR_RESEARCH'


def test_funding_settlement_not_predicted(frame):
    raw=frame.derivatives.model_copy(update={'funding_timestamp':frame.timestamp,'current_funding':.99})
    _,clean=sanitize(frame.flow,raw)
    assert clean.current_funding is None and clean.next_funding_time is None
    assert clean.funding.value==raw.funding.value and clean.data_quality['funding']=='UNAVAILABLE'
    out=result(frame.model_copy(update={'derivatives':raw}))
    assert out.coverage_flags['funding_settlement']=='SETTLEMENT_ONLY'


def test_entry_missing_spread_earns_no_points(frame):
    p=pattern(frame)
    research,_,geometry,_=core_entry(frame,p,CONFIG)
    live,_,live_geometry,_=entry_score(frame,p,assess(frame,CONFIG),CONFIG)
    # Same geometry and deductions; live spread component earns 16 of 20 points.
    assert geometry==live_geometry
    assert research==pytest.approx(live-16)
    assert research<=80
    out=result(frame)
    assert out.score_details['entry'].missing_groups==('LIVE_SPREAD',)


def test_deterministic_and_future_evidence_blocked(frame):
    assert result(frame).model_dump_json()==result(frame).model_dump_json()
    for key in ('flow','derivatives'):
        altered=frame.model_copy(update={key:getattr(frame,key).model_copy(update={'timestamp':frame.timestamp+timedelta(minutes=5)})})
        out=result(altered)
        assert out.opportunity_state=='NO_ENTRY' and signal_from_decision(out,frame.timestamp) is None
    future=pattern(frame).model_copy(update={'timestamp':frame.timestamp+timedelta(minutes=5)})
    assert decide_core(frame,[future],CONFIG).detected_patterns==()


def test_actionable_uses_original_planner_and_tags(frame,tmp_path):
    out=result(frame); assert out.opportunity_state in {'VALID_SETUP','STRONG_SETUP'}
    cfg=ReplayConfig(symbol=frame.candle.symbol,start=frame.timestamp-timedelta(days=1),end=frame.timestamp)
    replay=ResearchReplay(cfg,{},root=tmp_path)
    replay.as_of=frame.timestamp
    signal=signal_from_decision(out,frame.timestamp)
    expected=build_plan(signal,out,frame,CONFIG)
    with patch('backend.shadow.research.engine.build_plan',wraps=build_plan) as spy:
        replay.chain(out,frame,'FULL');spy.assert_called_once()
    actual=list(replay.store.events('plan'))
    assert actual and actual[0]['profile']==PROFILE
    for key,value in expected.model_dump(mode='json').items(): assert actual[0][key]==value
    assert list(replay.store.events('signal'))[0]['coverage_flags']==out.coverage_flags
    before=replay.counts['signals_created']
    replay.chain(out.model_copy(update={'opportunity_state':'WATCH'}),frame,'FULL')
    assert replay.counts['signals_created']==before


def sample_positions():
    return [dict(id=str(n),signal_id=str(n),status='CLOSED',closed_at=f'2026-01-01T0{n}:00:00Z',
        opened_at=f'2026-01-01T0{n}:00:00Z',pnl_r=value,mfe=mfe,mae=mae,
        exit_reason='TP1' if value>0 else 'STOP_AMBIGUOUS' if n==1 else 'STOP',direction='LONG' if n<2 else 'SHORT')
        for n,(value,mfe,mae) in enumerate([(2,2,.2),(-1,.5,1),(-1,1,1),(3,3,.8)])]


def test_expectancy_streaks_and_excursions_segments():
    rows=sample_positions();signals=[dict(id=p['id'],setup_score=85,entry_score=60,market_regime='TRENDING',pattern_type='TREND_PULLBACK') for p in rows]
    out=analytics(rows,signals);m=out['performance']
    assert (m['trades'],m['win_rate'],m['total_R'],m['expectancy_R'],m['profit_factor_R'])==(4,50,3,.75,2.5)
    assert m['max_consecutive_losses']==2 and m['max_consecutive_wins']==1
    assert m['ambiguous_stop_count']==1
    assert out['segments']['direction']['LONG']['average_R']==.5
    assert out['segments']['direction']['SHORT']['average_R']==1
    assert out['excursions']['losers_reached_MFE_R']=={'0.25':2,'0.5':2,'1.0':1}
    assert out['excursions']['winning_MAE_R']['maximum']==.8
    assert metrics([])['expectancy_R'] is None
    assert metrics([rows[0]])['profit_factor_R'] is None
    assert not any(k in json.dumps(out).lower() for k in ('equity','dollar','capital'))


def test_short_replay_deterministic_isolated_and_future_safe(tmp_path):
    cfg=ReplayConfig(symbol='ADAUSDT',start=BASE,end=BASE+timedelta(days=1))
    options=dict(phase5=Phase5Config(macro_interval='15',primary_interval='15',execution_interval='5'))
    def blocked(*args,**kwargs):raise AssertionError('Live access forbidden')
    with patch('backend.market.rest.BybitRESTClient.request',blocked),patch('backend.shadow.recorder.ShadowRecorder.__init__',blocked):
        a=ResearchReplay(cfg,data(),root=tmp_path/'a',**options); sa=a.run()
        b=ResearchReplay(cfg,data(),root=tmp_path/'b',**options); sb=b.run()
    assert sa==sb and sa['deterministic_hash']==sb['deterministic_hash']
    assert sa['funnel']['signals']==0
    assert sa['profile']==PROFILE and sa['source']=='HISTORICAL_CORE_RESEARCH'
    for e in a.store.events('decision'):
        assert e['profile']==PROFILE and e['decision']['profile']==PROFILE
    assert a.store.path.is_relative_to(tmp_path)


def test_future_observation_not_admitted(frame,tmp_path):
    at=frame.timestamp
    row=EvidenceAt(known_at=at+timedelta(minutes=5),flow=frame.flow,derivatives=frame.derivatives)
    cfg=ReplayConfig(symbol=frame.candle.symbol,start=at-timedelta(days=1),end=at+timedelta(days=1))
    r=ResearchReplay(cfg,{},root=tmp_path,evidence=[row])
    assert r.observation(at)==(None,None)
