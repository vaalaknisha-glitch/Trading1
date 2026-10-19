from datetime import datetime, timedelta, timezone
from pathlib import Path
from math import sin
import sqlite3
import pytest
from backend.market.models import Candle
from backend.patterns.config import Phase5Config
from backend.patterns.models import PatternResult
from backend.scoring.engine import decide
from backend.patterns.quality import assess
from backend.shadow.replay import Replay, ReplayConfig, EvidenceAt
from backend.shadow.replay.engine import fidelity_at
from backend.shadow.replay.coverage import audit
from backend.shadow.recorder import ShadowRecorder, ShadowConfig
from test_patterns import frame, CONFIG

BASE=datetime(2026,1,1,tzinfo=timezone.utc)


def data(n=90):
    rows=[Candle(symbol='ADAUSDT',interval='5',timestamp=BASE+timedelta(minutes=5*i),
        open=100+sin(i)*3,high=104+sin(i)*3,low=96+sin(i)*3,close=101+sin(i)*3,volume=100+i) for i in range(n)]
    higher=[]
    for i in range(0,n-2,3):
        batch=rows[i:i+3]
        higher.append(Candle(symbol='ADAUSDT',interval='15',timestamp=batch[0].timestamp,
            open=batch[0].open,close=batch[-1].close,high=max(c.high for c in batch),low=min(c.low for c in batch),volume=sum(c.volume for c in batch)))
    return {'5':rows,'15':higher}


def replay(tmp_path,rows=None,**kwargs):
    return Replay(ReplayConfig(symbol='ADAUSDT',start=BASE,end=BASE+timedelta(days=1)),rows or data(),root=tmp_path,
        phase5=Phase5Config(macro_interval='15',primary_interval='15',execution_interval='5'),**kwargs)


def test_future_candles_levels_profile_cannot_change_prefix(tmp_path):
    first=replay(tmp_path/'a');first.run();events=list(first.store.events())
    rows=data();cut=BASE+timedelta(minutes=150)
    for interval,values in rows.items():
        rows[interval]=[c.model_copy(update={'open':500,'high':600,'low':400,'close':550,'volume':1e9}) if c.timestamp>=cut else c for c in values]
    second=replay(tmp_path/'b',rows);second.run();changed=list(second.store.events())
    assert [e for e in events if e['as_of']<=cut.isoformat()]==[e for e in changed if e['as_of']<=cut.isoformat()]
    assert events[-1]['candle_evidence']['volume_profile']!=changed[-1]['candle_evidence']['volume_profile']
    for event in events:
        assert event['setup_candle_closed_at']<=event['as_of']
        for swing in event['candle_evidence']['swings']:assert swing['confirmation_timestamp']<=event['decision']['timestamp']
        for structure in event['candle_evidence']['structure_events']:assert structure['confirmation_timestamp']<=event['decision']['timestamp']


def test_five_fifteen_close_alignment_and_unconfirmed(tmp_path):
    rows=data(12)
    rows['15'][1]=rows['15'][1].model_copy(update={'confirmed':False,'close':1000,'high':1001})
    r=replay(tmp_path,rows);r.run();events=list(r.store.events())
    first=events[0]
    assert first['as_of']==(BASE+timedelta(minutes=15)).isoformat()
    assert first['setup_candle_closed_at']==first['as_of']
    assert next(e for e in events if e['as_of']==(BASE+timedelta(minutes=35)).isoformat())['setup_candle_closed_at']==first['as_of']
    assert all(e['candle_evidence']['indicators']['close']<200 for e in events)


def test_warmup_and_missing_not_zero(tmp_path):
    r=replay(tmp_path,data(12));s=r.run()
    assert s['FULL']==s['PARTIAL']==0 and s['INSUFFICIENT']==s['decision_snapshots']
    event=next(r.store.events())
    assert event['candle_evidence']['indicators']['trend']['ema_200'] is None
    assert 'orderbook' in event['missing_groups'] and 'oi' in event['missing_groups']
    assert event['decision']['data_quality']['sources']['order_flow']=='UNAVAILABLE'
    assert event['decision']['entry_score'] is None and s['signals_created']==0


def test_identical_twice_and_clock_independent(tmp_path,monkeypatch):
    r=replay(tmp_path/'one');a=r.run()
    def forbidden(*a,**k):raise AssertionError('Live or wall-clock dependency')
    monkeypatch.setattr('backend.shadow.simulator.utcnow',forbidden)
    monkeypatch.setattr('backend.patterns.service.PatternService.get',forbidden)
    monkeypatch.setattr('backend.market.rest.BybitRESTClient.request',forbidden)
    monkeypatch.setattr('backend.market.service.MarketService.__init__',forbidden)
    monkeypatch.setattr('backend.bybit_private.service.AccountService.__init__',forbidden)
    monkeypatch.setattr('backend.journal.storage.JournalStore.__init__',forbidden)
    monkeypatch.setattr('backend.shadow.recorder.ShadowRecorder.observe',forbidden)
    class NoNow(datetime):
        @classmethod
        def now(cls,*a,**k):raise AssertionError('Wall clock in signal projection')
    monkeypatch.setattr('backend.shadow.recorder.datetime',NoNow)
    second=replay(tmp_path/'two');b=second.run()
    assert {k:v for k,v in a.items() if k!='duration_seconds'}=={k:v for k,v in b.items() if k!='duration_seconds'}
    assert list(r.store.events())==list(second.store.events())


def test_future_evidence_and_availability_delay(tmp_path,frame):
    at=frame.timestamp
    r=replay(tmp_path,evidence=[EvidenceAt(known_at=at+timedelta(minutes=1),flow=frame.flow,derivatives=frame.derivatives)])
    assert r.observation(at)==(None,None)
    assert r.observation(at+timedelta(minutes=1))==(None,None) # Different symbol is also rejected.
    r.config=r.config.model_copy(update={'symbol':frame.candle.symbol})
    assert r.observation(at+timedelta(minutes=1))[0]==frame.flow
    r.current_evidence=EvidenceAt(known_at=at,flow=frame.flow.model_copy(update={'book':frame.flow.book.model_copy(update={'timestamp':at+timedelta(days=1)})}))
    assert r.observation(at)[0] is None


def test_fidelity_full_partial_insufficient(frame):
    assert fidelity_at(frame,frame,CONFIG)[0]=='FULL'
    partial=frame.model_copy(update={'derivatives':frame.derivatives.model_copy(update={'long_short_ratio':None})})
    assert fidelity_at(partial,frame,CONFIG)[0]=='PARTIAL'
    missing=frame.model_copy(update={'flow':None,'derivatives':None})
    assert fidelity_at(missing,frame,CONFIG)[0]=='INSUFFICIENT'


def full_chain(tmp_path,frame,zone=False):
    r=Replay(ReplayConfig(symbol=frame.candle.symbol,start=frame.timestamp-timedelta(minutes=5),end=frame.timestamp+timedelta(hours=1),setup='5'),{},root=tmp_path)
    r.as_of=frame.timestamp
    p=PatternResult(id='fixture',symbol=frame.candle.symbol,interval='5',timestamp=frame.timestamp,confirmed_at=frame.timestamp,
        pattern_type='TREND_PULLBACK',direction='BULLISH',state='CONFIRMED',invalidation_level=99,important_levels=(110,),data_quality=assess(frame,CONFIG),quality=99)
    result=decide(frame,[p],[],CONFIG,entry_interval='5',price=101,entry_frame=frame)
    assert result.opportunity_state=='STRONG_SETUP' and fidelity_at(frame,frame,CONFIG)[0]=='FULL'
    if zone:result=result.model_copy(update={'geometry':{**result.geometry,'entry_zone_low':100,'entry_zone_high':101}})
    r.chain(result,frame,'FULL')
    return r,result


def test_full_real_decision_planner_simulator_ambiguity(tmp_path,frame):
    r,result=full_chain(tmp_path,frame)
    assert r.counts['signals_created']==r.counts['plans_valid']==1
    p=r.simulator.positions()[0]
    assert p.actual_virtual_entry==101 and p.mfe==p.mae==0
    # A candle overlapping entry cannot grant past excursion or stop/target fills.
    r.simulator.observe_candle(p.symbol,p.opened_at-timedelta(minutes=5),p.opened_at,1,999,101)
    assert r.simulator.positions()[0]==p
    r.as_of+=timedelta(minutes=5)
    r.forward(frame.candle.model_copy(update={'timestamp':p.opened_at,'low':98,'high':111,'close':101}))
    p=r.simulator.positions()[0]
    assert p.exit_reason=='STOP_AMBIGUOUS' and p.mfe==0 and p.pnl_r==-1
    r.chain(result,frame,'FULL')
    assert r.counts['signals_created']==1


def test_pending_zone_only_after_signal_and_close_observation(tmp_path,frame):
    r,_=full_chain(tmp_path,frame,True)
    assert r.simulator.positions()[0].status=='PENDING_ENTRY'
    r.as_of+=timedelta(minutes=5)
    r.forward(frame.candle.model_copy(update={'timestamp':frame.timestamp,'low':98,'high':111,'close':100.5}))
    p=r.simulator.positions()[0]
    assert p.status=='OPEN' and p.actual_virtual_entry==100.5 and p.mfe==p.mae==0
    assert p.opened_at>frame.timestamp


def test_missing_entry_bar_marks_gap_without_backfilling(tmp_path,frame):
    r,_=full_chain(tmp_path,frame)
    r.last_entry_close=r.as_of
    r.as_of+=timedelta(minutes=15)
    r.forward(frame.candle.model_copy(update={'timestamp':frame.timestamp+timedelta(minutes=10),'low':100,'high':103,'close':102}))
    assert r.simulator.positions()[0].observation_gap is True


def test_planner_cannot_use_future_geometry(tmp_path,frame):
    from backend.shadow.planner import build_plan
    from backend.shadow.recorder import signal_from_decision
    r,result=full_chain(tmp_path,frame)
    signal=signal_from_decision(result,frame.timestamp)
    future=frame.model_copy(update={'timestamp':frame.timestamp+timedelta(minutes=5)})
    plan=build_plan(signal,result,future,CONFIG)
    assert plan.geometry_quality=='INCOMPLETE' and plan.stop_price is None and plan.tp1 is None


def test_partial_cannot_create_positions_and_no_live_writes(tmp_path,frame):
    live=ShadowRecorder(tmp_path/'live'/'signals.sqlite',ShadowConfig(enabled=True))
    journal=tmp_path/'journal';journal.write_text('unchanged')
    bybit={'position':'ETCUSDT LONG'}
    before=live.path.read_bytes()
    r,result=full_chain(tmp_path/'historical',frame)
    r.chain(result.model_copy(update={'symbol':'OTHERUSDT'}),frame,'PARTIAL')
    assert r.counts['signals_created']==1 and live.signals()==[]
    assert live.path.read_bytes()==before and journal.read_text()=='unchanged' and bybit=={'position':'ETCUSDT LONG'}
    with live.connect() as db:assert not db.execute("SELECT name FROM sqlite_master WHERE name='shadow_positions'").fetchall()
    with pytest.raises(FileExistsError):Replay(r.config,{},root=tmp_path/'historical')


def test_readonly_audit_reports_real_rows_not_complete_coverage(tmp_path):
    path=tmp_path/'evidence.sqlite'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE evidence(kind,symbol,ts)')
        db.execute('INSERT INTO evidence VALUES(?,?,?)',('oi:15','ADAUSDT',BASE.timestamp()))
    before=path.read_bytes()
    report=audit(path,'ADAUSDT',BASE,BASE+timedelta(days=60))
    assert report['oi']['classification']=='PARTIAL_POINT_IN_TIME' and not report['oi']['used_in_replay']
    assert report['orderbook']['classification']=='UNAVAILABLE'
    assert report['trades_delta_cvd']['rows']==0 and path.read_bytes()==before
