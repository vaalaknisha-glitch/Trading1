import math
from datetime import datetime,timedelta,timezone
import pytest
from backend.market.models import Candle
from backend.structure import StructureEngine,StructureConfig,calculate_batch
from backend.structure.models import Swing,TrendState
from backend.structure.swings import confirm_swings
from backend.structure.trend import classify,structural_trend
from backend.structure.levels import ZoneBook
from backend.structure.liquidity import PeriodLevels,equal_levels
from backend.structure.market_state import extension,distance
from backend.structure.volume_profile import calculate_profile,summarize

BASE=datetime(2026,1,5,tzinfo=timezone.utc)

def bars(prices,interval='15'):
    return [Candle(symbol='BTCUSDT',interval=interval,timestamp=BASE+timedelta(minutes=int(interval)*i),
                   open=p,high=p+.4,low=p-.4,close=p,volume=10+i) for i,p in enumerate(prices)]

def swing(side,price,n):
    return Swing(id=f'{side}:{n}',side=side,price=price,pivot_timestamp=BASE+timedelta(minutes=n),
                 confirmation_timestamp=BASE+timedelta(minutes=n+1),strength=2,pivot_left=1,pivot_right=1)

SMALL=StructureConfig(pivot_left=1,pivot_right=1,range_min_bars=8,range_window=20)


def test_pivot_confirmation_delay_high_low_and_ties():
    rows=bars([1,2,5,2,1,3,5])
    config=StructureConfig(pivot_left=2,pivot_right=2)
    assert confirm_swings(rows[:4],config)==[]
    high=confirm_swings(rows[:5],config)[0]
    assert high.side=='HIGH' and high.pivot_timestamp==rows[2].timestamp
    assert high.confirmation_timestamp==rows[4].timestamp+timedelta(minutes=15)
    low=confirm_swings(rows,config)[0]
    assert low.side=='LOW' and low.price==.6
    assert confirm_swings(bars([1,3,3,1,1]),config)==[]


def test_classification_and_trend_requires_both_sides():
    assert classify(swing('HIGH',12,2),swing('HIGH',10,0)).classification=='HH'
    assert classify(swing('HIGH',8,2),swing('HIGH',10,0)).classification=='LH'
    assert classify(swing('LOW',8,2),swing('LOW',6,0)).classification=='HL'
    assert classify(swing('LOW',4,2),swing('LOW',6,0)).classification=='LL'
    assert structural_trend([swing('HIGH',10,0),swing('HIGH',12,2)])==TrendState.UNDEFINED
    seq=[swing('HIGH',10,0),swing('LOW',5,1),swing('HIGH',12,2),swing('LOW',7,3)]
    assert structural_trend(seq)==TrendState.BULLISH
    assert structural_trend(seq+[swing('HIGH',14,4),swing('LOW',9,5)])==TrendState.STRONG_BULLISH
    assert structural_trend([s.model_copy(update={'price':30-s.price,'side':'LOW' if s.side=='HIGH' else 'HIGH'}) for s in seq])==TrendState.BEARISH


@pytest.mark.parametrize('mirror',[False,True])
def test_bos_protected_and_choch_both_directions(mirror):
    prices=[7,10,7,5,8,12,9,7,10,14,11,9,11,5]
    if mirror:prices=[30-p for p in prices]
    engine=StructureEngine(SMALL)
    for c in bars(prices[:-1]):engine.update(c)
    assert engine.protected_high is not None if mirror else engine.protected_low is not None
    assert any(e.type=='BOS' and e.direction==('BEARISH' if mirror else 'BULLISH') for e in engine.events)
    engine.update(bars(prices)[-1])
    assert engine.last_choch is not None
    assert engine.last_choch.direction==('BULLISH' if mirror else 'BEARISH')
    assert engine.last_choch.previous_structure_state in ({'BEARISH','STRONG_BEARISH'} if mirror else {'BULLISH','STRONG_BULLISH'})
    assert engine.protected_high is None and engine.protected_low is None


def test_wick_is_sweep_not_bos_and_provisional_cannot_commit():
    data=bars([7,10,7,8])
    engine=StructureEngine(SMALL)
    for c in data[:3]:engine.update(c)
    before=list(engine.events)
    last=data[3].model_copy(update={'high':12,'confirmed':False})
    snapshot=engine.update(last)
    assert snapshot.status=='PROVISIONAL'
    assert list(engine.events)==before
    engine.update(last.model_copy(update={'confirmed':True}))
    assert engine.last_bos is None
    sweep=next(e for e in engine.events if e.type=='LIQUIDITY_SWEEP')
    assert sweep.side=='HIGH' and sweep.level==10.4 and sweep.wick_extreme==12
    assert sweep.confirmed
    assert sweep.confirmation_timestamp==data[3].timestamp+timedelta(minutes=15)


def test_false_breakout_appends_without_erasing_bos():
    data=bars([7,10,7,12,9])
    engine=StructureEngine(SMALL)
    for c in data[:4]:engine.update(c)
    bos=engine.last_bos
    engine.update(data[4])
    assert bos is not None and bos in engine.events
    failure=next(e for e in engine.events if e.type=='FALSE_BREAKOUT')
    assert failure.related_event_id==bos.id


def test_acceptance_prevents_late_false_breakout():
    _,events=calculate_batch(bars([7,10,7,12,13,14,9]),SMALL)
    first=next(e for e in events if e.type=='BOS')
    assert not any(e.type=='FALSE_BREAKOUT' and e.related_event_id==first.id for e in events)


def test_zone_clustering_merges_overlap_and_flips():
    config=SMALL.model_copy(update={'zone_atr':1.,'zone_percent':0.})
    book=ZoneBook(config)
    book.add(swing('HIGH',10,0),2)
    book.add(swing('HIGH',11,2),2)
    book.add(swing('HIGH',13,4),2)
    assert len(book.visible())==1
    z=book.visible()[0]
    assert z.touches==3 and z.lower_bound==9 and z.upper_bound==14
    book.update(bars([15])[-1],bars([12])[-1])
    z=book.visible()[0]
    assert z.role=='SUPPORT' and z.role_flips==1 and z.broken
    for a,b in zip(sorted(book.zones,key=lambda z:z.lower_bound),sorted(book.zones,key=lambda z:z.lower_bound)[1:]):assert a.upper_bound<b.lower_bound


def test_equal_highs_and_lows():
    seq=[swing('HIGH',10,0),swing('HIGH',10.01,2),swing('LOW',5,3),swing('LOW',5.01,5)]
    levels=equal_levels(seq,1,SMALL)
    assert {l.type for l in levels}=={'EQH','EQL'}
    assert all(l.touches==2 for l in levels)
    assert next(l for l in levels if l.type=='EQH').known_since==seq[1].confirmation_timestamp


def test_daily_weekly_levels_no_future_daily_leakage():
    daily=[]
    for i in range(14):
        daily.append(Candle(symbol='BTCUSDT',interval='D',timestamp=BASE+timedelta(days=i),open=10,high=20+i,low=5,close=12,volume=100))
    periods=PeriodLevels(daily)
    assert periods.levels(BASE)==[]
    values={l.type:l.price for l in periods.levels(BASE+timedelta(days=7))}
    assert values=={'PDH':26,'PDL':5,'PWH':26,'PWL':5}
    assert all(l.known_since<=BASE+timedelta(days=7) for l in periods.levels(BASE+timedelta(days=7)))
    assert {l.type for l in PeriodLevels(daily[1:7]).levels(BASE+timedelta(days=7))}=={'PDH','PDL'}


def test_range_and_confirmed_range_break():
    config=SMALL.model_copy(update={'range_min_bars':10,'range_window':30,'range_edge_atr':1.})
    prices=[10,12,10,8]*12
    engine=StructureEngine(config)
    for c in bars(prices):engine.update(c)
    assert engine.active_range is not None
    assert engine.active_range.range_high==12.4 and engine.active_range.range_low==7.6
    c=bars(prices+[16])[-1]
    before=list(engine.events)
    engine.update(c.model_copy(update={'confirmed':False}))
    assert list(engine.events)==before and engine.active_range is not None
    engine.update(c)
    assert engine.active_range is None
    assert any(e.type=='RANGE_BREAK' for e in engine.events)


def test_no_lookahead_prefix_and_realtime_revisions_match():
    data=bars([100+7*math.sin(i*.4)+i*.03 for i in range(240)])
    batch,events=calculate_batch(data,SMALL)
    prefix,prefix_events=calculate_batch(data[:120],SMALL)
    assert batch[:120]==prefix
    assert [e for e in events if e.confirmation_timestamp<=data[119].timestamp+timedelta(minutes=15)]==prefix_events
    engine=StructureEngine(SMALL)
    for c in data:
        old=list(engine.events)
        engine.update(c.model_copy(update={'high':c.high+10,'confirmed':False}))
        engine.update(c.model_copy(update={'low':c.low-10,'confirmed':False}))
        assert list(engine.events)==old
        engine.update(c)
        assert list(engine.events)[:len(old)]==old
    assert list(engine.events)==events
    assert engine.snapshot().model_dump(exclude={'volume_profile_summary'})==batch[-1].model_dump(exclude={'volume_profile_summary'})
    with pytest.raises(ValueError):engine.update(data[-1].model_copy(update={'high':999}))
    assert list(engine.events)==events


def test_insufficient_invalid_and_missing_confirmation():
    engine=StructureEngine()
    s=engine.update(bars([10])[0])
    assert s.trend_state=='UNDEFINED' and s.last_swing_high is None and not s.recent_events
    c=bars([10,11])[1]
    with pytest.raises(ValueError):engine.update(c.model_copy(update={'high':float('nan')}))
    engine.update(c.model_copy(update={'confirmed':False}))
    with pytest.raises(ValueError):engine.update(bars([10,11,12])[2])
    engine.update(c)
    with pytest.raises(ValueError):engine.update(c.model_copy(update={'interval':'60'}))


def test_extension_signed_distances():
    assert [extension(v,(1.5,2.5,4)) for v in [0,1.5,-2.5,4,None]]==['NORMAL','EXTENDED','HIGHLY_EXTENDED','EXTREME','UNDEFINED']
    d=distance(110,100,5)
    assert (d.absolute,d.percent,d.atr)==(10,10,2)
    assert distance(10,None,None).atr is None


def test_profile_volume_conservation_poc_area_nodes():
    rows=[]
    for i,v in enumerate([10,50,0,20,5]):
        rows.append(bars([i+.5])[0].model_copy(update={'open':i+.5,'high':i+1.,'low':float(i),'close':i+.5,'volume':v}))
    p=calculate_profile(rows,bins=5,value_area=.7,bars=5)
    assert [b.volume for b in p.bins]==[10,50,0,20,5]
    assert p.total_volume==85 and sum(b.volume for b in p.bins)==85
    assert p.poc==1.5 and p.val==0 and p.vah==2
    assert p.hvns==(1.5,) and p.lvns==(2.5,)
    assert p.method=='CANDLE_APPROXIMATION'
    summary=summarize(p,3,1)
    assert summary.price_vs_poc=='ABOVE' and summary.price_vs_value_area=='ABOVE_VAH'
    assert summary.distance_to_poc_atr==1.5


def test_profile_spread_flat_zero_and_modes():
    rows=bars([10,12,14])
    p=calculate_profile(rows,bins=7,bars=3)
    assert sum(b.volume for b in p.bins)==pytest.approx(sum(c.volume for c in rows))
    flat=[rows[0].model_copy(update={'open':10,'high':10,'low':10,'close':10})]
    assert calculate_profile(flat).poc==10
    assert calculate_profile([flat[0].model_copy(update={'volume':0})]).poc is None
    assert calculate_profile([]).bins==()
    p=calculate_profile(rows,profile='visible',start=rows[1].timestamp,end=rows[2].timestamp)
    assert p.total_volume==23 and p.complete
    assert calculate_profile(rows,profile='session').total_volume==33
    assert calculate_profile(rows,profile='anchored',start=rows[1].timestamp).total_volume==23
    with pytest.raises(ValueError):calculate_profile(rows,profile='visible')


def test_market_state_is_deterministic_and_descriptive():
    data=bars([100+math.sin(i*.4)*3 for i in range(220)])
    engines=[StructureEngine(SMALL),StructureEngine(SMALL)]
    for engine in engines:
        for c in data:engine.update(c)
    assert engines[0].market_state()==engines[1].market_state()
    payload=engines[0].market_state().model_dump(mode='json')
    assert payload['volume_profile']['method']=='CANDLE_APPROXIMATION'
    assert payload['regime'] in {'BASE','COMPRESSION','BREAKOUT','EXPANSION','IMPULSE','PULLBACK','PARABOLIC','CLIMAX','POST_CLIMAX','CONSOLIDATION','TRANSITION'}
    assert not {'recommendation','score','order','signal'} & payload.keys()
