from datetime import datetime,timedelta,timezone
import pytest
from backend.derivatives.models import Observation,LiquidatedPositionSide
from backend.derivatives.open_interest import open_interest
from backend.derivatives.funding import funding
from backend.derivatives.long_short import positioning
from backend.derivatives.state import price_oi
from backend.derivatives.liquidations import normalize_liquidations,LiquidationEngine

BASE=datetime(2026,9,12,tzinfo=timezone.utc)

def observations(n=60):return [Observation(timestamp=BASE+timedelta(minutes=i*5),value=100+i,secondary=1-(100+i)/1000) for i in range(n)]


def test_oi_known_changes_statistics_acceleration_and_future_cutoff():
    rows=observations();s=open_interest(rows)
    assert s.change==1 and s.change_5m==pytest.approx(100/158)
    assert s.change_15m==pytest.approx(100*3/156)
    assert s.change_1h==pytest.approx(100*12/147)
    assert s.change_4h==pytest.approx(100*48/111)
    assert s.mean==129.5 and s.acceleration==pytest.approx(0)
    assert s.zscore==pytest.approx((159-129.5)/(sum((i-29.5)**2 for i in range(60))/60)**.5)
    assert open_interest(rows,as_of=rows[19].timestamp)==open_interest(rows[:20])
    assert open_interest([]).value is None and open_interest(rows[:3]).zscore is None


@pytest.mark.parametrize('p,o,state',[(1,1,'PRICE_UP_OI_UP'),(1,-1,'PRICE_UP_OI_DOWN'),(-1,1,'PRICE_DOWN_OI_UP'),(-1,-1,'PRICE_DOWN_OI_DOWN'),(0,1,'MIXED'),(None,1,'UNDEFINED')])
def test_price_oi(p,o,state):assert price_oi(p,o)==state


@pytest.mark.parametrize('value,state',[(-.002,'EXTREME_NEGATIVE'),(.002,'EXTREME_POSITIVE'),(.0001,'POSITIVE'),(-.0001,'NEGATIVE'),(0,'NEUTRAL')])
def test_funding_states(value,state):
    assert funding([Observation(timestamp=BASE,value=value)]).state==state


def test_funding_and_ratio_no_future_and_account_ratio():
    rows=[Observation(timestamp=BASE+timedelta(minutes=5*i),value=.00001*i) for i in range(30)]
    assert funding(rows,as_of=rows[20].timestamp)==funding(rows[:21])
    ratio=positioning([Observation(timestamp=BASE,value=.8,secondary=.2)])
    assert ratio['long_short_ratio']==4 and ratio['positioning_state']=='LONG_HEAVY'
    assert positioning([])['long_short_ratio'] is None


def liq_message(side='Buy',size=10,seconds=0,multiple=1):
    stamp=int((BASE+timedelta(seconds=seconds)).timestamp()*1000)
    return {'topic':'allLiquidation.BTCUSDT','ts':stamp,'data':[{'s':'BTCUSDT','T':stamp,'S':side,'v':str(size),'p':'100'} for _ in range(multiple)]}


def test_liquidation_side_is_position_not_execution_direction():
    longs=normalize_liquidations(liq_message('Buy',multiple=2));shorts=normalize_liquidations(liq_message('Sell'))
    assert longs[0].side==LiquidatedPositionSide.LONG and shorts[0].side==LiquidatedPositionSide.SHORT
    assert len({r.event_id for r in longs})==2
    engine=LiquidationEngine('BTCUSDT');engine.coverage_start=BASE
    engine.add(longs);engine.add(longs);engine.add(shorts)
    snapshot=engine.snapshot(BASE+timedelta(seconds=30))
    assert snapshot.windows['1m'].long_notional==2000 and snapshot.windows['1m'].short_notional==1000
    assert snapshot.imbalance==pytest.approx(1/3)
    assert snapshot.clusters==[]


def test_liquidation_statistical_spike_and_cluster():
    engine=LiquidationEngine('BTCUSDT');engine.coverage_start=BASE
    for i in range(60):engine.add(normalize_liquidations(liq_message(size=1+i%2,seconds=i*60)))
    engine.add(normalize_liquidations(liq_message(size=100,seconds=3600,multiple=3)))
    s=engine.snapshot(BASE+timedelta(seconds=3610))
    assert s.event=='LIQUIDATION_SPIKE' and s.intensity=='EXTREME'
    assert s.clusters[-1].classification=='LIQUIDATION_CLUSTER_LONGS' and s.clusters[-1].count>=3


def test_positioning_does_not_use_future_observations():
    rows=[Observation(timestamp=BASE+timedelta(minutes=5*i),value=v,secondary=1-v) for i,v in enumerate([.4,.5,.8])]
    assert positioning(rows,as_of=rows[1].timestamp)==positioning(rows[:2])


def test_partial_liquidation_window_hides_totals_and_imbalance():
    engine=LiquidationEngine('BTCUSDT')
    message={'ts':int(BASE.timestamp()*1000),'data':[{'s':'BTCUSDT','T':int(BASE.timestamp()*1000),'S':'Buy','p':'100','v':'2'}]}
    engine.add(normalize_liquidations(message))
    engine.coverage_start=BASE+timedelta(seconds=10)
    snapshot=engine.snapshot(BASE+timedelta(seconds=20))
    assert snapshot.data_quality=='INITIALIZING'
    assert snapshot.windows=={} and snapshot.imbalance is None and snapshot.state=='UNDEFINED'
    snapshot=engine.snapshot(BASE+timedelta(minutes=2))
    assert snapshot.data_quality=='LIVE' and snapshot.windows['1m'].long_notional==0
