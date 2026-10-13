import asyncio
from datetime import datetime,timedelta,timezone
from types import SimpleNamespace
import pytest
from backend.orderflow.models import FlowConfig,Trade,AggressorSide,ObservationGap
from backend.orderflow.trades import normalize_trades
from backend.orderflow.delta import TradeAggregator
from backend.orderflow.cvd import divergence,change
from backend.orderflow.orderbook import OrderBook
from backend.orderflow.volume_profile import trade_profile
from backend.orderflow.service import EvidenceService,TierLimit
from backend.structure.models import Swing

BASE=datetime(2026,9,12,tzinfo=timezone.utc)
CONFIG=FlowConfig()

def trade(i,side='Buy',size=2,price=100,seconds=0):
    return {'T':int((BASE+timedelta(seconds=seconds)).timestamp()*1000),'s':'BTCUSDT','S':side,'v':str(size),'p':str(price),'i':str(i),'seq':10}

def batch(*rows): return {'topic':'publicTrade.BTCUSDT','data':list(rows)}

def book_message(kind='snapshot',u=10,seq=20,bids=None,asks=None,seconds=0):
    return {'topic':'orderbook.50.BTCUSDT','type':kind,'ts':int((BASE+timedelta(seconds=seconds)).timestamp()*1000),
            'data':{'s':'BTCUSDT','u':u,'seq':seq,'b':bids if bids is not None else [['99','2'],['98','3']],
                    'a':asks if asks is not None else [['101','1'],['102','2']]}}


def test_trade_batch_side_identity_and_validation():
    rows=normalize_trades(batch(trade('a'),trade('b','Sell',3)))
    assert len(rows)==2 and rows[0].taker_side==AggressorSide.BUY and rows[1].taker_side==AggressorSide.SELL
    assert rows[1].notional==300 and rows[1].quantity==3
    with pytest.raises((ValueError,KeyError)):normalize_trades(batch(trade('x','Unknown')))
    with pytest.raises(ValueError):normalize_trades(batch(trade('x',price='NaN')))


def test_dedup_uses_trade_id_not_shared_sequence_and_replay_agrees():
    rows=normalize_trades(batch(trade('a'),trade('b','Sell',1),trade('c',size=4,seconds=61)))
    full=TradeAggregator('BTCUSDT',CONFIG);live=TradeAggregator('BTCUSDT',CONFIG)
    full.add(rows)
    for row in rows:live.add([row]);live.add([row])
    assert full.buckets==live.buckets and live.duplicates==3
    assert len(live.trades)==3
    b=live.buckets[int(BASE.timestamp())]
    assert (b.buy_volume,b.sell_volume,b.delta,b.notional_delta,b.trade_count)==(2,1,1,100,2)
    assert b.delta_percent==pytest.approx(100/3)


@pytest.mark.parametrize('seconds',[1,5,60,300])
def test_configurable_trade_windows(seconds):
    engine=TradeAggregator('BTCUSDT',CONFIG);engine.coverage_start=BASE
    engine.add(normalize_trades(batch(trade('a',seconds=0),trade('b','Sell',size=1,seconds=seconds))))
    b=engine.window(seconds,BASE+timedelta(seconds=seconds))
    assert b.buy_volume==0 and b.sell_volume==1 and b.delta==-1


def test_session_cvd_and_missing_horizon():
    engine=TradeAggregator('BTCUSDT',CONFIG)
    engine.add(normalize_trades(batch(trade('a',size=3,seconds=86340),trade('b','Sell',size=2,seconds=86400))))
    values=engine.series('1',BASE+timedelta(days=1,minutes=1))
    assert [v.cvd for v in values]==[3,-2]
    assert values[-1].rolling_cvd==1
    assert change(engine.buckets,BASE+timedelta(days=1,minutes=1),5,None) is None
    assert change(engine.buckets,BASE+timedelta(days=1,minutes=1),1,BASE)==-2


@pytest.mark.parametrize('side,direction,prices,amounts',[('HIGH','BEARISH',(100,110),(5,-3)),('LOW','BULLISH',(100,90),(-5,3))])
def test_confirmed_cvd_divergence_no_future_pivots(side,direction,prices,amounts):
    engine=TradeAggregator('BTCUSDT',CONFIG)
    for i,amount in enumerate(amounts):engine.add(normalize_trades(batch(trade(str(i),'Buy' if amount>0 else 'Sell',abs(amount),seconds=i*60))))
    swings=[Swing(id=str(i),side=side,price=p,pivot_timestamp=BASE+timedelta(minutes=i),confirmation_timestamp=BASE+timedelta(minutes=i+1),strength=2,pivot_left=1,pivot_right=1) for i,p in enumerate(prices)]
    assert divergence(swings,engine.buckets,BASE+timedelta(minutes=1),BASE) is None
    event=divergence(swings,engine.buckets,BASE+timedelta(minutes=2),BASE)
    assert event.direction==direction and event.confirmed
    assert divergence(swings,engine.buckets,BASE+timedelta(minutes=2),BASE+timedelta(minutes=1)) is None


def test_book_replay_insert_update_delete_new_snapshot():
    book=OrderBook('BTCUSDT',CONFIG)
    assert book.apply(book_message())
    assert book.apply(book_message('delta',11,21,[['99','4'],['98','0'],['97','2']],[['101','3']],1))
    s=book.snapshot(BASE+timedelta(seconds=1))
    assert s.bids==[(99.,4.),(97.,2.)] and s.asks==[(101.,3.),(102.,2.)]
    assert s.best_bid==99 and s.best_ask==101 and s.spread==2 and s.spread_percent==2
    assert book.apply(book_message('snapshot',50,70,[['80','1']],[['81','1']],2))
    assert book.snapshot(BASE+timedelta(seconds=2)).bids==[(80.,1.)]
    assert book.apply(book_message('delta',1,1,[['70','1']],[['71','1']],3))
    assert book.snapshot(BASE+timedelta(seconds=3)).best_bid==70


def test_book_corruption_reconnect_and_stale():
    book=OrderBook('BTCUSDT',CONFIG)
    assert not book.apply(book_message('delta'))
    book.apply(book_message())
    assert not book.apply(book_message('delta',9,19,[],[],1))
    assert not book.snapshot(BASE+timedelta(seconds=1)).valid
    book.apply(book_message())
    assert not book.apply(book_message('delta',11,21,[['102','1']],[],1))
    book.apply(book_message())
    book.reset()
    assert not book.apply(book_message('delta',12,23,[],[],2))
    book.apply(book_message())
    assert book.snapshot(BASE+timedelta(seconds=30)).data_quality=='STALE'


def test_noncontiguous_ids_are_not_fabricated_gap_detection():
    book=OrderBook('BTCUSDT',CONFIG);book.apply(book_message())
    assert book.apply(book_message('delta',100,900,[],[],1))


def test_imbalance_and_wall_lifecycle():
    book=OrderBook('BTCUSDT',CONFIG)
    bids=[['99.99','20'],['99.98','1'],['99.97','1']];asks=[['100.01','1'],['100.02','1'],['100.03','1']]
    book.apply(book_message(bids=bids,asks=asks))
    first=book.snapshot(BASE);assert first.windows[0].imbalance>0 and not first.windows[0].complete
    assert first.walls[0].status=='APPEARED'
    book.apply(book_message('delta',11,21,[],[],12))
    assert book.snapshot(BASE+timedelta(seconds=12)).walls[0].status=='PERSISTENT'
    book.apply(book_message('delta',12,22,[['99.99','30']],[],13))
    assert book.snapshot(BASE+timedelta(seconds=13)).walls[0].change_state=='STRENGTHENED'
    book.apply(book_message('delta',13,23,[['99.99','0']],[],14))
    assert book.snapshot(BASE+timedelta(seconds=14)).walls[0].status=='DISAPPEARED'


def test_trade_profile_expected_value_area_and_directional_bins():
    rows=normalize_trades(batch(trade('a',size=5,price=10),trade('b','Sell',3,12)))
    p=trade_profile(rows,bins=2)
    assert p.method=='TRADE_BASED' and p.poc==10.5 and p.val==10 and p.vah==12
    assert p.total_volume==8
    assert p.bins[0].buy_volume==5 and p.bins[1].sell_volume==3
    assert [b.delta for b in p.bins]==[5,-3]
    assert trade_profile([],bins=2).poc is None
    assert trade_profile(rows,bins=2,end=BASE-timedelta(seconds=1)).total_volume==0


@pytest.mark.asyncio
async def test_persistence_restart_dedup_and_observation_gap(tmp_path):
    path=tmp_path/'evidence.sqlite';structure=SimpleNamespace(entries={})
    service=EvidenceService(None,path,{},structure,CONFIG)
    await service.ensure('BTCUSDT')
    message=batch(trade('a',size=5),trade('b','Sell',size=2,seconds=60))
    service.process(message);await service.flush()
    restored=EvidenceService(None,path,{},structure,CONFIG);await restored.ensure('BTCUSDT')
    assert restored.flows['BTCUSDT'].buckets==service.flows['BTCUSDT'].buckets
    restored.process(message)
    assert restored.flows['BTCUSDT'].duplicates==2
    assert restored.flows['BTCUSDT'].gaps>=1
    assert restored.flows['BTCUSDT'].gap_records
    assert restored.flows['BTCUSDT'].series('1',BASE+timedelta(minutes=2))[-1].cvd==3
    restored.disconnected()
    assert restored.flows['BTCUSDT'].coverage_start is None
    assert not restored.books['BTCUSDT'].valid
    await restored.flush()
    # Retention does not remove aggregate continuity together with raw trades.
    restored.store.prune(BASE.timestamp()+2*86400)
    assert restored.store.read('trade','BTCUSDT',100)==[]
    assert len(restored.store.read('delta','BTCUSDT',100))==2


@pytest.mark.asyncio
async def test_tier_limits_and_initializing_not_zero(tmp_path):
    config=FlowConfig(tier2_limit=2,tier3_limit=1)
    service=EvidenceService(None,tmp_path/'e.sqlite',{},SimpleNamespace(entries={}),config)
    await service.ensure('BTCUSDT',True);await service.ensure('ETHUSDT')
    with pytest.raises(TierLimit):await service.ensure('LSKUSDT')
    with pytest.raises(TierLimit):await service.ensure('ETHUSDT',True)
    assert len(service.manager.desired)==5
    s=await service.snapshot('BTCUSDT','5')
    assert s.current_cvd is None and s.bucket is None and s.data_quality=='INITIALIZING'
    assert service.liquidations['BTCUSDT'].snapshot(BASE).windows=={}


def test_recorded_public_fixture_book_and_trade_replay():
    import json
    from pathlib import Path
    from decimal import Decimal
    messages=json.loads((Path(__file__).parent/'fixtures/phase4_public_replay.json').read_text())
    book=OrderBook('BTCUSDT',CONFIG);flow=TradeAggregator('BTCUSDT',CONFIG);all_trades=[]
    expected_bids={};expected_asks={};now=None
    for message in messages:
        if message['topic'].startswith('publicTrade'):
            trades=normalize_trades(message);all_trades.extend(trades);flow.add(trades);flow.add(trades)
        else:
            data=message['data']
            if message['type']=='snapshot' or data['u']==1:expected_bids={};expected_asks={}
            for key,levels in [('b',expected_bids),('a',expected_asks)]:
                for price,size in data[key]:
                    if Decimal(size)==0:levels.pop(Decimal(price),None)
                    else:levels[Decimal(price)]=Decimal(size)
            assert book.apply(message)
            now=datetime.fromtimestamp(message.get('cts',message['ts'])/1000,timezone.utc)
    assert all_trades and now is not None
    assert book.bids==dict(sorted(expected_bids.items(),reverse=True)[:50])
    assert book.asks==dict(sorted(expected_asks.items())[:50])
    historical=TradeAggregator('BTCUSDT',CONFIG);historical.add(sorted(all_trades,key=lambda t:t.timestamp))
    assert historical.buckets==flow.buckets

@pytest.mark.asyncio
async def test_failed_storage_backpressure_is_bounded_and_resumable(tmp_path,monkeypatch):
    service=EvidenceService(None,tmp_path/'e.sqlite',{},SimpleNamespace(entries={}),FlowConfig(memory_trades=1000))
    await service.ensure('BTCUSDT')
    service.process(batch(*(trade(i) for i in range(1000))))
    write=service.store.write
    def fail(records):raise OSError('simulated disk failure')
    monkeypatch.setattr(service.store,'write',fail)
    await service.flush()
    assert service.storage_paused and not service.manager.desired
    count=len(service.pending)
    for _ in range(5):await service.flush()
    assert len(service.pending)==count
    assert service.flows['BTCUSDT'].coverage_start is None
    monkeypatch.setattr(service.store,'write',write)
    await service.flush()
    assert not service.storage_paused and not service.pending
    assert 'publicTrade.BTCUSDT' in service.manager.desired
    assert len(service.store.read('trade','BTCUSDT',2000))==1000


def test_reconnect_request_immediately_invalidates_connection_status():
    from backend.market.subscriptions import SubscriptionManager
    manager=SubscriptionManager(None);manager.connected=True;manager.active={'orderbook.50.BTCUSDT'}
    manager.request_reconnect('corrupt book')
    assert not manager.connected and not manager.active
