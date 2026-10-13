import asyncio
import time
import httpx
import pytest
from backend.api.app import app
from backend.indicators import calculate_batch
from backend.indicators.service import IndicatorCache
from backend.market.models import Candle, Instrument
from backend.market.service import MarketService
from backend.market.storage import ParquetCandleStore


def rows(count=220):
    return [Candle(symbol='BTCUSDT', interval='15', timestamp=i*900000,
                   open=i+1,high=i+2,low=i,close=i+1,volume=10) for i in range(count)]

class Rest:
    def __init__(self):self.calls=0;self.data=rows()
    async def get_klines(self,*args,**kwargs):
        self.calls+=1
        return self.data

@pytest.mark.asyncio
async def test_cache_seed_once_and_live_revisions():
    rest=Rest();cache=IndicatorCache(rest)
    initial=await cache.get('BTCUSDT','15')
    for _ in range(3):assert await cache.get('BTCUSDT','15')==initial
    assert rest.calls==1
    revised=rest.data[-1].model_copy(update={'close':220.5,'volume':42,'confirmed':False})
    cache.push(revised)
    assert (await cache.get('BTCUSDT','15'))[-1]==calculate_batch(rest.data[:-1]+[revised])[-1]
    assert rest.calls==1
    cache.push(rows(221)[-1])
    assert len(await cache.get('BTCUSDT','15'))==221
    assert rest.calls==1

@pytest.mark.asyncio
async def test_events_during_seed_are_not_lost_or_replaced_by_stale_argument():
    entered=asyncio.Event();release=asyncio.Event()
    class Slow(Rest):
        async def get_klines(self,*a,**kw):
            entered.set();await release.wait();return self.data
    rest=Slow();cache=IndicatorCache(rest)
    task=asyncio.create_task(cache.get('BTCUSDT','15',latest_live=rest.data[-1].model_dump(mode='json')))
    await entered.wait()
    revised=rest.data[-1].model_copy(update={'close':220.5,'volume':300,'confirmed':False})
    cache.push(revised)
    release.set()
    result=await task
    assert result[-1]==calculate_batch(rest.data[:-1]+[revised])[-1]

@pytest.mark.asyncio
async def test_gap_invalidates_then_rest_repairs_and_eviction():
    rest=Rest();cache=IndicatorCache(rest,capacity=1)
    await cache.get('BTCUSDT','15')
    cache.push(rows(223)[-1])
    assert cache.latest('BTCUSDT','15') is None
    rest.data=rows(223)
    assert len(await cache.get('BTCUSDT','15'))==223
    rest.data=[c.model_copy(update={'symbol':'ETHUSDT'}) for c in rest.data]
    await cache.get('ETHUSDT','15')
    assert cache.latest('BTCUSDT','15') is None
    assert len(cache.entries)==1

@pytest.mark.asyncio
async def test_indicator_api_latest_history_nulls_and_errors(tmp_path):
    rest=Rest();service=MarketService(rest,ParquetCandleStore(tmp_path))
    service.instruments=[Instrument(symbol='BTCUSDT')]
    app.state.service=service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
        response=await client.get('/markets/btcusdt/indicators?interval=15')
        assert response.status_code==200
        result=response.json()
        assert result['trend']['ema_200']==pytest.approx(120.5)
        assert set(['trend','momentum','volatility','volume']).issubset(result)
        history=(await client.get('/markets/BTCUSDT/indicators?interval=15&limit=10')).json()
        assert len(history)==10 and history[-1]==result
        assert (await client.get('/markets/BTCUSDT/indicators?limit=1001')).status_code==422
        assert (await client.get('/markets/BTCUSDT/indicators?interval=2')).status_code==422
        assert (await client.get('/markets/NOPE/indicators')).status_code==404
        service.indicators=IndicatorCache(rest)
        rest.data=rows(1)
        small=(await client.get('/markets/BTCUSDT/indicators')).json()
        assert small['momentum']['rsi'] is None
        service.indicators=IndicatorCache(rest)
        rest.data=[]
        assert (await client.get('/markets/BTCUSDT/indicators')).status_code==502

@pytest.mark.asyncio
async def test_market_kline_updates_shared_indicator_cache(tmp_path):
    rest=Rest();service=MarketService(rest,ParquetCandleStore(tmp_path))
    await service.indicators.get('BTCUSDT','15')
    c=rest.data[-1]
    await service.on_message({'topic':'kline.15.BTCUSDT','data':[{
        'start':int(c.timestamp.timestamp()*1000),'open':220,'high':221,'low':219,
        'close':220.5,'volume':20,'confirm':False}]})
    latest=service.indicators.latest('BTCUSDT','15')
    assert latest['close']==220.5 and latest['confirmed'] is False
    assert rest.calls==1
