from datetime import datetime, timezone
import json
import asyncio
import pytest
from backend.market.historical import download_historical
from backend.market.models import Candle
from backend.market.storage import ParquetCandleStore
from backend.market.subscriptions import SubscriptionManager
from backend.market.service import MarketService


def candle(n):
    return Candle(symbol='BTCUSDT', interval='1', timestamp=n*60000, open=1, high=2, low=0, close=1, volume=1)

class Pages:
    def __init__(self): self.calls=[]
    async def get_klines(self, symbol, interval, limit, end):
        self.calls.append(end)
        return [candle(n) for n in reversed(range(2501)) if n*60000<=end][:limit]

@pytest.mark.asyncio
async def test_pages_and_idempotent_resume(tmp_path):
    client=Pages();store=ParquetCandleStore(tmp_path)
    # Existing newest and oldest data must not prevent interior gap repair.
    store.write([candle(0),candle(2500)])
    args=dict(symbols=['BTCUSDT'],intervals=['1'],start='1970-01-01',end=datetime.fromtimestamp(2500*60,timezone.utc),store=store,client=client)
    await download_historical(**args)
    assert len(client.calls)==3
    assert all(a>b for a,b in zip(client.calls,client.calls[1:]))
    frame=store.read('BTCUSDT','1')
    assert frame.height==2501
    assert frame['timestamp'].is_sorted()
    await download_historical(**args)
    assert store.read('BTCUSDT','1').height==2501

@pytest.mark.asyncio
async def test_empty_and_invalid_ranges(tmp_path):
    class Empty:
        async def get_klines(self,*args,**kwargs):return []
    store=ParquetCandleStore(tmp_path)
    assert await download_historical(['BTCUSDT'],['1'],days=1,store=store,client=Empty())==0
    with pytest.raises(ValueError):
        await download_historical(['BTCUSDT'],['1'],days=0,store=store,client=Empty())

@pytest.mark.asyncio
async def test_partial_page_range_and_nonprogress(tmp_path):
    store=ParquetCandleStore(tmp_path)
    class Stuck:
        async def get_klines(self,*args,**kwargs):return [candle(10)]
    with pytest.raises(RuntimeError):
        await download_historical(['BTCUSDT'],['1'],start='1970-01-01',end=datetime.fromtimestamp(1200,timezone.utc),store=store,client=Stuck())
    client=Pages()
    await download_historical(['BTCUSDT'],['1'],start=datetime.fromtimestamp(2450*60,timezone.utc),end=datetime.fromtimestamp(2500*60,timezone.utc),store=ParquetCandleStore(tmp_path/'range'),client=client)
    assert len(client.calls)==1
    assert ParquetCandleStore(tmp_path/'range').read('BTCUSDT','1').height==51

class Socket:
    def __init__(self): self.sent=[]
    async def send(self,raw):self.sent.append(json.loads(raw))

@pytest.mark.asyncio
async def test_multi_symbol_ack_remove_and_rejection():
    received=[]
    async def handler(m): received.append(m)
    manager=SubscriptionManager(handler);socket=Socket()
    manager.set_topics(['tickers.BTCUSDT','tickers.ETHUSDT','tickers.BTCUSDT'])
    await manager.sync(socket)
    assert len(socket.sent)==1
    assert not manager.active
    await manager.handle({'req_id':socket.sent[-1]['req_id'],'success':True})
    assert len(manager.active)==2
    await manager.sync(socket)
    assert len(socket.sent)==1
    manager.set_topics(['tickers.ETHUSDT'])
    await manager.sync(socket)
    assert socket.sent[-1]['op']=='unsubscribe'
    await manager.handle({'req_id':socket.sent[-1]['req_id'],'success':True})
    assert manager.active=={'tickers.ETHUSDT'}
    await manager.handle({'topic':'tickers.BTCUSDT','data':{}})
    assert not received
    manager.set_topics(['tickers.SOLUSDT'])
    await manager.sync(socket)
    with pytest.raises(RuntimeError):
        await manager.handle({'req_id':socket.sent[-1]['req_id'],'success':False})

@pytest.mark.asyncio
async def test_reconnect_restores_desired_and_cancellation():
    sockets=[]; restored=asyncio.Event()
    class Connection(Socket):
        async def __aenter__(self):sockets.append(self);return self
        async def __aexit__(self,*a):pass
        def __aiter__(self):return self
        async def __anext__(self):
            while not self.sent:await asyncio.sleep(.001)
            if len(sockets)==1:raise OSError('disconnect')
            restored.set()
            await asyncio.Future()
    async def handler(m):pass
    manager=SubscriptionManager(handler,connect=lambda *a,**k:Connection(),retry_delay=.001)
    manager.set_topics(['tickers.BTCUSDT','tickers.ETHUSDT'])
    task=asyncio.create_task(manager.run())
    await asyncio.wait_for(restored.wait(),2)
    task.cancel()
    await asyncio.gather(task,return_exceptions=True)
    assert sockets[0].sent[0]['args']==sockets[1].sent[0]['args']
    assert not manager.connected and not manager.active

@pytest.mark.asyncio
async def test_ticker_delta_preserves_fields(tmp_path):
    service=MarketService(None,ParquetCandleStore(tmp_path))
    await service.on_message({'topic':'tickers.BTCUSDT','type':'snapshot','ts':1000,'data':{'lastPrice':'42','volume24h':'100','price24hPcnt':'.02'}})
    await service.on_message({'topic':'tickers.BTCUSDT','type':'delta','ts':2000,'data':{'bid1Price':'41'}})
    assert service.tickers['BTCUSDT']['last_price']==42
    assert service.tickers['BTCUSDT']['volume_24h']==100
    assert service.tickers['BTCUSDT']['change_24h']==2

@pytest.mark.asyncio
async def test_api_routes_and_validation(tmp_path):
    import httpx
    from backend.api.app import app
    from backend.market.models import Instrument
    class Rest:
        async def get_klines(self,*args,**kwargs):return [candle(1)]
    service=MarketService(Rest(),ParquetCandleStore(tmp_path))
    service.instruments=[Instrument(symbol='BTCUSDT')]
    service.tickers['BTCUSDT']={'symbol':'BTCUSDT','last_price':42}
    app.state.service=service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
        for route in ['/system/status','/realtime/status','/markets/instruments','/markets/tickers','/markets/BTCUSDT/ticker','/markets/BTCUSDT/klines']:
            assert (await client.get(route)).status_code==200
        assert (await client.get('/markets/BTCUSDT/klines?interval=999')).status_code==422
        assert (await client.get('/markets/NOPE/ticker')).status_code==404
        assert (await client.get('/system/status')).json()['storage']['candle_count']==1
