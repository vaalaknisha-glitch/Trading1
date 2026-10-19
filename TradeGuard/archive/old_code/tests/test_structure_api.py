import asyncio
from datetime import datetime,timedelta,timezone
import httpx
import pytest
from backend.api.app import app
from backend.market.models import Candle,Instrument
from backend.market.service import MarketService
from backend.market.storage import ParquetCandleStore
from backend.structure import StructureEngine,StructureConfig
from backend.structure.service import StructureService


def rows(n=100):
    start=datetime(2026,1,1,tzinfo=timezone.utc)
    return [Candle(symbol='BTCUSDT',interval='15',timestamp=start+timedelta(minutes=15*i),open=10+i%5,high=11+i%5,low=9+i%5,close=10+i%5,volume=10) for i in range(n)]

class Rest:
    def __init__(self):self.data=rows();self.calls=[]
    async def get_klines(self,symbol,interval,**kwargs):
        self.calls.append((symbol,interval,kwargs))
        if interval=='D':return []
        start=kwargs.get('start',0) or 0;end=kwargs.get('end',float('inf')) or float('inf')
        return [c for c in self.data if start<=c.timestamp.timestamp()*1000<=end][-kwargs.get('limit',1000):]

@pytest.mark.asyncio
async def test_api_structure_events_profile_and_market_state(tmp_path):
    rest=Rest();service=MarketService(rest,ParquetCandleStore(tmp_path))
    service.instruments=[Instrument(symbol='BTCUSDT')];app.state.service=service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
        for path in ['structure','structure/events','volume-profile','market-state']:
            response=await client.get(f'/markets/BTCUSDT/{path}?interval=15')
            assert response.status_code==200,response.text
        state=(await client.get('/markets/BTCUSDT/market-state')).json()
        assert state['structure']['status']=='CONFIRMED'
        events=(await client.get('/markets/BTCUSDT/structure/events?limit=5')).json()
        assert len(events)<=5 and all(e['confirmed'] for e in events)
        assert [e['confirmation_timestamp'] for e in events]==sorted(e['confirmation_timestamp'] for e in events)
        assert (await client.get('/markets/BTCUSDT/volume-profile?profile=visible')).status_code==422
        assert (await client.get('/markets/BTCUSDT/volume-profile?bins=201')).status_code==422
        assert (await client.get('/markets/BTCUSDT/structure?interval=2')).status_code==422
        assert (await client.get('/markets/NOPE/structure')).status_code==404
        assert (await client.get('/markets/BTCUSDT/structure/events?limit=1001')).status_code==422
        visible=await client.get('/markets/BTCUSDT/volume-profile',params={'profile':'visible','start':rest.data[-3].timestamp.isoformat(),'end':rest.data[-1].timestamp.isoformat(),'bins':8})
        assert visible.status_code==200 and visible.json()['total_volume']==30

@pytest.mark.asyncio
async def test_service_gap_repair_preserves_confirmed_events():
    rest=Rest();service=StructureService(rest)
    engine=await service.get('BTCUSDT','15');before=list(engine.events)
    rest.data=rows(104)
    service.push(rest.data[-1])
    assert service.latest('BTCUSDT','15') is None
    updated=await service.get('BTCUSDT','15')
    assert updated is engine and list(engine.events)[:len(before)]==before
    replay=StructureEngine()
    for c in rest.data:replay.update(c)
    assert list(engine.events)==list(replay.events)

@pytest.mark.asyncio
async def test_service_provisional_does_not_confirm_from_next_timestamp():
    rest=Rest();service=StructureService(rest)
    engine=await service.get('BTCUSDT','15')
    additional=rows(102)
    service.push(additional[-2].model_copy(update={'confirmed':False}))
    before=list(engine.events)
    service.push(additional[-1].model_copy(update={'confirmed':False}))
    assert list(engine.events)==before and service.entries[('BTCUSDT','15')].dirty
    rest.data=additional
    repaired=await service.get('BTCUSDT','15')
    assert repaired._confirmed.timestamp==additional[-1].timestamp

@pytest.mark.asyncio
async def test_service_keeps_events_on_confirmed_correction():
    rest=Rest();service=StructureService(rest,refresh_seconds=0)
    engine=await service.get('BTCUSDT','15');events=list(engine.events)
    rest.data[-1]=rest.data[-1].model_copy(update={'volume':99})
    with pytest.raises(ValueError,match='corrected'):
        await service.get('BTCUSDT','15')
    assert list(engine.events)==events

@pytest.mark.asyncio
async def test_seed_pending_event_retained_without_repainting():
    entered=asyncio.Event();release=asyncio.Event()
    class Slow(Rest):
        async def get_klines(self,*args,**kwargs):
            if args[1]!='D':entered.set();await release.wait()
            return await super().get_klines(*args,**kwargs)
    rest=Slow();service=StructureService(rest)
    task=asyncio.create_task(service.get('BTCUSDT','15'))
    await entered.wait()
    next_c=rows(101)[-1]
    service.push(next_c.model_copy(update={'confirmed':False}))
    service.push(next_c)
    release.set();engine=await task
    assert engine._confirmed.timestamp==next_c.timestamp
    expected=StructureEngine()
    for c in rows(101):expected.update(c)
    assert list(engine.events)==list(expected.events)
