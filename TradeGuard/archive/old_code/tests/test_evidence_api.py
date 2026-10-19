from datetime import datetime,timedelta,timezone
import httpx
import pytest
from backend.api.app import app
from backend.market.models import Instrument,Candle
from backend.market.service import MarketService
from backend.market.storage import ParquetCandleStore


class PublicRest:
    async def request(self,path,params):
        stamp=int(datetime.now(timezone.utc).timestamp())//300*300
        rows=[]
        for i in range(30):
            ts=(stamp-i*300)*1000
            if path.endswith('open-interest'):r={'timestamp':str(ts),'openInterest':str(1000-i)}
            elif path.endswith('account-ratio'):r={'timestamp':str(ts),'buyRatio':'.6','sellRatio':'.4'}
            else:r={'fundingRateTimestamp':str(ts),'fundingRate':'.0001'}
            rows.append(r)
        return {'list':rows}
    async def get_klines(self,symbol,interval,**kwargs):return []


@pytest.mark.asyncio
async def test_all_evidence_routes_typed_quality_and_validation(tmp_path):
    service=MarketService(PublicRest(),ParquetCandleStore(tmp_path))
    service.instruments=[Instrument(symbol='BTCUSDT')];app.state.service=service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        for path in ['orderflow','order-flow','derivatives','trades','cvd','open-interest','funding','long-short','liquidations','orderbook','volume-profile?method=trade_based']:
            r=await c.get('/markets/BTCUSDT/'+path)
            assert r.status_code==200,(path,r.text)
        flow=(await c.get('/markets/BTCUSDT/order-flow?window=1s')).json()
        assert flow['bucket'] is None and flow['data_continuity']=='INITIALIZING'
        d=(await c.get('/markets/BTCUSDT/derivatives')).json()
        assert d['oi']['value']==1000 and d['long_short_ratio']==pytest.approx(1.5)
        assert d['data_quality']['oi']=='LIVE'
        assert (await c.get('/markets/BTCUSDT/derivatives?interval=1')).status_code==422
        assert (await c.get('/markets/BTCUSDT/order-flow?window=2s')).status_code==422
        assert (await c.get('/markets/BTCUSDT/volume-profile?method=trade_based&profile=visible')).status_code==422
        assert (await c.get('/markets/UNKNOWN/orderbook')).status_code==404
