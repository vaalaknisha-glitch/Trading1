from datetime import datetime,timedelta,timezone
from math import sin
import httpx
import pytest
from backend.api.app import app
from backend.market.service import MarketService
from backend.market.storage import ParquetCandleStore
from backend.market.models import Candle,Instrument


class DecisionRest:
    async def get_klines(self,symbol,interval,**kwargs):
        minutes=1440 if interval=='D' else int(interval)
        end=int(datetime.now(timezone.utc).timestamp())//(minutes*60)*(minutes*60)
        return [Candle(symbol=symbol,interval=interval,timestamp=datetime.fromtimestamp(end-(240-i)*minutes*60,timezone.utc),open=100+i*.1+sin(i/4),high=102+i*.1+sin(i/4),low=99+i*.1+sin(i/4),close=101+i*.1+sin(i/4),volume=100,confirmed=True) for i in range(240)]
    async def request(self,*args,**kwargs):return {'list':[]}


@pytest.mark.asyncio
async def test_decision_routes_missing_flow_are_honest_and_cached(tmp_path):
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path));market.instruments=[Instrument(symbol='BTCUSDT')];app.state.service=market
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
        response=await client.get('/markets/BTCUSDT/decision');assert response.status_code==200,response.text
        value=response.json()
        assert value['entry_score'] is None and value['opportunity_state']=='NO_ENTRY'
        assert value['data_quality']['state']!='COMPLETE' and 'order_flow' in value['data_quality']['disabled']
        assert value['evidence_against'] and value['waiting_for']
        repeated=(await client.get('/markets/BTCUSDT/decision')).json()
        assert repeated==value
        patterns=await client.get('/markets/BTCUSDT/patterns');assert patterns.status_code==200
        assert patterns.json()==value['detected_patterns']
        assert (await client.get('/markets/BTCUSDT/decision?entry_interval=2')).status_code==422
        assert (await client.get('/markets/UNKNOWN/decision')).status_code==404


@pytest.mark.asyncio
async def test_missing_candle_history_returns_explicit_unavailable(tmp_path):
    class Empty(DecisionRest):
        async def get_klines(self,*args,**kwargs):return []
    market=MarketService(Empty(),ParquetCandleStore(tmp_path));market.instruments=[Instrument(symbol='BTCUSDT')];app.state.service=market
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
        result=await client.get('/markets/BTCUSDT/decision')
        assert result.status_code==503 and 'unavailable' in result.json()['detail']
