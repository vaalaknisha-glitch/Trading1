import httpx,pytest
from backend.api.app import app
from backend.market.service import MarketService
from backend.market.storage import ParquetCandleStore
from backend.market.models import Instrument
from test_decision_api import DecisionRest
from test_patterns import frame as market_frame

@pytest.mark.asyncio
async def test_phase6_end_to_end_local_workflow(tmp_path):
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path));market.instruments=[Instrument(symbol='BTCUSDT')];app.state.service=market
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        profile=(await c.get('/risk/profile')).json();assert profile['account_equity'] is None
        profile['account_equity']=2000;assert (await c.put('/risk/profile',json=profile)).status_code==200
        plan={'symbol':'BTCUSDT','direction':'LONG','planned_entry':100,'stop_loss':98,'target_1':110,'risk_pct':.5,'thesis':'Test local plan'}
        review=await c.post('/risk/check-trade',json=plan);assert review.status_code==200,review.text
        assert review.json()['sizing']['risk_amount']==10 and review.json()['state']=='WAIT'
        saved=await c.post('/journal/trades',json=plan);assert saved.status_code==200,saved.text
        saved=saved.json();assert saved['state']=='DRAFT' and saved['thesis']==plan['thesis']
        opened=await c.post('/positions/simulate',json={'trade_plan_id':saved['id']});assert opened.status_code==200,opened.text
        opened=opened.json();assert opened['simulated'] and opened['quantity']==5
        decision=await c.get(f"/positions/{opened['id']}/decision?full_exit=true");assert decision.status_code==200,decision.text
        assert decision.json()['early_exit_risk']=='UNAVAILABLE' and decision.json()['exit_score'] is None
        request={'price':104,'fraction':.5,'reason':'test partial','expected_version':0,'request_id':'unique-partial'}
        result=await c.post(f"/positions/{opened['id']}/record-exit",json=request);assert result.status_code==200,result.text
        again=await c.post(f"/positions/{opened['id']}/record-exit",json=request);assert again.json()==result.json()
        request.update(fraction=1,expected_version=1,request_id='unique-final')
        assert (await c.post(f"/positions/{opened['id']}/record-exit",json=request)).status_code==200
        trades=(await c.get('/journal/trades')).json();assert trades[0]['pnl']==20 and trades[0]['r_result']==2
        assert (await c.get('/risk/session')).json()['trades_today']==0
        assert (await c.get('/positions/missing/decision')).status_code==404
        assert (await c.post('/positions/simulate',json={'trade_plan_id':saved['id']})).status_code==422
        invalid=await c.post('/risk/check-trade',json={**plan,'stop_loss':101});assert invalid.json()['state']=='BLOCKED'
    restored=MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    assert restored.risk.profile().account_equity==2000 and restored.journal.trades()[0].pnl==20

@pytest.mark.asyncio
async def test_unavailable_market_does_not_break_risk_calculation(tmp_path):
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path));market.instruments=[Instrument(symbol='BTCUSDT')];app.state.service=market
    async def unavailable(*args,**kwargs):raise ValueError('offline')
    market.patterns.get=unavailable
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        p=(await c.get('/risk/profile')).json();p['account_equity']=2000;await c.put('/risk/profile',json=p)
        r=await c.post('/risk/check-trade',json={'symbol':'BTCUSDT','direction':'LONG','planned_entry':100,'stop_loss':98,'target_1':110,'thesis':'offline context'})
        assert r.status_code==200 and r.json()['sizing']['risk_amount']==10 and r.json()['state']=='WAIT'
        assert r.json()['data_quality']=='UNAVAILABLE'


@pytest.mark.asyncio
async def test_draft_review_ready_active_closed_same_plan_id(tmp_path,market_frame):
    from test_phase6 import decision
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path));market.instruments=[Instrument(symbol='BTCUSDT')];app.state.service=market
    market.risk.set_profile(market.risk.profile().model_copy(update={'account_equity':2000}))
    current=None
    async def snapshot(*args):return current
    market.patterns.get=snapshot
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        data={'symbol':'BTCUSDT','direction':'LONG','planned_entry':101,'stop_loss':98,'target_1':110,'thesis':'Lifecycle validation'}
        p=(await c.post('/journal/trades',json=data)).json();assert p['state']=='DRAFT'
        current=decision(market_frame,92,80).model_copy(update={'direction':'BULLISH','geometry':{'price':101,'extension_atr':.5,'reward_risk':3}})
        updated=await c.post(f"/journal/plans/{p['id']}/review");assert updated.status_code==200,updated.text
        assert updated.json()['state']=='READY' and updated.json()['id']==p['id'] and updated.json()['created_at']==p['created_at']
        assert len((await c.get('/journal/plans')).json())==1
        opened=(await c.post('/positions/manual',json={'trade_plan_id':p['id'],'actual_entry':100.5,'quantity':4})).json()
        assert opened['state']=='ACTIVE' and not opened['simulated']
        assert (await c.post(f"/journal/plans/{p['id']}/review")).status_code==409
        request={'price':103,'fraction':1,'reason':'manual completion','request_id':'lifecycle-final','expected_version':0}
        closed=(await c.post(f"/positions/{opened['id']}/record-exit",json=request)).json()
        assert closed['state']=='CLOSED' and closed['realized_R']==1
        assert (await c.get('/journal/plans')).json()[0]['state']=='CLOSED'
        assert (await c.get('/risk/session')).json()['trades_today']==1
