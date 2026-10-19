import asyncio
from datetime import datetime,timezone
import httpx
import pytest
from backend.bybit_private.config import PrivateConfig
from backend.bybit_private.rest import ReadOnlyClient, CheckError
from backend.bybit_private.service import AccountService
from backend.bybit_private.auth import sign_get
from backend.bybit_private.normalize import wallet,positions

NOW=datetime(2026,9,20,tzinfo=timezone.utc)
WALLET={'list':[{'accountType':'UNIFIED','totalEquity':'2100','totalWalletBalance':'2000','totalAvailableBalance':'1800','totalPerpUPL':'100','totalInitialMargin':'200','totalMaintenanceMargin':'20'}]}
def row(side='Buy',idx=1):
    return {'symbol':'ADAUSDT','side':side,'size':'200','avgPrice':'0.4','markPrice':'0.45','positionValue':'90','leverage':'2','liqPrice':'','unrealisedPnl':'10','cumRealisedPnl':'1','takeProfit':'0','stopLoss':'0.3','positionIdx':idx,'tradeMode':0,'updatedTime':'1790000000000'}


def test_wallet_fields_and_blank_values():
    s=wallet(WALLET,'TESTNET',NOW)
    assert (s.total_equity_usd,s.total_wallet_balance_usd,s.total_available_balance_usd,s.total_perp_unrealized_pnl,s.total_initial_margin,s.total_maintenance_margin)==(2100,2000,1800,100,200,20)
    missing=wallet({'list':[{'accountType':'UNIFIED','totalEquity':'','totalPerpUPL':'0'}]},'TESTNET',NOW)
    assert missing.total_equity_usd is None and missing.total_perp_unrealized_pnl==0 and missing.status=='PARTIAL'


@pytest.mark.parametrize('side,idx,expected',[('Buy',1,'LONG'),('Sell',2,'SHORT')])
def test_position_mapping(side,idx,expected):
    p=positions([row(side,idx)],'TESTNET',NOW).positions[0]
    assert p.side==expected and p.size==200 and p.avg_entry_price==.4 and p.mark_price==.45
    assert p.position_idx==idx and p.liquidation_price is None and p.take_profit is None and p.stop_loss==.3
    assert p.trade_mode is None and p.unrealized_pnl==10 and p.source=='BYBIT_READ_ONLY'


def test_empty_positions_and_hedge_separation():
    rows=[dict(row(),size='0',side=''),dict(row(),size='',side=''),row(),row('Sell',2),dict(row(),symbol='BTCUSDC')]
    assert len(positions(rows,'MAINNET',NOW).positions)==2
    with pytest.raises(ValueError):positions([dict(row(),size='')],'MAINNET',NOW)


def service(handler,configured=True):
    c=PrivateConfig('synthetic-key-123456789',bytes(range(32)).hex(),'testnet') if configured else PrivateConfig()
    return AccountService(c,ReadOnlyClient(c,transport=httpx.MockTransport(handler),clock=lambda:1700000000))


@pytest.mark.asyncio
async def test_endpoints_cache_signed_query_and_no_leaks(monkeypatch,caplog):
    from backend.api.app import app
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        assert request.method=='GET'
        query=request.url.query.decode()
        assert request.headers['X-BAPI-SIGN']==sign_get(s.config.api_secret,s.config.api_key,1700000000000,query=query)
        if request.url.path=='/v5/user/query-api':result={'readOnly':1,'permissions':{'ContractTrade':['Position']}}
        elif request.url.path=='/v5/account/wallet-balance':
            assert query=='accountType=UNIFIED';result=WALLET
        else:
            assert request.url.params['settleCoin']=='USDT' and request.url.params['category']=='linear'
            result={'list':[dict(row(),secret=s.config.api_secret,apiKey=s.config.api_key)],'nextPageCursor':''}
        return httpx.Response(200,json={'retCode':0,'result':result})
    s=service(handler);monkeypatch.setattr(app.state,'account',s)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1') as c:
        a,b=await asyncio.gather(c.get('/account/summary'),c.get('/account/positions'))
        assert a.status_code==b.status_code==200 and a.json()['total_equity_usd']==2100
        assert b.json()['positions'][0]['side']=='LONG'
        await c.get('/account/summary');assert len(calls)==3
        for private in [s.config.api_secret,s.config.api_key]:assert private not in a.text+b.text+caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,state',[('missing','DISABLED'),('unsafe','UNSAFE_PERMISSIONS'),('invalid','INVALID_CREDENTIALS')])
async def test_auth_failure_prevents_account_data_calls(kind,state):
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200,json={'retCode':10003} if kind=='invalid' else {'retCode':0,'result':{'readOnly':0,'permissions':{'ContractTrade':['Position']}}})
    s=service(handler,configured=kind!='missing');await s.refresh()
    assert s.summary.status==s.positions.status==state
    assert calls==([] if kind=='missing' else ['/v5/user/query-api'])
    assert not s.positions.positions and s.summary.total_equity_usd is None


@pytest.mark.asyncio
async def test_permission_error_sanitized_and_other_endpoint_available():
    def handler(request):
        if request.url.path.endswith('query-api'):return httpx.Response(200,json={'retCode':0,'result':{'readOnly':1,'permissions':{'ContractTrade':['Position']}}})
        if request.url.path.endswith('wallet-balance'):return httpx.Response(200,json={'retCode':10005,'retMsg':'Permission denied '+s.config.api_secret})
        return httpx.Response(200,json={'retCode':0,'result':{'list':[]}})
    s=service(handler);await s.refresh()
    assert s.summary.status=='MISSING_PERMISSIONS' and s.summary.error_code=='10005'
    assert s.config.api_secret not in s.summary.model_dump_json()
    assert s.positions.status=='LIVE'


@pytest.mark.asyncio
async def test_pagination_and_endpoint_allowlist():
    def handler(request):
        page=2 if request.url.params.get('cursor') else 1
        return httpx.Response(200,json={'retCode':0,'result':{'list':[row('Buy' if page==1 else 'Sell',page)],'nextPageCursor':'next+/=' if page==1 else ''}})
    s=service(handler)
    assert len(await s.client.positions())==2
    with pytest.raises(CheckError):await s.client._get('/v5/order/create',{})
    assert {n for n in dir(ReadOnlyClient) if not n.startswith('_') and callable(getattr(ReadOnlyClient,n))}=={'query_api','wallet_balance','positions','executions','orders'}


@pytest.mark.asyncio
async def test_pagination_loop_never_returns_partial_empty_success():
    s=service(lambda r:httpx.Response(200,json={'retCode':0,'result':{'list':[],'nextPageCursor':'same'}}))
    with pytest.raises(CheckError,match='Private account check failed'):await s.client.positions()


@pytest.mark.asyncio
async def test_missing_credentials_endpoints_are_disabled(monkeypatch):
    from backend.api.app import app
    s=AccountService(PrivateConfig());monkeypatch.setattr(app.state,'account',s)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1') as c:
        for path in ['/account/summary','/account/positions']:
            r=await c.get(path);assert r.status_code==200 and r.json()['status']=='DISABLED'
        assert (await c.get('/health')).status_code==200


@pytest.mark.asyncio
async def test_auth_lost_during_wallet_stops_positions_read():
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        data={'retCode':0,'result':{'readOnly':1,'permissions':{'ContractTrade':['Position']}}} if request.url.path.endswith('query-api') else {'retCode':10003,'retMsg':'Key invalid'}
        return httpx.Response(200,json=data)
    s=service(handler);await s.refresh()
    assert s.status.status==s.summary.status==s.positions.status=='INVALID_CREDENTIALS'
    assert calls==['/v5/user/query-api','/v5/account/wallet-balance']
