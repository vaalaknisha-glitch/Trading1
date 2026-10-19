import json
from datetime import datetime, timezone, timedelta

import httpx
import pytest
from backend.bybit_private.config import PrivateConfig
from backend.bybit_private.service import AccountService
from backend.bybit_private.rest import CheckError
from backend.bybit_private.executions import ExecutionCache
from backend.bybit_private.normalize import execution
from test_private_position_ws import account, Socket
from test_bybit_account_data import service

NOW=datetime.now(timezone.utc)


def row(id='fill-1', **changes):
    result=dict(execId=id,orderId='same-order',orderLinkId='',symbol='ADAUSDT',side='Buy',
        execPrice='100.5',execQty='2',execFee='-.01',feeCurrency='USDT',isMaker=True,
        execValue='201',execType='Trade',execTime=str(int(NOW.timestamp()*1000)),closedSize='0',seq=10)
    result.update(changes)
    return result


@pytest.mark.parametrize('side,expected,maker',[('Buy','BUY',True),('Sell','SELL',False)])
def test_normalization(side,expected,maker):
    p=execution(row(side=side,isMaker=maker),NOW)
    assert p.side==expected and p.is_maker is maker and p.exec_fee==-.01
    assert p.exec_price==100.5 and p.exec_qty==2 and p.exec_value==201
    assert p.fee_currency=='USDT' and p.closed_size==0 and p.seq==10
    assert p.source=='BYBIT_EXECUTION' and p.order_link_id is None and p.received_at==NOW


def test_missing_fields_are_null_not_zero():
    p=execution({'execId':'id','symbol':'ADAUSDT','execFee':'','isMaker':'','execTime':''},NOW)
    assert all(getattr(p,k) is None for k in ['side','exec_price','exec_qty','exec_fee','is_maker','exec_time','seq','closed_size','order_id'])


@pytest.mark.asyncio
async def test_every_ws_item_partial_fills_same_order_dedup_and_seq():
    a=account();await a.refresh()
    records=[row('a'),row('b',seq=900),row('c',symbol='BTCUSDT',seq=900)]
    msg={'topic':'execution.linear','data':records}
    await a.stream.apply(msg);await a.stream.apply(msg)
    assert len(a.executions.rows)==3 and a.executions.duplicates==3
    assert {e.order_id for e in a.executions.rows.values()}=={'same-order'}
    assert not a.positions.positions and not a.observer.rows


def test_bounded_cache_invalid_row_does_not_discard_other_fills():
    cache=ExecutionCache(capacity=2)
    assert not cache.ingest([row('a'),row('bad',execQty='nan'),row('b'),row('c')],NOW)
    assert len(cache.rows)==2 and cache.coverage=='GAPPED' and 'bad' not in cache.rows
    assert len(cache.snapshot('LIVE',True,True).executions)==2


@pytest.mark.asyncio
async def test_rest_and_ws_shared_cache_and_recovery_after_gap():
    a=account();await a.refresh()
    await a.stream.apply({'topic':'execution.linear','data':[row('seen')]})
    calls=[]
    async def fetch(start,end):
        calls.append((start,end))
        return [row('seen'),row('missed')]
    a.client.executions=fetch
    await a.executions.reconcile(a,force=True)
    assert set(a.executions.rows)=={'seen','missed'} and a.executions.duplicates==1
    assert a.executions.reconciliation_status=='OK'
    assert calls[0][1]-calls[0][0]<=900000
    await a.executions.reconcile(a)
    assert len(calls)==1  # Never fetch full history on each UI/account refresh.
    await a.executions.reconcile(a,force=True)
    assert len(a.executions.rows)==2 and calls[1][1]-calls[1][0]<31000
    a.executions.last_reconciliation=NOW-timedelta(hours=1)
    await a.executions.reconcile(a,force=True)
    assert a.executions.coverage=='GAPPED' and calls[-1][1]-calls[-1][0]<=900000


@pytest.mark.asyncio
async def test_empty_rest_no_fabrication_failure_preserves_cache():
    a=account();await a.refresh()
    async def empty(*args):return []
    a.client.executions=empty
    await a.executions.reconcile(a,force=True)
    assert not a.executions.rows and a.executions.reconciliation_status=='OK'
    a.executions.ingest([row()],NOW)
    last=a.executions.last_reconciliation
    async def fail(*args):raise CheckError('HTTP_500','raw private error')
    a.client.executions=fail
    await a.executions.reconcile(a,force=True)
    assert len(a.executions.rows)==1 and a.executions.last_reconciliation==last
    assert a.executions.reconciliation_status=='ERROR'


@pytest.mark.asyncio
async def test_fixed_get_paginated_signed_window_and_loop_guard():
    calls=[]
    def handler(request):
        calls.append(request)
        assert request.method=='GET' and request.url.path=='/v5/execution/list'
        assert request.url.params['category']=='linear' and request.url.params['settleCoin']=='USDT'
        assert request.url.params['startTime']=='1000' and request.url.params['endTime']=='2000'
        assert request.headers.get('X-BAPI-SIGN')
        page=2 if request.url.params.get('cursor') else 1
        return httpx.Response(200,json={'retCode':0,'result':{'list':[row(str(page))],
            'nextPageCursor':'next' if page==1 else ''}})
    a=service(handler)
    rows=await a.client.executions(1000,2000)
    assert [r['execId'] for r in rows]==['1','2'] and len(calls)==2
    with pytest.raises(CheckError):await a.client.executions(0,900001)
    loop=service(lambda r:httpx.Response(200,json={'retCode':0,'result':{'list':[],'nextPageCursor':'repeat'}}))
    with pytest.raises(CheckError):await loop.client.executions(1000,2000)


@pytest.mark.asyncio
async def test_session_reconnect_uses_both_only_and_recovers_missed_execution():
    a=account();ws=Socket();a.stream.connect=lambda *args,**kwargs:ws
    fills=[row('first')]
    calls=[]
    async def fetch(*args):calls.append(True);return list(fills)
    a.client.executions=fetch
    with pytest.raises(ConnectionError):await a.stream.session()
    fills.append(row('during-gap'))
    ws.responses=[{'op':'auth','success':True},{'op':'subscribe','success':True}]
    with pytest.raises(ConnectionError):await a.stream.session()
    assert len(calls)==4 and set(a.executions.rows)=={'first','during-gap'}
    assert [m['args'] for m in ws.sent if m['op']=='subscribe']==[['position.linear','execution.linear','order.linear']]*2
    assert {m['op'] for m in ws.sent}=={'auth','subscribe'}


@pytest.mark.asyncio
async def test_api_security_limits_and_no_local_mutations(tmp_path,monkeypatch):
    from backend.api.app import app
    from backend.market.service import MarketService
    from backend.market.storage import ParquetCandleStore
    from test_decision_api import DecisionRest
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    a=account();await a.refresh()
    def local():return (market.journal.trades(),market.positions.list(),market.risk.profile(),market.risk.session())
    before=local()
    await a.stream.apply({'topic':'execution.linear','data':[row(uid='SENSITIVE_UID',apiKey=a.config.api_key,
        secret=a.config.api_secret,signature='PRIVATE_SIGNATURE')]})
    assert local()==before and not a.observer.rows and not a.positions.positions
    monkeypatch.setattr(app.state,'account',a)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        r=await c.get('/account/executions?symbol=ADAUSDT&limit=1')
        assert r.status_code==200 and len(r.json()['executions'])==1
        assert not (await c.get('/account/executions?symbol=BTCUSDT')).json()['executions']
        assert (await c.get('/account/executions?limit=201')).status_code==422
        assert (await c.get('/health')).status_code==200
    def safe(value):
        if isinstance(value,dict):
            for key,child in value.items():
                assert key.lower().replace('_','') not in {'uid','accountuid','accountid','apikey','apisecret','secret','signature','auth'}
                safe(child)
        elif isinstance(value,list):
            for child in value:safe(child)
        elif isinstance(value,str):
            assert not any(s in value for s in [a.config.api_key,a.config.api_secret,'SENSITIVE_UID','PRIVATE_SIGNATURE'])
    safe(r.json())


@pytest.mark.asyncio
@pytest.mark.parametrize('missing',[True,False])
async def test_missing_or_unsafe_no_execution_sync(missing,monkeypatch):
    from backend.api.app import app
    a=AccountService(PrivateConfig()) if missing else service(lambda r:httpx.Response(200,json={
        'retCode':0,'result':{'readOnly':0,'permissions':{'ContractTrade':['Position']}}}))
    def connect(*args,**kwargs):raise AssertionError('Unsafe private connect')
    a.stream.connect=connect
    await a.stream.session()
    await a.stream.apply({'topic':'execution.linear','data':[row()]})
    await a.executions.reconcile(a,force=True)
    assert not a.executions.rows
    monkeypatch.setattr(app.state,'account',a)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        r=await c.get('/account/executions')
        assert r.json()['status']==('DISABLED' if missing else 'ERROR')
        assert (await c.get('/health')).status_code==200
