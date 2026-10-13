from datetime import datetime,timezone,timedelta
import httpx
import pytest
from backend.bybit_private.normalize import order
from backend.bybit_private.orders import OrderCache
from backend.bybit_private.config import PrivateConfig
from backend.bybit_private.service import AccountService
from backend.bybit_private.rest import CheckError
from test_private_position_ws import account,Socket
from test_bybit_account_data import service

NOW=datetime.now(timezone.utc)


def row(id='order-1',status='New',stamp=1000,**changes):
    r=dict(orderId=id,symbol='ADAUSDT',side='Buy',orderType='Limit',orderStatus=status,
        price='100',qty='10',cumExecQty='0',leavesQty='10',avgPrice='',positionIdx=0,
        createdTime='500',updatedTime=str(stamp),reduceOnly=False,closeOnTrigger=False)
    r.update(changes);return r


def test_fields_and_optional_nulls():
    p=order(row(orderLinkId='child',parentOrderLinkId='parent',triggerPrice='101',
        triggerBy='MarkPrice',triggerDirection=1,takeProfit='110',stopLoss='98',
        tpTriggerBy='LastPrice',slTriggerBy='IndexPrice',tpslMode='Partial',
        reduceOnly=True,closeOnTrigger=True,stopOrderType='StopLoss',timeInForce='GTC',
        rejectReason='EC_NoError',cancelType='UNKNOWN'),NOW)
    assert p.source=='BYBIT_ORDER' and p.order_status=='New' and p.side=='BUY'
    assert p.parent_order_link_id=='parent' and p.order_link_id=='child'
    assert (p.price,p.qty,p.trigger_price,p.take_profit,p.stop_loss)==(100,10,101,110,98)
    assert (p.trigger_by,p.trigger_direction,p.tp_trigger_by,p.sl_trigger_by,p.tpsl_mode)==('MarkPrice',1,'LastPrice','IndexPrice','Partial')
    assert p.reduce_only and p.close_on_trigger and p.avg_price is None and p.position_idx==0
    assert p.stop_order_type=='StopLoss' and p.time_in_force=='GTC'
    blank=order({'orderId':'id','symbol':'ADAUSDT','price':'','reduceOnly':'','updatedTime':''},NOW)
    assert all(getattr(blank,k) is None for k in ['price','qty','reduce_only','updated_time','side','parent_order_link_id'])


@pytest.mark.asyncio
@pytest.mark.parametrize('terminal',['Filled','Cancelled','Rejected'])
async def test_lifecycle_duplicates_stale_and_separation(terminal):
    a=account();await a.refresh()
    async def send(r):await a.stream.apply({'topic':'order.linear','data':[r]})
    await send(row())
    await send(row(status='PartiallyFilled',stamp=2000,cumExecQty='4',leavesQty='6',avgPrice='100'))
    assert len(a.orders.rows)==1 and a.orders.rows['order-1'].cum_exec_qty==4
    final=row(status=terminal,stamp=3000,cumExecQty='10',leavesQty='0',avgPrice='100')
    await send(final);await send(final)
    assert len(a.orders.rows)==1 and a.orders.rows['order-1'].order_status==terminal
    await send(row(stamp=1000))
    assert a.orders.rows['order-1'].order_status==terminal
    if terminal=='Filled':
        await send({**final,'cancelType':'CancelByUser','rejectReason':'EC_OrigClOrdIDDoesNotExist'})
        assert len(a.orders.rows)==1 and a.orders.rows['order-1'].order_status=='Filled'
    assert not a.executions.rows and not a.positions.positions and not a.observer.rows


@pytest.mark.asyncio
async def test_multiple_records_and_bad_item_independent():
    a=account();await a.refresh()
    await a.stream.apply({'topic':'order.linear','data':[row('a'),row('bad',qty='nan'),row('b',side='Sell')]})
    assert set(a.orders.rows)=={'a','b'} and a.orders.rows['b'].side=='SELL'
    assert a.orders.coverage=='PARTIAL'


def test_equal_time_cannot_undo_partial_and_cache_bounded():
    c=OrderCache(capacity=2)
    c.ingest([row(status='PartiallyFilled',cumExecQty='5')],NOW)
    c.ingest([row()],NOW+timedelta(seconds=1))
    assert c.rows['order-1'].order_status=='PartiallyFilled'
    c.ingest([row('closed','Filled'),row('active')],NOW)
    assert len(c.rows)==2 and 'closed' not in c.rows and c.coverage=='CAPACITY_LIMITED'


@pytest.mark.asyncio
async def test_rest_shared_state_missing_not_cancelled_and_failure_preserves():
    a=account();await a.refresh()
    rows=[row()]
    async def fetch():return list(rows)
    a.client.orders=fetch
    await a.orders.reconcile(a,force=True)
    assert len(a.orders.rows)==1 and a.orders.reconciliation_status=='OK'
    rows.clear()
    await a.orders.reconcile(a,force=True)
    p=a.orders.rows['order-1']
    assert p.order_status=='New' and p.observation_status=='NOT_IN_OPEN_SNAPSHOT'
    a.orders.ingest([row()],NOW+timedelta(seconds=1))
    assert a.orders.rows['order-1'].observation_status=='NOT_IN_OPEN_SNAPSHOT'
    assert a.orders.snapshot('LIVE',True,True).active_count==0
    async def fail():raise CheckError('OFFLINE')
    a.client.orders=fail
    await a.orders.reconcile(a,force=True)
    assert a.orders.rows['order-1']==p and a.orders.reconciliation_status=='ERROR'


@pytest.mark.asyncio
async def test_reconnect_exact_topics_and_order_reconciliation():
    a=account();ws=Socket();a.stream.connect=lambda *args,**kwargs:ws
    count=0
    async def fetch():
        nonlocal count
        count+=1;return [row(stamp=count*1000)]
    a.client.orders=fetch
    for _ in range(2):
        ws.responses=[{'op':'auth','success':True},{'op':'subscribe','success':True}]
        with pytest.raises(ConnectionError):await a.stream.session()
    assert count==4 and len(a.orders.rows)==1
    assert [x['args'] for x in ws.sent if x['op']=='subscribe']==[['position.linear','execution.linear','order.linear']]*2


@pytest.mark.asyncio
async def test_fixed_rest_pagination_and_allowlist():
    calls=[]
    def handler(r):
        assert r.method=='GET' and r.url.path=='/v5/order/realtime'
        assert r.url.params['category']=='linear' and r.url.params['settleCoin']=='USDT' and r.url.params['openOnly']=='0'
        calls.append(r)
        return httpx.Response(200,json={'retCode':0,'result':{'list':[row(str(len(calls)))],
            'nextPageCursor':'next' if len(calls)==1 else ''}})
    a=service(handler)
    assert len(await a.client.orders())==2
    for path in ['/v5/order/create','/v5/order/amend','/v5/order/cancel']:
        with pytest.raises(CheckError):await a.client._get(path,{})
    loop=service(lambda r:httpx.Response(200,json={'retCode':0,'result':{'list':[],'nextPageCursor':'same'}}))
    with pytest.raises(CheckError):await loop.client.orders()


@pytest.mark.asyncio
async def test_api_security_filters_and_no_local_writes(tmp_path,monkeypatch):
    from backend.api.app import app
    from backend.market.service import MarketService
    from backend.market.storage import ParquetCandleStore
    from test_decision_api import DecisionRest
    m=MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    a=account();await a.refresh()
    def local():return (m.journal.trades(),m.positions.list(),m.risk.session(),m.risk.profile())
    before=local()
    await a.stream.apply({'topic':'order.linear','data':[row(uid='RAW_UID',apiKey=a.config.api_key,secret=a.config.api_secret,signature='RAW_SIGNATURE')]})
    assert local()==before and not a.executions.rows and not a.observer.rows
    monkeypatch.setattr(app.state,'account',a)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        r=await c.get('/account/orders?symbol=ADAUSDT&status=New&limit=1')
        assert r.status_code==200 and len(r.json()['orders'])==1
        assert not (await c.get('/account/orders?status=Filled')).json()['orders']
        assert (await c.get('/account/orders?limit=201')).status_code==422
    def safe(value):
        if isinstance(value,dict):
            for k,v in value.items():
                assert k.lower().replace('_','') not in {'uid','accountuid','accountid','apikey','secret','apisecret','signature','auth'}
                safe(v)
        elif isinstance(value,list):
            for v in value:safe(v)
        elif isinstance(value,str):
            assert not any(x in value for x in [a.config.api_key,a.config.api_secret,'RAW_UID','RAW_SIGNATURE'])
    safe(r.json())


@pytest.mark.asyncio
@pytest.mark.parametrize('missing',[True,False])
async def test_disabled_unsafe_public_stays_available(missing,monkeypatch):
    from backend.api.app import app
    a=AccountService(PrivateConfig()) if missing else service(lambda r:httpx.Response(200,json={
        'retCode':0,'result':{'readOnly':0,'permissions':{'ContractTrade':['Position']}}}))
    def no_connect(*args,**kwargs):raise AssertionError('Must not connect')
    a.stream.connect=no_connect
    await a.stream.session();await a.orders.reconcile(a,force=True)
    await a.stream.apply({'topic':'order.linear','data':[row()]})
    assert not a.orders.rows
    monkeypatch.setattr(app.state,'account',a)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        assert (await c.get('/account/orders')).json()['status']==('DISABLED' if missing else 'ERROR')
        assert (await c.get('/health')).status_code==200
