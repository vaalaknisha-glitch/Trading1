import asyncio
import hashlib
import hmac
import json
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

import httpx
import pytest
from backend.bybit_private.auth import private_auth
from backend.bybit_private.config import PrivateConfig
from backend.bybit_private.models import AccountPositions
from backend.bybit_private.service import AccountService
from backend.bybit_private.websocket import PrivatePositionStream
from test_bybit_account_data import service, WALLET


def account():
    def handler(request):
        if request.url.path.endswith('query-api'):
            result={'readOnly':1,'permissions':{'ContractTrade':['Position']}}
        elif request.url.path.endswith('wallet-balance'):result=WALLET
        else:result={'list':[]}
        return httpx.Response(200,json={'retCode':0,'result':result})
    return service(handler)


def message(side='Buy',idx=0,seq=10,stamp=None,**changes):
    row=dict(symbol='ADAUSDT',category='linear',positionIdx=idx,side=side,size='5',
        entryPrice='100',markPrice='102',seq=seq,
        updatedTime=str(stamp or int(datetime.now(timezone.utc).timestamp()*1000)+1000))
    row.update(changes)
    return {'topic':'position.linear','data':[row]}


class Socket:
    def __init__(self, auth=True):
        self.sent=[]
        self.responses=[{'op':'auth','success':auth},{'op':'subscribe','success':True}]
        self.closed=False
    async def __aenter__(self):return self
    async def __aexit__(self,*args):self.closed=True
    async def send(self,value):self.sent.append(json.loads(value))
    async def recv(self):
        if self.responses:return json.dumps(self.responses.pop(0))
        raise ConnectionError('synthetic disconnect')
    async def close(self):self.closed=True


def test_auth_signature_and_environment():
    c=PrivateConfig('synthetic-key','synthetic-secret','testnet')
    payload=private_auth(c,1700000010000)
    expected=hmac.new(c.api_secret.encode(),b'GET/realtime1700000010000',hashlib.sha256).hexdigest()
    assert payload=={'op':'auth','args':[c.api_key,1700000010000,expected]}
    assert c.api_secret not in json.dumps(payload)
    a=AccountService(c)
    assert a.stream.url=='wss://stream-testnet.bybit.com/v5/private'
    a.config=PrivateConfig('k','s','mainnet')
    assert a.stream.url=='wss://stream.bybit.com/v5/private'


@pytest.mark.asyncio
@pytest.mark.parametrize('side,idx,direction',[('Buy',0,'LONG'),('Sell',0,'SHORT'),('Buy',1,'LONG'),('Sell',2,'SHORT')])
async def test_update_identity_dedup_size_and_excursion(side,idx,direction):
    a=account();await a.refresh()
    m=message(side,idx)
    await a.stream.apply(m)
    p,o=next(iter(a.observer.rows.values()))
    assert p.side==direction and p.avg_entry_price==100 and p.seq==10
    await a.stream.apply(m)
    assert len(a.observer.rows)==1 and next(iter(a.observer.rows.values()))[1].samples==1
    later=int(m['data'][0]['updatedTime'])+1
    await a.stream.apply(message(side,idx,seq=100,stamp=later,size='3',entryPrice='100.000',markPrice='101'))
    p,new=next(iter(a.observer.rows.values()))
    assert p.size==3 and new.first_observed_at==o.first_observed_at
    assert new.mfe_absolute>=o.mfe_absolute and new.mae_absolute>=o.mae_absolute
    assert new.samples==2 and a.positions.positions[0]==p
    await a.stream.apply(message(side,idx,seq=99,stamp=later-1,size='9'))
    assert a.positions.positions[0].size==3


@pytest.mark.asyncio
async def test_hedge_close_tombstone_and_unrelated_topics():
    a=account();await a.refresh()
    m=message(idx=1);ts=int(m['data'][0]['updatedTime'])
    await a.stream.apply(m)
    await a.stream.apply(message('Sell',2,stamp=ts))
    assert len(a.observer.rows)==2
    await a.stream.apply(message(idx=1,stamp=ts+1,seq=20,size='0',side=''))
    assert len(a.observer.rows)==1 and a.positions.positions[0].side=='SHORT'
    await a.stream.apply(m)
    assert len(a.observer.rows)==1
    await a.stream.apply({'topic':'order','data':[{}]})
    assert len(a.observer.rows)==1


@pytest.mark.asyncio
async def test_missing_fields_are_null_and_rebase_only_for_changed_entry():
    a=account();await a.refresh()
    m=message();m['data'][0].pop('markPrice')
    await a.stream.apply(m)
    p,o=next(iter(a.observer.rows.values()))
    assert p.mark_price is None and p.leverage is None and o.mfe_absolute is None
    await a.stream.apply(message(stamp=int(m['data'][0]['updatedTime'])+1,entryPrice='101',markPrice='102'))
    assert next(iter(a.observer.rows.values()))[1].mfe_absolute==1


@pytest.mark.asyncio
async def test_reconnect_reconciles_before_live_and_does_not_close_on_disconnect():
    a=account();await a.refresh()
    await a.stream.apply(message())
    calls=[]
    async def refresh(force=False):calls.append(force)
    a.refresh=refresh
    ws=Socket()
    a.stream.connect=lambda *args,**kwargs:ws
    for _ in range(2):
        ws.responses=[{'op':'auth','success':True},{'op':'subscribe','success':True}]
        with pytest.raises(ConnectionError):await a.stream.session()
        assert len(a.observer.rows)==1
    assert calls==[True,True,True,True]
    subscriptions=[x for x in ws.sent if x['op']=='subscribe']
    assert subscriptions==[{'op':'subscribe','args':['position.linear','execution.linear','order.linear']}]*2
    assert {x['op'] for x in ws.sent}=={'auth','subscribe'}


@pytest.mark.asyncio
async def test_rest_close_and_older_rest_does_not_overwrite_new_ws():
    a=account();await a.refresh()
    m=message();await a.stream.apply(m)
    p=a.positions.positions[0]
    older=p.model_copy(update={'size':1,'updated_at':p.updated_at-timedelta(seconds=1)})
    snapshot=AccountPositions(environment='TESTNET',status='LIVE',synced_at=datetime.now(timezone.utc),positions=[older])
    merged=a.stream.reconcile(snapshot,a.positions,datetime.now(timezone.utc))
    assert merged.positions[0].size==5
    empty=snapshot.model_copy(update={'positions':[]})
    merged=a.stream.reconcile(empty,a.positions,p.updated_at+timedelta(seconds=1))
    a.observer.sync(merged)
    assert not a.observer.rows


@pytest.mark.asyncio
async def test_auth_failure_and_disabled_do_not_affect_public_api(monkeypatch,caplog):
    from backend.api.app import app
    a=account();ws=Socket(auth=False)
    a.stream.connect=lambda *args,**kwargs:ws
    with pytest.raises(ValueError,match='Private handshake failed'):await a.stream.session()
    assert [x['op'] for x in ws.sent]==['auth']
    monkeypatch.setattr(app.state,'account',a)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
        assert (await client.get('/health')).status_code==200
        response=await client.get('/account/positions/observed')
    signature=ws.sent[0]['args'][2]
    for value in [a.config.api_key,a.config.api_secret,signature]:
        assert value not in response.text+caplog.text
    disabled=AccountService(PrivateConfig())
    await disabled.stream.run()
    assert disabled.stream.status=='DISABLED'


@pytest.mark.asyncio
async def test_unsafe_credentials_never_connect():
    a=service(lambda r:httpx.Response(200,json={'retCode':0,'result':{'readOnly':0,'permissions':{'ContractTrade':['Position']}}}))
    def forbidden(*args,**kwargs):raise AssertionError('Must not connect')
    a.stream.connect=forbidden
    await a.stream.session()
    assert a.stream.status=='ERROR' and not a.status.read_only_verified


@pytest.mark.asyncio
async def test_public_mark_cache_and_local_state_untouched(tmp_path):
    from backend.market.service import MarketService
    from backend.market.storage import ParquetCandleStore
    from test_decision_api import DecisionRest
    market=MarketService(DecisionRest(),ParquetCandleStore(tmp_path))
    a=account();await a.refresh();await a.stream.apply(message())
    def local():return (market.journal.trades(),market.positions.list(),market.risk.profile(),market.risk.session())
    before=local()
    market.raw_tickers['ADAUSDT']={'markPrice':'105','_received_at':datetime.now(timezone.utc).timestamp()}
    task=asyncio.create_task(a.stream.maintain(market))
    await asyncio.sleep(.02)
    task.cancel();await asyncio.gather(task,return_exceptions=True)
    assert next(iter(a.observer.rows.values()))[1].mfe_absolute==5
    assert local()==before


@pytest.mark.asyncio
async def test_auth_timeout():
    a=account()
    class TimedSocket(Socket):
        async def recv(self):raise asyncio.TimeoutError()
    ws=TimedSocket();a.stream.connect=lambda *args,**kwargs:ws
    with pytest.raises(asyncio.TimeoutError):await a.stream.session()
    assert [x['op'] for x in ws.sent]==['auth']


@pytest.mark.asyncio
async def test_close_reopen_same_batch_starts_new_observation():
    a=account();await a.refresh()
    first=message(markPrice='110');await a.stream.apply(first)
    ts=int(first['data'][0]['updatedTime'])
    batch=message(stamp=ts+1,seq=11,size='0',side='')
    batch['data']+=message(stamp=ts+2,seq=12,markPrice='101')['data']
    await a.stream.apply(batch)
    assert len(a.observer.rows)==1
    o=next(iter(a.observer.rows.values()))[1]
    assert o.mfe_absolute==1 and o.samples==1
