import asyncio
import json
from urllib.parse import urlparse

import pytest
import pytest_asyncio

from backend.multi_market import feeds


class Socket:
    def __init__(self):
        self.messages=asyncio.Queue()
        self.sent=[]
        self.auto_ack=True
        self.reject=False

    def __aiter__(self):return self

    async def __anext__(self):
        message=await self.messages.get()
        if message is None:raise StopAsyncIteration
        return json.dumps(message)

    async def send(self,raw):
        request=json.loads(raw);self.sent.append(request)
        if self.reject:self.messages.put_nowait(dict(code=2,msg='Invalid stream',id=request['id']))
        elif self.auto_ack:self.messages.put_nowait(dict(result=None,id=request['id']))


class Connection:
    def __init__(self,url,gate):
        self.url=url;self.gate=gate;self.socket=Socket()

    async def __aenter__(self):
        if self.gate is not None:await self.gate.wait()
        return self.socket

    async def __aexit__(self,*args):pass


class Connections:
    def __init__(self):self.items=[];self.gate=None

    def __call__(self,url,**kwargs):
        connection=Connection(url,self.gate);self.items.append(connection);return connection

    def route(self,route):
        return [c for c in self.items if urlparse(c.url).path.startswith('/'+route+'/')]

    def socket(self,route):return self.route(route)[-1].socket


async def eventually(predicate,timeout=1):
    async with asyncio.timeout(timeout):
        while not predicate():await asyncio.sleep(.001)


@pytest_asyncio.fixture
async def running_feed(monkeypatch):
    connections=Connections();monkeypatch.setattr(feeds.websockets,'connect',connections)
    feed=feeds.Feeds({})
    try:yield feed,connections
    finally:
        for task in feed.tasks:task.cancel()
        await asyncio.gather(*feed.tasks,return_exceptions=True)
        await feed.client.aclose()


async def start(feed,symbols):
    await feed.subscribe(symbols)
    await eventually(lambda:all(feed.ws.get(route)=='LIVE' for route in ('public','market')))


def trade(feed,symbol,trade_id=1):
    feed.message(dict(e='aggTrade',s=symbol,a=trade_id,q='2',p='100',m=False,T=feed.now()*1000))


def quote(feed,symbol,bid='100'):
    return dict(e='bookTicker',s=symbol,b=bid,a='102',T=feed.now()*1000)


@pytest.mark.asyncio
async def test_ranking_reorder_keeps_connections_and_continuity(running_feed):
    feed,connections=running_feed
    await start(feed,['BTCUSDT','ETHUSDT'])
    trade(feed,'BTCUSDT');feed.message(quote(feed,'BTCUSDT'))
    tasks=list(feed.tasks);old_quote=feed.quotes['BTCUSDT']
    await feed.subscribe(['ETHUSDT','BTCUSDT','BTCUSDT'])
    await asyncio.sleep(.01)
    assert feed.tasks==tasks and len(connections.items)==2
    assert feed.flow['BTCUSDT']['quality']=='OBSERVATION_ONLY'
    assert feed.quotes['BTCUSDT'] is old_quote
    assert all(not c.socket.sent for c in connections.items)


@pytest.mark.asyncio
async def test_membership_update_preserves_retained_market_and_filters_late_quotes(running_feed):
    feed,connections=running_feed
    await start(feed,['BTCUSDT','ETHUSDT'])
    for symbol in feed.symbols:trade(feed,symbol);feed.message(quote(feed,symbol))
    await feed.subscribe(['BTCUSDT','SOLUSDT'])
    await eventually(lambda:all(s['subscription_updates']==2 for s in feed.continuity.values()))
    assert len(connections.items)==2
    assert feed.flow['BTCUSDT']['quality']=='OBSERVATION_ONLY'
    assert feed.flow['ETHUSDT']['quality']=='GAPPED'
    assert 'ETHUSDT' not in feed.quotes
    assert connections.socket('public').sent[0]['params']==['solusdt@bookTicker']
    assert connections.socket('public').sent[1]['params']==['ethusdt@bookTicker']
    assert connections.socket('market').sent[0]['params']==['solusdt@aggTrade','solusdt@forceOrder']
    assert connections.socket('market').sent[1]['params']==['ethusdt@aggTrade','ethusdt@forceOrder']
    for route in ('public','market'):
        assert [r['method'] for r in connections.socket(route).sent]==['SUBSCRIBE','UNSUBSCRIBE']
    socket=connections.socket('public')
    socket.messages.put_nowait(dict(data=quote(feed,'ETHUSDT')))
    socket.messages.put_nowait(dict(data=quote(feed,'BTCUSDT','101')))
    await eventually(lambda:feed.quotes['BTCUSDT']['bid']==101)
    assert 'ETHUSDT' not in feed.quotes


@pytest.mark.asyncio
async def test_universe_change_during_connection_is_reconciled(running_feed):
    feed,connections=running_feed;connections.gate=asyncio.Event()
    await feed.subscribe(['BTCUSDT'])
    await eventually(lambda:len(connections.items)==2)
    await feed.subscribe(['BTCUSDT','SOLUSDT'])
    connections.gate.set()
    await eventually(lambda:all(s['subscription_updates']==1 for s in feed.continuity.values()))
    assert len(connections.items)==2
    assert connections.socket('public').sent[0]['params']==['solusdt@bookTicker']


@pytest.mark.asyncio
async def test_changes_while_waiting_for_ack_are_not_lost(running_feed):
    feed,connections=running_feed
    await start(feed,['BTCUSDT'])
    socket=connections.socket('public');socket.auto_ack=False
    await feed.subscribe(['BTCUSDT','ETHUSDT'])
    await eventually(lambda:bool(socket.sent))
    assert feed.continuity['public']['subscription_updates']==0
    await feed.subscribe(['BTCUSDT','SOLUSDT'])
    socket.auto_ack=True
    socket.messages.put_nowait(dict(result=None,id=socket.sent[0]['id']))
    await eventually(lambda:feed.continuity['public']['subscription_updates']==3)
    assert [(r['method'],r['params']) for r in socket.sent]==[
        ('SUBSCRIBE',['ethusdt@bookTicker']),('SUBSCRIBE',['solusdt@bookTicker']),
        ('UNSUBSCRIBE',['ethusdt@bookTicker'])]
    assert len(connections.items)==2


@pytest.mark.asyncio
@pytest.mark.parametrize('route',['public','market'])
async def test_clean_disconnect_invalidates_only_affected_route(running_feed,route):
    feed,connections=running_feed
    await start(feed,['BTCUSDT'])
    trade(feed,'BTCUSDT');feed.message(quote(feed,'BTCUSDT'))
    connections.socket(route).messages.put_nowait(None)
    await eventually(lambda:feed.ws[route].startswith('RECONNECTING'))
    assert feed.continuity[route]['last_disconnect'] is not None
    assert 'Market stream closed' in feed.continuity[route]['last_error']
    if route=='public':
        assert not feed.quotes and feed.flow['BTCUSDT']['quality']=='OBSERVATION_ONLY'
        assert feed.ws['market']=='LIVE'
    else:
        assert feed.flow['BTCUSDT']['quality']=='GAPPED' and feed.quotes
        assert feed.flow_status('BTCUSDT')['delta_quality']=='INCOMPLETE'
        assert feed.ws['public']=='LIVE'


@pytest.mark.asyncio
async def test_subscription_rejection_reconnects_and_discards_quotes(running_feed):
    feed,connections=running_feed
    await start(feed,['BTCUSDT'])
    feed.message(quote(feed,'BTCUSDT'));connections.socket('public').reject=True
    await feed.subscribe(['BTCUSDT','SOLUSDT'])
    await eventually(lambda:feed.ws['public'].startswith('RECONNECTING'))
    assert not feed.quotes
    assert feed.continuity['public']['subscription_updates']==0
    assert 'subscription rejected' in feed.continuity['public']['last_error']


@pytest.mark.asyncio
async def test_reconnect_subscribes_full_current_universe(running_feed):
    feed,connections=running_feed
    await start(feed,['BTCUSDT','ETHUSDT'])
    trade(feed,'BTCUSDT')
    connections.socket('market').messages.put_nowait(None)
    await eventually(lambda:feed.ws['market'].startswith('RECONNECTING'))
    gap=feed.flow['BTCUSDT']['last_gap']
    await feed.subscribe(['BTCUSDT','SOLUSDT'])
    await eventually(lambda:feed.continuity['market']['connections']==2,timeout=6)
    assert connections.route('market')[-1].url.endswith(
        '?streams=btcusdt@aggTrade/btcusdt@forceOrder/solusdt@aggTrade/solusdt@forceOrder')
    assert feed.continuity['market']['reconnects']==1
    assert feed.flow['BTCUSDT']['last_gap']>gap
    assert feed.flow['BTCUSDT']['quality']=='GAPPED'


@pytest.mark.asyncio
async def test_silent_stream_is_reconnected(running_feed,monkeypatch):
    # 16.10: the quote stream stayed "LIVE" (pings answered) but sent nothing for 15 minutes.
    monkeypatch.setattr(feeds,'STALE_STREAM_SECONDS',.05)
    feed,connections=running_feed
    await start(feed,['BTCUSDT'])
    await eventually(lambda:'No market data' in (feed.continuity['public']['last_error'] or ''))
    assert feed.ws['public'].startswith('RECONNECTING')
