import asyncio
import json
import time
import httpx
import pytest
from backend.multi_market.binance_live import Client,Live,LiveError,quantize,order_size,safe_leverage
from backend.multi_market.config import Settings

INFO={'symbol':'XUSDT','status':'TRADING','quoteAsset':'USDT','filters':[
    {'filterType':'LOT_SIZE','stepSize':'.1','minQty':'.1','maxQty':'10000'},
    {'filterType':'MARKET_LOT_SIZE','stepSize':'.1','minQty':'.1','maxQty':'10000'},
    {'filterType':'PRICE_FILTER','tickSize':'.01'}, {'filterType':'MIN_NOTIONAL','notional':'5'}]}

@pytest.mark.parametrize('allowed',[True,False])
def test_connect_uses_account_config_not_v3_balance_response(monkeypatch,tmp_path,allowed):
    import backend.multi_market.binance_live as module
    async def run():
        calls=[]
        class Connection:
            async def clock(self):pass
            async def close(self):pass
            async def call(self,method,path,**kwargs):
                calls.append((method,path))
                return {
                    '/fapi/v3/account':{'availableBalance':'20'},
                    '/fapi/v1/accountConfig':{'canTrade':allowed},
                    '/fapi/v1/positionSide/dual':{'dualSidePosition':False},
                    '/fapi/v1/multiAssetsMargin':{'multiAssetsMargin':False},
                    '/fapi/v1/exchangeInfo':{'symbols':[INFO]},
                }[path]
        connection=Connection()
        monkeypatch.setattr(module,'Client',lambda key,secret:connection)
        live=Live(Settings(),tmp_path/'connect.sqlite')
        async def reconcile():pass
        monkeypatch.setattr(live,'reconcile',reconcile)
        if allowed:
            await live.connect('TEST_KEY','TEST_SECRET')
            assert live.client is connection and not live.armed
        else:
            with pytest.raises(LiveError,match='TRADING_PERMISSION_REQUIRED'):
                await live.connect('TEST_KEY','TEST_SECRET')
            assert live.client is None and not live.armed
        assert ('GET','/fapi/v1/accountConfig') in calls
        assert all(method=='GET' for method,path in calls)
        await live.shutdown()
    asyncio.run(run())

class Exchange:
    def __init__(self):
        self.calls=[];self.orders={};self.guards={};self.amount=0.;self.lost=False;self.reject_stop=False;self.foreign=False
        self.symbols=[INFO];self.brackets=[{'bracket':1,'initialLeverage':50,'notionalCap':50000,'notionalFloor':0,'maintMarginRatio':.005,'cum':0}]
    async def clock(self):pass
    async def close(self):pass
    async def call(self,method,path,params=None,signed=True):
        p=params or {};self.calls.append((method,path,p.copy()))
        if path=='/fapi/v3/account':return {'availableBalance':'20','canTrade':True}
        if path=='/fapi/v1/exchangeInfo':return {'symbols':self.symbols}
        if path=='/fapi/v1/leverageBracket':
            if self.brackets is None:raise LiveError(-1001,status=503)
            return [{'symbol':p['symbol'],'brackets':self.brackets}]
        if path=='/fapi/v1/income':return []
        if path=='/fapi/v1/commissionRate':return {'takerCommissionRate':'.0005'}
        if path=='/fapi/v1/ticker/bookTicker':return {'bidPrice':'1','askPrice':'1'}
        if path=='/fapi/v3/positionRisk':return [{'symbol':'OTHER' if self.foreign else 'XUSDT','positionSide':'BOTH','positionAmt':str(self.amount),'unRealizedProfit':'0'}]
        if path=='/fapi/v1/openOrders':return []
        if path=='/fapi/v1/openAlgoOrders':return list(self.guards.values())
        if path=='/fapi/v1/marginType':return {}
        if path=='/fapi/v1/leverage':return {'leverage':p['leverage'],'maxNotionalValue':'100000'}
        if path=='/fapi/v1/order':
            if method=='POST':
                qty=float(p['quantity']);qty=qty if p['side']=='BUY' else -qty
                if p.get('reduceOnly')=='true':
                    assert self.amount*qty<0
                    self.amount=0.
                else:self.amount+=qty
                r={'orderId':len(self.orders)+1,'status':'FILLED','executedQty':p['quantity'],'avgPrice':'1','updateTime':int(time.time()*1000)}
                self.orders[p['newClientOrderId']]=r
                if self.lost:self.lost=False;raise LiveError('NETWORK')
                return r
            return self.orders[p['origClientOrderId']]
        if path=='/fapi/v1/algoOrder':
            cid=p['clientAlgoId']
            if method=='POST':
                if self.reject_stop:raise LiveError(-2021)
                self.guards[cid]={'clientAlgoId':cid,'algoStatus':'NEW'};return self.guards[cid]
            if method=='GET':return self.guards[cid]
            self.guards.pop(cid,None);return {}
        if path=='/fapi/v1/userTrades':return [{'id':i+1,'orderId':i+1,'side':side,'price':'1','qty':'19','commission':'.005','commissionAsset':'USDT','realizedPnl':str(i*.5),'time':int(time.time()*1000)} for i,side in enumerate(('BUY','SELL'))]
        raise AssertionError((method,path,p))

def setup(tmp_path):
    live=Live(Settings(),tmp_path/'live.sqlite');exchange=Exchange();live.client=exchange;live.exchange={'XUSDT':INFO};live.armed=True
    signal=dict(symbol='XUSDT',side='LONG',atr=.01,created=time.time(),signal_id='X:1',decision={})
    return live,exchange,signal

def test_rounding_and_minimum_notional_never_increase_budget():
    qty,tick=order_size(INFO,1,.01,20,20,1,.0005)
    assert float(qty)<=19 and tick=='.01'
    assert quantize(1.231,.01,True)=='1.24' and quantize(1.239,.01)=='1.23'
    with pytest.raises(LiveError):order_size(INFO,1,.01,2,20,1,.0005)

def test_lost_entry_response_reconciled_once_and_protected(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);e.lost=True
        await l.enter(s)
        assert l.state['position']['entry']==1 and e.guards and not l.armed
        assert len([c for c in e.calls if c[:2]==('POST','/fapi/v1/order')])==1
        await l.enter(s)
        assert len(e.orders)==1
        assert l.state.get('intent') is None
        await l.shutdown()
    asyncio.run(run())

def test_stop_install_failure_emergency_reduce_only_close(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);e.reject_stop=True;await l.enter(s)
        orders=[c[2] for c in e.calls if c[:2]==('POST','/fapi/v1/order')]
        assert len(orders)==2 and orders[1]['reduceOnly']=='true' and e.amount==0 and not l.armed
        await l.reconcile();assert l.state.get('position') is None
        assert l.store.trades()[0]['reason']=='PROTECTION_FAILURE'
        await l.shutdown()
    asyncio.run(run())

def test_stop_replacement_confirmed_before_old_cancel(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);old=list(e.guards)[0];e.calls.clear()
        l.state['position']['stop']=.99;await l.protect()
        sequence=[(m,p) for m,p,v in e.calls]
        assert sequence==[('POST','/fapi/v1/algoOrder'),('DELETE','/fapi/v1/algoOrder')]  # create response confirms NEW
        assert old not in e.guards and len(e.guards)==1
        await l.shutdown()
    asyncio.run(run())

def test_foreign_position_blocks_entry_without_writes(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);e.amount=1;e.foreign=True
        with pytest.raises(LiveError,match='OTHER_ACCOUNT_POSITIONS'):await l.enter(s)
        assert not any(m!='GET' for m,p,v in e.calls)
        await l.shutdown()
    asyncio.run(run())

def test_stale_signal_and_disarmed_cannot_trade(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);s['created']-=100;await l.enter(s);assert not e.calls
        s['created']=time.time();l.armed=False;await l.enter(s);assert not e.calls
        await l.shutdown()
    asyncio.run(run())

def test_unknown_submission_persisted_and_no_second_post(tmp_path):
    async def run():
        l,e,s=setup(tmp_path)
        original=e.call
        async def unknown(method,path,params=None,signed=True):
            if path=='/fapi/v1/order':
                e.calls.append((method,path,params))
                raise LiveError('NETWORK')
            return await original(method,path,params,signed)
        e.call=unknown
        with pytest.raises(LiveError,match='ORDER_RESULT_UNKNOWN'):await l.enter(s)
        cid=l.state['intent']['cid'];assert not l.armed
        await l.enter(s);assert len([c for c in e.calls if c[:2]==('POST','/fapi/v1/order')])==1
        await l.shutdown()
        restored=Live(Settings(),tmp_path/'live.sqlite');assert not restored.armed and restored.state['intent']['cid']==cid
        await restored.shutdown()
    asyncio.run(run())

def test_live_dynamic_close_and_real_fill_ledger(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);p=l.state['position'];now=time.time();p['opened']=now-310;p['last_quote']=now
        class Policy:
            def decide(self,*args,**kw):
                assert kw['research'] is False  # real exits never run the legacy model in research mode
                return {'action':'CLOSE','values_r':{}}
        await l.tick({'symbol':'XUSDT','t':now,'atr':.01,'features':{}},{'bid':1,'ask':1,'t':now,'received':now},now,Policy())
        assert e.amount==0
        await l.reconcile();trade=l.store.trades()[0]
        assert trade['pnl']==pytest.approx(.49) and trade['reason']=='LEARNED_EXIT'
        assert l.status()['position'] is None
        await l.shutdown()
    asyncio.run(run())

def test_ai_exit_still_decides_after_quote_gap(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);p=l.state['position'];now=time.time();p['opened']=now-310;p['last_quote']=now-60
        seen=[]
        class Policy:
            def decide(self,features,state,*args,**kw):
                seen.append(state['quality'])
                return {'action':'CLOSE','values_r':{}}
        await l.tick({'symbol':'XUSDT','t':now,'atr':.01,'features':{}},{'bid':1,'ask':1,'t':now,'received':now},now,Policy())
        assert seen==['OBSERVED_QUOTES'] and e.amount==0
        await l.reconcile();trade=l.store.trades()[0]
        assert trade['reason']=='LEARNED_EXIT' and trade['quality']=='GAPPED'
        await l.shutdown()
    asyncio.run(run())

def test_signed_error_never_exposes_secret_or_signed_url():
    async def run():
        def handler(request):
            assert request.headers['X-MBX-APIKEY']=='SAMPLE_KEY'
            assert 'signature' in request.url.params
            return httpx.Response(400,json={'code':-2015,'msg':'SAMPLE_SECRET SAMPLE_KEY signed_url'})
        client=Client('SAMPLE_KEY','SAMPLE_SECRET',httpx.MockTransport(handler))
        with pytest.raises(LiveError) as caught:await client.call('GET','/fapi/v3/account')
        assert str(caught.value)=='Binance: -2015'
        await client.close();assert client.key==client.secret==''
    asyncio.run(run())

def test_real_api_requires_same_origin(monkeypatch,tmp_path):
    from fastapi.testclient import TestClient
    import backend.multi_market.service as module
    class S:pass
    s=S();s.live=Live(Settings(),tmp_path/'api.sqlite');monkeypatch.setattr(module,'service',s)
    client=TestClient(module.app)
    assert client.post('/api/real/armed/true').status_code==403
    response=client.post('/api/real/connect',headers={'Origin':'http://127.0.0.1:8780'},json={'api_key':['SAMPLE_SECRET']})
    assert response.status_code==400 and 'SAMPLE_SECRET' not in response.text
    response=client.post('/api/real/armed/true',headers={'Origin':'http://127.0.0.1:8780'})
    assert response.status_code==400 and not s.live.armed
    asyncio.run(s.live.shutdown())

def test_percentage_settings_scale_and_persist_without_orders(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);l.armed=False
        settings=dict(budget_usdt=100,max_notional=200,leverage=10,risk_percent=2,daily_loss_percent=8)
        await l.configure(settings)
        assert l.risk==2 and l.daily_limit==8 and not e.calls
        await l.configure({**settings,'budget_usdt':200})
        assert l.risk==4 and l.daily_limit==16
        await l.shutdown()
        restored=Live(Settings(),tmp_path/'live.sqlite')
        assert restored.limits.leverage==10 and restored.risk==4 and not restored.armed
        await restored.shutdown()
    asyncio.run(run())

@pytest.mark.parametrize('field,value',[('leverage',0),('leverage',1.5),('leverage',126),('budget_usdt',float('nan')),('risk_percent',0),('daily_loss_percent',101)])
def test_invalid_settings_rejected(tmp_path,field,value):
    async def run():
        l,e,s=setup(tmp_path);l.armed=False;before=l.limits.model_dump()
        with pytest.raises(ValueError):await l.configure({**before,field:value})
        assert l.limits.model_dump()==before and not e.calls
        await l.shutdown()
    asyncio.run(run())

def test_settings_cannot_change_armed_or_open_trade(tmp_path):
    async def run():
        l,e,s=setup(tmp_path)
        with pytest.raises(LiveError):await l.configure(l.limits.model_dump())
        await l.enter(s);l.armed=False
        with pytest.raises(LiveError):await l.configure(l.limits.model_dump())
        await l.shutdown()
    asyncio.run(run())

def test_leverage_expands_margin_capacity_not_stop_risk():
    a,_=order_size(INFO,1,.01,20,200,100,.0005,leverage=1)
    b,_=order_size(INFO,1,.01,20,200,100,.0005,leverage=10)
    assert float(b)>float(a) and float(b)/10+float(b)*.0007<=19
    c,_=order_size(INFO,1,.01,20,200,.2,.0005,leverage=10)
    assert float(c)*(.02+.0014)<=.2

def test_selected_leverage_sent_and_saved_on_entry(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);l.armed=False
        await l.configure(dict(budget_usdt=100,max_notional=50,leverage=5,risk_percent=1,daily_loss_percent=5))
        l.armed=True;await l.enter(s)
        assert any(path=='/fapi/v1/leverage' and p['leverage']==5 for m,path,p in e.calls)
        assert l.state['position']['limits']['leverage']==5
        await l.shutdown()
    asyncio.run(run())

def test_wide_stop_lowers_leverage_so_liquidation_stays_beyond_stop(tmp_path):
    assert safe_leverage(10,.41565,.02361,mmr=.005)==7  # BRUSDT 16.10: stop 11.4 % away, 10x would liquidate at ~9.5 %
    assert safe_leverage(10,1,.01,mmr=.005)==10 and safe_leverage(3,1,.2,mmr=.005)==2 and safe_leverage(3,1,.5,mmr=.005)==1
    async def run():
        l,e,s=setup(tmp_path);l.armed=False
        await l.configure(dict(budget_usdt=100,max_notional=50,leverage=10,risk_percent=5,daily_loss_percent=10))
        l.armed=True;await l.enter({**s,'atr':.06})
        assert [p['leverage'] for m,path,p in e.calls if path=='/fapi/v1/leverage']==[7]
        assert l.state['position']['limits']['leverage']==7 and l.limits.leverage==10
        await l.shutdown()
    asyncio.run(run())

def test_timestamp_rejection_resyncs_clock_and_retries_once():
    calls=[]
    def handler(request):
        if request.url.path=='/fapi/v1/time':return httpx.Response(200,json={'serverTime':int(time.time()*1000)+60000})
        calls.append(dict(request.url.params))
        if len(calls)==1:return httpx.Response(400,json={'code':-1021,'msg':'Timestamp outside recvWindow'})
        return httpx.Response(200,json={'ok':True})
    c=Client('key','secret',httpx.MockTransport(handler))
    assert asyncio.run(c.call('GET','/fapi/v3/account'))=={'ok':True}
    assert len(calls)==2 and int(calls[1]['timestamp'])-int(calls[0]['timestamp'])>50000  # second try uses Binance time
    def always(request):
        if request.url.path=='/fapi/v1/time':return httpx.Response(200,json={'serverTime':int(time.time()*1000)})
        return httpx.Response(400,json={'code':-1021})
    with pytest.raises(LiveError,match='-1021'):asyncio.run(Client('key','secret',httpx.MockTransport(always)).call('GET','/fapi/v3/account'))

def test_network_failure_retries_reads_only_and_names_the_request():
    calls=[]
    def flaky(request):
        calls.append((request.method,request.url.path,dict(request.url.params)))
        if len(calls)<3:raise httpx.ReadTimeout('slow',request=request)
        return httpx.Response(200,json={'ok':True})
    c=Client('key','secret',httpx.MockTransport(flaky))
    assert asyncio.run(c.call('GET','/fapi/v3/account'))=={'ok':True}
    assert len(calls)==3 and calls[0][2]['signature']!=calls[2][2]['signature']  # re-signed with a fresh timestamp
    posts=[]
    def down(request):
        posts.append(request.method);raise httpx.ConnectError('down',request=request)
    with pytest.raises(LiveError) as err:asyncio.run(Client('key','secret',httpx.MockTransport(down)).call('POST','/fapi/v1/order',{'symbol':'BTCUSDT'}))
    assert posts==['POST'] and err.value.code=='NETWORK'  # an order is never resent blindly
    assert str(err.value)=='Binance: NETWORK (ConnectError, POST /fapi/v1/order)' and 'secret' not in str(err.value)


def test_stop_confirmed_when_algo_query_lags_behind_creation(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);original=e.call;misses=[]
        async def lagging(method,path,params=None,signed=True):
            r=await original(method,path,params,signed)
            if path=='/fapi/v1/algoOrder' and method=='POST':return {'clientAlgoId':r['clientAlgoId']}  # no status in the answer
            if path=='/fapi/v1/algoOrder' and method=='GET' and len(misses)<2:misses.append(1);raise LiveError(-2013)
            return r
        e.call=lagging;await l.enter(s)
        assert l.state['position'] and l.state['position']['exchange_stop'] and len(misses)==2
        assert len([c for c in e.calls if c[:2]==('POST','/fapi/v1/order')])==1  # no safety close
        await l.shutdown()
    asyncio.run(run())

def test_protection_failure_is_logged_and_bnb_fees_give_a_result(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);e.reject_stop=True;original=e.call
        async def bnb(method,path,params=None,signed=True):
            if path=='/fapi/v1/ticker/price':return {'symbol':params['symbol'],'price':'600'}
            r=await original(method,path,params,signed)
            if path=='/fapi/v1/userTrades':
                for f in r:f['commission']='.00001';f['commissionAsset']='BNB'
            return r
        e.call=bnb;await l.enter(s)
        posts=[c for c in e.calls if c[:2]==('POST','/fapi/v1/algoOrder')]
        assert len(posts)==2  # one more try before the safety close
        failures=l.store.db.execute("SELECT body FROM events WHERE kind='REAL_PROTECTION_FAILURE'").fetchall()
        assert len(failures)==2 and '-2021' in failures[0][0] and '-2021' in l.note
        await l.reconcile();t=l.store.trades()[0]
        assert t['reason']=='PROTECTION_FAILURE' and t['fee_rates_usdt']=={'BNB':600.0}
        assert t['pnl']==pytest.approx(.5-2*.00001*600)
        await l.shutdown()
    asyncio.run(run())

def test_exit_refused_after_exchange_stop_closed_position_is_booked_not_unknown(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);original=e.call
        async def stopped_first(method,path,params=None,signed=True):
            if path=='/fapi/v1/order' and method=='POST':
                e.calls.append((method,path,params));e.amount=0.;raise LiveError(-2022)  # exchange stop filled a moment earlier
            if path=='/fapi/v1/order' and method=='GET' and params['origClientOrderId'] not in e.orders:raise LiveError(-2013)
            return await original(method,path,params,signed)
        e.call=stopped_first
        await l.close_position('STOP')
        assert l.state.get('intent') is None and l.state['position']['exit_rejected_at']
        await l.reconcile()
        assert l.state.get('position') is None and l.store.trades()[0]['reason']=='STOP'
        await l.shutdown()
    asyncio.run(run())

def test_order_missing_on_exchange_long_after_sending_is_dropped(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);original=e.call
        async def missing(method,path,params=None,signed=True):
            if path=='/fapi/v1/order' and method=='GET':raise LiveError(-2013)
            return await original(method,path,params,signed)
        e.call=missing
        l.state['intent']=dict(kind='exit',cid='tgmm-exit-x',symbol='XUSDT',created=time.time(),context=None)
        with pytest.raises(LiveError,match=r'ORDER_RESULT_UNKNOWN \(-2013\)'):await l.resolve_intent()
        l.state['intent']['created']-=60
        await l.resolve_intent();assert l.state.get('intent') is None
        await l.shutdown()
    asyncio.run(run())

def test_stop_hit_waits_for_exchange_stop_before_market_close(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);p=l.state['position'];now=time.time();p['last_quote']=now
        e.calls.clear();price=p['stop']-.001
        quote=lambda t:{'bid':price,'ask':price,'t':t,'received':t}
        mk={'symbol':'XUSDT','t':now-600,'atr':.01,'features':{}}
        await l.tick(mk,quote(now),now,None)
        assert not [c for c in e.calls if c[:2]==('POST','/fapi/v1/order')] and p['close_reason']=='STOP'
        await l.tick(mk,quote(now+13),now+13,None)
        assert [c for c in e.calls if c[:2]==('POST','/fapi/v1/order')]
        await l.shutdown()
    asyncio.run(run())

def test_successful_answer_with_string_code_is_not_an_error():
    # Binance answers an algo-order cancel with {"code": "200", "msg": "success"}; comparing that string with 0
    # crashed the trailing-stop replacement on 16.10 (STRKUSDT) and stopped real mode.
    def handler(request):
        if request.method=='DELETE':return httpx.Response(200,json={'algoId':1,'clientAlgoId':'x','code':'200','msg':'success'})
        return httpx.Response(400,json={'code':-2011,'msg':'Unknown order'})
    c=Client('key','secret',httpx.MockTransport(handler))
    assert asyncio.run(c.call('DELETE','/fapi/v1/algoOrder',{'clientAlgoId':'x'}))['msg']=='success'
    with pytest.raises(LiveError) as err:asyncio.run(c.call('GET','/fapi/v1/algoOrder',{'clientAlgoId':'x'}))
    assert err.value.code==-2011

def test_saved_key_is_restored_without_arming(monkeypatch):
    from backend.multi_market import keystore
    from backend.multi_market.service import Service
    connected=[]
    class FakeLive:
        note='';armed=False
        async def connect(self,key,secret):connected.append((key,secret))
    s=Service.__new__(Service);s.live=FakeLive()
    monkeypatch.setattr(keystore,'load',lambda:('k','s'))
    asyncio.run(s.restore_key())
    assert connected==[('k','s')] and s.live.armed is False and 'выключены' in s.live.note
    def broken():raise OSError('DPAPI failed')
    monkeypatch.setattr(keystore,'load',broken);s.live=FakeLive();asyncio.run(s.restore_key())
    assert 'Введите ключ заново' in s.live.note
    monkeypatch.setattr(keystore,'load',lambda:None);s.live=FakeLive();asyncio.run(s.restore_key())
    assert s.live.note==''

def test_close_button_closes_bot_position_at_market_and_disarms(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);assert e.amount and e.guards
        assert await l.close_now() is True
        assert e.amount==0 and not l.armed
        exit_order=[c[2] for c in e.calls if c[:2]==('POST','/fapi/v1/order')][-1]
        assert exit_order['reduceOnly']=='true'
        await l.reconcile()
        assert l.state.get('position') is None and not e.guards and l.store.trades()[0]['reason']=='MANUAL_CLOSE'
        assert await l.close_now() is False
        await l.shutdown()
    asyncio.run(run())

def test_failure_pulls_stop_to_breakeven_only_in_profit(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);p=l.state['position'];now=time.time();p['last_quote']=now
        mk={'symbol':'XUSDT','t':now-600,'atr':.01,'features':{}}
        quote=lambda price,t:{'bid':price,'ask':price,'t':t,'received':t}
        l.error(RuntimeError('boom'));assert l.fault and 'безубыток' in l.note
        await l.tick(mk,quote(1.001,now),now,None)
        assert p['stop']<1  # not far enough in profit: initial stop kept
        await l.tick(mk,quote(1.01,now+1),now+1,None)
        assert p['stop']==pytest.approx(1.0014) and p['exchange_stop']=='1.01'
        await l.shutdown()
    asyncio.run(run())

def test_shutdown_leaves_breakeven_stop_and_restart_picks_position_up(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);p=l.state['position'];p['last_price']=1.02
        await l.shutdown()
        assert list(e.guards.values()) and p['exchange_stop']=='1.01'
        restored=Live(Settings(),tmp_path/'live.sqlite');restored.client=e;restored.exchange={'XUSDT':INFO}
        e.guards.clear()  # the stop was lost while the program was down
        await restored.reconcile()
        assert restored.state['position']['symbol']=='XUSDT' and e.guards and not restored.armed
        await restored.shutdown()
    asyncio.run(run())

def test_closing_fill_late_in_history_waits_instead_of_stopping(tmp_path,monkeypatch):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);l.armed=True;original=e.call;lag=[True]
        async def late(method,path,params=None,signed=True):
            r=await original(method,path,params,signed)
            if path=='/fapi/v1/userTrades' and lag[0]:return r[:1]  # exchange stop filled, closing fill not listed yet
            return r
        e.call=late;e.amount=0.
        await l.reconcile()
        assert l.state['position'] and l.armed and 'ждём' in l.note and not l.store.trades()
        lag[0]=False;await l.reconcile()
        assert l.state.get('position') is None and l.store.trades() and l.armed and 'ждём' not in l.note
        await l.shutdown()
    asyncio.run(run())

def test_closing_fill_missing_after_two_minutes_still_stops(tmp_path,monkeypatch):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);original=e.call
        async def late(method,path,params=None,signed=True):
            r=await original(method,path,params,signed)
            return r[:1] if path=='/fapi/v1/userTrades' else r
        e.call=late;e.amount=0.
        await l.reconcile();assert l.state['position']['flat_seen']
        l.state['position']['flat_seen']-=121
        with pytest.raises(LiveError) as err:await l.reconcile()
        assert err.value.code=='FILLS_INCOMPLETE' and l.state['position']
        await l.shutdown()
    asyncio.run(run())

def test_server_error_status_is_unknown_not_a_rejection():
    def handler(request):
        if request.url.path=='/fapi/v1/order':return httpx.Response(503,json={'code':-1001,'msg':'Internal error; unable to process your request'})
        return httpx.Response(400,json={'code':-2019,'msg':'Margin is insufficient'})
    c=Client('key','secret',httpx.MockTransport(handler))
    with pytest.raises(LiveError) as err:asyncio.run(c.call('POST','/fapi/v1/order',{'symbol':'XUSDT'}))
    assert err.value.code==-1001 and err.value.unknown
    with pytest.raises(LiveError) as err:asyncio.run(c.call('POST','/fapi/v1/marginType',{'symbol':'XUSDT'}))
    assert err.value.code==-2019 and not err.value.unknown
    assert all(LiveError(code).unknown for code in (-1000,-1001,-1006,-1007,'NETWORK')) and LiveError(-2010,status=502).unknown

def test_entry_filled_behind_503_is_tracked_and_protected(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);original=e.call
        async def busy(method,path,params=None,signed=True):
            r=await original(method,path,params,signed)
            if path=='/fapi/v1/order' and method=='POST':raise LiveError(-1001,status=503)  # filled, but the answer is 503
            return r
        e.call=busy;await l.enter(s)
        assert l.state['position']['qty']==e.orders[list(e.orders)[0]]['executedQty'] and e.amount>0
        assert e.guards and l.state['position']['exchange_stop'] and l.state.get('intent') is None and not l.armed
        assert len([c for c in e.calls if c[:2]==('POST','/fapi/v1/order')])==1
        await l.shutdown()
    asyncio.run(run())

def test_zero_fill_close_keeps_managing_and_time_exit_still_acts(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);original=e.call;expire=[True]
        async def expired(method,path,params=None,signed=True):
            if path=='/fapi/v1/order' and method=='POST' and params.get('reduceOnly')=='true' and expire[0]:
                e.calls.append((method,path,params))
                r={'orderId':99,'status':'EXPIRED','executedQty':'0','avgPrice':'0','updateTime':int(time.time()*1000)}
                e.orders[params['newClientOrderId']]=r;return r
            return await original(method,path,params,signed)
        e.call=expired;p=l.state['position']
        await l.close_position('TIME')
        assert not p.get('awaiting_flat') and p['exit_rejected_at'] and l.state.get('intent') is None and e.amount>0
        assert l.store.db.execute("SELECT count(*) FROM events WHERE kind='REAL_ORDER_REJECTED' AND body LIKE '%EXPIRED%'").fetchone()[0]==1
        await l.shutdown()
        restored=Live(Settings(),tmp_path/'live.sqlite');restored.client=e;restored.exchange={'XUSDT':INFO}
        p=restored.state['position'];assert not p.get('awaiting_flat')
        expire[0]=False;later=time.time()+20;p['opened']=later-7*3600;p['last_quote']=later
        await restored.tick({'symbol':'XUSDT','t':later-600,'atr':.01,'features':{}},{'bid':1,'ask':1,'t':later,'received':later},later,None)
        assert e.amount==0 and p['close_reason']=='TIME' and p['awaiting_flat']
        await restored.shutdown()
    asyncio.run(run())

@pytest.mark.parametrize('mmr',[.02,.025])
def test_liquidation_stays_beyond_stop_with_real_maintenance_rate(mmr):
    assert safe_leverage(10,1,.04,mmr=mmr)==8 and safe_leverage(20,1,.01,mmr=mmr,max_leverage=5)==5
    for wanted in (3,5,10,20,50,125):
        for stop in (.01,.03,.06,.1,.2):
            lev=safe_leverage(wanted,1,stop/2,mmr=mmr)
            assert 1<=lev<=wanted
            if lev>1:  # isolated liquidation distance of a long and of a short (the closer one)
                assert (1/lev-mmr)/(1+mmr)>=stop+.01-1e-12 and (1/lev-mmr)/(1-mmr)>=stop+.01-1e-12

def test_entry_uses_symbol_bracket_and_falls_back_to_conservative_rate(tmp_path):
    async def run(name,brackets,atr):
        folder=tmp_path/name;folder.mkdir()
        l,e,s=setup(folder);l.armed=False;e.brackets=brackets
        await l.configure(dict(budget_usdt=100,max_notional=50,leverage=10,risk_percent=5,daily_loss_percent=10))
        l.armed=True;await l.enter({**s,'atr':atr})
        used=[p['leverage'] for m,path,p in e.calls if path=='/fapi/v1/leverage']
        fallback=l.store.db.execute("SELECT count(*) FROM events WHERE kind='REAL_BRACKET_UNAVAILABLE'").fetchone()[0]
        await l.shutdown();return used,fallback
    tier=lambda mmr,lev:[{'bracket':1,'initialLeverage':lev,'notionalCap':5000,'notionalFloor':0,'maintMarginRatio':mmr,'cum':0}]
    assert asyncio.run(run('cap',tier(.02,5),.01))==([5],0)  # capped at the symbol's maximum leverage
    assert asyncio.run(run('mmr',tier(.02,50),.06))==([6],0)  # 13 % stop, 2 % maintenance: 6x
    assert asyncio.run(run('none',None,.06))==([6],1)  # bracket unreadable: 2.5 %, never the old 0.5 % guess (7x)

def test_pre_entry_checks_skip_signal_and_keep_real_mode_on(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);original=e.call
        async def wide(method,path,params=None,signed=True):
            if path=='/fapi/v1/ticker/bookTicker':return {'bidPrice':'1','askPrice':'1.01'}
            return await original(method,path,params,signed)
        e.call=wide;await l.enter(s)
        assert l.armed and not l.state.get('position') and not [c for c in e.calls if c[0]=='POST']
        assert 'пропущен' in l.note and 'спред' in l.note
        assert 'SPREAD_TOO_WIDE' in l.store.db.execute("SELECT body FROM events WHERE kind='REAL_SIGNAL_SKIPPED'").fetchone()[0]
        e.call=original;l.available=1;l.reconcile_orig=l.reconcile
        async def poor():
            await l.reconcile_orig();l.available=1  # 1 USDT free: below Binance's 5 USDT minimum order
        l.reconcile=poor;await l.enter({**s,'created':time.time()})
        assert l.armed and 'минимума' in l.note and not [c for c in e.calls if c[1]=='/fapi/v1/order']
        l.reconcile=l.reconcile_orig
        async def refused(method,path,params=None,signed=True):
            if path=='/fapi/v1/leverage':raise LiveError(-4028)
            return await original(method,path,params,signed)
        e.call=refused;await l.enter({**s,'created':time.time()});assert l.armed and 'плечо' in l.note
        async def margin(method,path,params=None,signed=True):
            if path=='/fapi/v1/order' and method=='POST':raise LiveError(-2019)
            return await original(method,path,params,signed)
        e.call=margin  # a genuine order refusal is not a skip: it reaches the service, which stops real mode
        with pytest.raises(LiveError,match='-2019'):await l.enter({**s,'created':time.time()})
        await l.shutdown()
    asyncio.run(run())

def test_unknown_symbol_refreshes_exchange_info(tmp_path):
    async def run(folder):
        folder.mkdir();l,e,s=setup(folder);return l,e,s
    async def unknown():
        l,e,s=await run(tmp_path/'a');l.exchange={};l.exchange_time=time.time()-120;e.symbols=[]
        await l.enter(s);assert l.armed and 'не торгуется' in l.note
        await l.enter({**s,'created':time.time()})  # refreshed a moment ago: not asked again
        assert len([c for c in e.calls if c[1]=='/fapi/v1/exchangeInfo'])==1
        e.symbols=[INFO];l.exchange_time-=120;await l.enter({**s,'created':time.time()})  # listed since then
        assert l.state['position']['symbol']=='XUSDT'
        await l.shutdown()
    async def periodic():
        l,e,s=await run(tmp_path/'b');l.exchange_time=time.time()-7*3600
        await l.enter(s);assert [c for c in e.calls if c[1]=='/fapi/v1/exchangeInfo'] and l.state['position']
        await l.shutdown()
    asyncio.run(unknown());asyncio.run(periodic())

def test_new_key_allowed_after_trades_but_not_with_open_position(monkeypatch,tmp_path):
    import backend.multi_market.binance_live as module
    class Connection:
        async def clock(self):pass
        async def close(self):pass
        async def call(self,method,path,**kwargs):
            return {'/fapi/v3/account':{'availableBalance':'20'},'/fapi/v1/accountConfig':{'canTrade':True},
                '/fapi/v1/positionSide/dual':{'dualSidePosition':False},'/fapi/v1/multiAssetsMargin':{'multiAssetsMargin':False},
                '/fapi/v1/exchangeInfo':{'symbols':[INFO]}}[path]
    async def run(state):
        live=Live(Settings(),tmp_path/'key.sqlite');live.state=state;live.store.set('key_identity','old key')
        monkeypatch.setattr(module,'Client',lambda key,secret:Connection())
        async def reconcile():pass
        monkeypatch.setattr(live,'reconcile',reconcile)
        try:await live.connect('NEW_KEY','NEW_SECRET');return live.client is not None
        finally:
            live.state={};await live.shutdown()
    assert asyncio.run(run({'guards':[]}))  # state after a finished trade
    for state in ({'guards':[],'position':{'symbol':'XUSDT'}},{'guards':[],'intent':{'cid':'x'}}):
        with pytest.raises(LiveError,match='RECONNECT_ORIGINAL_KEY'):asyncio.run(run(state))

def test_stop_that_would_trigger_keeps_old_stop_or_closes_unprotected_position(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);p=l.state['position'];old=dict(e.guards);before=p['exchange_stop']
        e.reject_stop=True;p['stop']=.995
        await l.protect();await l.protect()  # replacement refused (-2021): the confirmed stop stays
        assert e.guards==old and p['exchange_stop']==before and l.state['guards']==list(old) and e.amount>0
        assert l.store.db.execute("SELECT count(*) FROM events WHERE kind='REAL_STOP_WOULD_TRIGGER'").fetchone()[0]==1
        e.guards.clear()  # no stop on the exchange any more and a new one is refused: close at market
        await l.reconcile()
        assert e.amount==0 and p['close_reason']=='STOP'
        await l.reconcile();assert l.state.get('position') is None and l.store.trades()[0]['reason']=='STOP'
        await l.shutdown()
    asyncio.run(run())

def test_flat_reading_keeps_stop_until_closing_fills_confirm(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);original=e.call;qty=e.amount
        async def late(method,path,params=None,signed=True):
            r=await original(method,path,params,signed)
            return r[:1] if path=='/fapi/v1/userTrades' else r
        e.call=late;e.amount=0.
        await l.reconcile()
        assert l.state['position']['flat_seen'] and e.guards and l.state['guards']
        assert not [c for c in e.calls if c[:2]==('DELETE','/fapi/v1/algoOrder')]
        e.amount=qty;await l.reconcile()  # the flat reading did not last: position open again
        assert 'flat_seen' not in l.state['position'] and e.guards
        e.call=original;e.amount=0.;await l.reconcile()
        assert l.state.get('position') is None and not e.guards
        await l.shutdown()
    asyncio.run(run())

def test_close_button_reports_refused_close(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);await l.enter(s);original=e.call;flatten=[False]
        async def refused(method,path,params=None,signed=True):
            if path=='/fapi/v1/order' and method=='POST':
                if flatten[0]:e.amount=0.
                raise LiveError(-2022)
            if path=='/fapi/v1/order' and method=='GET' and params['origClientOrderId'] not in e.orders:raise LiveError(-2013)
            return await original(method,path,params,signed)
        e.call=refused
        with pytest.raises(LiveError,match='CLOSE_REJECTED'):await l.close_now()
        assert l.state['position'] and e.amount>0 and e.guards and not l.armed and 'не принял' in l.note
        flatten[0]=True;l.state['position']['exit_rejected_at']=0  # the exchange stop closed it a moment earlier
        assert await l.close_now() is True and l.state.get('position') is None
        await l.shutdown()
    asyncio.run(run())

def test_position_management_runs_when_reconcile_keeps_failing(monkeypatch):
    import backend.multi_market.service as module
    from types import SimpleNamespace
    ticks=[];entered=[];events=[]
    class Stop(Exception):pass
    class FakeLive:
        client=object();last_sync=0;net_failures=0;armed=True;note=''
        def __init__(self):self.lock=asyncio.Lock();self.state={'position':{'symbol':'XUSDT'}}
        async def reconcile(self):raise LiveError(-1003)
        async def tick(self,*args):ticks.append(args)
        async def enter(self,signal):entered.append(signal)
        def save(self):pass
        def error(self,exc):self.armed=False;self.note=str(exc)
    async def stop(seconds):raise Stop
    async def run():
        s=module.Service.__new__(module.Service);s.live=FakeLive();s.markets={'XUSDT':{'symbol':'XUSDT'}}
        s.feed=SimpleNamespace(quotes={'XUSDT':{'bid':1}},now=lambda:1.);s.paper_exit_policy=SimpleNamespace(pin=lambda p,**kw:False)
        s.store=SimpleNamespace(event=lambda kind,body:events.append(kind));s.real_signals=asyncio.Queue();s.real_signals.put_nowait({'symbol':'XUSDT'})
        monkeypatch.setattr(module.asyncio,'sleep',stop)
        try:await s.real_execution()
        except Stop:pass
        return s
    s=asyncio.run(run())
    assert len(ticks)==1 and not entered and not s.live.armed and events==['REAL_STOPPED']


def test_losing_trade_pauses_coin_for_six_hours(tmp_path):
    async def run():
        l,e,s=setup(tmp_path);now=time.time()
        add=lambda symbol,closed,pnl:l.store.db.execute('INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',
            (symbol,closed-600,closed,json.dumps(dict(symbol=symbol,pnl=pnl,entry_order_id=closed))))
        add(s['symbol'],now-5*3600,-.5);add('OTHERUSDT',now-60,-.5);add(s['symbol'],now-60,1.2);l.store.db.commit()
        await l.enter({**s,'created':time.time()})
        assert l.armed and not l.state.get('position') and not [c for c in e.calls if c[0]=='POST']
        assert 'пауза 6 ч' in l.note and 'COIN_PAUSED_AFTER_LOSS' in l.store.db.execute(
            "SELECT body FROM events WHERE kind='REAL_SIGNAL_SKIPPED'").fetchone()[0]
        assert l.paused_until('OTHERUSDT',now) and l.paused_until(s['symbol'],now+3600+1) is None  # 6 h after the loss
        l.store.db.execute('DELETE FROM trades');l.store.db.commit()
        add(s['symbol'],now-7*3600,-.5);add(s['symbol'],now-60,1.2);l.store.db.commit()  # old loss, recent win: trades
        await l.enter({**s,'created':time.time()})
        assert l.state.get('position')
        await l.shutdown()
    asyncio.run(run())
