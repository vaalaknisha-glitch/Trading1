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
    async def clock(self):pass
    async def close(self):pass
    async def call(self,method,path,params=None,signed=True):
        p=params or {};self.calls.append((method,path,p.copy()))
        if path=='/fapi/v3/account':return {'availableBalance':'20','canTrade':True}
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
                assert kw['research'] is True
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
    assert safe_leverage(10,.41565,.02361)==7  # BRUSDT 16.10: stop 11.4 % away, 10x would liquidate at ~9.5 %
    assert safe_leverage(10,1,.01)==10 and safe_leverage(3,1,.2)==2 and safe_leverage(3,1,.5)==1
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
