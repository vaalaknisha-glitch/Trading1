import asyncio
import json
import httpx
import pytest

from backend.ada_bot.live import RealGateway, TradingCredentials
from backend.ada_bot.real_session import RealSession

LOT={'tick':.0001,'step':1.,'min_qty':1.,'max_qty':10000.,'min_notional':5.}
def decision(t,enter=True):
    return dict(ready=True,bar=t,enter=enter,atr=.003,initial_stop=.49,weak=False,
                features={'relative_volume':1.2},checks={})

class Exchange:
    def __init__(self):
        self.position={'positionIdx':0,'leverage':'1','size':'0','avgPrice':'0','stopLoss':'0','side':''}
        self.orders={};self.fills=[];self.writes=[];self.read_only=0;self.balance='20';self.protect=True
    def handle(self,r):
        path=r.url.path
        if r.method=='POST':
            body=json.loads(r.content);self.writes.append((path,body))
            if path.endswith('trading-stop'):
                self.position['stopLoss']=body['stopLoss'];result={}
            else:
                link=body['orderLinkId'];qty=body['qty'];order_id=str(len(self.orders)+1)
                self.orders[link]={'orderId':order_id,'orderLinkId':link,'orderStatus':'Filled','cumExecQty':qty}
                self.fills.append({'execId':order_id,'orderId':order_id,'execType':'Trade','execQty':qty,
                    'execPrice':'.5','execFee':str(float(qty)*.5*.00055),'side':body['side']})
                if body['side']=='Buy':self.position.update(size=qty,avgPrice='.5',side='Buy',stopLoss=body['stopLoss'] if self.protect else '0')
                else:self.position.update(size='0',avgPrice='0',side='',stopLoss='0')
                result={'orderId':order_id}
        elif path.endswith('query-api'):result={'readOnly':self.read_only}
        elif path.endswith('fee-rate'):result={'list':[{'takerFeeRate':'.00055'}]}
        elif path.endswith('position/list'):result={'list':[dict(self.position)]}
        elif path.endswith('wallet-balance'):result={'list':[{'totalAvailableBalance':self.balance}]}
        elif path.endswith('order/realtime'):
            link=r.url.params.get('orderLinkId');result={'list':[self.orders[link]] if link in self.orders else []}
        elif path.endswith('execution/list'):
            order_id=r.url.params.get('orderId');result={'list':[x for x in self.fills if not order_id or x['orderId']==order_id]}
        else:raise AssertionError(path)
        return httpx.Response(200,json={'retCode':0,'result':result})

def session(tmp_path,exchange):
    return RealSession(RealGateway(TradingCredentials('fake','fake-secret'),tmp_path/'real.db',armed=True,
                                  transport=httpx.MockTransport(exchange.handle)))

def test_real_full_lifecycle_actual_fees_and_reduce_only(tmp_path):
    e=Exchange();s=session(tmp_path,e)
    asyncio.run(s.tick(100000,.5,.5001,decision(100000),LOT))
    p=dict(s.state['position']);assert p['entry']==.5 and p['quality']=='ACTUAL_FILLS'
    assert e.writes[0][1]['stopLoss']=='0.49'
    d=decision(121600,False)
    asyncio.run(s.tick(121600,.501,.5011,d,LOT))
    assert s.state['position'] is None and s.state['trades']==1
    assert s.state['net_pnl']==pytest.approx(-p['entry_fee']*2)
    assert e.writes[-1][1]['reduceOnly'] is True

@pytest.mark.parametrize('case,reason',[('permission','PERMISSION'),('leverage','LEVERAGE'),('manual','MANUAL'),('hedge','ONE_WAY')])
def test_account_preflight_never_writes_on_invalid_account(tmp_path,case,reason):
    e=Exchange()
    if case=='permission':e.read_only=1
    if case=='leverage':e.position['leverage']='10'
    if case=='manual':e.position.update(size='10',side='Buy',avgPrice='.5',stopLoss='.49')
    if case=='hedge':e.position['positionIdx']=1
    s=session(tmp_path,e)
    with pytest.raises(RuntimeError,match=reason):asyncio.run(s.tick(100000,.5,.5001,decision(100000),LOT))
    assert not e.writes

def test_missing_protection_attempts_reduce_only_flatten_then_halts(tmp_path):
    e=Exchange();e.protect=False;s=session(tmp_path,e)
    with pytest.raises(RuntimeError,match='PROTECTION_FAILED'):
        asyncio.run(s.tick(100000,.5,.5001,decision(100000),LOT))
    assert len(e.writes)==2 and e.writes[1][1]['reduceOnly']
    assert s.state['position'] is None and s.state['halt']

def test_restart_recovers_owned_position_without_duplicate_entry(tmp_path):
    e=Exchange();s=session(tmp_path,e)
    asyncio.run(s.tick(100000,.5,.5001,decision(100000),LOT));s.db.close()
    s=session(tmp_path,e)
    asyncio.run(s.tick(100002,.5,.5001,decision(100000),LOT))
    assert len(e.writes)==1 and s.state['position']

def test_balance_below_minimum_skips(tmp_path):
    e=Exchange();e.balance='2';s=session(tmp_path,e)
    asyncio.run(s.tick(100000,.5,.5001,decision(100000),LOT))
    assert not e.writes and not s.state['position']

def test_daily_limit_prevents_order(tmp_path):
    e=Exchange();s=session(tmp_path,e);s.state['daily_losses'][str(100000//86400)]=10
    asyncio.run(s.tick(100000,.5,.5001,decision(100000),LOT))
    assert not e.writes

def test_real_trailing_verified_on_exchange(tmp_path):
    e=Exchange();s=session(tmp_path,e)
    asyncio.run(s.tick(100000,.5,.5001,decision(100000),LOT))
    asyncio.run(s.tick(100300,.52,.5201,decision(100300,False),LOT))
    assert s.state['position']['stop']>.49
    assert float(e.position['stopLoss'])==s.state['position']['stop']
