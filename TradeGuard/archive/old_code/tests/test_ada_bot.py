import asyncio
import json
from datetime import datetime, timezone

import httpx
import pytest

from backend.ada_bot.core import Config, Paper, Policy, down
from backend.ada_bot.live import RealGateway, TradingCredentials
from backend.market.models import Candle

LOT={'tick':0.0001,'step':1.0,'min_qty':1,'max_qty':100000,'min_notional':5}

def decision(t=100000, enter=True, atr=.003, weak=False):
    return {'ready':True,'bar':t,'enter':enter,'atr':atr,'initial_stop':.49,'weak':weak,
            'features':{'relative_volume':1.2},'checks':{}}


def test_paper_open_persist_fee_size_no_duplicate(tmp_path):
    bot=Paper(tmp_path/'p.db');bot.tick(100000,.5,.5001,decision(),LOT)
    p=bot.state['position'];assert p and p['qty']*p['entry']<=18
    assert p['qty']*p['risk_distance']<=.5
    assert bot.state['cash']==pytest.approx(20-p['entry_fee'])
    bot.db.close();bot=Paper(tmp_path/'p.db')
    bot.tick(100002,.5,.5001,decision(),LOT)
    assert bot.db.execute("SELECT COUNT(*) FROM events WHERE kind='OPEN'").fetchone()[0]==1


def test_stop_uses_current_worse_price_and_both_fees(tmp_path):
    b=Paper(tmp_path/'p.db');b.tick(100000,.5,.5001,decision(),LOT)
    p=dict(b.state['position']);b.tick(100002,.48,.4801,decision(),LOT)
    event=json.loads(b.db.execute("SELECT body FROM events WHERE kind='CLOSE'").fetchone()[0])
    assert event['exit']<.48 and event['reason']=='STOP'
    assert event['pnl']==pytest.approx((event['exit']-p['entry'])*p['qty']-p['entry_fee']-event['exit_fee'])
    assert b.state['cash']==pytest.approx(20+event['pnl'])


def test_trailing_stop_only_tightens(tmp_path):
    b=Paper(tmp_path/'p.db');b.tick(100000,.5,.5001,decision(),LOT)
    b.tick(100300,.52,.5201,decision(100300,False),LOT)
    stop=b.state['position']['stop'];assert stop>.49
    b.tick(100600,.519,.5191,decision(100600,False,atr=.008),LOT)
    assert b.state['position']['stop']==stop


@pytest.mark.parametrize('reason,elapsed,weak',[('TIME_6H',21600,False),('MOMENTUM_FADE',7200,True)])
def test_time_exits(tmp_path,reason,elapsed,weak):
    b=Paper(tmp_path/'p.db');b.tick(100000,.5,.5001,decision(),LOT)
    b.tick(100000+elapsed,.501,.5011,decision(100000+elapsed,False,weak=weak),LOT)
    event=json.loads(b.db.execute("SELECT body FROM events WHERE kind='CLOSE'").fetchone()[0])
    assert event['reason']==reason
    assert event['quality']=='GAPPED'
    assert b.summary()['gapped_trades']==1


def test_weak_before_two_hours_does_not_exit(tmp_path):
    b=Paper(tmp_path/'p.db');b.tick(100000,.5,.5001,decision(),LOT)
    b.tick(100300,.501,.5011,decision(100300,False,weak=True),LOT)
    assert b.state['position']


@pytest.mark.parametrize('case',['daily','pause','spread','stale','minimum'])
def test_entry_blocks(tmp_path,case):
    b=Paper(tmp_path/'p.db');lot=dict(LOT);ask=.5001
    if case=='daily':b.state['daily_losses'][str(100000//86400)]=10
    if case=='spread':ask=.51
    if case=='minimum':lot['min_notional']=100
    b.tick(100000,.5,ask,decision(99000 if case=='stale' else 100000),lot,paused=case=='pause')
    assert not b.state['position']


def test_config_change_cannot_mix_experiments(tmp_path):
    b=Paper(tmp_path/'p.db');b.save();b.db.close()
    with pytest.raises(ValueError,match='CONFIG_CHANGED'):Paper(tmp_path/'p.db',Config(capital=100))


def candles(tf,n,start=0):
    return [Candle(symbol='ADAUSDT',interval=tf,timestamp=datetime.fromtimestamp(start+i*int(tf)*60,timezone.utc),
                   open=.5+i*.0001,high=.502+i*.0001,low=.498+i*.0001,close=.501+i*.0001,volume=100+i%10) for i in range(n)]


def test_future_candle_cannot_affect_features_and_missing_htf():
    a,b=Policy(),Policy()
    for tf in ('5','15'):
        data=candles(tf,210 if tf=='15' else 630)
        a.feed(tf,data,189000)
        b.feed(tf,data+candles(tf,2,189000),189000)
    assert a.decision(189000)==b.decision(189000)
    assert a.decision(189000)['ready']
    c=Policy();c.feed('5',candles('5',630),189000)
    assert not c.decision(189000)['ready']


def test_sequential_and_batch_identical():
    a,b=Policy(),Policy()
    for tf in ('5','15'):
        data=candles(tf,210 if tf=='15' else 630)
        a.feed(tf,data,189000)
        for bar in data:b.feed(tf,[bar],bar.timestamp.timestamp()+int(tf)*60)
    assert a.decision(189000)==b.decision(189000)


def test_gap_rejected():
    p=Policy();data=candles('5',3)
    with pytest.raises(ValueError,match='CANDLE_GAP'):p.feed('5',[data[0],data[2]],1000)


def test_gateway_disabled_never_calls_transport(tmp_path):
    def transport(_):raise AssertionError('Network used')
    g=RealGateway(TradingCredentials('test','secret'),tmp_path/'live.db',transport=httpx.MockTransport(transport))
    with pytest.raises(RuntimeError,match='DISABLED'):
        asyncio.run(g.order(link='tgada-1',side='Buy',qty=10,stop=.49,reference_price=.5,lot=LOT))


def test_gateway_ack_not_fill_and_no_duplicate(tmp_path):
    calls=[]
    def transport(r):
        calls.append(json.loads(r.content));return httpx.Response(200,json={'retCode':0,'result':{'orderId':'1'}})
    g=RealGateway(TradingCredentials('test','secret'),tmp_path/'live.db',armed=True,transport=httpx.MockTransport(transport))
    args=dict(link='tgada-1',side='Buy',qty=10,stop=.49,reference_price=.5,lot=LOT)
    assert asyncio.run(g.order(**args))['status']=='ACK_NOT_FILL'
    assert calls[0]['stopLoss']=='0.49' and calls[0]['reduceOnly'] is False
    with pytest.raises(RuntimeError,match='RECONCILE'):asyncio.run(g.order(**args))
    assert len(calls)==1


def test_uncertain_post_not_retried_or_leaked(tmp_path):
    count=[]
    def transport(r):
        count.append(1);raise httpx.ReadTimeout('secret test signature')
    g=RealGateway(TradingCredentials('test','secret'),tmp_path/'live.db',armed=True,transport=httpx.MockTransport(transport))
    args=dict(link='tgada-1',side='Buy',qty=10,stop=.49,reference_price=.5,lot=LOT)
    with pytest.raises(RuntimeError,match='UNCERTAIN') as err:asyncio.run(g.order(**args))
    assert 'secret' not in str(err.value)
    with pytest.raises(RuntimeError,match='RECONCILE'):asyncio.run(g.order(**args))
    assert len(count)==1


def test_reduce_only_exit_and_tighten_guard(tmp_path):
    calls=[]
    def transport(r):
        calls.append(json.loads(r.content));return httpx.Response(200,json={'retCode':0,'result':{'orderId':'1'}})
    g=RealGateway(TradingCredentials('test','secret'),tmp_path/'live.db',armed=True,transport=httpx.MockTransport(transport))
    asyncio.run(g.order(link='tgada-close',side='Sell',qty=10,reference_price=.5,lot=LOT))
    assert calls[0]['reduceOnly'] and 'stopLoss' not in calls[0]
    with pytest.raises(ValueError,match='TIGHTEN'):
        asyncio.run(g.tighten_stop(old_stop=.49,new_stop=.48,current_price=.5,lot=LOT))


def test_decimal_quantization():
    assert down(.4999999,.0001)==.4999


def test_invalid_quote_rejected(tmp_path):
    b=Paper(tmp_path/'p.db')
    with pytest.raises(ValueError,match='QUOTE'):b.tick(100000,float('nan'),.5,decision(),LOT)


def test_partial_fill_reconciliation_uses_actual_quantity_deduplicates(tmp_path):
    def transport(r):
        if r.method=='POST':return httpx.Response(200,json={'retCode':0,'result':{'orderId':'1'}})
        if r.url.path.endswith('/realtime'):
            result={'list':[{'orderId':'1','orderLinkId':'tgada-1','orderStatus':'Cancelled','cumExecQty':'4'}]}
        else:
            fill={'execId':'a','orderId':'1','execType':'Trade','execQty':'4','execPrice':'.501','execFee':'.0011'}
            result={'list':[fill,fill]}
        return httpx.Response(200,json={'retCode':0,'result':result})
    g=RealGateway(TradingCredentials('test','secret'),tmp_path/'live.db',armed=True,transport=httpx.MockTransport(transport))
    asyncio.run(g.order(link='tgada-1',side='Buy',qty=10,stop=.49,reference_price=.5,lot=LOT))
    result=asyncio.run(g.reconcile('tgada-1'))
    assert result=={'status':'Cancelled','qty':4,'average_price':.501,'fees_usdt':.0011,'execution_count':1}


def test_order_absence_never_means_no_fill(tmp_path):
    def transport(r):
        return httpx.Response(200,json={'retCode':0,'result':{'orderId':'1','list':[]}})
    g=RealGateway(TradingCredentials('test','secret'),tmp_path/'live.db',armed=True,transport=httpx.MockTransport(transport))
    asyncio.run(g.order(link='tgada-1',side='Buy',qty=10,stop=.49,reference_price=.5,lot=LOT))
    with pytest.raises(RuntimeError,match='NOT_YET_RECONCILED'):asyncio.run(g.reconcile('tgada-1'))
    assert g.db.execute('SELECT status FROM intents').fetchone()[0]=='ACK_NOT_FILL'


def test_atomic_status_retries_windows_reader_lock(tmp_path,monkeypatch):
    from backend.ada_bot import __main__ as runtime
    original=runtime.os.replace;calls=[]
    def replace(a,b):
        calls.append(1)
        if len(calls)<3:raise PermissionError('reader lock')
        original(a,b)
    monkeypatch.setattr(runtime.os,'replace',replace)
    runtime.atomic_json(tmp_path/'status.json',{'status':'OK'})
    assert len(calls)==3 and json.loads((tmp_path/'status.json').read_text())=={'status':'OK'}
