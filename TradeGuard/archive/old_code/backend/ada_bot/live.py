"""Opt-in real-order gateway. Never activated by the paper loop.

Write-ahead intent journal, no POST retries, exchange acknowledgements are not fills.
The caller must reconcile every intent and actual position before a subsequent action.
"""
import hashlib
import hmac
import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from urllib.parse import urlencode

import httpx


@dataclass(frozen=True)
class TradingCredentials:
    key: str = field(repr=False)
    secret: str = field(repr=False)
    testnet: bool = True


class RealGateway:
    def __init__(self, credentials, journal, *, armed=False, transport=None):
        self.credentials, self.armed, self.transport = credentials, armed, transport
        self.clock_offset = 0.0
        self.db = sqlite3.connect(journal)
        self.db.execute('CREATE TABLE IF NOT EXISTS intents (link TEXT PRIMARY KEY, body TEXT, status TEXT)')

    async def request(self, method, path, params):
        permitted_get = {'/v5/order/realtime','/v5/execution/list','/v5/position/list','/v5/user/query-api',
                         '/v5/account/wallet-balance','/v5/account/fee-rate'}
        permitted_post = {'/v5/order/create','/v5/position/trading-stop'}
        if (method == 'GET' and path not in permitted_get) or (method == 'POST' and path not in permitted_post) or method not in {'GET','POST'}:
            raise ValueError('ENDPOINT_FORBIDDEN')
        if not self.armed or not self.credentials.key or not self.credentials.secret:
            raise RuntimeError('REAL_EXECUTION_DISABLED')
        payload = urlencode(params) if method == 'GET' else json.dumps(params,separators=(',',':'),allow_nan=False)
        stamp = str(int((time.time()+self.clock_offset)*1000))
        signature = hmac.new(self.credentials.secret.encode(),(stamp+self.credentials.key+'5000'+payload).encode(),hashlib.sha256).hexdigest()
        headers = {'X-BAPI-API-KEY':self.credentials.key,'X-BAPI-SIGN':signature,
                   'X-BAPI-TIMESTAMP':stamp,'X-BAPI-RECV-WINDOW':'5000','Content-Type':'application/json'}
        host = 'https://api-testnet.bybit.com' if self.credentials.testnet else 'https://api.bybit.com'
        try:
            async with httpx.AsyncClient(transport=self.transport,timeout=10,follow_redirects=False,trust_env=False) as client:
                response = await client.request(method,host+path+('?' + payload if method == 'GET' else ''),
                    headers=headers,content=payload if method == 'POST' else None)
                response.raise_for_status()
                data=response.json()
                if data.get('retCode') != 0 or not isinstance(data.get('result'),dict):
                    raise ValueError()
                return data['result']
        except Exception:
            # No server error body, headers or request object can escape to logs/UI.
            raise RuntimeError('EXCHANGE_UNCERTAIN_RECONCILE_REQUIRED') from None

    async def order(self, *, link, side, qty, stop=None, reference_price, lot):
        """Caller must supply freshly validated limits. Does not infer a fill from ACK."""
        from .core import down
        if not self.armed: raise RuntimeError('REAL_EXECUTION_DISABLED')
        if not link.startswith('tgada-') or len(link)>36: raise ValueError('INVALID_ID')
        if side not in {'Buy','Sell'} or not all(math.isfinite(v) and v>0 for v in (qty,reference_price)):
            raise ValueError('INVALID_ORDER')
        if qty != down(qty,lot['step']) or qty>lot['max_qty']: raise ValueError('INVALID_LOT')
        if side == 'Buy' and (qty<lot['min_qty'] or qty*reference_price<lot['min_notional'] or qty*reference_price>18):
            raise ValueError('NOTIONAL_LIMIT')
        if side == 'Buy' and (stop is None or not math.isfinite(stop) or not 0 < stop < reference_price
                              or stop != down(stop,lot['tick']) or (reference_price-stop)*qty>0.5):
            raise ValueError('INVALID_PROTECTION')
        # Never retry an ambiguous request with a new ID; durable uncertainty blocks new writes.
        if self.db.execute("SELECT 1 FROM intents WHERE status != 'RECONCILED' LIMIT 1").fetchone():
            raise RuntimeError('RECONCILE_REQUIRED')
        body={'category':'linear','symbol':'ADAUSDT','side':side,'orderType':'Market','qty':str(qty),
              'positionIdx':0,'orderLinkId':link,'reduceOnly':side=='Sell'}
        if side=='Buy':
            # IOC limit caps entry price/notional; do not claim a market-price risk cap.
            price=down(reference_price,lot['tick'])
            if price<=stop:raise ValueError('INVALID_PROTECTION')
            body.update(orderType='Limit',price=str(price),timeInForce='IOC',
                        stopLoss=str(stop),tpslMode='Full',slOrderType='Market',slTriggerBy='LastPrice')
        self.db.execute('INSERT INTO intents VALUES(?,?,?)',(link,json.dumps(body),'UNCERTAIN'))
        self.db.commit()
        result = await self.request('POST','/v5/order/create',body)
        self.db.execute('UPDATE intents SET status=? WHERE link=?',('ACK_NOT_FILL',link));self.db.commit()
        return {'order_id':result.get('orderId'),'link':link,'status':'ACK_NOT_FILL'}

    async def inspect_order(self, link):
        if not self.db.execute('SELECT 1 FROM intents WHERE link=?',(link,)).fetchone():
            raise ValueError('UNKNOWN_LOCAL_INTENT')
        return await self.request('GET','/v5/order/realtime',{'category':'linear','symbol':'ADAUSDT','orderLinkId':link})

    async def reconcile(self, link):
        """Resolve terminal exchange status using actual, deduplicated execution records.

        Partial fills are returned as their actual quantity. Absence of an order is
        uncertainty, NOT rejection and never a reason to submit it again.
        """
        page = await self.inspect_order(link)
        rows = [r for r in page.get('list',[]) if r.get('orderLinkId')==link]
        if len(rows)!=1: raise RuntimeError('ORDER_NOT_YET_RECONCILED')
        order=rows[0]
        if order.get('orderStatus') not in {'Filled','Cancelled','Rejected','PartiallyFilledCanceled'}:
            raise RuntimeError('ORDER_NOT_TERMINAL')
        fills={};cursor=None
        for _ in range(20):
            params={'category':'linear','symbol':'ADAUSDT','orderId':order['orderId'],'limit':100}
            if cursor:params['cursor']=cursor
            page=await self.request('GET','/v5/execution/list',params)
            for r in page.get('list',[]):
                if r.get('orderId')==order['orderId'] and r.get('execType')=='Trade':fills[r['execId']]=r
            next_cursor=page.get('nextPageCursor')
            if not next_cursor:break
            if next_cursor==cursor:raise RuntimeError('EXECUTIONS_INCOMPLETE')
            cursor=next_cursor
        else:raise RuntimeError('EXECUTIONS_INCOMPLETE')
        qty=sum(float(r['execQty']) for r in fills.values())
        if not math.isclose(qty,float(order.get('cumExecQty') or 0),abs_tol=1e-9):
            raise RuntimeError('EXECUTIONS_INCOMPLETE')
        value=sum(float(r['execQty'])*float(r['execPrice']) for r in fills.values())
        fee=sum(float(r['execFee']) for r in fills.values())
        if not all(math.isfinite(x) for x in (qty,value,fee)):raise RuntimeError('INVALID_EXECUTIONS')
        # Caller must reconcile the resulting position/protection before issuing its next intent.
        self.db.execute('UPDATE intents SET status=? WHERE link=?',('RECONCILED',link));self.db.commit()
        return {'status':order['orderStatus'],'qty':qty,'average_price':value/qty if qty else None,
                'fees_usdt':fee,'execution_count':len(fills)}

    async def tighten_stop(self, *, old_stop, new_stop, current_price, lot):
        from .core import down
        if not all(math.isfinite(x) and x>0 for x in (old_stop,new_stop,current_price)):
            raise ValueError('INVALID_STOP')
        if not old_stop <= new_stop < current_price or new_stop != down(new_stop,lot['tick']):
            raise ValueError('STOP_CAN_ONLY_TIGHTEN')
        if self.db.execute("SELECT 1 FROM intents WHERE status != 'RECONCILED' LIMIT 1").fetchone():
            raise RuntimeError('RECONCILE_REQUIRED')
        return await self.request('POST','/v5/position/trading-stop',{'category':'linear','symbol':'ADAUSDT',
            'positionIdx':0,'tpslMode':'Full','stopLoss':str(new_stop),'slTriggerBy':'LastPrice'})
