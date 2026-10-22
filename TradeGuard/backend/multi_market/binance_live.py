"""Explicitly armed Binance USDT-M execution. Credentials exist only in memory.

One owned position, one-way, isolated by default (cross only if the owner switches it); durable intent before every market order.
Unknown submissions are reconciled by client ID, never blindly retried.
"""
import asyncio
import copy
from decimal import Decimal,ROUND_DOWN,ROUND_UP
import hashlib
import hmac
import json
import time
from typing import Literal
import uuid
from urllib.parse import urlencode
import httpx
from pydantic import BaseModel,Field,ConfigDict
from .config import HOME
from .store import Store
from .dynamic_exit import apply_action,trail,target_hit,protect_profit
from . import keystore

# Binance: HTTP 5xx and these codes mean the request may still have been executed ("execution status unknown").
UNKNOWN_CODES=(-1000,-1001,-1006,-1007)
FALLBACK_MMR=.025  # maintenance margin rate used when the symbol's leverage bracket cannot be read

class LiveError(Exception):
    def __init__(self,code='NETWORK',detail='',status=None):
        self.code=code;self.detail=detail
        self.unknown=code=='NETWORK' or code in UNKNOWN_CODES or (status or 0)>=500
        # Never include signed URL, query, request or raw exchange message: detail is only error type + method + path.
        super().__init__(f'Binance: {code}'+(f' ({detail})' if detail else ''))

class SkipSignal(LiveError):
    """A pre-entry check failed before any order was sent: this signal is skipped, real mode stays on."""

SKIP_TEXT={'SYMBOL_UNAVAILABLE':'монета не торгуется на Binance Futures к USDT','SPREAD_TOO_WIDE':'слишком широкий спред',
    'BELOW_EXCHANGE_MINIMUM':'объём меньше биржевого минимума','LEVERAGE_NOT_CONFIRMED':'биржа не подтвердила плечо',
    'LEVERAGE_ABOVE_SYMBOL_MAX':'плечо выше допустимого для монеты','EXCHANGE_NOTIONAL_LIMIT':'объём выше биржевого предела для этого плеча',
    'COIN_PAUSED_AFTER_LOSS':'пауза 6 ч по монете после убыточной сделки'}
# Owner's rule (22.10): after a losing REAL trade a coin gets no new REAL entries for 6 h. PAPER is unaffected.
LOSS_PAUSE_SECONDS=6*3600

class Client:
    def __init__(self,key,secret,transport=None):
        if not isinstance(key,str) or not isinstance(secret,str):
            raise LiveError('CREDENTIAL_FORMAT')
        # Browser/clipboard input can carry leading/trailing whitespace or invisible BOM/ZWSP.
        # Binance returns -2014 when X-MBX-APIKEY has an invalid format, so normalize only
        # characters that cannot be part of a normal API credential.
        key=key.strip().replace('\ufeff','').replace('\u200b','')
        secret=secret.strip().replace('\ufeff','').replace('\u200b','')
        if not key or not secret:
            raise LiveError('EMPTY_CREDENTIALS')
        if any(ch.isspace() for ch in key):
            raise LiveError('API_KEY_HAS_WHITESPACE')
        self.key=key;self.secret=secret;self.offset=0
        self.http=httpx.AsyncClient(base_url='https://fapi.binance.com',trust_env=False,
            follow_redirects=False,timeout=10,transport=transport)
    async def call(self,method,path,params=None,signed=True,retried=False):
        params=dict(params or {});headers={}
        if signed:
            params.update(timestamp=int(time.time()*1000+self.offset),recvWindow=10000)
            q=urlencode(params);params['signature']=hmac.new(self.secret.encode(),q.encode(),hashlib.sha256).hexdigest()
            headers['X-MBX-APIKEY']=self.key
        for attempt in range(3):
            try:
                r=await self.http.request(method,path,params=params,headers=headers)
                body=r.json();break
            except (httpx.HTTPError,ValueError) as exc:
                # A read (GET) changes nothing on the exchange, so a short network failure is retried twice.
                # Orders and settings (POST/DELETE) are never resent here: their unknown result is reconciled by client ID.
                if method!='GET' or attempt==2:raise LiveError('NETWORK',f'{type(exc).__name__}, {method} {path}') from None
                await asyncio.sleep(.5*(attempt+1))
                if signed:
                    params.pop('signature',None);params.update(timestamp=int(time.time()*1000+self.offset))
                    q=urlencode(params);params['signature']=hmac.new(self.secret.encode(),q.encode(),hashlib.sha256).hexdigest()
        # Error codes are negative ints; some successful answers carry a string code (algo cancel: "code": "200").
        if r.status_code>=400 or isinstance(body,dict) and isinstance(body.get('code'),int) and body['code']<0:
            code=body.get('code',r.status_code) if isinstance(body,dict) else r.status_code
            # -1021: timestamp outside recvWindow (PC clock drift or a delayed send). Binance rejects such a
            # request before acting on it, so one retry with a fresh clock offset is safe for orders too.
            if code==-1021 and signed and not retried:
                await self.clock();params.pop('signature',None);return await self.call(method,path,params,signed,retried=True)
            raise LiveError(code,status=r.status_code)
        return body
    async def clock(self):
        # Keep the offset from the fastest of up to three round trips: a slow one skews the midpoint.
        best=None
        for _ in range(3):
            start=time.time()*1000;r=await self.call('GET','/fapi/v1/time',signed=False);end=time.time()*1000
            if best is None or end-start<best[0]:best=(end-start,r['serverTime']-(start+end)/2)
            if end-start<1000:break
        self.offset=best[1]
    async def close(self):
        self.key='';self.secret='';await self.http.aclose()

def quantize(value,step,up=False):
    v=Decimal(str(value));s=Decimal(str(step))
    if not v.is_finite() or not s.is_finite() or s<=0 or v<0:raise LiveError('INVALID_NUMBER')
    return format((v/s).to_integral_value(rounding=ROUND_UP if up else ROUND_DOWN)*s,'f')

class LiveSettings(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    budget_usdt:float=Field(20,gt=0)
    max_notional:float=Field(20,gt=0)
    leverage:int=Field(1,ge=1,le=125,strict=True)
    risk_percent:float=Field(5,gt=0,le=100)
    daily_loss_percent:float=Field(50,gt=0,le=100)
    stop_after_loss:bool=Field(True,strict=True)  # owner's switch: no new entries after a losing trade
    margin_mode:Literal['ISOLATED','CROSSED']='ISOLATED'  # CROSSED puts the whole futures balance behind the position
    @property
    def risk_usdt(self):return self.budget_usdt*self.risk_percent/100
    @property
    def daily_loss_usdt(self):return self.budget_usdt*self.daily_loss_percent/100

def order_size(info,price,atr,available,cap,risk,fee,leverage=1,initial_atr=2):
    f={v['filterType']:v for v in info['filters']}
    lot=f.get('MARKET_LOT_SIZE',f['LOT_SIZE']);step=lot['stepSize']
    if Decimal(step)<=0:lot=f['LOT_SIZE'];step=lot['stepSize']
    qty=quantize(min(cap/price,available*.95/(price/leverage+price*(fee+.0002)),risk/(initial_atr*atr+price*2*(fee+.0002)),float(lot['maxQty'])),step)
    minimum=float(f.get('MIN_NOTIONAL',{}).get('notional',f.get('NOTIONAL',{}).get('minNotional',0)))
    if float(qty)<float(lot['minQty']) or float(qty)*price<minimum:raise SkipSignal('BELOW_EXCHANGE_MINIMUM')
    return qty,f['PRICE_FILTER']['tickSize']

def safe_leverage(leverage,price,atr,initial_atr=2,mmr=FALLBACK_MMR,buffer=.01,max_leverage=125):
    # Isolated liquidation sits (1/leverage - mmr)/(1 -/+ mmr) away from entry (long/short; the short side is closer).
    # Keep it beyond the initial stop with a buffer, otherwise Binance liquidates the position before the stop can close it
    # (BRUSDT 16.10: stop 11.4 %, 10x). mmr is the symbol's real maintenance rate (leverageBracket), not a guess.
    gap=initial_atr*atr/price+buffer
    return max(1,min(leverage,max_leverage,int(1/(mmr+gap*(1+mmr)))))

class Live:
    def __init__(self,config,path=None):
        self.config=config;self.store=Store(path or HOME/'live.sqlite');self.client=None
        self.store.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS live_fill_once ON trades(symbol,json_extract(body,'$.entry_order_id'))")
        self.store.db.commit()
        self.armed=False;self.lock=asyncio.Lock();self.state=self.store.get('state',{})
        self.note='Ключ не подключён';self.available=None;self.daily=None;self.exchange={};self.exchange_time=0;self.brackets={};self.hedge_mode=False
        self.limits=LiveSettings(**self.store.get('limits',{}));self.last_sync=0;self.net_failures=0;self.fees_backfilled=False
        self.fault=False  # set when a failure stops real mode while a position is open: the stop is pulled to breakeven
        if self.state.get('position'):self.state['position']['quality']='GAPPED'
    def save(self):self.store.set('state',self.state)
    @property
    def max_notional(self):return self.limits.max_notional
    @property
    def risk(self):return self.limits.risk_usdt
    @property
    def daily_limit(self):return self.limits.daily_loss_usdt
    async def configure(self,limits):
        async with self.lock:
            if self.armed or self.state.get('position') or self.state.get('intent'):raise LiveError('PAUSE_AND_FLATTEN_BEFORE_SETTINGS')
            self.limits=LiveSettings.model_validate(limits)
            self.store.set('limits',self.limits.model_dump())
            return self.status()
    def status(self):
        return dict(connected=self.client is not None,armed=self.armed,note=self.note,
            position=self.state.get('position'),pending=self.state.get('intent') is not None,
            available_usdt=self.available,account_daily_net_usdt=self.daily,
            max_notional=self.max_notional,risk=self.risk,daily_limit=self.daily_limit,
            leverage=self.limits.leverage,settings=self.limits.model_dump(),max_positions=1,last_sync=self.last_sync,
            trades=self.store.trades(),mode='REAL',key_saved=keystore.saved(),position_mode='HEDGE' if self.hedge_mode else 'ONE_WAY',automatic_exit_retraining=True,
            exit_training_labels='Observed quote counterfactuals; modeled costs, not actual execution PnL')
    async def connect(self,key,secret):
        async with self.lock:
            if self.client:raise LiveError('ALREADY_CONNECTED')
            c=Client(key,secret)
            try:
                await c.clock();account=await c.call('GET','/fapi/v3/account')
                config=await c.call('GET','/fapi/v1/accountConfig')
                mode=await c.call('GET','/fapi/v1/positionSide/dual')
                multi=await c.call('GET','/fapi/v1/multiAssetsMargin')
                if config.get('canTrade') is False:raise LiveError('TRADING_PERMISSION_REQUIRED')
                self.hedge_mode=bool(mode.get('dualSidePosition'))
                if multi.get('multiAssetsMargin') is True:raise LiveError('SINGLE_ASSET_MODE_REQUIRED')
                identity=hashlib.sha256(key.encode()).hexdigest()
                # Only an open position or an unresolved order binds the bot to the key it was made with
                # (state also keeps an empty guard list after every trade, which must not lock the key forever).
                if (self.state.get('position') or self.state.get('intent')) and self.store.get('key_identity')!=identity:raise LiveError('RECONNECT_ORIGINAL_KEY')
                self.exchange={r['symbol']:r for r in (await c.call('GET','/fapi/v1/exchangeInfo',signed=False))['symbols']};self.exchange_time=time.time()
                self.store.set('key_identity',identity);self.client=c
                await self.reconcile();self.note='Подключено. Реальные входы выключены'
            except Exception:
                self.client=None;await c.close();raise
    async def arm(self,enabled):
        async with self.lock:
            if not enabled:self.armed=False;self.note='Новые реальные входы остановлены; защита позиции работает';return
            if not self.client:raise LiveError('CONNECT_KEY_FIRST')
            await self.reconcile()
            if self.state.get('intent'):raise LiveError('UNRESOLVED_ORDER')
            if self.state.get('position') and self.state['position'].get('uncertain'):raise LiveError('POSITION_REQUIRES_REVIEW')
            await self.ensure_exclusive()
            self.armed=True;self.fault=False;self.note='Реальная торговля включена'
    def position_side(self,side):
        return side if self.hedge_mode else 'BOTH'
    async def ensure_exclusive(self):
        p=self.state.get('position');owned_side=self.position_side(p['side']) if p else None
        for r in await self.client.call('GET','/fapi/v3/positionRisk'):
            if float(r['positionAmt']) and (not p or r['symbol']!=p['symbol'] or r.get('positionSide','BOTH')!=owned_side):raise LiveError('OTHER_ACCOUNT_POSITIONS')
        for r in await self.client.call('GET','/fapi/v1/openOrders'):
            raise LiveError('OTHER_ACCOUNT_ORDERS')
        for r in await self.client.call('GET','/fapi/v1/openAlgoOrders'):
            if r.get('clientAlgoId') not in self.state.get('guards',[]):raise LiveError('OTHER_ACCOUNT_ALGO_ORDERS')
    async def cancel_guards(self,keep=()):
        for cid in list(self.state.get('guards',[])):
            if cid in keep:continue
            try:await self.client.call('DELETE','/fapi/v1/algoOrder',{'clientAlgoId':cid})
            except LiveError as exc:
                if exc.code not in (-2011,-2013):raise
            self.state['guards'].remove(cid);self.save()
    async def protect(self,fallback=True):
        p=self.state['position'];desired=quantize(p['stop'],p['tick'],up=p['side']=='LONG')
        # Never cancel the previous confirmed stop before the replacement is confirmed.
        if desired==p.get('exchange_stop') and self.state.get('guards'):return
        cid='tgmm-s-'+uuid.uuid4().hex[:24]
        self.state.setdefault('guards',[]).append(cid);self.save()
        params=dict(symbol=p['symbol'],side='SELL' if p['side']=='LONG' else 'BUY',
            algoType='CONDITIONAL',type='STOP_MARKET',positionSide=p.get('position_side',self.position_side(p['side'])),quantity=p['qty'],
            triggerPrice=desired,workingType='CONTRACT_PRICE',clientAlgoId=cid)
        if not self.hedge_mode:params['reduceOnly']='true'
        try:created=await self.client.call('POST','/fapi/v1/algoOrder',params)
        except LiveError as exc:
            # -2021: the tick-rounded stop would trigger at once. Repeating it every cycle used to stop real mode.
            # A confirmed older stop stays in place; with no stop on the exchange the position is closed at market.
            # The entry path (fallback=False) keeps its own two tries and the safety close.
            if exc.code!=-2021 or not fallback:raise
            self.state['guards'].remove(cid);self.save()
            active=bool(p.get('exchange_stop') and self.state.get('guards'))
            if p.get('stop_rejected')!=desired:
                p['stop_rejected']=desired;self.save()
                self.store.event('REAL_STOP_WOULD_TRIGGER',dict(symbol=p['symbol'],stop=desired,kept=p.get('exchange_stop') if active else None))
            if not active:await self.close_position('STOP')
            return
        p.pop('stop_rejected',None)
        status=created.get('algoStatus') if isinstance(created,dict) else None
        # The create response already carries the status. Binance's algo service can answer "not found" to a query
        # sent milliseconds after creation, so a query is only a fallback and is retried briefly.
        for wait in (0,.3,.7,1.5):
            if status in ('NEW','WORKING'):break
            await asyncio.sleep(wait)
            try:status=(await self.client.call('GET','/fapi/v1/algoOrder',{'clientAlgoId':cid})).get('algoStatus')
            except LiveError as exc:
                if exc.code not in (-2013,-2011):raise
        else:raise LiveError('STOP_NOT_CONFIRMED',f'algoStatus={status}')
        p['exchange_stop']=desired;self.save();await self.cancel_guards(keep=(cid,))
    async def submit_market(self,kind,params,context=None):
        cid='tgmm-'+kind+'-'+uuid.uuid4().hex[:23]
        params={**params,'type':'MARKET','newClientOrderId':cid,'newOrderRespType':'RESULT'}
        params.setdefault('positionSide','BOTH')
        self.state['intent']=dict(kind=kind,cid=cid,symbol=params['symbol'],created=time.time(),context=context);self.save()
        try:await self.client.call('POST','/fapi/v1/order',params)
        except LiveError as exc:
            if isinstance(exc.code,int) and exc.code<0 and not exc.unknown:
                # Binance answered with a refusal code: the order was not accepted, so there is nothing to reconcile.
                # Typical case: the exchange stop closed the position a moment before the bot's own market close.
                self.state.pop('intent',None);self.save()
                self.store.event('REAL_ORDER_REJECTED',dict(kind=kind,symbol=params['symbol'],code=exc.code))
                if kind=='exit' and self.state.get('position'):
                    # Reconcile at once: if the position is already flat it is booked; if not, the close is retried later.
                    self.state['position']['exit_rejected_at']=time.time();self.save();self.last_sync=0;return
                raise
            # No answer (network), HTTP 5xx or -1000/-1001/-1006/-1007: the order may have been accepted. Resolve by the same ID.
            self.armed=False;self.note='Проверяем неизвестный результат ордера; повторный вход запрещён'
        await self.resolve_intent()
    async def resolve_intent(self):
        intent=self.state.get('intent')
        if not intent:return
        try:r=await self.client.call('GET','/fapi/v1/order',dict(symbol=intent['symbol'],origClientOrderId=intent['cid']))
        except LiveError as exc:
            if exc.code==-2013 and time.time()-intent['created']>30:
                # Binance still has no order with this ID long after it was sent: the order never reached the exchange.
                self.store.event('REAL_ORDER_NOT_FOUND',dict(kind=intent['kind'],symbol=intent['symbol']))
                self.state.pop('intent',None);self.save();return
            self.armed=False;raise LiveError('ORDER_RESULT_UNKNOWN',str(exc.code)) from None
        if r['status'] not in ('FILLED','CANCELED','EXPIRED','REJECTED','EXPIRED_IN_MATCH'):
            # Cancel remaining quantity before adopting a partial fill. No duplicate entry.
            self.armed=False
            await self.client.call('DELETE','/fapi/v1/order',dict(symbol=intent['symbol'],origClientOrderId=intent['cid']))
            r=await self.client.call('GET','/fapi/v1/order',dict(symbol=intent['symbol'],origClientOrderId=intent['cid']))
            if r['status'] not in ('FILLED','CANCELED','EXPIRED','REJECTED','EXPIRED_IN_MATCH'):raise LiveError('ORDER_NOT_FINAL')
        quantity=float(r.get('executedQty',0))
        if intent['kind']=='entry' and quantity>0:
            ctx=intent['context'];price=float(r.get('avgPrice',0))
            if price<=0:raise LiveError('FILL_PRICE_UNKNOWN')
            d=1 if ctx['side']=='LONG' else -1;distance=self.config.initial_atr*ctx['atr']
            p=dict(symbol=intent['symbol'],side=ctx['side'],position_side=self.position_side(ctx['side']),qty=r['executedQty'],entry=price,
                opened=float(r.get('updateTime',int(time.time()*1000)))/1000,stop=price-d*distance,
                initial_stop=price-d*distance,target=price+d*self.config.reward_r*distance,
                best=price,atr=ctx['atr'],tick=ctx['tick'],quality='OBSERVED_QUOTES',last_quote=time.time(),
                submitted=intent['created'],limits=ctx.get('limits',self.limits.model_dump()),
                entry_order_id=r['orderId'],signal_id=ctx['signal_id'],decision=ctx['decision'],unrealized=0.)
            self.state['position']=p;self.store.event('REAL_ENTRY',p)
        self.state.pop('intent',None);self.save()
        if intent['kind']=='exit' and self.state.get('position'):
            if quantity>0:self.state['position']['awaiting_flat']=True
            else:
                # EXPIRED/CANCELED/REJECTED with nothing filled: the position is still open. Waiting for "flat" here froze
                # its management for good; treat it like a refused close instead, so exits are retried.
                self.state['position']['exit_rejected_at']=time.time();self.last_sync=0
                self.store.event('REAL_ORDER_REJECTED',dict(kind='exit',symbol=intent['symbol'],status=r['status']))
            self.save()
        if intent['kind']=='entry' and quantity>0:
            for attempt in (1,2):
                try:await self.protect(fallback=False);break
                except LiveError as exc:
                    self.store.event('REAL_PROTECTION_FAILURE',dict(attempt=attempt,symbol=intent['symbol'],error=str(exc)))
                    if attempt==2:
                        self.armed=False;self.note=f'Не подтверждён биржевой стоп ({exc}): позиция бота закрыта'
                        await self.close_position('PROTECTION_FAILURE')
    async def convert_fees(self,trade):
        # Fees paid in BNB (Binance fee discount) are converted to USDT at the current BNB price, as Binance's own
        # position history does; the rate is stored with the trade. Without a rate the result stays unknown.
        try:
            rates={}
            for f in trade['fills']:
                a=f.get('commissionAsset')
                if a and a!='USDT' and a not in rates:
                    rates[a]=float((await self.client.call('GET','/fapi/v1/ticker/price',{'symbol':a+'USDT'},signed=False))['price'])
            fees=sum(float(f['commission'])*(1 if f.get('commissionAsset')=='USDT' else rates[f['commissionAsset']]) for f in trade['fills'])
            trade['fees_usdt']=fees;trade['fee_rates_usdt']=rates
            trade['pnl']=sum(float(f['realizedPnl']) for f in trade['fills'])-fees
        except (LiveError,KeyError,ValueError,TypeError):pass
    async def backfill_fees(self):
        rows=self.store.db.execute("SELECT id,body FROM trades WHERE json_extract(body,'$.pnl') IS NULL AND json_extract(body,'$.fills') IS NOT NULL").fetchall()
        for id,body in rows:
            trade=json.loads(body);await self.convert_fees(trade)
            if trade.get('pnl') is not None:
                with self.store.db:self.store.db.execute('UPDATE trades SET body=? WHERE id=?',(json.dumps(trade),id))
    async def close_position(self,reason):
        p=self.state.get('position')
        if not p or self.state.get('intent'):return
        p['close_reason']=reason;self.save()
        params=dict(symbol=p['symbol'],side='SELL' if p['side']=='LONG' else 'BUY',quantity=p['qty'],positionSide=p.get('position_side',self.position_side(p['side'])))
        if not self.hedge_mode:params['reduceOnly']='true'
        await self.submit_market('exit',params)
    async def close_now(self):
        # Owner's "close at market" button: entries stop, the bot's position is closed with a reduce-only market order.
        # The exchange stop is cancelled by reconcile once Binance shows the position flat.
        async with self.lock:
            self.armed=False
            if not self.client:raise LiveError('CONNECT_KEY_FIRST')
            await self.resolve_intent()
            if not self.state.get('position'):
                self.note='Открытой позиции бота нет; новые входы остановлены';return False
            started=time.time();await self.close_position('MANUAL_CLOSE');self.last_sync=0
            p=self.state.get('position')
            if p and p.get('exit_rejected_at',0)>=started:
                # submit_market books a refusal (or a close that filled nothing) without raising; the button must not report success.
                # A refusal because the exchange stop closed the position a moment earlier is a success: check Binance first.
                try:await self.reconcile()
                except LiveError:pass
                p=self.state.get('position')
            if p and p.get('exit_rejected_at',0)>=started and not p.get('flat_seen'):
                self.note='Binance не принял закрытие: позиция ещё открыта, биржевой стоп стоит. Новые входы остановлены'
                raise LiveError('CLOSE_REJECTED')
            self.note='Позиция закрыта по рынку вашей кнопкой; новые входы остановлены';return True
    def breakeven(self,p):
        # Entry price plus both legs of fees and slippage: a stop there closes at about zero after costs.
        d=1 if p['side']=='LONG' else -1;cost=2*(self.config.fee+self.config.slippage)
        return p['entry']*(1+d*cost)
    def pull_to_breakeven(self,p,price,atr):
        # Only when price is clearly past breakeven, so the new stop is not hit by the very next tick.
        d=1 if p['side']=='LONG' else -1;level=self.breakeven(p)
        if d*(price-level)<.5*atr or d*(p['stop']-level)>=0:return False
        p['stop']=level;self.store.event('REAL_BREAKEVEN_ON_FAILURE',dict(symbol=p['symbol'],stop=level,price=price));return True
    async def reconcile(self):
        if not self.client:return
        await self.client.clock()
        await self.resolve_intent()
        account=await self.client.call('GET','/fapi/v3/account');self.available=float(account['availableBalance'])
        now=time.time();income=await self.client.call('GET','/fapi/v1/income',dict(startTime=int(now//86400*86400*1000),limit=1000))
        if len(income)>=1000:raise LiveError('INCOME_PAGINATION_REQUIRED')
        self.daily=sum(float(r['income']) for r in income if r.get('asset')=='USDT' and r['incomeType'] in ('REALIZED_PNL','COMMISSION','FUNDING_FEE'))
        p=self.state.get('position')
        if p:
            rows=await self.client.call('GET','/fapi/v3/positionRisk',{'symbol':p['symbol']})
            expected_side=p.get('position_side',self.position_side(p['side']))
            current=next((r for r in rows if r.get('positionSide','BOTH')==expected_side),{})
            amount=float(current.get('positionAmt',0));expected=float(p['qty'])*(1 if p['side']=='LONG' else -1)
            if amount!=0 and p.pop('flat_seen',None) is not None:self.save()  # a flat reading that did not last
            if amount==0:
                fills=await self.client.call('GET','/fapi/v1/userTrades',dict(symbol=p['symbol'],startTime=int(p.get('submitted',p['opened'])*1000)-1000,limit=1000))
                # Dedicated-symbol ownership is required. Preserve fills and their currencies explicitly.
                if len(fills)>=1000:raise LiveError('FILL_PAGINATION_REQUIRED')
                owned=[r for r in fills if r.get('positionSide','BOTH')==p.get('position_side',self.position_side(p['side']))]
                missing='FILLS_NOT_READY' if not owned or not any(r['orderId']==p['entry_order_id'] for r in owned) else \
                    'FILLS_INCOMPLETE' if abs(sum(float(r['qty'])*(1 if r['side']=='BUY' else -1) for r in owned))>1e-8 else None
                if missing:
                    # Owner's choice 19.10: Binance shows the position flat a few seconds before the closing fill appears
                    # in the trade history. Wait up to 2 minutes (the position stays booked, so no new entry), then stop as before.
                    first=p.setdefault('flat_seen',now);self.save()
                    if now-first<120:
                        self.note='Позиция закрыта на бирже, ждём сделку в истории Binance';self.last_sync=now;return
                    raise LiveError(missing)
                # The stop is cancelled only once the closing fills confirm the position is really flat.
                await self.cancel_guards()
                fees=sum(float(r['commission']) for r in owned if r.get('commissionAsset')=='USDT')
                pnl=sum(float(r['realizedPnl']) for r in owned)-fees
                foreign_fees=any(r.get('commissionAsset')!='USDT' and float(r['commission'])!=0 for r in owned)
                trade={**p,'closed':now,'reason':p.get('close_reason','EXCHANGE_EXIT'),'pnl':None if foreign_fees else pnl,
                    'fees_usdt':fees,'funding_included':False,'fills':[{k:r.get(k) for k in ('id','orderId','price','qty','commission','commissionAsset','realizedPnl','time','positionSide')} for r in owned]}
                if foreign_fees:await self.convert_fees(trade)
                with self.store.db:self.store.db.execute('INSERT OR IGNORE INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',
                    (p['symbol'],p['opened'],now,__import__('json').dumps(trade)))
                self.state.pop('position');self.save()
                if p.get('flat_seen'):self.note='Реальная торговля включена' if self.armed else 'Сделка записана'
                if self.limits.stop_after_loss and (trade['pnl'] is None or trade['pnl']<0):
                    self.armed=False;self.note='Сделка закрыта в минус: новые входы остановлены (включена остановка после стоп-лосса)'
            elif abs(amount-expected)>max(1e-9,abs(expected)*1e-8):
                p['uncertain']=True;self.save();self.armed=False;raise LiveError('POSITION_CHANGED_EXTERNALLY')
            else:
                p['unrealized']=float(current.get('unRealizedProfit',0));self.save()
                if not p.get('uncertain'):
                    guards=await self.client.call('GET','/fapi/v1/openAlgoOrders',{'symbol':p['symbol']})
                    if not any(r.get('clientAlgoId') in self.state.get('guards',[]) for r in guards):
                        p.pop('exchange_stop',None);await self.protect()
        if not self.fees_backfilled:self.fees_backfilled=True;await self.backfill_fees()
        if self.daily<=-self.daily_limit:
            self.armed=False;self.note='Дневной предел убытка достигнут'
        self.last_sync=time.time()
    async def enter(self,signal):
        async with self.lock:
            if not self.armed or not self.client or self.state.get('position') or self.state.get('intent'):return
            if time.time()-signal['created']>15:return
            await self.reconcile();await self.ensure_exclusive()
            if not self.armed:return
            try:await self.open_position(signal)
            except SkipSignal as exc:
                # Checks before any order: this signal is skipped, real mode stays on (until 19.10 each of these stopped it).
                self.store.event('REAL_SIGNAL_SKIPPED',dict(symbol=signal['symbol'],side=signal['side'],reason=exc.code,detail=exc.detail))
                self.note=f'Реальная торговля включена. Сигнал {signal["symbol"]} пропущен: {SKIP_TEXT.get(exc.code,exc.code)}'+(f' (до {exc.detail})' if exc.code=='COIN_PAUSED_AFTER_LOSS' else '')
    async def refresh_exchange(self,symbol):
        # Symbol list is refreshed every 6 h and once when a signal names an unknown symbol (new listings after a
        # saved key reconnects). A failed refresh keeps the list already loaded.
        now=time.time()
        if now-self.exchange_time<6*3600 and (symbol in self.exchange or now-self.exchange_time<60):return
        try:rows=(await self.client.call('GET','/fapi/v1/exchangeInfo',signed=False))['symbols']
        except (LiveError,KeyError,TypeError):return
        self.exchange={r['symbol']:r for r in rows};self.exchange_time=now
    async def bracket(self,symbol,notional):
        # Real maintenance margin rate and leverage cap of the tier covering the planned notional (signed leverageBracket,
        # cached 6 h). Unreadable: an older cached copy, else a conservative 2.5 % rate.
        cached=self.brackets.get(symbol)
        if not cached or time.time()-cached[0]>6*3600:
            try:
                r=await self.client.call('GET','/fapi/v1/leverageBracket',{'symbol':symbol})
                row=next(x for x in (r if isinstance(r,list) else [r]) if x.get('symbol')==symbol)
                tiers=sorted((float(b['notionalCap']),float(b['maintMarginRatio']),int(b['initialLeverage'])) for b in row['brackets'])
                if not tiers or any(not 0<m<1 or lev<1 for cap,m,lev in tiers):raise ValueError('bracket')
                cached=self.brackets[symbol]=(time.time(),tiers)
            except (LiveError,StopIteration,KeyError,ValueError,TypeError,AttributeError):
                if not cached:
                    self.store.event('REAL_BRACKET_UNAVAILABLE',dict(symbol=symbol,mmr=FALLBACK_MMR));return FALLBACK_MMR,125
        cap,mmr,lev=next((t for t in cached[1] if t[0]>=notional),cached[1][-1])
        return mmr,lev
    def paused_until(self,symbol,now):
        # Unknown result (late fills, fees not readable) counts as a loss, as stop_after_loss does.
        rows=self.store.db.execute("SELECT closed FROM trades WHERE symbol=? AND closed>=? AND "
            "(json_extract(body,'$.pnl') IS NULL OR json_extract(body,'$.pnl')<0)",(symbol,now-LOSS_PAUSE_SECONDS)).fetchall()
        return max(r[0] for r in rows)+LOSS_PAUSE_SECONDS if rows else None
    async def open_position(self,signal):
        symbol=signal['symbol']
        until=self.paused_until(symbol,time.time())
        if until:raise SkipSignal('COIN_PAUSED_AFTER_LOSS',time.strftime('%H:%M UTC',time.gmtime(until)))
        await self.refresh_exchange(symbol);info=self.exchange.get(symbol,{})
        if info.get('status')!='TRADING' or info.get('quoteAsset')!='USDT':raise SkipSignal('SYMBOL_UNAVAILABLE')
        fees=await self.client.call('GET','/fapi/v1/commissionRate',{'symbol':symbol})
        quote=await self.client.call('GET','/fapi/v1/ticker/bookTicker',{'symbol':symbol},signed=False)
        bid,ask=float(quote['bidPrice']),float(quote['askPrice'])
        if not 0<bid<=ask or (ask-bid)/bid*10000>self.config.max_spread_bps:raise SkipSignal('SPREAD_TOO_WIDE')
        price=ask if signal['side']=='LONG' else bid
        mmr,max_leverage=await self.bracket(symbol,self.max_notional)
        leverage=safe_leverage(self.limits.leverage,price,signal['atr'],self.config.initial_atr,mmr=mmr,max_leverage=max_leverage)
        qty,tick=order_size(info,price,signal['atr'],min(self.available,self.limits.budget_usdt),self.max_notional,min(self.risk,self.daily_limit+self.daily),float(fees['takerCommissionRate']),leverage,self.config.initial_atr)
        try:await self.client.call('POST','/fapi/v1/marginType',{'symbol':symbol,'marginType':self.limits.margin_mode})
        except LiveError as exc:
            if exc.code!=-4046:raise
        try:confirmed=await self.client.call('POST','/fapi/v1/leverage',{'symbol':symbol,'leverage':leverage})
        except LiveError as exc:
            if exc.code==-4028:raise SkipSignal('LEVERAGE_ABOVE_SYMBOL_MAX',f'{leverage}x') from None
            raise
        if confirmed.get('leverage')!=leverage:raise SkipSignal('LEVERAGE_NOT_CONFIRMED')
        if float(qty)*price>float(confirmed.get('maxNotionalValue','inf')):raise SkipSignal('EXCHANGE_NOTIONAL_LIMIT')
        await self.submit_market('entry',dict(symbol=symbol,side='BUY' if signal['side']=='LONG' else 'SELL',quantity=qty,positionSide=self.position_side(signal['side'])),{**signal,'tick':tick,'limits':{**self.limits.model_dump(),'leverage':leverage}})
    async def tick(self,s,q,now,policy):
        async with self.lock:
            p=self.state.get('position')
            if not self.client or not p or self.state.get('intent') or p.get('uncertain') or p.get('awaiting_flat'):return
            if s['symbol']!=p['symbol'] or now-q['received']>10 or not -2<=now-q['t']<=10:return
            d=1 if p['side']=='LONG' else -1;price=q['bid'] if d==1 else q['ask'];a=s.get('atr') or p['atr']
            if now-p['last_quote']>15:p['quality']='GAPPED'
            p['last_quote']=now;p['last_price']=price
            if self.fault and not self.armed:self.pull_to_breakeven(p,price,a)
            if now-p.get('exit_rejected_at',0)<15:return
            reason='STOP' if d*(price-p['stop'])<=0 else 'TARGET' if target_hit(p,price) else 'TIME' if now-p['opened']>=self.config.max_hold_hours*3600 else None
            if reason=='STOP':
                await self.stop_hit(p,reason,now);return
            if p.pop('stop_seen',None) is not None:p.pop('close_reason',None)
            if reason:await self.close_position(reason);return
            if now-p['opened']>=300 and 0<=now-s.get('t',0)<=90 and s.get('t',0)>p.get('last_policy_candle',0):
                # GAPPED marks the trade record only. The quote checked above is fresh, so the exit model decides on the
                # present state; until 19.10 one gap >15 s switched AI exits off for the rest of the trade (BNBUSDT 18.10).
                state={**p,'quality':'OBSERVED_QUOTES','d':d,'risk':abs(p['entry']-p['initial_stop']),'config':self.config.model_dump()}
                # research=False: when the router falls back to the legacy model (no activated sequential model), a model that
                # failed its audit must not drive real exits; the rule-based exit applies. Pinned sequential versions are unchanged.
                choice=policy.decide(s['features'],state,price,now,a,research=False)
                p['last_policy_candle']=s['t']
                if choice:
                    p['exit_decision']=choice;self.store.event('REAL_AI_EXIT_DECISION',dict(symbol=p['symbol'],t=now,decision=choice))
                    if choice['action']=='CLOSE':await self.close_position('LEARNED_EXIT');return
                    apply_action(p,choice['action'],price,a)
            trail(p,price,a)
            protect_profit(p,price,a,abs(p['entry']-p['initial_stop']),self.config.trail_atr,self.config.fee)
            self.save()
            if d*(price-p['stop'])<=0:await self.stop_hit(p,'TRAIL_STOP',now);return
            await self.protect()
    async def stop_hit(self,p,reason,now):
        # The exchange stop at the same level closes the position by itself. A market close sent at the same moment
        # races it and is refused once the position is gone, so give the exchange a few seconds first.
        if p.get('exchange_stop')==quantize(p['stop'],p['tick'],up=p['side']=='LONG'):
            first=p.setdefault('stop_seen',now);p['close_reason']=reason;self.save();self.last_sync=0
            if now-first<12:return
        await self.close_position(reason)
    def error(self,exc):
        self.armed=False;self.note=str(exc) if isinstance(exc,LiveError) else 'Сбой реального режима; новые входы остановлены'
        if self.state.get('position'):
            self.fault=True;self.note+='. Позиция под защитой: биржевой стоп стоит, в плюсе стоп переносится в безубыток'
    async def shutdown(self):
        self.armed=False
        # The program is closing and can no longer trail: if the position is in profit, leave the exchange stop at breakeven.
        p=self.state.get('position')
        if self.client and p and p.get('last_price') and not self.state.get('intent') and not p.get('uncertain'):
            try:
                if self.pull_to_breakeven(p,p['last_price'],p['atr']):await asyncio.wait_for(self.protect(),8)
            except Exception:pass
        self.save()
        if self.client:await self.client.close()
        self.store.db.close()
