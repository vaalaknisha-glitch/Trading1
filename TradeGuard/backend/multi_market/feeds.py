"""Public-only market acquisition. Missing observations remain explicit."""
import asyncio
import json
import time
from collections import deque
import httpx
import numpy as np
import websockets
from .config import HOME

# A live Binance connection can keep answering pings while sending no market data. With dozens of subscribed
# markets bookTicker/aggTrade arrive many times per second, so this much silence means a dead stream: reconnect.
STALE_STREAM_SECONDS=30

def book_metrics(data):
    bids=[(float(p),float(q)) for p,q in data['bids'] if float(q)>0]
    asks=[(float(p),float(q)) for p,q in data['asks'] if float(q)>0]
    if not bids or not asks or bids[0][0]>=asks[0][0]:raise ValueError('Invalid/crossed book')
    mid=(bids[0][0]+asks[0][0])/2;windows={}
    for fraction in (.0025,.005):
        complete=bids[-1][0]<=mid*(1-fraction) and asks[-1][0]>=mid*(1+fraction)
        bv=sum(p*q for p,q in bids if p>=mid*(1-fraction));av=sum(p*q for p,q in asks if p<=mid*(1+fraction))
        windows[str(fraction)]=dict(quality='SNAPSHOT' if complete else 'PARTIAL',bid_notional=bv,ask_notional=av,
            imbalance=(bv-av)/(bv+av) if complete and bv+av else None)
    return dict(quality='SAMPLED_SNAPSHOT',windows=windows,depth=[len(bids),len(asks)],
        largest_bid=max(bids,key=lambda v:v[0]*v[1]),largest_ask=max(asks,key=lambda v:v[0]*v[1]),
        wall_persistence=None,update_id=data.get('lastUpdateId'))

class Feeds:
    def __init__(self,store):
        self.store=store;self.client=httpx.AsyncClient(base_url='https://fapi.binance.com',timeout=20,trust_env=False)
        self.lock=asyncio.Lock();self.quotes={};self.flow={};self.liquidations={};self.ws={};self.tasks=[];self.symbols=[]
        self.subscription_changed={route:asyncio.Event() for route in ('public','market')}
        self.continuity={route:dict(connections=0,reconnects=0,subscription_updates=0,last_connected=None,
            last_disconnect=None,last_error=None) for route in ('public','market')}
        self.request_id=0
        self.rest='INITIALIZING';self.offset=0.;self.last_request=0.
        for s,v in store.get('flow',{}).items():
            self.flow[s]=dict(**{**v,'quality':'GAPPED','last_gap':self.now()},trades=deque())
    def now(self):return time.time()+self.offset
    async def get(self,path,**params):
        async with self.lock:
            await asyncio.sleep(max(0,.15-(time.monotonic()-self.last_request)))
            self.last_request=time.monotonic()
            for attempt in range(3):
                try:
                    r=await self.client.get(path,params=params)
                    if r.status_code in (429,418):
                        self.rest='RATE_LIMITED';await asyncio.sleep(min(120,max(5,float(r.headers.get('Retry-After','30')))));continue
                    r.raise_for_status();self.rest='LIVE';return r.json()
                except (httpx.HTTPError,ValueError):
                    self.rest='ERROR'
                    if attempt==2:raise
                    await asyncio.sleep(2**attempt)
            raise RuntimeError('REST rate limit; no data substituted')
    async def clock(self):
        start=time.time();data=await self.get('/fapi/v1/time');self.offset=data['serverTime']/1000-(start+time.time())/2
    async def universe(self):
        info=await self.get('/fapi/v1/exchangeInfo');valid={r['symbol'] for r in info['symbols'] if r['status']=='TRADING' and r['contractType']=='PERPETUAL' and r['quoteAsset']=='USDT'}
        tickers=await self.get('/fapi/v1/ticker/24hr')
        return sorted([dict(symbol=r['symbol'],turnover=float(r['quoteVolume']),change=float(r['priceChangePercent']),price=float(r['lastPrice'])) for r in tickers if r['symbol'] in valid],key=lambda r:-r['turnover'])
    async def history(self,symbol,days=16):
        folder=HOME/'candles';folder.mkdir(parents=True,exist_ok=True);path=folder/(symbol+'.npy')
        end=int(self.now()//60)*60;start=(end-days*86400)//3600*3600
        old=np.load(path) if path.exists() else np.empty((0,8))
        old=old[(old[:,0]>=start)&(old[:,0]<end)]
        cursor=int(old[-1,0]+60) if len(old) else start;chunks=[old]
        while cursor<end:
            rows=await self.get('/fapi/v1/klines',symbol=symbol,interval='1m',startTime=cursor*1000,endTime=end*1000-1,limit=1500)
            if not rows:break
            arr=self.closed_klines(rows,end)
            if not len(arr):break
            chunks.append(arr);new=int(arr[-1,0]+60)
            if new<=cursor:raise ValueError('History did not advance')
            cursor=new
        data=np.concatenate(chunks);data=data[np.unique(data[:,0],return_index=True)[1]]
        if not len(data):raise ValueError('No closed candle history')
        # Never carry indicators across a missing interval. Keep last contiguous suffix.
        gaps=np.flatnonzero(np.diff(data[:,0])!=60)
        if len(gaps):
            # One missing minute used to cut history to the last contiguous run: INITIALIZING for 24 h.
            # Ask Binance once for each of the latest few holes; cut only where a hole is still there.
            for g in gaps[-3:]:
                a,b=int(data[g,0]+60),int(data[g+1,0])
                try:rows=await self.get('/fapi/v1/klines',symbol=symbol,interval='1m',startTime=a*1000,endTime=b*1000-1,limit=1500)
                except Exception:continue
                arr=self.closed_klines(rows or [],end)
                if len(arr):chunks.append(arr[(arr[:,0]>=a)&(arr[:,0]<b)])
            data=np.concatenate(chunks);data=data[np.unique(data[:,0],return_index=True)[1]]
            gaps=np.flatnonzero(np.diff(data[:,0])!=60)
            if len(gaps):data=data[gaps[-1]+1:]
        with path.with_suffix('.tmp').open('wb') as f:np.save(f,data)
        path.with_suffix('.tmp').replace(path);return data
    def closed_klines(self,rows,end):
        # A minute still forming at the server (close time r[6] not yet 2 s in the past) must not be cached for good.
        limit=(self.now()-2)*1000
        return np.array([[r[0]/1000,*map(float,r[1:6]),float(r[8]),float(r[9])] for r in rows if r[0]/1000+60<=end and r[6]<limit]).reshape(-1,8)
    async def derivatives(self,symbol):
        result={'observed_at':self.now()}
        for key,path,params in [
            ('oi','/fapi/v1/openInterest',{}),('funding','/fapi/v1/premiumIndex',{}),
            ('account_ratio','/futures/data/globalLongShortAccountRatio',{'period':'5m','limit':2}),
            ('oi_history','/futures/data/openInterestHist',{'period':'5m','limit':30})]:
            try:result[key]=dict(quality='REST_OBSERVED',data=await self.get(path,symbol=symbol,**params))
            except Exception as exc:result[key]=dict(quality='UNAVAILABLE',error=type(exc).__name__,data=None)
        return result
    def message(self,d):
        now=self.now();s=d.get('s');event=d.get('e')
        if event=='bookTicker':
            bid,ask=float(d['b']),float(d['a'])
            if 0<bid<=ask:self.quotes[s]=dict(bid=bid,ask=ask,t=d.get('T',d.get('E',now*1000))/1000,received=now)
        elif event=='aggTrade':
            state=self.flow.setdefault(s,dict(last=None,cvd=0.,quality='OBSERVATION_ONLY',started=now,trades=deque(),seen=now))
            trade_id=int(d['a'])
            if state['last'] is not None and trade_id<=state['last']:return
            if state['last'] is not None and trade_id!=state['last']+1:state['quality']='GAPPED';state['last_gap']=now
            delta=float(d['q'])*(-1 if d['m'] else 1);state['cvd']+=delta;state['last']=trade_id;state['seen']=now
            state['trades'].append((d['T']/1000,delta,float(d['p']),float(d['q'])))
            while state['trades'] and state['trades'][0][0]<now-300:state['trades'].popleft()
        elif event=='forceOrder':
            o=d['o'];s=o['s'];state=self.liquidations.setdefault(s,dict(events=deque(),started=now))
            # SELL forced order closes liquidated LONG, unlike public aggressor side.
            state['events'].append(dict(t=o['T']/1000,liquidated_side='LONG' if o['S']=='SELL' else 'SHORT',notional=float(o['ap'])*float(o['z'])))
            # Pruned here too (same 1 h window): liquidation_status() runs only when a market page is opened.
            while state['events'] and state['events'][0]['t']<now-3600:state['events'].popleft()
    async def subscribe(self,symbols):
        symbols=list(dict.fromkeys(symbols));old=set(self.symbols);desired=set(symbols)
        if desired==old and self.tasks:return
        # Ranking order changes do not interrupt observation of existing markets.
        self.symbols=symbols
        for s in old-desired:self.quotes.pop(s,None)
        self.mark_flow_gap(old ^ desired)
        for changed in self.subscription_changed.values():changed.set()
        if not self.tasks:self.tasks=[asyncio.create_task(self.stream(route)) for route in ('public','market')]
    def mark_flow_gap(self,symbols):
        now=self.now()
        for s in symbols:
            if s in self.flow:self.flow[s]['quality']='GAPPED';self.flow[s]['last_gap']=now
    @staticmethod
    def stream_names(route,symbols):
        suffixes=['bookTicker'] if route=='public' else ['aggTrade','forceOrder']
        return [s.lower()+'@'+suffix for s in sorted(symbols) for suffix in suffixes]
    async def stream_session(self,socket,route,initial):
        pending={};changed=self.subscription_changed[route]
        async def receive():
            messages=aiter(socket)
            while True:
                try:raw=await asyncio.wait_for(anext(messages),STALE_STREAM_SECONDS if self.symbols else None)
                except StopAsyncIteration:break
                except TimeoutError:raise ConnectionError(f'No market data for {STALE_STREAM_SECONDS} s') from None
                payload=json.loads(raw)
                if 'code' in payload:raise ValueError('Stream subscription rejected: '+str(payload.get('msg',payload['code'])))
                request=pending.get(payload.get('id'))
                if request is not None and not request.done():
                    if 'result' not in payload or payload['result'] is not None:raise ValueError('Invalid subscription acknowledgement')
                    request.set_result(None)
                data=payload.get('data',{})
                symbol=data.get('s') or data.get('o',{}).get('s')
                # Late messages after removal must not repopulate a stale quote.
                if symbol in self.symbols:self.message(data)
            raise ConnectionError('Market stream closed')
        async def update():
            subscribed=set(initial)
            while True:
                await changed.wait();changed.clear();desired=set(self.symbols)
                for method,symbols in [('SUBSCRIBE',desired-subscribed),('UNSUBSCRIBE',subscribed-desired)]:
                    if not symbols:continue
                    self.request_id+=1;request_id=self.request_id
                    request=asyncio.get_running_loop().create_future();pending[request_id]=request
                    try:
                        await socket.send(json.dumps(dict(method=method,params=self.stream_names(route,symbols),id=request_id)))
                        await asyncio.wait_for(request,timeout=10)
                    finally:pending.pop(request_id,None)
                    self.continuity[route]['subscription_updates']+=1
                    if method=='SUBSCRIBE':
                        subscribed.update(symbols)
                        if route=='market':
                            for s in symbols:self.liquidations.setdefault(s,dict(events=deque(),started=self.now()))
                    else:subscribed.difference_update(symbols)
        tasks=[asyncio.create_task(receive()),asyncio.create_task(update())]
        try:
            done,_=await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
            for task in done:task.result()
        finally:
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    async def stream(self,route):
        while True:
            symbols=set(self.symbols)
            streams='/'.join(self.stream_names(route,symbols))
            url=f'wss://fstream.binance.com/{route}/stream'+(f'?streams={streams}' if streams else '')
            try:
                self.ws[route]='CONNECTING'
                async with websockets.connect(url,ping_interval=20,ping_timeout=20,max_queue=1024) as socket:
                    self.ws[route]='LIVE'
                    stats=self.continuity[route];stats['connections']+=1
                    stats['reconnects']=max(0,stats['connections']-1);stats['last_connected']=self.now()
                    if route=='market':
                        self.mark_flow_gap(symbols)
                        for s in symbols:self.liquidations.setdefault(s,dict(events=deque(),started=self.now()))
                    # Reconcile changes that arrived while opening the connection.
                    self.subscription_changed[route].set()
                    await self.stream_session(socket,route,symbols)
            except asyncio.CancelledError:raise
            except Exception as exc:
                self.ws[route]='RECONNECTING: '+type(exc).__name__
                self.continuity[route].update(last_disconnect=self.now(),last_error=type(exc).__name__+': '+str(exc)[:160])
            finally:
                affected=symbols|set(self.symbols)
                if route=='market':self.mark_flow_gap(affected)
                else:
                    for s in affected:self.quotes.pop(s,None)
            await asyncio.sleep(5)
    def flow_status(self,symbol):
        s=self.flow.get(symbol)
        if not s:return dict(quality='INITIALIZING',cvd=None,delta_5m=None)
        now=self.now();trades=[r for r in s['trades'] if r[0]>=now-300]
        profile={}
        for r in trades:profile[r[2]]=profile.get(r[2],0)+r[3]
        return dict(quality='STALE' if now-s['seen']>60 else s['quality'],cvd=s['cvd'],
            delta_5m=sum(r[1] for r in trades) if now-max(s['started'],s.get('last_gap',0))>=300 and now-s['seen']<=60 else None,
            delta_quality='OBSERVED_WINDOW' if now-max(s['started'],s.get('last_gap',0))>=300 and now-s['seen']<=60 else 'INCOMPLETE',
            started=s['started'],last=s['seen'],trade_count_5m=len(trades),profile_method='TRADE_BASED',
            profile=[dict(price=p,volume=v) for p,v in sorted(profile.items())])
    def liquidation_status(self,symbol):
        s=self.liquidations.get(symbol)
        if not s:return dict(quality='INITIALIZING',notional=None)
        now=self.now()
        while s['events'] and s['events'][0]['t']<now-3600:s['events'].popleft()
        return dict(quality='PARTIAL' if self.ws.get('market')=='LIVE' else 'STALE',
            reason='Exchange sampled stream, not complete liquidation history',observed_notional=sum(e['notional'] for e in s['events']),events=list(s['events'])[-20:])
