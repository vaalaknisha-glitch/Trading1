"""Public-only exchange adapters for the isolated bot."""
import hashlib
import hmac
import time
from urllib.parse import urlencode
import httpx
from backend.market.rest import BybitRESTClient
from backend.market.models import Candle


class BybitFeed(BybitRESTClient):
    async def instrument(self):
        r=(await self.request('/v5/market/instruments-info',{'category':'linear','symbol':'ADAUSDT'}))['list'][0]
        if r['status']!='Trading' or r['contractType']!='LinearPerpetual':raise ValueError('NOT_TRADING')
        f=r['lotSizeFilter']
        return dict(tick=float(r['priceFilter']['tickSize']),step=float(f['qtyStep']),
                    min_qty=float(f['minOrderQty']),max_qty=float(f['maxMktOrderQty']),min_notional=float(f['minNotionalValue']))
    async def server_time(self):
        return int((await self.request('/v5/market/time',{}))['timeNano'])/1e9
    async def quote(self):
        r=await self.request('/v5/market/orderbook',{'category':'linear','symbol':'ADAUSDT','limit':1})
        return float(r['b'][0][0]),float(r['a'][0][0]),int(r['ts'])/1000


class BinanceFeed:
    def __init__(self,*,transport=None):
        self.client=httpx.AsyncClient(base_url='https://fapi.binance.com',timeout=10,
                                     transport=transport,follow_redirects=False,trust_env=False)
    async def __aenter__(self):return self
    async def __aexit__(self,*_):await self.client.aclose()
    async def get(self,path,params=None):
        r=await self.client.get(path,params=params or {});r.raise_for_status();return r.json()
    async def instrument(self):
        data=await self.get('/fapi/v1/exchangeInfo')
        r=next(r for r in data['symbols'] if r['symbol']=='ADAUSDT')
        if r['status']!='TRADING' or r['contractType']!='PERPETUAL' or r['quoteAsset']!='USDT':
            raise ValueError('NOT_TRADING')
        f={f['filterType']:f for f in r['filters']};lot=f['LOT_SIZE'];market=f.get('MARKET_LOT_SIZE',lot)
        return dict(tick=float(f['PRICE_FILTER']['tickSize']),step=float(lot['stepSize']),
                    min_qty=max(float(lot['minQty']),float(market['minQty'])),
                    max_qty=min(float(lot['maxQty']),float(market['maxQty'])),
                    min_notional=float(f['MIN_NOTIONAL']['notional']))
    async def server_time(self):return int((await self.get('/fapi/v1/time'))['serverTime'])/1000
    async def quote(self):
        r=await self.get('/fapi/v1/depth',{'symbol':'ADAUSDT','limit':5})
        return float(r['bids'][0][0]),float(r['asks'][0][0]),int(r['E'])/1000
    async def get_klines(self,symbol,interval,limit=250):
        rows=await self.get('/fapi/v1/klines',{'symbol':symbol,'interval':interval+'m','limit':limit})
        return [Candle(symbol=symbol,interval=interval,timestamp=r[0],open=float(r[1]),high=float(r[2]),
                       low=float(r[3]),close=float(r[4]),volume=float(r[5]),turnover=float(r[7])) for r in rows]


async def check_binance_key(key,secret,*,transport=None):
    """Two signed GETs only. No key persistence, no order endpoint, no raw error leakage."""
    if not key.strip() or not secret.strip():raise ValueError('Введите оба поля ключа Binance')
    try:
        async with httpx.AsyncClient(base_url='https://fapi.binance.com',timeout=10,transport=transport,
                                     follow_redirects=False,trust_env=False) as client:
            r=await client.get('/fapi/v1/time');r.raise_for_status();stamp=r.json()['serverTime']
            async def signed(path,params):
                query=urlencode({**params,'timestamp':stamp,'recvWindow':5000})
                signature=hmac.new(secret.encode(),query.encode(),hashlib.sha256).hexdigest()
                result=await client.get(path+'?'+query+'&signature='+signature,headers={'X-MBX-APIKEY':key})
                result.raise_for_status();return result.json()
            account=await signed('/fapi/v3/account',{})
            fees=await signed('/fapi/v1/commissionRate',{'symbol':'ADAUSDT'})
            return {'can_trade':account.get('canTrade') is True,
                    'taker':float(fees['takerCommissionRate']), 'maker':float(fees['makerCommissionRate'])}
    except Exception:
        raise RuntimeError('Binance не подтвердил доступ. Проверьте ключ, права USDT-M, IP и доступность API.') from None
