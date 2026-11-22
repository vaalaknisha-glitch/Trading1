"""Binance USDT-M REST client for real trading (moved from the old scanner's binance_live.py on 26.10.2026, unchanged).

Signed requests, clock offset, safe retries of reads only; orders are never resent here.
"""
import asyncio
from decimal import Decimal,ROUND_DOWN,ROUND_UP
import hashlib
import hmac
import time
from urllib.parse import urlencode
import httpx

# Binance: HTTP 5xx and these codes mean the request may still have been executed ("execution status unknown").
UNKNOWN_CODES=(-1000,-1001,-1006,-1007)

class LiveError(Exception):
    def __init__(self,code='NETWORK',detail='',status=None,retry_after=None):
        self.code=code;self.detail=detail
        self.unknown=code=='NETWORK' or code in UNKNOWN_CODES or (status or 0)>=500
        # Owner 22.11 19:01 PC: -1003 / HTTP 429 / 418 = Binance limits the PC's IP for a while (too many requests from all
        # programs on the PC together). Temporary: the saved key is tried again soon, after Binance's Retry-After.
        self.rate_limited=code in (-1003,429,418) or status in (429,418)
        try:self.retry_after=max(0.0,float(retry_after)) if retry_after not in (None,'') else None
        except (TypeError,ValueError):self.retry_after=None
        # Never include signed URL, query, request or raw exchange message: detail is only error type + method + path.
        super().__init__(f'Binance: {code}'+(f' ({detail})' if detail else ''))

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
            raise LiveError(code,status=r.status_code,retry_after=r.headers.get('Retry-After'))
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
