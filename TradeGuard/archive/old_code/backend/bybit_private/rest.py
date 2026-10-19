"""Fixed read-only Bybit V5 GET operations. No trading transport."""
import time
import re
from urllib.parse import urlencode
import httpx
from .auth import sign_get


class CheckError(Exception):
    def __init__(self, code, message='Read-only request failed'):
        self.code=code
        self.message=message
        super().__init__('Private account check failed')


class ReadOnlyClient:
    def __init__(self, config, *, transport=None, clock=time.time):
        self._config=config
        self._transport=transport
        self._clock=clock

    async def query_api(self):
        result=await self._get('/v5/user/query-api',{})
        return {'read_only':type(result.get('readOnly')) is int and result['readOnly']==1,
                'permissions_present':isinstance(result.get('permissions'),dict) and
                    any(isinstance(v,list) and bool(v) for v in result['permissions'].values())}

    async def wallet_balance(self):
        return await self._get('/v5/account/wallet-balance',{'accountType':'UNIFIED'})

    async def positions(self):
        rows=[];cursor=None;seen=set()
        for _ in range(20):
            params={'category':'linear','settleCoin':'USDT','limit':200}
            if cursor:params['cursor']=cursor
            page=await self._get('/v5/position/list',params)
            if not isinstance(page.get('list'),list):raise CheckError('INVALID_RESPONSE')
            rows.extend(page['list']);cursor=page.get('nextPageCursor')
            if not cursor:return rows
            if cursor in seen:raise CheckError('PAGINATION_INCOMPLETE')
            seen.add(cursor)
        raise CheckError('PAGINATION_INCOMPLETE')

    async def executions(self, start_ms, end_ms):
        if not 0 <= start_ms <= end_ms or end_ms-start_ms > 15*60*1000:
            raise CheckError('INVALID_EXECUTION_WINDOW')
        rows=[];cursor=None;seen=set()
        for _ in range(20):
            params={'category':'linear','settleCoin':'USDT','startTime':start_ms,'endTime':end_ms,'limit':100}
            if cursor:params['cursor']=cursor
            page=await self._get('/v5/execution/list',params)
            if not isinstance(page.get('list'),list):raise CheckError('INVALID_RESPONSE')
            rows.extend(page['list']);cursor=page.get('nextPageCursor')
            if not cursor:return rows
            if cursor in seen:raise CheckError('PAGINATION_INCOMPLETE')
            seen.add(cursor)
        raise CheckError('PAGINATION_INCOMPLETE')

    async def orders(self):
        rows=[];cursor=None;seen=set()
        for _ in range(20):
            params={'category':'linear','settleCoin':'USDT','openOnly':0,'limit':50}
            if cursor:params['cursor']=cursor
            page=await self._get('/v5/order/realtime',params)
            if not isinstance(page.get('list'),list):raise CheckError('INVALID_RESPONSE')
            rows.extend(page['list']);cursor=page.get('nextPageCursor')
            if not cursor:return rows
            if cursor in seen:raise CheckError('PAGINATION_INCOMPLETE')
            seen.add(cursor)
        raise CheckError('PAGINATION_INCOMPLETE')

    async def _get(self,path,params):
        if path not in {'/v5/user/query-api','/v5/account/wallet-balance','/v5/position/list','/v5/execution/list','/v5/order/realtime'}:
            raise CheckError('ENDPOINT_NOT_ALLOWED')
        config=self._config
        timestamp=int(self._clock()*1000)
        query=urlencode(params)
        headers={'X-BAPI-API-KEY':config.api_key,
                 'X-BAPI-TIMESTAMP':str(timestamp),'X-BAPI-RECV-WINDOW':'5000',
                 'X-BAPI-SIGN':sign_get(config.api_secret,config.api_key,timestamp,query=query)}
        # No redirects: signed headers must never be forwarded to another host.
        # No caller-supplied URL, method, path or authenticated POST helper.
        try:
            async with httpx.AsyncClient(transport=self._transport,timeout=10,
                                         follow_redirects=False,trust_env=False) as client:
                response=await client.get(config.base_url+path+('?' + query if query else ''),headers=headers)
                if response.status_code!=200:
                    raise CheckError('HTTP_'+str(response.status_code))
                value=response.json()
                code=value.get('retCode')
                if type(code) is not int:raise CheckError('INVALID_RESPONSE')
                if code!=0:
                    message=str(value.get('retMsg','Read-only request failed'))
                    for sensitive in [config.api_secret,config.api_key,headers['X-BAPI-SIGN']]:
                        if sensitive:message=message.replace(sensitive,'[REDACTED]')
                    message=re.sub(r'[a-fA-F0-9]{64}', '[REDACTED]',message)
                    if any(word in message.lower() for word in ['x-bapi','signature','secret','api_key','apikey']):
                        message='Bybit rejected the read-only request; sensitive diagnostics omitted.'
                    raise CheckError(str(code),message[:240])
                result=value.get('result')
                if not isinstance(result,dict):raise CheckError('INVALID_RESPONSE')
                # Discard apiKey, secret, notes and all other raw response data.
                return result
        except CheckError:
            raise
        except Exception:
            # Never propagate raw server messages, signed request objects or errors.
            raise CheckError('TRANSPORT_OR_RESPONSE_ERROR') from None
