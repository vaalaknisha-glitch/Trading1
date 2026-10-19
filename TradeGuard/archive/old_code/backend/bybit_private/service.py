import asyncio
import time
from datetime import datetime, timezone
from .config import PrivateConfig, masked_key
from .models import AccountConnectionStatus, AccountSummary, AccountPositions
from . import normalize
from .rest import ReadOnlyClient, CheckError
from .observed import ExchangeObserver
from .executions import ExecutionCache
from .orders import OrderCache


class AccountService:
    def __init__(self, config=None, client=None):
        self.config=config if config is not None else PrivateConfig.from_env()
        self.client=client or ReadOnlyClient(self.config)
        self.lock=asyncio.Lock()
        self.refresh_lock=asyncio.Lock()
        self.cached_until=0.
        self.status=AccountConnectionStatus(
            enabled=self.config.configured,
            environment=self.config.environment.upper() if self.config.environment in {'mainnet','testnet'} else 'UNKNOWN',
            masked_api_key=masked_key(self.config.api_key))
        self.summary=AccountSummary(environment=self.status.environment)
        self.positions=AccountPositions(environment=self.status.environment)
        self.observer=ExchangeObserver()
        self.executions=ExecutionCache()
        self.orders=OrderCache()
        from .websocket import PrivatePositionStream
        self.stream=PrivatePositionStream(self)

    async def refresh(self, force=False):
        async with self.refresh_lock:
            if not force and time.monotonic()<self.cached_until:return
            previous=self.positions
            started=datetime.now(timezone.utc)
            await self.check()
            env=self.status.environment
            self.summary=AccountSummary(environment=env,status=self.status.status,error_code=self.status.error_code,error_message=self.status.error_message)
            self.positions=AccountPositions(environment=env,status=self.status.status,error_code=self.status.error_code,error_message=self.status.error_message)
            if self.status.read_only_verified:
                for kind,fetch,parse in [('summary',self.client.wallet_balance,normalize.wallet),
                                         ('positions',self.client.positions,normalize.positions)]:
                    try:
                        data=await fetch()
                        parsed=parse(data,env,datetime.now(timezone.utc))
                        if kind=='positions':parsed=self.stream.reconcile(parsed,previous,started)
                        setattr(self,kind,parsed)
                    except Exception as exc:
                        code=exc.code if isinstance(exc,CheckError) else 'INVALID_ACCOUNT_RESPONSE'
                        message=exc.message if isinstance(exc,CheckError) else 'Account data could not be normalized.'
                        state='MISSING_PERMISSIONS' if code=='10005' else 'INVALID_CREDENTIALS' if code in {'10003','10004','10007','10010','33004','-2015','HTTP_401'} else 'ERROR'
                        self.fail(state,code,message)
                        setattr(self,kind,type(getattr(self,kind))(environment=env,status=state,error_code=code,error_message=message))
                        if state=='INVALID_CREDENTIALS':
                            self.summary=AccountSummary(environment=env,status=state,error_code=code,error_message=message)
                            self.positions=AccountPositions(environment=env,status=state,error_code=code,error_message=message)
                            break
            if self.positions.status!='LIVE':
                self.positions=self.positions.model_copy(update={'positions':previous.positions})
            self.observer.sync(self.positions)
            self.cached_until=time.monotonic()+5

    def fail(self,state,code,message):
        self.status=self.status.model_copy(update={'status':state,'read_only_verified':False,
                                                   'error_code':code,'error_message':message})
        return self.status

    async def check(self):
        async with self.lock:
            self.cached_until=0.
            if not self.config.configured:
                return self.fail('DISABLED','CREDENTIALS_NOT_CONFIGURED','Private credentials are not configured.')
            if self.config.environment not in {'mainnet','testnet'}:
                return self.fail('ERROR','INVALID_ENVIRONMENT','BYBIT_ENV must be mainnet or testnet.')
            self.status=self.status.model_copy(update={'status':'CONNECTING','read_only_verified':False,
                                                       'error_code':None,'error_message':None})
            try:
                info=await self.client.query_api()
                if not info['read_only']:
                    return self.fail('UNSAFE_PERMISSIONS','READ_ONLY_REQUIRED',
                                     'The configured Bybit key is not read-only. TradeGuard refused to use it.')
                if not info['permissions_present']:
                    return self.fail('MISSING_PERMISSIONS','EMPTY_PERMISSION_METADATA',
                                     'Bybit returned no available permissions. Account initialization refused.')
                self.status=self.status.model_copy(update={'status':'LIVE','read_only_verified':True,
                                                           'last_successful_check':datetime.now(timezone.utc)})
            except CheckError as exc:
                state='INVALID_CREDENTIALS' if exc.code in {'10003','10004','10005','10007','10009','10010','33004','-2015','HTTP_401'} else 'ERROR'
                if exc.code=='10005':state='MISSING_PERMISSIONS'
                # Codes are locally constructed integers/constants, never remote text.
                self.fail(state,exc.code,exc.message)
            except Exception:
                self.fail('ERROR','CHECK_FAILED','Read-only authentication check failed.')
            return self.status
