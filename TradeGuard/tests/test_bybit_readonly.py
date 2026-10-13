import asyncio
import importlib
import logging
from pathlib import Path
from types import SimpleNamespace
import httpx
import pytest
from backend.bybit_private.auth import sign_get
from backend.bybit_private.config import PrivateConfig, masked_key
from backend.bybit_private.rest import ReadOnlyClient
from backend.bybit_private.service import AccountService


def config(environment='testnet'):
    # Synthetic material generated in memory; never real account credentials.
    return PrivateConfig('fixture-account-key-123456',bytes(range(32)).hex(),environment)


def mocked(value,settings=None):
    settings=settings or config()
    def handler(request):
        assert request.method=='GET' and request.url.path=='/v5/user/query-api'
        assert request.url.host==('api.bybit.com' if settings.environment=='mainnet' else 'api-testnet.bybit.com')
        assert request.headers['X-BAPI-TIMESTAMP']=='1700000000000'
        assert request.headers['X-BAPI-SIGN']==sign_get(settings.api_secret,settings.api_key,1700000000000)
        return httpx.Response(200,json=value)
    return AccountService(settings,ReadOnlyClient(settings,transport=httpx.MockTransport(handler),clock=lambda:1700000000))


def response(readonly=1):
    return {'retCode':0,'result':{'readOnly':readonly,'permissions':{'ContractTrade':['Order','Position']}}}


def test_signature_known_fixed_timestamp():
    assert sign_get(bytes(range(32)).hex(),'fixture-key',1700000000000)=='7697bb5b827070e1dc1af711b96f95f50c4216022ca658c5716807da609d9e8f'


def test_environment_loading_and_mask(monkeypatch):
    for key in ['BYBIT_API_KEY','BYBIT_API_SECRET','BYBIT_ENV']:monkeypatch.delenv(key,raising=False)
    assert not PrivateConfig.from_env().configured
    monkeypatch.setenv('BYBIT_ENV','TESTNET');assert PrivateConfig.from_env().environment=='testnet'
    assert masked_key('abcd123456789wxyz')=='abcd********wxyz'
    assert masked_key('short')=='********' and masked_key('') is None
    assert config().api_secret not in repr(config()) and config().api_key not in repr(config())


@pytest.mark.asyncio
@pytest.mark.parametrize('environment',['mainnet','testnet'])
async def test_readonly_accepted(environment):
    result=await mocked(response(),config(environment)).check()
    assert result.status=='LIVE' and result.read_only_verified and result.last_successful_check


@pytest.mark.asyncio
@pytest.mark.parametrize('readonly',[0,None,'1',True,2])
async def test_non_readonly_fails_closed(readonly):
    result=await mocked(response(readonly)).check()
    assert result.status=='UNSAFE_PERMISSIONS' and not result.read_only_verified


@pytest.mark.asyncio
@pytest.mark.parametrize('code,state',[(10003,'INVALID_CREDENTIALS'),(10005,'MISSING_PERMISSIONS'),(10002,'ERROR'),(10010,'INVALID_CREDENTIALS')])
async def test_errors_are_safe(code,state):
    result=await mocked({'retCode':code,'retMsg':config().api_secret}).check()
    assert result.status==state and not result.read_only_verified
    assert config().api_secret not in result.model_dump_json()


@pytest.mark.asyncio
async def test_empty_permission_metadata_and_invalid_environment():
    value=response();value['result']['permissions']={}
    assert (await mocked(value).check()).status=='MISSING_PERMISSIONS'
    assert (await AccountService(config('invalid')).check()).status=='ERROR'


@pytest.mark.asyncio
async def test_endpoint_serialization_and_logs_never_contain_credentials(caplog,monkeypatch):
    from backend.api.app import app
    settings=config();value=response()
    value['result'].update(secret=settings.api_secret,apiKey=settings.api_key,note=settings.api_secret)
    service=mocked(value)
    monkeypatch.setattr(app.state,'account',service)
    with caplog.at_level(logging.DEBUG):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1') as client:
            checked=await client.post('/account/check');assert checked.status_code==200
            status=await client.get('/account/status');assert status.json()['read_only_verified']
            output=status.text+checked.text+repr(service.status)+caplog.text
    for private in [settings.api_secret,settings.api_key,sign_get(settings.api_secret,settings.api_key,1700000000000)]:
        assert private not in output
    assert '********' in status.text


@pytest.mark.asyncio
@pytest.mark.parametrize('kind',['missing','invalid','unsafe'])
async def test_private_failure_never_prevents_public_startup(monkeypatch,kind):
    module=importlib.import_module('backend.api.app')
    service=AccountService(PrivateConfig()) if kind=='missing' else mocked(response(0) if kind=='unsafe' else {'retCode':10003})
    class PublicClient:
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
    async def idle():await asyncio.Event().wait()
    async def flush():pass
    public=SimpleNamespace(refresh=idle,manager=SimpleNamespace(run=idle),positions=SimpleNamespace(run=idle),evidence=SimpleNamespace(manager=SimpleNamespace(run=idle),run=idle,flush=flush))
    monkeypatch.setattr(module,'AccountService',lambda:service)
    monkeypatch.setattr(module,'BybitRESTClient',PublicClient)
    monkeypatch.setattr(module,'MarketService',lambda *args:public)
    monkeypatch.setattr(module,'ParquetCandleStore',lambda:None)
    async with module.app.router.lifespan_context(module.app):
        await asyncio.sleep(0)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=module.app),base_url='http://127.0.0.1') as client:
            assert (await client.get('/health')).json()=={'status':'ok'}
            assert (await client.get('/account/status')).json()['status']=={'missing':'DISABLED','invalid':'INVALID_CREDENTIALS','unsafe':'UNSAFE_PERMISSIONS'}[kind]


def test_client_exposes_only_fixed_read_method():
    methods={name for name in dir(ReadOnlyClient) if not name.startswith('_') and callable(getattr(ReadOnlyClient,name))}
    assert methods=={'query_api','wallet_balance','positions','executions','orders'}
    assert '.post(' not in Path('backend/bybit_private/rest.py').read_text(encoding='utf-8')


@pytest.mark.asyncio
async def test_transport_exception_not_exposed(caplog):
    settings=config()
    def broken(request):raise RuntimeError(settings.api_secret+settings.api_key)
    service=AccountService(settings,ReadOnlyClient(settings,transport=httpx.MockTransport(broken)))
    result=await service.check()
    assert result.status=='ERROR'
    assert settings.api_secret not in result.model_dump_json()+caplog.text
