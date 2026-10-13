from fastapi import APIRouter, Request, HTTPException, Query
from backend.bybit_private.models import AccountOrders
from backend.bybit_private.models import AccountConnectionStatus, AccountSummary, AccountPositions, ObservedPositions, AccountExecutions

router=APIRouter()


@router.get('/account/orders',response_model=AccountOrders)
async def orders(request:Request,symbol:str|None=Query(None,pattern='^[A-Z0-9]+USDT$'),
                 status:str|None=Query(None,max_length=40),limit:int=Query(100,ge=1,le=200)):
    account=request.app.state.account
    return account.orders.snapshot(account.stream.status,account.config.configured,
        account.status.read_only_verified,symbol,status,limit)


@router.get('/account/status',response_model=AccountConnectionStatus)
async def status(request:Request):
    return request.app.state.account.status


@router.post('/account/check',response_model=AccountConnectionStatus)
async def check(request:Request):
    # This local action only repeats GET query-api; it accepts no credentials.
    if not request.client or request.client.host not in {'127.0.0.1','::1','testclient'}:
        raise HTTPException(403,'Local access required')
    return await request.app.state.account.check()


@router.get('/account/summary',response_model=AccountSummary)
async def summary(request:Request):
    await request.app.state.account.refresh()
    return request.app.state.account.summary


@router.get('/account/positions',response_model=AccountPositions)
async def positions(request:Request):
    await request.app.state.account.refresh()
    return request.app.state.account.positions


@router.get('/account/positions/observed', response_model=ObservedPositions)
async def observed_positions(request:Request):
    account = request.app.state.account
    await account.refresh()
    result = await account.observer.snapshot(getattr(request.app.state, 'service', None))
    return result.model_copy(update=account.stream.public_status())


@router.get('/account/executions', response_model=AccountExecutions)
async def executions(request:Request, symbol:str|None=Query(None,pattern='^[A-Z0-9]+USDT$'),
                     limit:int=Query(100,ge=1,le=200)):
    account=request.app.state.account
    # Polling this view does not refetch history or create another refresh loop.
    return account.executions.snapshot(account.stream.status,account.config.configured,
                                       account.status.read_only_verified,symbol,limit)
