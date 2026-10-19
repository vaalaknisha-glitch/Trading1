"""Local record/review routes. No route sends exchange orders."""
from fastapi import APIRouter,Request,HTTPException,Query
from backend.risk.models import RiskProfile,TradePermissionResult,DailySession
from backend.journal.models import PlanInput,TradePlan,JournalTrade
from backend.position.models import OpenPositionRequest,ExitRequest,PositionState,PositionDecisionSnapshot

router=APIRouter()
def service(request):return request.app.state.service
def market(request,plan):
    if plan.symbol not in {i.symbol for i in service(request).instruments}:raise HTTPException(404,'Unknown public instrument')

@router.get('/risk/profile',response_model=RiskProfile)
async def profile(request:Request):return service(request).risk.profile()

@router.put('/risk/profile',response_model=RiskProfile)
async def set_profile(request:Request,profile:RiskProfile):return service(request).risk.set_profile(profile)

@router.get('/risk/session',response_model=DailySession)
async def session(request:Request):return service(request).risk.session()

@router.post('/risk/check-trade',response_model=TradePermissionResult)
async def check(request:Request,plan:PlanInput):
    market(request,plan);return (await service(request).risk.check(plan))[0]

@router.post('/journal/trades',response_model=TradePlan)
async def save_plan(request:Request,plan:PlanInput):
    market(request,plan);return await service(request).risk.save_plan(plan)

@router.get('/journal/plans',response_model=list[TradePlan])
async def plans(request:Request):return service(request).journal.plans()

@router.post('/journal/plans/{id}/review',response_model=TradePlan)
async def review_plan(request:Request,id:str):
    try:return await service(request).risk.review_plan(id)
    except KeyError as exc:raise HTTPException(404,'Plan not found') from exc
    except ValueError as exc:raise HTTPException(409,str(exc)) from exc

@router.get('/journal/trades',response_model=list[JournalTrade])
async def trades(request:Request):return service(request).journal.trades()

@router.post('/positions/simulate',response_model=PositionState)
async def simulate(request:Request,data:OpenPositionRequest):
    try:return service(request).positions.open(data,True)
    except KeyError as exc:raise HTTPException(404,'Plan not found') from exc
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc

@router.post('/positions/manual',response_model=PositionState)
async def manual(request:Request,data:OpenPositionRequest):
    """Record a position the user already opened externally, even if local permission blocked."""
    try:return service(request).positions.open(data,False)
    except KeyError as exc:raise HTTPException(404,'Plan not found') from exc
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc

@router.get('/positions',response_model=list[PositionState])
async def positions(request:Request):return service(request).positions.list()

@router.get('/positions/{id}/decision',response_model=PositionDecisionSnapshot)
async def decision(request:Request,id:str,full_exit:bool=False,mode:str=Query('STRUCTURE',pattern='^(STRUCTURE|ATR|EMA|VWAP|MANUAL)$'),manual_level:float|None=Query(None,gt=0)):
    try:return await service(request).positions.decision(id,full_exit,mode,manual_level)
    except KeyError as exc:raise HTTPException(404,'Position not found') from exc

@router.post('/positions/{id}/record-exit',response_model=PositionState)
async def record_exit(request:Request,id:str,data:ExitRequest):
    try:return service(request).positions.close(id,data)
    except KeyError as exc:raise HTTPException(404,'Position not found') from exc
    except ValueError as exc:raise HTTPException(409,str(exc)) from exc
