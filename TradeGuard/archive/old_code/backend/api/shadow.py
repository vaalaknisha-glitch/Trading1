import asyncio
from typing import Literal
from fastapi import APIRouter, Request, Query, HTTPException
from backend.shadow.recorder import ShadowSignal
from backend.shadow.simulator import ShadowPosition, PositionStatus
from backend.shadow.planner import ShadowTradePlan, GeometryQuality

router = APIRouter(prefix='/shadow', tags=['shadow'])

@router.get('/signals', response_model=list[ShadowSignal])
async def signals(request: Request, symbol: str | None = None,
                  direction: Literal['LONG', 'SHORT'] | None = None,
                  limit: int = Query(50, ge=1, le=200)):
    try:
        return await asyncio.to_thread(request.app.state.service.shadow.signals, symbol, direction, limit)
    except Exception as exc:
        raise HTTPException(503, 'Shadow storage unavailable') from exc

@router.get('/status')
async def status(request: Request):
    service=request.app.state.service
    result=await asyncio.to_thread(service.shadow.status)
    if hasattr(service,'shadow_simulator'):
        result.update(await asyncio.to_thread(service.shadow_simulator.status))
    if hasattr(service,'shadow_planner'):
        result.update(await asyncio.to_thread(service.shadow_planner.status))
    if hasattr(service,'shadow_watcher'):
        result.update(service.shadow_watcher.status())
    return result

@router.get('/plans', response_model=list[ShadowTradePlan])
async def plans(request: Request, symbol: str | None = None, geometry_quality: GeometryQuality | None = None,
                limit: int = Query(50, ge=1, le=200)):
    try:
        return await asyncio.to_thread(request.app.state.service.shadow_planner.plans,symbol,geometry_quality,limit)
    except Exception as exc:
        raise HTTPException(503,'Shadow plan storage unavailable') from exc

@router.get('/positions', response_model=list[ShadowPosition])
async def positions(request: Request, symbol: str | None = None, status: PositionStatus | None = None,
                    limit: int = Query(50, ge=1, le=200)):
    try:
        return await asyncio.to_thread(request.app.state.service.shadow_simulator.positions,symbol,status,limit)
    except Exception as exc:
        raise HTTPException(503,'Shadow position storage unavailable') from exc
