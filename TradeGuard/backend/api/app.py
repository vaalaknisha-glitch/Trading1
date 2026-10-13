"""Local developer API; run one worker to share subscriptions and storage."""
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Query, HTTPException, WebSocket, WebSocketDisconnect
from backend.market.rest import BybitRESTClient
from backend.market.storage import ParquetCandleStore
from backend.market.service import MarketService
from backend.indicators.models import IndicatorSnapshot
from backend.structure.models import StructureSnapshot, StructureEvent, VolumeProfile, MarketStateSnapshot
from datetime import datetime
from backend.orderflow.models import OrderFlowSnapshot, Trade, FlowBucket, BookSnapshot, TradeProfile
from backend.orderflow.service import TierLimit
from backend.derivatives.models import DerivativesSnapshot, Observation, LiquidationSnapshot
from backend.bybit_private.service import AccountService
from backend.api.account import router as account_router

@asynccontextmanager
async def lifespan(app):
    app.state.account = AccountService()
    async with BybitRESTClient() as client:
        service = MarketService(client, ParquetCandleStore())
        app.state.service = service
        tasks = [asyncio.create_task(app.state.account.stream.run(service)), asyncio.create_task(service.refresh()), asyncio.create_task(service.manager.run()),
                 asyncio.create_task(service.evidence.manager.run()), asyncio.create_task(service.evidence.run()), asyncio.create_task(service.positions.run()),
                 asyncio.create_task(service.shadow_simulator.run()), asyncio.create_task(service.shadow_watcher.run())]
        try: yield
        finally:
            for task in tasks: task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await service.evidence.flush()

app = FastAPI(title='TradeGuard Developer API', version='0.6.0', lifespan=lifespan)
app.state.account = AccountService()
app.include_router(account_router)

from backend.api.phase6 import router as phase6_router
app.include_router(phase6_router)
from backend.api.shadow import router as shadow_router
app.include_router(shadow_router)

def validate(symbol, interval='15'):
    symbol = symbol.upper()
    if interval not in {'1','5','15','60','240'}: raise HTTPException(422, 'Unsupported interval')
    if symbol not in {i.symbol for i in app.state.service.instruments}:
        raise HTTPException(404, 'Instrument unavailable; check REST status')
    return symbol

@app.get('/health')
async def health(): return {'status': 'ok'}

@app.get('/system/status')
async def status(): return await app.state.service.status()

@app.get('/realtime/status')
async def realtime_status(): return app.state.service.manager.status()

@app.get('/markets/instruments')
async def instruments(): return [i.model_dump(mode='json') for i in app.state.service.instruments]

@app.get('/markets/tickers')
async def tickers(): return list(app.state.service.tickers.values())

@app.get('/markets/{symbol}/ticker')
async def ticker(symbol: str):
    symbol = validate(symbol)
    value = app.state.service.tickers.get(symbol)
    if value is None: raise HTTPException(503, 'Waiting for ticker')
    return value

@app.get('/markets/{symbol}/klines')
async def klines(symbol: str, interval: str = '15', limit: int = Query(500, ge=1, le=1000),
                 source: str = Query('remote', pattern='^(remote|local)$')):
    symbol = validate(symbol, interval)
    service = app.state.service
    if source == 'local':
        frame = await asyncio.to_thread(service.store.read, symbol, interval)
        return frame.tail(limit).to_dicts()
    try:
        candles = await service.rest.get_klines(symbol, interval, limit=limit)
        # REST includes an open candle: only closed bars belong in durable history.
        import time
        closed = [c for c in candles if c.timestamp.timestamp() + int(interval)*60 <= time.time()]
        await service.persist(closed)
        return [c.model_dump(mode='json') for c in candles]
    except Exception as exc:
        service.rest_status, service.rest_error = 'offline', str(exc)
        raise HTTPException(502, 'Bybit history unavailable') from exc

@app.get('/markets/{symbol}/indicators', response_model=IndicatorSnapshot | list[IndicatorSnapshot])
async def indicators(symbol: str, interval: str = '15', limit: int | None = Query(None, ge=1, le=1000)):
    symbol = validate(symbol, interval)
    service = app.state.service
    try:
        snapshots = await service.indicators.get(symbol, interval, latest_live=service.candles.get((symbol, interval)))
    except Exception as exc:
        raise HTTPException(502, f'Indicator history unavailable: {exc}') from exc
    return snapshots[-limit:] if limit is not None else snapshots[-1]


async def structure_engine(symbol: str, interval: str):
    symbol = validate(symbol, interval)
    try:
        return await app.state.service.structure.get(symbol, interval)
    except Exception as exc:
        raise HTTPException(502, f'Structure history unavailable: {exc}') from exc


@app.get('/markets/{symbol}/structure', response_model=StructureSnapshot)
async def structure(symbol: str, interval: str = '15'):
    return (await structure_engine(symbol, interval)).snapshot()


@app.get('/markets/{symbol}/structure/events', response_model=list[StructureEvent])
async def structure_events(symbol: str, interval: str = '15', limit: int = Query(100, ge=1, le=1000)):
    engine = await structure_engine(symbol, interval)
    return sorted(engine.events, key=lambda e: (e.confirmation_timestamp, e.id))[-limit:]


@app.get('/markets/{symbol}/volume-profile', response_model=VolumeProfile | TradeProfile)
async def volume_profile(symbol: str, interval: str = '15',
                         profile: str = Query('rolling', pattern='^(rolling|session|visible|anchored)$'),
                         bins: int = Query(40, ge=2, le=200), bars: int = Query(200, ge=10, le=1000),
                         start: datetime | None = None, end: datetime | None = None,
                         method: str = Query('candle_approximation', pattern='^(candle_approximation|trade_based)$')):
    from backend.market.models import utc_datetime
    if profile in {'visible', 'anchored'} and start is None:
        raise HTTPException(422, 'start is required for visible/anchored profiles')
    if profile == 'visible' and end is None:
        raise HTTPException(422, 'end is required for visible profile')
    start = utc_datetime(start) if start is not None else None
    end = utc_datetime(end) if end is not None else None
    if start is not None and end is not None and start > end:
        raise HTTPException(422, 'start must precede end')
    if method == 'trade_based':
        symbol=validate(symbol,interval)
        try: return await app.state.service.evidence.profile(symbol,interval,profile,bins,bars,start,end)
        except TierLimit as exc: raise HTTPException(429,str(exc)) from exc
    engine = await structure_engine(symbol, interval)
    return engine.profile(profile=profile, bins=bins, bars=bars, start=start, end=end)


@app.get('/markets/{symbol}/market-state', response_model=MarketStateSnapshot)
async def market_state(symbol: str, interval: str = '15'):
    result=(await structure_engine(symbol, interval)).market_state()
    return result.model_copy(update=app.state.service.evidence.context(symbol.upper(),interval))


async def evidence_symbol(symbol,interval='5',book=False,derivative=False):
    from backend.derivatives.service import PERIODS
    if derivative:
        if interval not in PERIODS: raise HTTPException(422,'Available derivatives periods: 5,15,30,60,240,1440')
        symbol=validate(symbol)
    else: symbol=validate(symbol,interval)
    service=app.state.service.evidence
    try: await service.ensure(symbol,book)
    except TierLimit as exc: raise HTTPException(429,str(exc)) from exc
    return symbol,service


@app.get('/markets/{symbol}/orderflow',response_model=OrderFlowSnapshot)
@app.get('/markets/{symbol}/order-flow',response_model=OrderFlowSnapshot)
async def orderflow(symbol:str,interval:str='5',book:bool=False,window:str|None=Query(None,pattern='^(1s|5s|1m|5m|15m|1h)$')):
    symbol,e=await evidence_symbol(symbol,interval,book)
    seconds={'1s':1,'5s':5,'1m':60,'5m':300,'15m':900,'1h':3600}.get(window)
    return await e.snapshot(symbol,interval,book,seconds)


@app.get('/markets/{symbol}/derivatives',response_model=DerivativesSnapshot)
async def derivatives(symbol:str,interval:str='5'):
    symbol,e=await evidence_symbol(symbol,interval,derivative=True)
    return await e.derivative_snapshot(symbol,interval)


@app.get('/markets/{symbol}/trades',response_model=list[Trade])
async def trades(symbol:str,limit:int=Query(100,ge=1,le=1000)):
    symbol,e=await evidence_symbol(symbol)
    return sorted(e.flows[symbol].trades,key=lambda t:(t.timestamp,t.trade_id))[-limit:]


@app.get('/markets/{symbol}/cvd',response_model=list[FlowBucket])
async def cvd(symbol:str,interval:str='5',limit:int=Query(500,ge=1,le=1000)):
    from datetime import timezone
    symbol,e=await evidence_symbol(symbol,interval)
    return e.flows[symbol].series(interval,datetime.now(timezone.utc),limit)


@app.get('/markets/{symbol}/open-interest',response_model=list[Observation])
async def oi_history(symbol:str,interval:str='5'):
    symbol,e=await evidence_symbol(symbol,interval,derivative=True)
    return await e.derivatives.history(symbol,'oi',interval)


@app.get('/markets/{symbol}/funding',response_model=list[Observation])
async def funding_history(symbol:str):
    symbol,e=await evidence_symbol(symbol)
    return await e.derivatives.history(symbol,'funding')


@app.get('/markets/{symbol}/long-short',response_model=list[Observation])
async def ratio_history(symbol:str,interval:str='5'):
    symbol,e=await evidence_symbol(symbol,interval,derivative=True)
    return await e.derivatives.history(symbol,'ratio',interval)


@app.get('/markets/{symbol}/liquidations',response_model=LiquidationSnapshot)
async def liquidation_snapshot(symbol:str):
    from datetime import timezone
    symbol,e=await evidence_symbol(symbol)
    return e.liquidations[symbol].snapshot(datetime.now(timezone.utc))


@app.get('/markets/{symbol}/orderbook',response_model=BookSnapshot)
async def orderbook(symbol:str):
    from datetime import timezone
    symbol,e=await evidence_symbol(symbol,book=True)
    return e.books[symbol].snapshot(datetime.now(timezone.utc))


@app.websocket('/realtime')
async def realtime(socket: WebSocket, symbol: str = 'BTCUSDT', interval: str = '15'):
    await socket.accept()
    try: symbol = validate(symbol, interval)
    except HTTPException:
        await socket.close(code=1008)
        return
    service = app.state.service
    token = id(socket)
    service.watchers[token] = (symbol, interval)
    service.topics()
    try:
        while True:
            structure_value=service.structure.latest(symbol,interval)
            if structure_value:
                structure_value['market_state'].update(service.evidence.context(symbol,interval))
            await socket.send_json({'ticker': service.tickers.get(symbol),
                                    'candle': service.candles.get((symbol, interval)),
                                    'indicators': service.indicators.latest(symbol, interval),
                                    'structure': structure_value,
                                    'realtime': service.manager.status()})
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, RuntimeError, OSError): pass
    finally:
        service.watchers.pop(token, None)
        service.topics()


from backend.patterns.models import DecisionSnapshot, PatternResult

@app.get('/markets/{symbol}/decision',response_model=DecisionSnapshot)
async def decision(symbol:str,setup_interval:str='15',entry_interval:str='5'):
    symbol=validate(symbol,setup_interval);validate(symbol,entry_interval)
    try:return await app.state.service.patterns.get(symbol,setup_interval,entry_interval)
    except ValueError as exc:raise HTTPException(503,str(exc)) from exc

@app.get('/markets/{symbol}/patterns',response_model=list[PatternResult])
async def patterns(symbol:str,setup_interval:str='15',entry_interval:str='5'):
    return (await decision(symbol,setup_interval,entry_interval)).detected_patterns
