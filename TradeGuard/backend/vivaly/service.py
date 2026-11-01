"""Web page and API of the new AI bot (http://127.0.0.1:8800)."""
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from . import forward as forward_check
from .binance import LiveError
from .config import HOME, PORT
from .engine import Engine
from .store_json import safe

engine: Engine | None = None
# Real-trading buttons may come only from this PC: the bot's own page or the panel (port 8790).
ORIGINS = {f'http://{h}:{p}' for h in ('127.0.0.1', 'localhost') for p in (8790, PORT)}
HOSTS = {f'{h}:{PORT}' for h in ('127.0.0.1', 'localhost')}
PAPER_CLOSE_ALL = HOME / 'PAPER_CLOSE_ALL'


@asynccontextmanager
async def lifespan(app):
    global engine
    engine = Engine()
    task = asyncio.create_task(engine.run())
    control = asyncio.create_task(paper_control())
    yield
    control.cancel()
    task.cancel()
    engine.flush()
    engine.paper.save()
    await engine.real.shutdown()
    if engine.procs is not None:                      # the feature processes of the entry round (rowpool.py)
        engine.procs.shutdown(wait=False, cancel_futures=True)


async def paper_control():
    """PAPER_CLOSE_ALL (a file Claude drops in data/vivaly on the owner's request) closes every paper position at the
    current price; the file is removed first, the result goes to the events. Real trading is never touched."""
    while True:
        await asyncio.sleep(10)
        try:
            if PAPER_CLOSE_ALL.exists():
                prices = {}
                for sym in engine.paper.open_symbols():
                    q = engine.feed.quotes.get(sym)
                    if q and engine.feed.now() - q['t'] <= 30:
                        prices[sym] = (q['bid'], q['ask'])
                # right after a start the quotes come in over a minute: wait for them (at most 10 min)
                if len(prices) < len(engine.paper.open_symbols()) and time.time() - PAPER_CLOSE_ALL.stat().st_mtime < 600:
                    continue
                PAPER_CLOSE_ALL.unlink()
                closed = engine.paper.close_all(prices, engine.feed.now())
                for trade in closed:
                    engine.store.event('CLOSE', trade)
                engine.store.event('PAPER_CLOSE_ALL', dict(closed=len(closed), left=len(engine.paper.open_symbols())))
        except Exception as exc:
            engine.errors['paper_control'] = type(exc).__name__ + ': ' + str(exc)[:160]


app = FastAPI(lifespan=lifespan)


@app.middleware('http')
async def cors(request, call_next):
    origin = request.headers.get('origin')
    # the training pause (owner 30.10) is a button like the real ones: only from this PC's pages
    if request.url.path.startswith(('/api/real', '/api/training')):
        if request.headers.get('host') not in HOSTS or (origin is not None and origin not in ORIGINS):
            return JSONResponse({'error': 'FORBIDDEN'}, status_code=403)
        if request.method == 'OPTIONS':
            response = Response(status_code=204)
            response.headers['Access-Control-Allow-Methods'] = 'GET, POST'
            response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        else:
            response = await call_next(request)
        if origin:
            response.headers['Access-Control-Allow-Origin'] = origin
            response.headers['Vary'] = 'Origin'
        return response
    response = await call_next(request)
    response.headers['Access-Control-Allow-Origin'] = '*'  # the panel (port 8790) reads the status
    return response


class Body(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ConnectBody(Body):
    key: str | None = Field(None, max_length=200)
    secret: str | None = Field(None, max_length=200)
    remember: bool = False


class ArmBody(Body):
    on: bool


class EntryDaysBody(Body):
    days: int = Field(strict=True)


class CloseOneBody(Body):
    symbol: str = Field(max_length=40)


class TrainPauseBody(Body):
    on: bool


class DisconnectBody(Body):
    forget: bool = False


def need_json(request: Request):
    # A JSON body forces the browser's preflight check for other sites: a plain form post cannot press the buttons.
    if not request.headers.get('content-type', '').startswith('application/json'):
        raise LiveError('JSON_REQUIRED')


async def act(request, action):
    try:
        need_json(request)
        await action()
    except LiveError as exc:
        return JSONResponse(safe(dict(ok=False, error=str(exc), real=engine.real.status())), status_code=409)
    return JSONResponse(safe(dict(ok=True, real=engine.real.status())))


@app.get('/api/status')
async def status():
    return JSONResponse(safe(engine.status()))


@app.get('/api/forward')
async def forward():
    # the working AI on the hours after its training (forward.py): the line «Проверка вперёд» and the panel's sound
    return JSONResponse(safe(forward_check.summary()))


@app.get('/api/trades')
async def trades(account: str = 'A', limit: int = 2000):
    # closed paper trades for the pages under «Закрытые сделки» (the status carries only the last 100)
    # owner 1.11: a «Скальп 15» account from its fresh start of the plan on (older trades stay in the base)
    return JSONResponse(safe(engine.store.trades(account=account[:8], limit=max(1, min(limit, 5000)),
                                                 opened_since=engine.paper.since(account[:8]))))


@app.get('/api/real')
async def real_status():
    return JSONResponse(safe(engine.real.status()))


@app.post('/api/real/connect')
async def real_connect(body: ConnectBody, request: Request):
    if (body.key is None) != (body.secret is None):
        return JSONResponse(dict(ok=False, error='KEY_AND_SECRET_TOGETHER'), status_code=422)
    return await act(request, lambda: engine.real.connect(body.key, body.secret, body.remember))


@app.post('/api/real/arm')
async def real_arm(body: ArmBody, request: Request):
    return await act(request, lambda: engine.real.arm(body.on))


@app.post('/api/real/settings')
async def real_settings(request: Request):
    async def apply():
        need_json(request)
        try:
            values = await request.json()
        except ValueError:
            raise LiveError('JSON_REQUIRED') from None
        try:
            await engine.real.configure(values)
        except ValueError as exc:      # pydantic validation: wrong number
            raise LiveError('INVALID_SETTINGS', str(exc).splitlines()[0][:80]) from None
    return await act(request, apply)


@app.post('/api/real/entry_days')
async def real_entry_days(body: EntryDaysBody, request: Request):
    return await act(request, lambda: engine.real.set_entry_days(body.days))


@app.post('/api/real/close_all')
async def real_close_all(request: Request):
    return await act(request, engine.real.close_all)


@app.post('/api/real/close_one')
async def real_close_one(body: CloseOneBody, request: Request):
    return await act(request, lambda: engine.real.close_one(body.symbol))


@app.post('/api/real/disconnect')
async def real_disconnect(body: DisconnectBody, request: Request):
    return await act(request, lambda: engine.real.disconnect(body.forget))


@app.post('/api/training/pause')
async def training_pause(body: TrainPauseBody, request: Request):
    # owner 30.10 22:34 PC: «Пауза обучения» / «Продолжить обучение» — only the training stops, paper and real trade on
    if not request.headers.get('content-type', '').startswith('application/json'):
        return JSONResponse(dict(ok=False, error='JSON_REQUIRED'), status_code=409)
    result = await asyncio.to_thread(engine.pause_training, body.on)
    return JSONResponse(safe(dict(ok=True, **result)))


@app.post('/api/training/now')
async def training_now(request: Request):
    # owner 2.11 01:18 PC: «Обучить сейчас» — the hourly training starts at once (engine.train_now)
    if not request.headers.get('content-type', '').startswith('application/json'):
        return JSONResponse(dict(ok=False, error='JSON_REQUIRED'), status_code=409)
    result = await asyncio.to_thread(engine.train_now)
    return JSONResponse(safe(dict(ok=True, **result)))


@app.get('/', response_class=HTMLResponse)
async def page():
    return (Path(__file__).parent / 'page.html').read_text(encoding='utf8')
