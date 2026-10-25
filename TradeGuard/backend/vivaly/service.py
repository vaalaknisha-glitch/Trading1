"""Web page and API of the new AI bot (http://127.0.0.1:8800)."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from .engine import Engine
from .store_json import safe

engine: Engine | None = None


@asynccontextmanager
async def lifespan(app):
    global engine
    engine = Engine()
    task = asyncio.create_task(engine.run())
    yield
    task.cancel()
    engine.flush()
    engine.paper.save()


app = FastAPI(lifespan=lifespan)


@app.middleware('http')
async def cors(request, call_next):
    response = await call_next(request)
    response.headers['Access-Control-Allow-Origin'] = '*'  # the panel (port 8790) reads the status
    return response


@app.get('/api/status')
async def status():
    return JSONResponse(safe(engine.status()))


@app.get('/', response_class=HTMLResponse)
async def page():
    return (Path(__file__).parent / 'page.html').read_text(encoding='utf8')
