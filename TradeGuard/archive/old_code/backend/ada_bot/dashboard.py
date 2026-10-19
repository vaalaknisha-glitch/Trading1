"""Read-only local dashboard; no credentials, orders or database file endpoints."""
import json
from pathlib import Path
from typing import Literal
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
ROOT=Path(__file__).resolve().parents[2]/'data/ada_bot'

@app.get('/')
def page():
    return HTMLResponse(Path(__file__).with_name('dashboard.html').read_text(encoding='utf-8'))

@app.get('/status')
def status(exchange:Literal['bybit','binance']='bybit'):
    path=ROOT/('binance_paper' if exchange=='binance' else 'paper')/'status.json'
    return JSONResponse(json.loads(path.read_text(encoding='utf-8')) if path.exists() else
                        {'connection':'INITIALIZING'},headers={'Cache-Control':'no-store'})

@app.get('/real-status')
def real_status(exchange:Literal['bybit','binance']='bybit'):
    if exchange=='binance':return {'connection':'DISABLED','mode':'REAL','halt':'Реальное исполнение Binance ещё не подключено'}
    path=ROOT/'real/status.json'
    return JSONResponse(json.loads(path.read_text(encoding='utf-8')) if path.exists() else
        {'connection':'DISABLED','mode':'REAL','halt':'Реальный режим не запущен'},headers={'Cache-Control':'no-store'})

@app.get('/binance-chart')
def chart():return HTMLResponse(Path(__file__).with_name('binance_chart.html').read_text(encoding='utf-8'))

@app.get('/binance-klines')
async def binance_klines():
    from .feeds import BinanceFeed
    try:
        async with BinanceFeed() as feed:
            bars=await feed.get_klines('ADAUSDT','5',limit=200)
            return [c.model_dump(mode='json') for c in bars]
    except Exception:return JSONResponse({'error':'Binance market data unavailable'},status_code=503)
