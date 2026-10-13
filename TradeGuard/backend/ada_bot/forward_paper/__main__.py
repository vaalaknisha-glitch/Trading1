"""Public Binance quotes + closed candles; isolated forward PAPER only."""
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import time
import numpy as np
from ..feeds import BinanceFeed
from ..night_search import digest, read, write
from .features import Features
from .paper import HASH, Paper

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT/'data/ada_bot/forward_paper'/HASH[:12]
SOURCE = ROOT/'data/ada_bot/rolling_audit/walk_forward_v1/window_07/selection.json'


def freeze(home=HOME):
    home.mkdir(parents=True, exist_ok=True)
    genome = read(SOURCE)['selected']['genome']
    if digest(genome) != HASH:
        raise ValueError('SOURCE_SELECTION_CHANGED')
    path = home/'frozen.json'
    contract = dict(hash=HASH, genome=genome, source=str(SOURCE), symbol='ADAUSDT',
        mode='PUBLIC_QUOTE_PAPER', fee_each=.0005, slip_each=.0002,
        spread='observed Binance bid/ask, NOT fixed research spread',
        sizing='constant entry notional; no leverage, account equity or compounding',
        funding='NOT_INCLUDED', execution='observed quotes about every 2 seconds; no retroactive fills')
    if path.exists() and read(path) != contract:
        raise ValueError('FROZEN_CONTRACT_CHANGED')
    if not path.exists():
        write(path, contract)
    return genome


def seed(dbpath):
    engine = Features()
    folder = Path(read(ROOT/'data/ada_bot/evolution/current.json')['folder'])
    with np.load(folder/'prepared.npz') as data:
        minutes = data['minutes']
    for row in minutes:
        engine.append(row)
    with sqlite3.connect(dbpath) as db:
        for (raw,) in db.execute('SELECT value FROM minutes WHERE timestamp>? ORDER BY timestamp', (engine.last_minute,)):
            engine.append(json.loads(raw))
    return engine


def normalize(raw):
    return [raw[0]/1000, *[float(raw[j]) for j in (1, 2, 3, 4, 5, 8, 9)]]


async def collect(feed, engine, db, now):
    end = int(now//60)*60
    # Pagination only for gaps; no synthetic bars, no edits to the research cache.
    while engine.last_minute+60 < end:
        start = engine.last_minute+60
        raw = await feed.get('/fapi/v1/klines', dict(symbol='ADAUSDT', interval='1m',
            startTime=int(start*1000), endTime=int(end*1000)-1, limit=1000))
        rows = [normalize(r) for r in raw if start <= r[0]/1000 < end]
        if not rows:
            raise ValueError('MISSING_CLOSED_MINUTES')
        for row in rows:
            engine.append(row)
            db.execute('INSERT INTO minutes VALUES (?,?)', (row[0], json.dumps(row)))
        db.commit()
        if engine.last_minute+60 < end:
            await asyncio.sleep(.25)


async def run():
    genome = freeze()
    import msvcrt
    lock = (HOME/'runner.lock').open('a+b')
    lock.seek(0)
    if not lock.read(1):
        lock.write(b'0'); lock.flush()
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print('Forward PAPER already running', flush=True)
        return
    write(HOME/'status.json', dict(status='INITIALIZING', updated_at=time.time(), mode='PAPER', strategy_hash=HASH))
    db = sqlite3.connect(HOME/'market.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS minutes (timestamp REAL PRIMARY KEY, value TEXT NOT NULL)')
    db.commit()
    engine = await asyncio.to_thread(seed, HOME/'market.sqlite')
    print('Historical indicator seed ready; no historical trades created', flush=True)
    async with BinanceFeed() as feed:
        offset = 0.
        async def sync_clock():
            before = time.time()
            server = await feed.server_time()
            after = time.time()
            if after-before > 2:
                raise ValueError('CLOCK_SYNC_LATENCY')
            return server-(before+after)/2
        offset = await sync_clock()
        await collect(feed, engine, db, time.time()+offset)
        paper = Paper(HOME/'paper.sqlite', genome, time.time()+offset)
        clock_checked = time.monotonic()
        collector = None
        last_error = None
        while True:
            try:
                if time.monotonic()-clock_checked > 60:
                    offset = await sync_clock()
                    clock_checked = time.monotonic()
                now = time.time()+offset
                if collector and collector.done():
                    collector.result()
                    collector = None
                if collector is None and engine.last_minute+60 < int(now//60)*60:
                    collector = asyncio.create_task(collect(feed, engine, db, now))
                began = time.monotonic()
                bid, ask, qt = await feed.quote()
                now = time.time()+offset
                if time.monotonic()-began > 10:
                    raise ValueError('QUOTE_REQUEST_LATENCY')
                ready = collector is None and engine.latest is not None and now-engine.latest['timestamp'] < 320
                paused = (HOME/'PAUSE').exists()
                ok = paper.tick(now, bid, ask, qt, engine.latest if ready else None,
                    engine.matches(genome['entry']) if ready else False,
                    engine.matches(genome['exit']) if ready else False, paused=paused or not ready)
                status = dict(**paper.status(bid if ok else None), updated_at=now,
                    status=('PAUSED_ENTRIES' if paused else 'ONLINE' if ready else 'CATCHING_UP') if ok else 'STALE',
                    bid=bid if ok else None, ask=ask if ok else None, mode='PAPER',
                    feature_timestamp=engine.latest['timestamp'] if engine.latest else None,
                    quote_timestamp=qt, last_error=None, pid=os.getpid())
                write(HOME/'status.json', status)
                last_error = None
            except Exception as exc:
                paper.gap(); paper.save()
                # No raw HTTP payloads/keys are logged; reconnect never manufactures fills.
                last_error = type(exc).__name__+': '+str(exc)[:200]
                write(HOME/'status.json', dict(**paper.status(), status='UNAVAILABLE',
                    updated_at=time.time()+offset, last_error=last_error, mode='PAPER', pid=os.getpid()))
                print(last_error, flush=True)
                if collector and collector.done():
                    collector = None
            await asyncio.sleep(2 if last_error is None else 10)


if __name__ == '__main__':
    asyncio.run(run())
