"""Isolated cross-market adapter; frozen ADA source files and databases stay untouched."""
import argparse
import asyncio
import hashlib
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import httpx
from .feeds import BinanceFeed
from .volume_learning import ROOT
from .night_search import read, write, digest, stamp
from .evolution import runner as engine, features as feature_module

SYMBOL = 'HBARUSDT'
HOME = ROOT/'cross_market'/SYMBOL
START = 1759190400  # 2025-09-30 UTC
END = 1790726400    # 2026-09-30 UTC, exclusive
SEED = ROOT/'evolution_transfer/seeds/1790819251390780300.json'


def validate_day(rows, day):
    if len(rows) != 1440 or any(r[0] != (day+i*60)*1000 for i, r in enumerate(rows)):
        raise ValueError('INCOMPLETE_DAY_'+stamp(day))
    for row in rows:
        o,h,l,c,v,b = [float(row[j]) for j in (1,2,3,4,5,9)]
        if not all(math.isfinite(x) for x in (o,h,l,c,v,b)) or not 0 < l <= min(o,c) <= max(o,c) <= h or not 0 <= b <= v:
            raise ValueError('INVALID_OHLCV')


async def download(folder, notify):
    cache = HOME/'binance_backtests/cache'; cache.mkdir(parents=True, exist_ok=True)
    async with BinanceFeed() as feed:
        info = await feed.get('/fapi/v1/exchangeInfo')
        market = next((s for s in info['symbols'] if s['symbol'] == SYMBOL), None)
        if not market or market['status'] != 'TRADING' or market['contractType'] != 'PERPETUAL':
            raise ValueError('TARGET_NOT_TRADING')
        days = list(range(START-3*86400, END, 86400))
        for i, day in enumerate(days):
            if (folder/'PAUSE').exists(): return False
            path = cache/(stamp(day)[:10]+'.json')
            if path.exists():
                validate_day(read(path), day)
            else:
                for attempt in range(6):
                    try:
                        rows = await feed.get('/fapi/v1/klines', {'symbol': SYMBOL, 'interval': '1m',
                            'startTime': day*1000, 'endTime': (day+86400)*1000-1, 'limit': 1500})
                        break
                    except httpx.HTTPStatusError as error:
                        status = error.response.status_code
                        if attempt == 5 or status not in (429, 500, 502, 503, 504): raise
                        await asyncio.sleep(max(float(error.response.headers.get('Retry-After', 0)), 2**attempt))
                    except httpx.TransportError:
                        if attempt == 5: raise
                        await asyncio.sleep(2**attempt)
                validate_day(rows, day); write(path, rows)
                await asyncio.sleep(.5)
            if (i+1) % 20 == 0 or i+1 == len(days): notify(f'История {SYMBOL}: {i+1}/{len(days)} дней готово')
    return True


def prepare_target(folder, notify=print):
    # Dependency injection is confined to this separate Python process; no source edits.
    old_root, old_candle = feature_module.ROOT, feature_module.Candle
    feature_module.ROOT = HOME
    feature_module.Candle = lambda **kw: old_candle(**{**kw, 'symbol': SYMBOL})
    try:
        data, manifest = feature_module.prepare(folder, notify)
    finally:
        feature_module.ROOT, feature_module.Candle = old_root, old_candle
    manifest.update(symbol=SYMBOL, source=f'cached Binance {SYMBOL} 1m klines')
    write(folder/'features.json', manifest)
    return data, manifest


def import_seeds(folder, data, manifest, seeds, notify):
    """Re-evaluate genomes; never import source fitness into target population."""
    seed_hashes = list(dict.fromkeys(digest(p['genome']) for p in seeds['parents']))
    db = engine.connect(folder)
    try:
        state = engine.get_state(db)
        end = int(len(data['times'])*.8); bounds = np.linspace(0, end, 5, dtype=int)
        for i, parent in enumerate(seeds['parents']):
            if (folder/'PAUSE').exists(): return False
            g = parent['genome']; key = digest(g)
            if db.execute('SELECT 1 FROM candidates WHERE hash=?', (key,)).fetchone(): continue
            results = [engine.evaluate(data, manifest['features'], g, int(a), int(b)) for a,b in zip(bounds[:-1],bounds[1:])]
            engine.commit(db, state, dict(hash=key, genome=g, folds=results, origin='ADA_SEED_REEVALUATED_ON_'+SYMBOL))
            notify(f'Исходные стратегии ADA на {SYMBOL}: {i+1}/{len(seeds["parents"])}')
        # Include incomplete seed batches in the starting population as well.
        items = [json.loads(db.execute('SELECT body FROM candidates WHERE hash=?', (key,)).fetchone()[0]) for key in seed_hashes]
        state['parents'] = engine.survivors(state['parents']+items)
        engine.commit(db, state)
        write(folder/'seed_validation.json', dict(symbol=SYMBOL, source=seeds['source_symbol'],
            source_generation=seeds['source_generation'], source_evaluated=seeds['source_evaluated'],
            count=len(items), unchanged_genomes=True, imported_source_fitness=False, results=items))
        return True
    finally: db.close()


def configure(seed_hash):
    original_report, original_provenance = engine.report, engine.provenance
    def report(folder, state, phase, extra=None):
        original_report(folder, state, phase, extra)
        path = folder/'report.html'
        text = path.read_text(encoding='utf-8').replace('ADAUSDT', SYMBOL)
        text = text.replace('PAUSE_STRATEGY_SEARCH.bat', 'PAUSE_HBAR_SEARCH.bat').replace('FINISH_STRATEGY_SEARCH.bat', 'FINISH_HBAR_SEARCH.bat')
        path.write_text(text, encoding='utf-8')
        status = read(folder/'status.json'); status['symbol'] = SYMBOL; write(folder/'status.json', status)
    def provenance():
        return {**original_provenance(), 'cross_market_adapter': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'seed_snapshot': seed_hash, 'target_symbol': SYMBOL}
    engine.report, engine.provenance, engine.prepare = report, provenance, prepare_target


def main():
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', action='store_true'); parser.add_argument('--pause', action='store_true')
    parser.add_argument('--finish', action='store_true')
    args = parser.parse_args()
    HOME.mkdir(parents=True, exist_ok=True); folder = HOME/'experiment'
    folder.mkdir(exist_ok=True)
    if args.report:
        import webbrowser
        if (folder/'report.html').exists(): webbrowser.open((folder/'report.html').as_uri())
        else: print('Поиск ещё не запускался.')
        return
    if args.pause or args.finish:
        (folder/('PAUSE' if args.pause else 'FINISH')).touch(); return
    import msvcrt
    with (HOME/'run.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError: print('HBAR поиск уже работает.'); return
        (folder/'PAUSE').unlink(missing_ok=True)
        signal.signal(signal.SIGINT, lambda *_: (folder/'PAUSE').touch())
        if not (folder/'seed_snapshot.json').exists(): write(folder/'seed_snapshot.json', read(SEED))
        seeds = read(folder/'seed_snapshot.json')
        configure(digest(seeds))
        protocol = dict(space=engine.SPACE, code_sha256=engine.provenance())
        if (folder/'protocol.json').exists() and read(folder/'protocol.json') != protocol:
            raise ValueError('CODE_OR_PROTOCOL_CHANGED: target experiment preserved')
        write(folder/'protocol.json', protocol)
        def notify(note):
            db = engine.connect(folder); state = engine.get_state(db); db.close()
            engine.report(folder, state, 'PREPARING', note)
        try:
            if not (folder/'seed_validation.json').exists():
                notify('Подготовка отдельного эксперимента HBAR; ADA продолжает работать.')
                if not asyncio.run(download(folder, notify)):
                    engine.report(folder, {'evaluated': 0, 'generation': 0, 'parents': []}, 'PAUSED'); return
                data, manifest = prepare_target(folder, notify)
                if not import_seeds(folder, data, manifest, seeds, notify):
                    db = engine.connect(folder); state = engine.get_state(db); db.close()
                    engine.report(folder, state, 'PAUSED'); return
                del data
            engine.run(folder)
        except Exception as error:
            write(folder/'error.json', dict(type=type(error).__name__, message=str(error)))
            db = engine.connect(folder); state = engine.get_state(db); db.close()
            engine.report(folder, state, 'ERROR', str(error)); raise


if __name__ == '__main__': main()
