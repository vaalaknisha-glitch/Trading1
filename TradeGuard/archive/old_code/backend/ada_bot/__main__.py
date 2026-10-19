"""Paper by default; real mode requires explicit flag and separate local credentials."""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from .feeds import BybitFeed, BinanceFeed
from .core import Paper, Policy, Config


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    # Windows readers may briefly hold the destination without delete-sharing.
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.02)


async def run(directory, once=False, credentials=None, exchange='bybit'):
    if exchange=='binance' and credentials is not None:
        raise ValueError('BINANCE_REAL_NOT_IMPLEMENTED: never route Binance keys to Bybit')
    directory.mkdir(parents=True, exist_ok=True)
    # OS lock: released even on a process crash, blocks concurrent writers on Windows/Linux.
    lock = (directory/'runner.lock').open('a+b')
    lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if credentials is None:
        cfg=Config(fee_rate=.0005,policy='ADA_LONG_EXPERIMENT_V1_BINANCE') if exchange=='binance' else Config()
        paper = Paper(directory/'paper.sqlite',cfg)
    else:
        from .live import RealGateway
        from .real_session import RealSession
        paper = RealSession(RealGateway(credentials,directory/'real.sqlite',armed=True))
    policy = Policy()
    fetched_bar = None
    last_quote = None
    initialized = False
    try:
        async with (BinanceFeed() if exchange=='binance' else BybitFeed(max_retries=1)) as rest:
            clock_offset, clock_checked = 0.0, 0.0
            lot=await rest.instrument()
            if any(v <= 0 for v in lot.values()): raise ValueError('INVALID_INSTRUMENT_LIMITS')
            while True:
                try:
                    if time.monotonic()-clock_checked > 60:
                        before = time.time()
                        exchange_time = await rest.server_time()
                        after = time.time()
                        if after-before > 2: raise ValueError('CLOCK_SYNC_TOO_SLOW')
                        clock_offset = exchange_time-(before+after)/2
                        clock_checked = time.monotonic()
                        if credentials is not None:paper.gateway.clock_offset=clock_offset
                    started = time.time()+clock_offset
                    bid,ask,source_ts=await rest.quote()
                    now = time.time()+clock_offset
                    if not -2 <= now-source_ts <= 10 or now-started > 10:
                        raise ValueError('STALE_QUOTE_OR_CLOCK_SKEW')
                    bar = int(now//300)
                    history_error = False
                    if fetched_bar != bar:
                        try:
                            for tf in ('5','15'):
                                candles = await rest.get_klines('ADAUSDT',tf,limit=250)
                                policy.feed(tf,candles,time.time()+clock_offset)
                            # REST can lag just after a boundary; retry until both last closed bars exist.
                            fetched_bar = bar if all(policy.last.get(tf,-1)+int(tf)*60 == int(now//(int(tf)*60))*int(tf)*60 for tf in ('5','15')) else None
                        except Exception:
                            # Missing indicator history blocks entries, not quote-based stop/time exits.
                            history_error=True
                            policy=Policy()
                            fetched_bar=None
                    # A slow candle request cannot turn an old quote into an executable price.
                    now = time.time()+clock_offset
                    if now-source_ts > 10: raise ValueError('QUOTE_EXPIRED_DURING_WARMUP')
                    decision = {'ready':False,'reason':'CANDLE_DATA_UNAVAILABLE'} if history_error else policy.decision(now)
                    if not initialized:
                        # Never enter on the historical candle already closed before process startup.
                        if decision.get('ready'):
                            paper.state['last_bar'] = decision['bar']
                        initialized = True
                    pause = (directory/'PAUSE').exists()
                    if credentials is None:
                        paper.tick(now,bid,ask,decision,lot,paused=pause)
                    else:
                        await paper.tick(now,bid,ask,decision,lot,paused=pause)
                    last_quote = bid
                    atomic_json(directory/'status.json', {'updated':time.time(),'exchange_timestamp':now,
                        'exchange':exchange,'maker_fee_rate':.0002 if exchange=='binance' else None,
                        'clock_offset_seconds':clock_offset,'connection':'ONLINE','bid':bid,'ask':ask,
                        'paused':pause,'decision':decision,'lot':lot,**paper.summary(bid)})
                except Exception as exc:
                    # Private transport sanitizes errors; never render any raw signed request.
                    atomic_json(directory/'status.json', {'updated':time.time(),'connection':'UNAVAILABLE',
                        'error':type(exc).__name__,'detail':str(exc)[:160] if credentials is None else
                        paper.state.get('halt') or 'ACCOUNT_OR_CONNECTION_UNAVAILABLE',**paper.summary()})
                    if once: raise
                if once: break
                await asyncio.sleep(2)
    finally:
        paper.db.close()
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ADAUSDT experimental bot. Default PAPER; real explicitly opt-in.')
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--mode', choices=['paper','real'], default='paper')
    parser.add_argument('--exchange',choices=['bybit','binance'],default='bybit')
    parser.add_argument('--confirm-real-orders',action='store_true')
    parser.add_argument('--once', action='store_true', help='One public-data validation cycle')
    args = parser.parse_args()
    credentials=None
    if args.mode=='real':
        if args.exchange=='binance':parser.error('Реальные ордера Binance ещё не подключены; Bybit-ключи не используются.')
        if not args.confirm_real_orders:parser.error('Real mode requires --confirm-real-orders')
        from getpass import getpass
        from .live import TradingCredentials
        credentials=TradingCredentials(getpass('NEW Bybit trading API key (local, hidden): ').strip(),
                                       getpass('NEW Bybit trading API secret (local, hidden): ').strip(),testnet=False)
        if not credentials.key or not credentials.secret:parser.error('Missing new credentials')
    default_dir=Path('data/ada_bot')/(('binance_'+args.mode) if args.exchange=='binance' else args.mode)
    asyncio.run(run(args.directory or default_dir,args.once,credentials,args.exchange))
