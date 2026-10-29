"""Read-only Binance websocket test (27.10, Claude): same streams as the bot, logs every disconnect with its close code.
Does not touch the bot, keys or orders. Usage: python ws_test.py [seconds_per_test]"""
import asyncio, json, sys, time
import httpx, websockets

DUR = int(sys.argv[1]) if len(sys.argv) > 1 else 180
SYMS = json.load(open(r'C:\Trading\TradeGuard\data\vivaly\universe.json', encoding='utf8'))['symbols']
SYMS = [s if isinstance(s, str) else s.get('symbol') for s in SYMS][:100]
out = open(r'C:\Trading\_diag\ws_test_result.txt', 'a', encoding='utf8')

def log(*a):
    line = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
    print(line, flush=True); out.write(line + '\n'); out.flush()

async def lag_probe(stats):
    while True:
        t = time.perf_counter(); await asyncio.sleep(0.1)
        stats['lag'] = max(stats.get('lag', 0), time.perf_counter() - t - 0.1)

async def conn(name, url, streams, stats, stop):
    while time.time() < stop:
        opened = time.time()
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=4096, max_size=2**22) as ws:
                for i in range(0, len(streams), 100):
                    await ws.send(json.dumps(dict(method='SUBSCRIBE', params=streams[i:i+100], id=i+1))); await asyncio.sleep(0.3)
                opened = time.time()
                while time.time() < stop:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    except asyncio.TimeoutError:
                        continue
                    stats['msgs'] += 1; stats['bytes'] += len(raw)
        except Exception as e:
            rcv = getattr(e, 'rcvd', None); snt = getattr(e, 'sent', None)
            log(f'  DROP {name} after {time.time()-opened:.0f}s: {type(e).__name__}: {e} | rcvd={rcv} sent={snt}')
            stats['drops'] += 1
            await asyncio.sleep(2)

async def test(title, groups):
    stats = dict(msgs=0, bytes=0, drops=0, lag=0)
    stop = time.time() + DUR
    log(f'=== {title}: {len(groups)} connection(s), {sum(len(g[1]) for g in groups)} streams, {DUR}s')
    probe = asyncio.create_task(lag_probe(stats))
    await asyncio.gather(*(conn(n, u, s, stats, stop) for n, u, s in groups))
    probe.cancel()
    log(f'=== {title}: drops={stats["drops"]} msgs/s={stats["msgs"]/DUR:.0f} KB/s={stats["bytes"]/DUR/1024:.0f} max_loop_lag={stats["lag"]:.2f}s')

def st(kinds, syms):
    return [f'{s.lower()}@{k}' for s in sorted(syms) for k in kinds]

async def main():
    log(f'START {len(SYMS)} coins, websockets {websockets.__version__}')
    async with httpx.AsyncClient(timeout=10) as c:
        for _ in range(3):
            t0 = time.time(); r = await c.get('https://fapi.binance.com/fapi/v1/time'); t1 = time.time()
            log(f'REST ping {1000*(t1-t0):.0f} ms, clock offset {(r.json()["serverTime"]/1000-(t0+t1)/2)*1000:.0f} ms')
    pub = st(('bookTicker', 'depth20@500ms'), SYMS)
    mkt = st(('kline_1m', 'markPrice@1s', 'forceOrder'), SYMS)
    P, M, L = 'wss://fstream.binance.com/public/stream', 'wss://fstream.binance.com/market/stream', 'wss://fstream.binance.com/stream'
    await test('A as bot (public 200 + market 300 streams, 2 connections)', [('public', P, pub), ('market', M, mkt)])
    q = [SYMS[i::4] for i in range(4)]
    await test('B public split into 4 connections + market', [(f'public{i}', P, st(('bookTicker', 'depth20@500ms'), g)) for i, g in enumerate(q)] + [('market', M, mkt)])
    await test('C public bookTicker only (100) + market', [('public', P, st(('bookTicker',), SYMS)), ('market', M, mkt)])
    log('END')

asyncio.run(main())
