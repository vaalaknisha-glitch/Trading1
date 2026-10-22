import json
from datetime import datetime, timezone
from types import SimpleNamespace

import polars as pl
import pytest

from backend.flow_recorder.aggregation import RecorderBook, TradeSeconds
from backend.flow_recorder.recorder import Recorder, select_universe
from backend.flow_recorder.storage import Store, atomic_parquet, day_of, merge


def book(kind='snapshot', u=10, seq=100, **extra):
    return dict(type=kind, ts=1791676800000, data=dict(s='BTCUSDT', u=u, seq=seq,
        b=[['99', '2'], ['97', '3']], a=[['101', '4'], ['103', '5']], **extra))


def test_book_shared_depth_partial_sequence_and_recovery():
    b = RecorderBook('BTCUSDT')
    assert b.apply(book())
    row = b.row(1791676800000)
    assert row['spread_bp'] == 200
    assert row['bid_usdt_2_0'] == 198
    assert row['ask_usdt_2_0'] == 404
    assert row['imbalance_2_0'] == pytest.approx((198-404)/(198+404))
    d = book('delta', 20, 500)
    d['data']['b'] = [['99', '0'], ['98', '7']]
    assert b.apply(d)  # seq/u need not be contiguous on Bybit.
    assert float(max(b.bids)) == 98
    assert not b.apply(book('delta', 21, 501, pu=19))
    assert not b.valid
    assert not b.apply(book('delta', 22, 502))
    assert b.apply(book(u=1, seq=1))
    assert b.apply(book('delta', 1, 0, pu=999))  # u=1 is exchange reset snapshot
    assert not b.apply(book('delta', 1 + 1, -1))
    assert b.apply(book())
    bad = book('delta', 11, 101); bad['data']['b'] = [['102', '1']]
    assert not b.apply(bad)
    assert b.apply(book())
    shallow = book(); shallow['data']['b'] = [['99.99', '1']]; shallow['data']['a'] = [['100.01', '1']]
    assert b.apply(shallow)
    row = b.row(1791676800000)
    assert row['quality_2_0'] == 'PARTIAL' and row['bid_usdt_2_0'] is None
    assert row['observed_bid_usdt_2_0'] == 99.99


def trades(rows):
    return dict(data=[dict(s='BTCUSDT', T=t, S=side, p=str(p), v=str(v), i=tid)
                      for t, side, p, v, tid in rows])


def test_seconds_vwap_sides_large_dedup_midnight():
    midnight = 1791676800000
    agg = TradeSeconds()
    msg = trades([(midnight-10, 'Buy', 100, 250, 'a'), (midnight-2, 'Sell', 102, 1, 'b'),
                  (midnight, 'Buy', 101, 2, 'c')])
    agg.add(msg); agg.add(msg)
    rows = agg.drain(midnight + 1000)
    assert len(rows) == 2
    r = rows[0]
    assert r['buy_count'] == r['sell_count'] == 1
    assert r['large_buy_usdt'] == r['largest_trade_usdt'] == 25000
    assert r['vwap'] == pytest.approx(25102 / 251)
    assert (r['open'], r['high'], r['low'], r['last']) == (100, 102, 100, 102)
    assert day_of(rows[0]['timestamp']) != day_of(rows[1]['timestamp'])
    restored = TradeSeconds({'BTCUSDT': midnight})
    restored.add(msg)
    assert restored.drain(midnight + 2000) == []
    assert len(restored.late) == 3


def test_atomic_parts_compaction_restart_and_duplicate_recovery(tmp_path, monkeypatch):
    s = Store(tmp_path)
    row = dict(symbol='BTCUSDT', timestamp=1791676800000, buy_volume=2.)
    s.add('trades_1s', row); s.add('trades_1s', row); s.flush()
    assert Store(tmp_path).watermarks['BTCUSDT'] == row['timestamp']
    folder = tmp_path / day_of(row['timestamp'])
    parts = list(folder.glob('*.parquet'))
    # Simulate crash after final replacement before part deletion.
    atomic_parquet(folder / 'trades_1s.parquet', pl.read_parquet(parts[0]))
    s.compact('2099-01-01')
    assert pl.read_parquet(folder / 'trades_1s.parquet').height == 1
    assert not list(folder.glob('*.part-*.parquet'))
    original = (folder / 'trades_1s.parquet').read_bytes()
    import backend.flow_recorder.storage as storage
    monkeypatch.setattr(storage.os, 'replace', lambda *a: (_ for _ in ()).throw(OSError('interruption')))
    with pytest.raises(OSError):
        atomic_parquet(folder / 'trades_1s.parquet', pl.DataFrame([dict(row, buy_volume=99.)]))
    assert (folder / 'trades_1s.parquet').read_bytes() == original


def test_exclusions_and_always_majors():
    names = ['NVDA', 'XAU', 'USDC'] + [f'COIN{i:02}' for i in range(35)] + ['BTC', 'ETH']
    instruments = [SimpleNamespace(symbol=n+'USDT', base_coin=n, quote_coin='USDT', settle_coin='USDT',
        status=SimpleNamespace(value='Trading'), contract_type='LinearPerpetual') for n in names]
    selected = select_universe(instruments, [dict(symbol=n+'USDT', turnover24h=str(1000-i)) for i,n in enumerate(names)])
    assert len(selected) == 32
    assert selected[-2:] == ['BTCUSDT', 'ETHUSDT']
    assert not set(selected) & {'NVDAUSDT', 'XAUUSDT', 'USDCUSDT'}
    filtered = select_universe(instruments, [dict(symbol=n+'USDT', turnover24h=str(1000-i)) for i,n in enumerate(names)],
                               {'COIN00USDT': 'stock', 'COIN01USDT': 'commodity', 'COIN02USDT': 'ETF'})
    assert not set(filtered) & {'COIN00USDT', 'COIN01USDT', 'COIN02USDT'}


@pytest.mark.asyncio
async def test_ticker_delta_reset_liquidation_mapping_and_missing(tmp_path):
    r = Recorder(tmp_path); r.symbols = ['BTCUSDT']; r.books['BTCUSDT'] = RecorderBook('BTCUSDT')
    await r.message(dict(topic='tickers.BTCUSDT', type='snapshot', ts=1,
                         data=dict(openInterest='2', lastPrice='100')))
    await r.message(dict(topic='tickers.BTCUSDT', type='delta', ts=2, data=dict(lastPrice='101')))
    assert r.tickers['BTCUSDT']['openInterest'] == 2
    assert r.tickers['BTCUSDT'].get('fundingRate') is None
    await r.message(dict(topic='allLiquidation.BTCUSDT', ts=3,
        data=[dict(s='BTCUSDT', T=1791676800000, S='Buy', p='100', v='2')]))
    r.store.flush()
    p = next(tmp_path.glob('*/liquidations*.parquet'))
    assert pl.read_parquet(p)['side'].to_list() == ['LONG']  # not trade aggressor mapping
    fake = SimpleNamespace(desired={'tickers.BTCUSDT'}, error='test')
    r.disconnected(fake)
    assert 'BTCUSDT' not in r.tickers
    await r.message(dict(topic='tickers.BTCUSDT', type='delta', ts=4, data=dict(lastPrice='102')))
    assert 'BTCUSDT' not in r.tickers


def test_sparse_events_do_not_invent_zero_or_disconnect(tmp_path):
    r = Recorder(tmp_path)
    topic = 'allLiquidation.BTCUSDT'
    r.managers = [SimpleNamespace(desired={topic}, active={topic})]
    r.observation_started[topic] = 1791676700000
    r.sample(1791676800000)
    assert r.coverage[topic][0] == 'UNCERTAIN'
    assert not r.store.buffer


def test_coverage_midnight_and_snapshot_restart_dedup(tmp_path):
    s = Store(tmp_path); midnight = 1791676800000
    s.add('coverage', dict(event_id='x', symbol='BTCUSDT', timestamp=midnight-1000,
                          end_timestamp=midnight+1000, state='GAP'))
    row = dict(symbol='BTCUSDT', timestamp=midnight, best_bid=100.)
    s.add('book_1s', row); s.flush()
    assert len(list(tmp_path.glob('*/coverage*.parquet'))) == 2
    restored = Store(tmp_path); restored.add('book_1s', row); restored.flush()
    assert len(list(tmp_path.glob('*/book*.parquet'))) == 1


def test_lock_and_subscription_backoff(tmp_path):
    from backend.flow_recorder.storage import ProcessLock
    from backend.flow_recorder.recorder import RecorderSubscriptions
    with ProcessLock(tmp_path):
        with pytest.raises(RuntimeError, match='already running'):
            with ProcessLock(tmp_path): pass
    calls = []
    m = RecorderSubscriptions(None, lambda manager: calls.append(manager))
    delays = []
    for _ in range(8):
        m.disconnected(); delays.append(m.retry_delay)
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60]


@pytest.mark.asyncio
async def test_low_disk_never_contacts_network_or_flushes(tmp_path, monkeypatch):
    import backend.flow_recorder.recorder as module
    r = Recorder(tmp_path)
    monkeypatch.setattr(module.shutil, 'disk_usage', lambda _: SimpleNamespace(free=1))
    async def forbidden(*a, **kw): raise AssertionError('must not query network')
    monkeypatch.setattr(r, 'universe', forbidden)
    monkeypatch.setattr(r.store, 'flush', lambda: (_ for _ in ()).throw(AssertionError('must not flush')))
    await r.run(seconds=1)
    assert json.loads((tmp_path / 'status.json').read_text('utf-8'))['state'] == 'STOPPED_LOW_DISK'


def test_reconnect_silence_never_creates_negative_interval(tmp_path):
    r = Recorder(tmp_path); topic = 'allLiquidation.BTCUSDT'
    r.transition(topic, 'GAP', 'DISCONNECTED', 20000)
    r.transition(topic, 'UNCERTAIN', 'NO_EVENTS_OVER_5S', 15000)
    row = next(iter(r.store.buffer.values()))[0]
    assert row['end_timestamp'] >= row['timestamp']


@pytest.mark.asyncio
async def test_bad_book_requests_resubscription(tmp_path):
    r = Recorder(tmp_path); r.books['BTCUSDT'] = RecorderBook('BTCUSDT')
    reasons = []
    r.managers = [SimpleNamespace(desired={'orderbook.50.BTCUSDT'}, request_reconnect=reasons.append)]
    first = dict(book(), topic='orderbook.50.BTCUSDT')
    await r.message(first)
    bad = dict(book('delta', 9, 99), topic='orderbook.50.BTCUSDT')
    await r.message(bad)
    assert reasons and not r.books['BTCUSDT'].valid
    assert r.coverage['orderbook.50.BTCUSDT'][0] == 'GAP'
    await r.message(first)
    assert r.books['BTCUSDT'].valid


@pytest.mark.asyncio
async def test_scanner_coins_are_added_to_the_day_universe(tmp_path, monkeypatch):
    import asyncio, os, time as t
    flow = tmp_path / 'flow'; candles = tmp_path / 'multi_market' / 'candles'; candles.mkdir(parents=True)
    for name in ('BTCUSDT', 'MAGMAUSDT', 'OLDUSDT', 'NOPEUSDT'):
        (candles / f'{name}.npy').write_bytes(b'')
    os.utime(candles / 'OLDUSDT.npy', (t.time() - 2 * 86400,) * 2)  # no longer watched by the scanner
    (flow / 'universe').mkdir(parents=True)
    from backend.flow_recorder.storage import day_of
    path = flow / 'universe' / f'{day_of(int(t.time() * 1000))}.json'
    path.write_text(json.dumps(dict(schema_version=2, symbols=['BTCUSDT', 'ETHUSDT'])), 'utf-8')
    r = Recorder(flow)
    raw = [dict(symbol=s, baseCoin=s[:-4], quoteCoin='USDT', settleCoin='USDT', status='Trading', contractType='LinearPerpetual')
           for s in ('BTCUSDT', 'ETHUSDT', 'MAGMAUSDT', 'OLDUSDT')]
    async def instruments(client): return raw
    r.instruments = instruments
    r.workers = []
    import backend.flow_recorder.recorder as module
    monkeypatch.setattr(module.RecorderSubscriptions, 'run', lambda self: asyncio.sleep(0))
    await r.universe(None)
    saved = json.loads(path.read_text('utf-8'))
    assert r.symbols == ['BTCUSDT', 'ETHUSDT', 'MAGMAUSDT']
    assert saved['scanner_added'] == ['MAGMAUSDT'] and saved['scanner_unavailable'] == ['NOPEUSDT']
    async def forbidden(client): raise AssertionError('nothing new: no network')
    r.instruments = forbidden
    await r.universe(None)
    for w in r.workers: w.cancel()
