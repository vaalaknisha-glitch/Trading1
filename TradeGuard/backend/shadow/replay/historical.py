"""Explicit offline imports. Never writes live evidence or calls private endpoints.

Exchange event time is a reconstructed availability assumption, NOT a recording
of historical network arrival time. Settled funding never becomes current funding.
"""
import asyncio
import csv
import gzip
import hashlib
import json
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from backend.market.rest import BybitRESTClient
from backend.derivatives.models import Observation, DerivativesSnapshot, LiquidationSnapshot, Statistics
from backend.derivatives.open_interest import open_interest
from backend.derivatives.long_short import positioning
from backend.derivatives.funding import funding
from backend.orderflow.models import FlowConfig, FlowBucket, BookSnapshot, OrderFlowSnapshot
from backend.orderflow.delta import TradeAggregator
from backend.orderflow.trades import normalize_trades
from backend.orderflow.cvd import change
from .engine import EvidenceAt

UTC = timezone.utc
COMPRESSED_LIMIT = 2_000_000_000
EXTRACTED_LIMIT = 5_000_000_000
SPECS = {
    'oi': ('/v5/market/open-interest', 'timestamp', 'openInterest', {'intervalTime': '5min'}),
    'ratio': ('/v5/market/account-ratio', 'timestamp', 'buyRatio', {'period': '5min'}),
    'funding_settlement': ('/v5/market/funding/history', 'fundingRateTimestamp', 'fundingRate', {}),
}


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8'); tmp.replace(path)


async def fetch_series(client, source, symbol, start, end):
    endpoint, key, value, extra = SPECS[source]
    rows = {}; upper = int(end.timestamp()*1000); lower = int(start.timestamp()*1000)
    # Bounded time slices avoid API retention/page-size truncation; paginate each
    # slice backwards by earliest event, rejecting pages that make no progress.
    while upper >= lower:
        left = max(lower, upper - 199*300_000)
        page = (await client.request(endpoint, dict(category='linear', symbol=symbol,
            startTime=left, endTime=upper, limit=200, **extra))).get('list', [])
        if not page:
            upper = left-1; continue
        stamps = [int(r[key]) for r in page]
        if any(t < left or t > upper for t in stamps):
            raise ValueError('API returned observations outside requested slice')
        for r in page:
            observation = Observation(timestamp=int(r[key]), value=float(r[value]),
                secondary=float(r['sellRatio']) if source == 'ratio' else None)
            stamp = int(r[key]); payload = observation.model_dump(mode='json')
            if stamp in rows and rows[stamp] != payload: raise ValueError('Conflicting historical observations')
            rows[stamp] = payload
        upper = min(stamps)-1
    return [rows[t] for t in sorted(rows)]


def size_guard(inventory):
    available = [x for x in inventory if x['available']]
    if any(x.get('compressed', 0) <= 0 or x.get('extracted', 0) <= 0 for x in available):
        raise ValueError('Unknown archive size')
    if sum(x['compressed'] for x in available) > COMPRESSED_LIMIT or sum(x['extracted'] for x in available) > EXTRACTED_LIMIT:
        raise ValueError('Archive exceeds 2 GB compressed / 5 GB extracted stop rule')


def aggregate_archive(path, symbol, day, expected_extracted):
    start = datetime.fromisoformat(day).replace(tzinfo=UTC)
    end = start + timedelta(days=1)
    aggregator = TradeAggregator(symbol, FlowConfig())
    # Full partition validation, CRC checked by gzip at EOF. No unfinished file
    # is promoted to covered. Reject out-of-order input rather than lose trades.
    previous = float('-inf'); batch = []; extracted = 0; minute_last = {}
    with gzip.open(path, 'rt', newline='') as stream:
        def counted():
            nonlocal extracted
            for line in stream:
                extracted += len(line.encode())
                if extracted > expected_extracted or extracted > EXTRACTED_LIMIT:
                    raise ValueError('Extracted size exceeds inventory')
                yield line
        for row in csv.DictReader(counted()):
            stamp = float(row['timestamp'])
            if not start.timestamp() <= stamp < end.timestamp() or stamp < previous:
                raise ValueError('Trade archive chronology/partition violation')
            if row['symbol'] != symbol or row['side'] not in ('Buy', 'Sell'):
                raise ValueError('Invalid archive symbol/side')
            previous = stamp
            minute_last[str(int(stamp)//60*60)] = stamp
            batch.append({'s': symbol, 'T': stamp*1000, 'S': row['side'],
                          'p': row['price'], 'v': row['size'], 'i': row['trdMatchID']})
            if len(batch) >= 1000:
                trades = normalize_trades({'data': batch})
                if len(trades) != len(batch): raise ValueError('Invalid trades')
                aggregator.add(trades); batch = []
        if batch:
            trades = normalize_trades({'data': batch})
            if len(trades) != len(batch): raise ValueError('Invalid trades')
            aggregator.add(trades)
    if extracted != expected_extracted or aggregator.rejected:
        raise ValueError('Incomplete archive or rejected trades')
    return dict(date=day, symbol=symbol, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        extracted=extracted, duplicates=aggregator.duplicates, minute_last=minute_last,
        first=aggregator.observed_since.isoformat() if aggregator.observed_since else None,
        last=aggregator.last_trade.isoformat() if aggregator.last_trade else None,
        buckets=[b.model_dump(mode='json') for b in aggregator.buckets.values()])


async def import_cache(root, symbol, start, end, inventory):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    # Cache is explicitly scoped, so another symbol/range cannot silently reuse it.
    identity = dict(symbol=symbol, start=start.isoformat(), end=end.isoformat())
    manifest = root/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity: raise ValueError('Cache scope mismatch')
    write_json(manifest, identity)
    async with BybitRESTClient(rate_limit_interval=.1) as client:
        for source in SPECS:
            path = root/(source+'.json')
            if not path.exists():
                rows = await fetch_series(client, source, symbol, start-timedelta(days=1), end)
                write_json(path, rows)
            print(source, len(json.loads(path.read_text())), flush=True)
    size_guard(inventory)
    async with httpx.AsyncClient(timeout=90) as client:
        for item in inventory:
            if not item['available']: continue
            target = root/'minutes'/(item['date']+'.json')
            if target.exists(): continue
            path = root/(item['date']+'.csv.gz')
            if not path.exists():
                tmp = path.with_suffix('.part'); received = 0
                async with client.stream('GET', item['url']) as response:
                    response.raise_for_status()
                    with tmp.open('wb') as out:
                        async for block in response.aiter_bytes():
                            received += len(block)
                            if received > item['compressed']: raise ValueError('Archive grew beyond inventory')
                            out.write(block)
                if received != item['compressed']: raise ValueError('Truncated download')
                tmp.replace(path)
            data = await asyncio.to_thread(aggregate_archive, path, symbol, item['date'], item['extracted'])
            write_json(target, data)
            print('trades', item['date'], sum(b['trade_count'] for b in data['buckets']), flush=True)


def grid_coverage(rows, start, end, cadence):
    expected = list(range(int(start.timestamp())//cadence*cadence+cadence, int(end.timestamp())+1, cadence))
    actual = {int(r.timestamp.timestamp()) for r in rows}
    present = [t for t in expected if t in actual]
    longest = run = 0
    for t in expected:
        run = 0 if t in actual else run+cadence; longest = max(longest, run)
    return dict(expected=len(expected), actual=len(present), coverage_percent=100*len(present)/len(expected) if expected else 0,
        actual_start=datetime.fromtimestamp(present[0], UTC).isoformat() if present else None,
        actual_end=datetime.fromtimestamp(present[-1], UTC).isoformat() if present else None,
        largest_gap_seconds=longest, requested_start=start.isoformat(), requested_end=end.isoformat())


def load_evidence(root, symbol, start, end, interval='5'):
    root = Path(root); identity = json.loads((root/'request.json').read_text())
    if identity['symbol'] != symbol or start < datetime.fromisoformat(identity['start']) or end > datetime.fromisoformat(identity['end']):
        raise ValueError('Replay outside imported cache scope')
    data = {k: [Observation.model_validate(r) for r in json.loads((root/(k+'.json')).read_text())] for k in SPECS}
    times = {k: [r.timestamp for r in rows] for k, rows in data.items()}
    days = {}; minutes = {}
    for path in sorted((root/'minutes').glob('*.json')):
        day = json.loads(path.read_text()); days[day['date']] = day
        minutes[day['date']] = {}
        for row in day['buckets']:
            bucket = FlowBucket.model_validate(row); minutes[day['date']][int(bucket.timestamp.timestamp())] = bucket
    result = []; step = int(interval)*60
    for stamp in range(int(start.timestamp())//step*step+step, int(end.timestamp())+1, step):
        at = datetime.fromtimestamp(stamp, UTC)
        selected = {k: rows[max(0, bisect_right(times[k], at)-101):bisect_right(times[k], at)] for k, rows in data.items()}
        # A missing scheduled sample is unavailable, never carried forward.
        for k in ('oi', 'ratio'):
            if not selected[k] or selected[k][-1].timestamp != at: selected[k] = []
            else:
                rows = selected[k]
                for i in range(len(rows)-1, 0, -1):
                    if (rows[i].timestamp-rows[i-1].timestamp).total_seconds() != 300:
                        selected[k] = rows[i:]; break
        oi = selected['oi']; ratio = selected['ratio']; settlements = selected['funding_settlement']
        derivatives = DerivativesSnapshot(symbol=symbol, interval=interval, timestamp=at,
            oi_timestamp=oi[-1].timestamp if oi else None, ratio_timestamp=ratio[-1].timestamp if ratio else None,
            current_oi=oi[-1].value if oi else None,
            oi=open_interest(oi) if oi else Statistics(intensity='UNDEFINED'),
            funding=funding(settlements, as_of=at), funding_timestamp=settlements[-1].timestamp if settlements else None,
            liquidations=LiquidationSnapshot(data_quality='UNAVAILABLE'),
            data_quality={'oi': 'LIVE' if oi else 'UNAVAILABLE', 'ratio': 'LIVE' if ratio else 'UNAVAILABLE',
                          'funding': 'UNAVAILABLE', 'current_ticker': 'UNAVAILABLE'},
            errors={'funding': 'Settlement history only; historical current/predicted funding unavailable'},
            **positioning(ratio))
        # Reconstruct the last fully observed instant before candle close using
        # existing live aggregation. Never admit trades from the next minute.
        observed_at = at-timedelta(microseconds=1)
        midnight = observed_at.replace(hour=0, minute=0, second=0, microsecond=0)
        covered = midnight.date().isoformat() in days
        flow = OrderFlowSnapshot(symbol=symbol, interval=interval, timestamp=observed_at,
            status='HISTORICAL_RECONSTRUCTION', data_quality='UNAVAILABLE', data_continuity='GAPPED',
            book=BookSnapshot(symbol=symbol, data_quality='UNAVAILABLE', reason='Historical book not imported'))
        if covered:
            agg = TradeAggregator(symbol, FlowConfig()); agg.coverage_start = midnight
            agg.buckets = {k: b for k, b in minutes[midnight.date().isoformat()].items() if k < stamp}
            series = agg.series(interval, observed_at, 1)
            last_times = days[midnight.date().isoformat()].get('minute_last', {})
            last_stamp = max((v for k,v in last_times.items() if int(k)<stamp), default=None)
            flow.last_trade = datetime.fromtimestamp(last_stamp, UTC) if last_stamp is not None else None
            flow.data_quality = 'UNAVAILABLE' if last_stamp is None else 'STALE' if (observed_at-flow.last_trade).total_seconds()>30 else 'LIVE'
            flow.data_continuity = 'COMPLETE'; flow.session_complete = True
            flow.observed_since = midnight; flow.bucket = agg.window(step, observed_at)
            flow.current_cvd = series[-1].cvd if series else None
            flow.rolling_cvd = None  # not a reconstruction of a live session's retention window
            for n in (1, 5, 15): setattr(flow, f'cvd_change_{n}m', change(agg.buckets, observed_at, n, midnight))
            d1 = flow.cvd_change_1m; bucket = flow.bucket
            flow.cvd_state = 'RISING' if d1 is not None and d1>0 else 'FALLING' if d1 is not None and d1<0 else 'FLAT' if d1==0 else 'UNDEFINED'
            flow.aggression_state = 'BUYERS_DOMINANT' if (bucket.delta_percent or 0)>20 else 'SELLERS_DOMINANT' if (bucket.delta_percent or 0)<-20 else 'BALANCED' if bucket.trade_count else 'UNDEFINED'
        result.append(EvidenceAt(known_at=at, flow=flow, derivatives=derivatives))
    coverage = {k: grid_coverage(v, start, end, 28800 if k == 'funding_settlement' else 300) for k, v in data.items()}
    covered_samples = [Observation(timestamp=r.known_at, value=1) for r in result if r.flow.session_complete]
    coverage['trades_delta_cvd'] = grid_coverage(covered_samples, start, end, step)
    coverage['trades_delta_cvd']['missing_utc_dates'] = sorted({r.known_at.date().isoformat() for r in result if not r.flow.session_complete})
    coverage['semantics'] = 'Exchange timestamps, not recorded arrival times. Closed-minute trades; UTC daily CVD; no rolling-session CVD, trade profile or divergence reconstruction. Funding settlements are NOT current funding. Book and liquidations UNAVAILABLE.'
    return result, coverage


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True, help='Reviewed JSON archive inventory with byte sizes')
    parser.add_argument('--output', required=True)
    parser.add_argument('--symbol', default='ADAUSDT')
    parser.add_argument('--start', required=True); parser.add_argument('--end', required=True)
    args = parser.parse_args()
    asyncio.run(import_cache(args.output, args.symbol, datetime.fromisoformat(args.start),
        datetime.fromisoformat(args.end), json.loads(Path(args.inventory).read_text())['trades']))
