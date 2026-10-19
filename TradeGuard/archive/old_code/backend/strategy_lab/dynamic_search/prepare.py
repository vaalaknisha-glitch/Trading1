"""Resume public candle preparation and fail closed on incomplete coverage."""
import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from backend.market.historical import download_historical
from backend.market.rest import BybitRESTClient
from backend.market.storage import ParquetCandleStore

ROOT = Path('data/strategy_lab/dynamic_search/9e_b')
START = datetime(2025, 8, 28, 0, 20, tzinfo=timezone.utc)
END = datetime(2026, 2, 24, 0, 20, tzinfo=timezone.utc)

async def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    store = ParquetCandleStore(ROOT/'candles')
    coverage = {}
    async with BybitRESTClient(rate_limit_interval=.15) as client:
        for interval in ('1', '5', '15', '60'):
            step = int(interval)*60
            begin = datetime.fromtimestamp(int(START.timestamp())//step*step, timezone.utc)-timedelta(seconds=step*250)
            for attempt in range(6):
                frame = store.read('ADAUSDT', interval)
                until = min(END-timedelta(milliseconds=1), frame['timestamp'].min()-timedelta(milliseconds=1)) if frame.height else END-timedelta(milliseconds=1)
                if until < begin: break
                try:
                    await download_historical(['ADAUSDT'], [interval], store=store, start=begin, end=until, client=client)
                except Exception:
                    if attempt == 5: raise
                    await asyncio.sleep(2)
            frame = store.read('ADAUSDT', interval)
            times = frame['timestamp'].to_list()
            if not times or times[0] != begin or times[-1]+timedelta(seconds=step) < END or any((b-a).total_seconds() != step for a,b in zip(times,times[1:])):
                raise ValueError('Incomplete coverage: '+interval)
            coverage[interval] = dict(rows=len(times), first=times[0].isoformat(), last_open=times[-1].isoformat(), coverage_percent=100, largest_gap_seconds=0,
                sha256=hashlib.sha256(store.path_for('ADAUSDT',interval).read_bytes()).hexdigest())
            print('Complete', interval, coverage[interval], flush=True)
    (ROOT/'coverage.json').write_text(json.dumps(dict(start=START.isoformat(),end=END.isoformat(),symbol='ADAUSDT',source='Bybit public v5 market/kline',intervals=coverage),indent=2))

if __name__ == '__main__': asyncio.run(main())
