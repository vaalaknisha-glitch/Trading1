"""Prepare only pre-reserved public OHLCV, resuming before the oldest cached bar."""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from backend.market.historical import download_historical
from backend.market.rest import BybitRESTClient, BybitAPIError
from backend.market.storage import ParquetCandleStore

ROOT = Path('data/strategy_lab/train_9b')
START = datetime(2026, 2, 24, 0, 20, tzinfo=timezone.utc)
END = datetime(2026, 5, 25, 0, 20, tzinfo=timezone.utc)


async def main():
    store = ParquetCandleStore(ROOT/'candles')
    ROOT.mkdir(parents=True, exist_ok=True)
    coverage = {}
    async with BybitRESTClient(rate_limit_interval=.15) as client:
        for interval in ('1', '5', '15', '60'):
            step = int(interval)*60
            begin = datetime.fromtimestamp(int(START.timestamp())//step*step, timezone.utc)-timedelta(seconds=step*250)
            for attempt in range(6):
                frame = store.read('ADAUSDT', interval)
                until = END-timedelta(milliseconds=1)
                if frame.height:
                    until = min(until, frame['timestamp'].min()-timedelta(milliseconds=1))
                if until < begin:
                    break
                try:
                    await download_historical(['ADAUSDT'], [interval], store=store, start=begin, end=until, client=client)
                except BybitAPIError as exc:
                    if exc.ret_code != 10016 or attempt == 5:
                        raise
                    print('Transient public kline error; resume cached boundary', interval, flush=True)
                    await asyncio.sleep(2)
            frame = store.read('ADAUSDT', interval)
            times = frame['timestamp'].to_list()
            if not times or times[0] != begin or any((b-a).total_seconds() != step for a, b in zip(times, times[1:])):
                raise ValueError('Incomplete/non-contiguous cache '+interval)
            if times[-1]+timedelta(seconds=step) < END:
                raise ValueError('Incomplete end '+interval)
            coverage[interval] = dict(rows=len(times), first=times[0].isoformat(), last_open=times[-1].isoformat(),
                                      coverage_percent=100, largest_gap_seconds=0, warmup_bars=250)
            print('Complete', interval, len(times), flush=True)
    report = dict(symbol='ADAUSDT', train_start=START.isoformat(), train_end=END.isoformat(), days=90,
                  source='Bybit public v5 market/kline', reserved_start=END.isoformat(), intervals=coverage)
    (ROOT/'coverage.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    asyncio.run(main())
