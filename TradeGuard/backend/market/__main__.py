from __future__ import annotations

import argparse
import asyncio
from backend.market.historical import download_historical

from .collector import download_history, run_klines
from .rest import BybitRESTClient
from .storage import ParquetCandleStore


async def _discover() -> None:
    async with BybitRESTClient() as client:
        for instrument in await client.get_instruments():
            print(instrument.symbol)


def main() -> None:
    parser = argparse.ArgumentParser(description="TradeGuard public Bybit data collector")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("symbols", help="list active USDT perpetual symbols")
    hist = sub.add_parser("history", help="download historical candles")
    hist.add_argument("symbol")
    hist.add_argument("--interval", default="15")
    hist.add_argument("--limit", type=int, default=1000)
    hist.add_argument("--start")
    hist.add_argument("--end")
    hist.add_argument("--days", type=int)
    hist.add_argument("--store", default="data/market")
    live = sub.add_parser("stream", help="persist a live kline stream")
    live.add_argument("symbol")
    live.add_argument("--interval", default="15")
    live.add_argument("--store", default="data/market")
    args = parser.parse_args()
    if args.command == "symbols":
        asyncio.run(_discover())
    elif args.command == "history":
        if args.start or args.end or args.days is not None:
            asyncio.run(download_historical([args.symbol], [args.interval], store=ParquetCandleStore(args.store), start=args.start, end=args.end, days=args.days))
        else:
            asyncio.run(download_history([args.symbol], [args.interval], store=ParquetCandleStore(args.store), limit=args.limit))
    else:
        run_klines(args.symbol, args.interval, args.store)


if __name__ == "__main__":
    main()

