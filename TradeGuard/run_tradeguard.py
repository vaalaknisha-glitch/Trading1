"""User-facing launcher for TradeGuard Phase 1."""
from __future__ import annotations

import argparse
import asyncio
from backend.market.historical import download_historical

from backend.market.collector import download_history, run_klines
from backend.market.rest import BybitRESTClient
from backend.market.storage import ParquetCandleStore


async def list_symbols() -> None:
    async with BybitRESTClient() as client:
        for instrument in await client.get_instruments():
            print(instrument.symbol)


def main() -> None:
    parser = argparse.ArgumentParser(prog="run_tradeguard.py", description="TradeGuard launcher")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("api", help="start the local read-only API")
    sub.add_parser("symbols", help="list active Bybit USDT perpetual symbols")

    history = sub.add_parser("history", help="download historical candles into Parquet")
    history.add_argument("symbol", help="for example BTCUSDT")
    history.add_argument("--interval", default="15", help="Bybit interval in minutes")
    history.add_argument("--limit", type=int, default=1000, help="number of candles, up to 1000")
    history.add_argument("--start")
    history.add_argument("--end")
    history.add_argument("--days", type=int)
    history.add_argument("--store", default="data/market")

    stream = sub.add_parser("stream", help="persist a realtime kline stream")
    stream.add_argument("symbol", help="for example BTCUSDT")
    stream.add_argument("--interval", default="15")
    stream.add_argument("--store", default="data/market")

    args = parser.parse_args()
    if args.command == "api":
        import uvicorn
        uvicorn.run("backend.api.app:app", host="127.0.0.1", port=8000, reload=False)
    elif args.command == "symbols":
        asyncio.run(list_symbols())
    elif args.command == "history":
        if args.start or args.end or args.days is not None:
            asyncio.run(download_historical([args.symbol], [args.interval], store=ParquetCandleStore(args.store), start=args.start, end=args.end, days=args.days))
        else:
            asyncio.run(download_history([args.symbol], [args.interval], store=ParquetCandleStore(args.store), limit=args.limit))
    else:
        run_klines(args.symbol, args.interval, args.store)


if __name__ == "__main__":
    main()

