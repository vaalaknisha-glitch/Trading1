# Start prompt for Codex

Open the entire TradeGuard repository and read:

1. AGENTS.md
2. ARCHITECTURE.md
3. ROADMAP.md
4. config/settings.example.yaml

We are starting Phase 1 only.

Before editing:
- inspect the repository;
- summarize the Phase 1 architecture you will implement;
- identify the minimum dependencies needed.

Then implement a reliable Python public Bybit data engine for active USDT perpetual futures.

Requirements:
- NO trading;
- NO order endpoints;
- NO private API key;
- fetch active USDT perpetual instruments;
- fetch historical OHLCV;
- subscribe to realtime tickers;
- subscribe to realtime klines;
- normalize data into typed internal models;
- handle reconnects and heartbeats;
- respect API rate limits;
- save candles locally in Parquet;
- add structured logging;
- add unit tests;
- keep architecture extensible for trades, order book, OI, funding and liquidations.

Do not implement the frontend.
Do not implement indicators yet.

After implementation:
1. run the test suite;
2. fix failures;
3. show the resulting file tree;
4. explain how to run the collector locally;
5. list known limitations;
6. stop and wait for the next phase.
