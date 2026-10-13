# TradeGuard — Phase 5 developer dashboard



Public Bybit USDT perpetual data, grouped indicators, confirmed market structure, order flow and typed patterns with separate evidence/setup/entry assessments. No API keys or order execution. Russian usage and limitations: [Phase 5 guide](docs/PHASE5.md).



**Indicator formulas, API and limitations:** [Phase 2 reference](docs/INDICATORS.md).



## Windows launch (PowerShell)



Install Python 3.11+ and Node.js 22.12+ (or a compatible newer LTS). From the project root:



```powershell

cd C:\Trading\TradeGuard

python -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000

```



Keep that terminal open. In a second PowerShell terminal:



```powershell

cd C:\Trading\TradeGuard\frontend

npm.cmd ci

npm.cmd run dev

```



Open http://127.0.0.1:5173. API documentation: http://127.0.0.1:8000/docs.

The Vite development proxy carries HTTP and WebSocket traffic to port 8000.

Stop each server with Ctrl+C. Always start the backend from the project root and use one worker.

`python run_tradeguard.py api` is an equivalent backend launcher.



## Historical downloads



Run from the project root, preferably while the backend is stopped:



```powershell

.\.venv\Scripts\python.exe run_tradeguard.py history BTCUSDT --interval 1 --days 30

.\.venv\Scripts\python.exe run_tradeguard.py history ETHUSDT --interval 15 --start 2026-08-01 --end 2026-09-01

```



Dates are ISO-8601; dates without a timezone mean UTC. Start and end are inclusive candle-open timestamps. `--days` counts backwards from `--end` (now by default). Use `--start` or `--days`, not both. The legacy `--limit` single-page download remains available when no range is given. `python -m backend.market history ...` also supports ranges.



Pages move backwards using the oldest returned timestamp minus 1 ms, with 1000 candles per request. The shared REST limiter and bounded retry backoff apply to every request. Each page merges and deduplicates existing data and saves it in time order using atomic file replacement. Resume deliberately rereads the requested range to repair interior gaps; it is data-safe but does not skip already complete pages. Partial current candles are marked provisional for numeric intervals.



## Architecture and endpoints



FastAPI owns one REST client, one SubscriptionManager and one MarketService. The manager dynamically batches topic changes, counts acknowledged subscriptions, sends heartbeats, reconnects, and restores desired topics. Ticker deltas merge with snapshots. All discovered markets receive ticker subscriptions; open dashboard charts reference shared kline topics. Closing a chart removes its subscription when no other viewer needs it.



- `GET /health`

- `GET /system/status`: API, REST refresh, WS, latency estimate and Parquet summary

- `GET /realtime/status`

- `GET /markets/instruments`

- `GET /markets/tickers`: scanner snapshot

- `GET /markets/{symbol}/indicators?interval=15`: latest grouped snapshot; optional `limit=1..1000` returns history

- `GET /markets/{symbol}/ticker`

- `GET /markets/{symbol}/klines?interval=15&limit=500&source=remote` (`local` also supported)

- `WS /realtime?symbol=BTCUSDT&interval=15`: latest ticker, kline and subscription status



Chart timeframes: 1, 5, 15, 60, 240 minutes. Confirmed realtime candles and closed chart history are persisted. Current chart candles stay in memory. Scanner/status polling uses a 3-second interval; chart snapshots stream every 500 ms. Reconnecting a dashboard reloads recent REST candles to cover its disconnect gap.



## Verification



```powershell

cd C:\Trading\TradeGuard

.\.venv\Scripts\python.exe -m pytest -q

cd frontend

npm.cmd run build

```



Tests cover pagination beyond 1000, chronology, gap repair, repeat downloads, empty pages, invalid ranges, stalled pagination, multiple symbols, acknowledgments/rejections, unsubscribe, reconnect, cancellation, ticker deltas and API routes.



## Known limitations



- Developer UI only. Production static serving is not configured; use `npm.cmd run dev` for this phase. Build output is in `frontend/dist`.

- One backend worker and one writer process per storage root. Thread locking protects in-process writes; atomic replacement protects files from interrupted writes. Concurrent CLI/backend writes are unsupported.

- Parquet partitions are one file per symbol/timeframe and rewritten on merge. Long histories will need partitioning and compaction. Status scans file metadata on each poll.

- One exchange connection currently carries all ticker topics. Batching supports many symbols, but sharding/load testing and bounded persistence queues are future work.

- Receive delay is local time minus exchange timestamp, clamped to zero; clock skew means it is not a network RTT measurement. REST latency covers instrument/ticker refresh, not every request.

- REST health refreshes every 30 seconds. Ticker timestamps remain visible during outages; online transport does not guarantee every symbol is actively trading.

- Historical reruns fetch existing pages again. No persisted download checkpoint, automatic full historical gap repair after backend downtime, or download progress UI yet. Empty upstream pages end a download.

- API chart intervals are limited to the five requested timeframes. CLI supports Bybit intervals; provisional-bar detection applies to numeric intervals.

- Network/region restrictions at Bybit can prevent market access. Errors appear in the system panel; no synthetic data substitutes for failed requests.



Protocol references: https://bybit-exchange.github.io/docs/v5/ws/connect and https://bybit-exchange.github.io/docs/v5/market/kline.

Chart API: https://tradingview.github.io/lightweight-charts/docs/series-types.



Phase 5 is implemented and validated. Stop after Phase 5. See docs/phase5-validation.json.



## Phase 3

Russian guides: [Structure and parameters](docs/STRUCTURE.md), [Volume Profile](docs/VOLUME_PROFILE.md), [Market state and usage](docs/MARKET_STATE.md).

- `GET /markets/{symbol}/structure?interval=15`
- `GET /markets/{symbol}/structure/events?interval=15&limit=100`
- `GET /markets/{symbol}/volume-profile?interval=15&profile=rolling&bins=40&bars=200`
- `GET /markets/{symbol}/market-state?interval=15`

The dashboard adds confirmed swings/BOS/CHOCH, clustered zones, liquidity levels and sweeps, range/extension descriptions and horizontal volume profile. Toggle layers above the chart. Market state cards are below it. Profile modes: rolling, UTC session, visible range. The cards always summarize the rolling profile. Current-candle values are PROVISIONAL; permanent structural events are CONFIRMED.

State is in memory: seed 1000 interval candles plus completed daily context, 16 cached symbol/interval engines, up to 3000 retained candles and 1000 events per engine. Results depend on the same initial history/configuration. No persistent event archive or visual replay controller yet. Candle profiles approximate volume distribution; Phase 4 also provides a separately labelled trade-based profile. See the Russian guides for detailed limitations.

Existing installations can run `python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000` from the root using their configured Python instead of creating a new virtual environment. The batch launcher starts only the API; start Vite separately. Do not start a second backend on an occupied port.


## Phase 4

Public trades, Delta/CVD with persisted observation gaps, derivatives histories, liquidation statistics, snapshot/delta order book and trade-based Volume Profile are implemented.

Russian usage, formulas, API, resource settings and limits: [docs/PHASE4.md](docs/PHASE4.md). Historical Phase 4 validation: [docs/phase4-validation.json](docs/phase4-validation.json). Run one backend worker. Phase 5 adds separate scores and explanations; execution remains absent.
# Phase 6 completion

Trader discipline, manual/simulated positions, exit reviews and a local journal are now
available. See [Russian Phase 6 guide](docs/PHASE6.md) for operation, Windows launch,
API contracts and limitations, and [validation](docs/phase6-validation.json) for results.
No account sync or exchange order execution is implemented.
