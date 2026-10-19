# TradeGuard Architecture

## 1. Data Sources

### Bybit public market data
Initial source.

Data classes:
- instruments;
- OHLCV;
- ticker;
- public trades;
- order book;
- open interest;
- funding;
- long/short ratio;
- liquidations.

### News
Pluggable source layer.

The news system should:
- ingest headlines/events;
- normalize timestamps;
- deduplicate repeated stories;
- classify direction;
- classify impact;
- classify scope;
- never dominate the final score.

## 2. Backend Modules

### backend/market
Responsibilities:
- symbol discovery;
- REST client;
- WebSocket client;
- subscriptions;
- reconnects;
- normalization;
- data persistence.

### backend/indicators
Indicator calculations.

Initial indicators:
- EMA 9/20/50/100/200
- SMA 50/200
- RSI
- Stoch RSI
- MACD
- ATR
- Bollinger Bands
- ADX / DMI
- VWAP
- OBV
- MFI
- CMF
- CCI
- ROC
- Williams %R
- Supertrend
- Donchian
- Keltner

Indicators must be grouped by category to avoid double-counting.

### backend/structure
- swing highs/lows;
- HH / HL / LH / LL;
- BOS;
- CHOCH;
- support/resistance zones;
- previous day/week high/low;
- equal highs/lows;
- range detection;
- liquidity sweep detection.

### backend/orderflow
- aggressive buy volume;
- aggressive sell volume;
- delta;
- CVD;
- order-book imbalance;
- liquidity concentration;
- large wall tracking.

### backend/derivatives
- OI change by horizon;
- OI z-score;
- OI acceleration;
- funding percentile;
- long/short ratio;
- liquidation intensity;
- price/OI interpretation.

### backend/patterns
Pattern detectors.

Initial set:
- liquidity sweep;
- false breakout;
- breakout + retest;
- range breakout;
- trend pullback;
- volume expansion;
- OI expansion;
- liquidation reversal;
- CVD divergence;
- momentum divergence;
- support/resistance rejection;
- volatility compression breakout.

### backend/scoring
Independent scores:
- MarketScore
- SetupScore
- EntryScore
- NewsBiasScore

Output:
- score;
- supporting factors;
- opposing factors;
- confidence of classification;
- final verdict.

### backend/risk
- reward/risk;
- position sizing;
- daily loss limits;
- max trade limits;
- consecutive loss limits;
- cooldown;
- FOMO detector;
- revenge-trading detector;
- overtrading detector;
- dynamic stricter mode after losses.

### backend/news
- ingestion;
- deduplication;
- event clustering;
- direction classification;
- impact classification;
- scope classification;
- news bias aggregation.

### backend/journal
Store:
- symbol;
- side;
- timestamps;
- entry;
- stop;
- targets;
- scores;
- market regime;
- indicators;
- pattern;
- news state;
- result;
- PnL;
- R multiple;
- MFE;
- MAE;
- behavioral warnings.

### backend/api
Local FastAPI service used by frontend.

## 3. Frontend

React + TypeScript.

Main screens:
1. Market Overview
2. Active Setups
3. Symbol Analysis
4. Analyze My Trade
5. Risk / Anti-Tilt
6. Journal
7. Statistics
8. Settings

## 4. Data Storage

### Parquet
Historical candles and large time-series data.

### DuckDB
Fast analytical queries over Parquet.

### SQLite
- settings;
- journal;
- cached metadata;
- user rules;
- application state.

## 5. Scanner Architecture

Use a two-tier scanner.

### Tier 1 — all eligible symbols
Cheap metrics:
- price change;
- volume;
- turnover;
- ATR / volatility;
- range expansion;
- ticker state.

### Tier 2 — interesting symbols only
Heavy metrics:
- public trades;
- CVD;
- order book;
- liquidations;
- detailed derivatives;
- complete pattern analysis.

## 6. Decision Model

Do NOT output simple BUY or SELL.

Output:
- STRONG_SETUP
- VALID_SETUP
- WAIT_FOR_CONFIRMATION
- WAIT_FOR_BETTER_ENTRY
- SKIP
- TRADE_BLOCKED

Example:

Symbol: SOLUSDT
Direction: LONG

MarketScore: 72
SetupScore: 87
EntryScore: 58
TraderRiskScore: 18
NewsBiasScore: +1

Verdict:
WAIT_FOR_BETTER_ENTRY

Reasons FOR:
- 1H bullish structure
- 15m breakout
- volume expansion
- OI rising
- CVD positive

Reasons AGAINST:
- price 1.8 ATR from local mean
- 5m momentum overextended
- poor current reward/risk

## 7. Historical Validation

Every detector should support:
- historical batch input;
- realtime incremental input.

Backtesting rules:
- preserve chronological order;
- avoid look-ahead bias;
- separate training/tuning from validation;
- include out-of-sample testing;
- always display sample size.

## Phase 1.5 runtime

FastAPI lifespan owns MarketService, a shared rate-limited REST client and a single
SubscriptionManager. All active market tickers share a connection. Browser sessions
reference-count kline topics through their selected market/timeframe. REST initializes
chart history; the browser merges WS candles by opening timestamp. Confirmed candles
are persisted through thread-serialized atomic Parquet replacement. Local frontend
traffic uses the Vite HTTP/WS proxy. Run one backend worker and one storage writer.


## Phase 2 indicator runtime

backend/indicators separates typed grouped outputs, smoothing/window primitives,
four calculation families, an IndicatorEngine, and an application cache. Both
batch and realtime use IndicatorEngine.update. A checkpoint before the last bar
supports provisional candle replacement without full-history recalculation.
MarketService routes kline events into the bounded cache; FastAPI exposes snapshots
and the browser draws the same server-computed values. No formulas are duplicated
in TypeScript. Family grouping expresses correlation, not independent votes.
See docs/INDICATORS.md for seed, warm-up, null, session and correction conventions.


## Phase 3 structure runtime

backend/structure separates typed contracts, causal swings/trend, zone clustering,
calendar/equal liquidity, ranges, price position, profile allocation and deterministic
market descriptions. StructureEngine commits only closed bars; both calculate_batch
and live append use update. Provisional updates cannot modify committed event history.
StructureService preserves engines during REST gap repair and rejects confirmed-data
corrections rather than silently rewriting events. The bounded LRU is in memory.
Daily candle context supplies prior complete UTC day/week without future leakage.
MarketService feeds existing shared kline subscriptions into both numeric and structure
engines. API/WS serialize their outputs; React contains drawing logic only.
Volume profile allocation is isolated so a future trade-based implementation can use
the same price-bin contract. Phase 4 now adds an actual-trade allocator.


## Phase 4 evidence runtime

EvidenceService owns bounded Tier 2/3 leases and a shared public WebSocket SubscriptionManager for trades, liquidations and order books. Tier 1 tickers retain their existing manager. Events are normalized into distinct aggressor/position-side models. Incremental minute/second aggregates feed typed snapshots; sequence resets discard the book and require a fresh snapshot. Positive update-ID jumps alone are not assumed to be gaps.

EvidenceStore uses SQLite WAL transactions for raw events, minute aggregates and restart metadata together, preserving deduplication and explicit observation gaps. This Phase 4 storage choice extends app state persistence; candle history remains Parquet. Raw retention and queues are bounded, writes are batched, and disk backpressure pauses observation. There is no process per symbol and no order-book delta archive.

DerivativesService merges cached public REST observations with persisted history. Typed snapshots separate source quality, current ticker values and historical statistics. MarketState receives descriptive context only for already observed markets. The frontend polls bounded snapshots and retains chart instances across realtime updates. See docs/PHASE4.md for contracts, settings and limitations.

## Phase 5 pattern and decision runtime

PatternEngine reuses the Phase 3 StructureEngine and its confirmation timestamps;
batch and closed-candle append share one path. Detectors consume typed Frames and
emit structured PatternResult transitions. Bounded state preserves first confirmation
and prevents invalidated attempts from resurrecting within the active window.
PatternService lazily warms selected symbol/timeframe engines, appends only new closed
candles and combines current public evidence at observation time, never backdating it.
The initial adapter serializes requests; an LRU and five-second decision cache bound work.

Quality assessment precedes the ten capped evidence groups. Market/Setup and current
Entry geometry remain separate; entry ATR/EMA and target context use the selected
entry interval. HardGateResult changes eligibility without rewriting SetupScore.
Reversal watch is distinct from causal CHOCH/BOS/retest confirmation. MTF disagreements
are described as context, not majority votes. FastAPI exposes /decision and /patterns;
React's DecisionPanel is independent of chart instance lifecycle. See docs/PHASE5.md,
docs/PATTERNS.md, docs/SCORING.md and docs/DECISION_ENGINE.md for exact initial rules.

## Phase 6 discipline and position runtime

RiskService composes the existing Phase 5 market decision with a separately persisted
manual RiskProfile and UTC journal session. Pure risk/behavior rules do not change
Market/Setup/Entry scores. JournalService persists plans, profiles, positions and
executions in SQLite WAL. Re-review replaces only an unused plan atomically, retaining
its identity; position opening and partial/final exits atomically update related records.
Exit request IDs and versions prevent duplicate PnL and stale concurrent mutations.

PositionService observes public prices and reuses cached confirmed Frames, quality
contracts and existing indicator values. Pure excursion, thesis, exit and trailing
functions work with historical or live observations. Restart explicitly marks active
observation gaps. Six capped groups separate health/exit evidence; missing sources stay
unavailable. TraderPanel has isolated state and a Phase 6 English string layer, outside
chart lifecycle. No private adapter or order execution exists. See docs/PHASE6.md.
