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
