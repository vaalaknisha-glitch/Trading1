# TradeGuard — Codex Working Rules

## Mission

Build a local decision-support application for crypto futures trading.

TradeGuard must:
- monitor Bybit USDT perpetual markets;
- detect active setups and market structure;
- combine indicators, order flow, derivatives data and news context;
- score setups objectively;
- calculate risk and position sizing;
- detect FOMO, revenge-trading and overtrading;
- journal decisions and trades;
- help the user decide whether to TRADE, WAIT, SKIP or STOP.

TradeGuard must NOT:
- place trades automatically;
- submit, modify or cancel orders;
- withdraw funds;
- require trading permissions;
- present a score as guaranteed probability of profit;
- hide uncertainty.

The application is a decision-support and discipline system, not an autonomous trading bot.

## Core Product Philosophy

The user already sees many patterns manually. The main problem is consistency, patience and emotional control.

The software must act like a cold second trader:
1. independently evaluate the market;
2. search for reasons FOR a trade;
3. search for reasons AGAINST a trade;
4. separate setup quality from entry quality;
5. stop the user from chasing price;
6. detect behavioral risk;
7. preserve all data for later statistical review.

## Required verdicts

Use these verdicts instead of simple BUY/SELL:

- STRONG_SETUP
- VALID_SETUP
- WAIT_FOR_CONFIRMATION
- WAIT_FOR_BETTER_ENTRY
- SKIP
- TRADE_BLOCKED

## Scores

Keep independent scores:

- MarketScore
- SetupScore
- EntryScore
- TraderRiskScore
- NewsBiasScore

A score such as 87/100 means criteria satisfaction, NOT 87% win probability.

Historical probability, win rate and expectancy may only be displayed when based on a real sample with sample count.

## Indicator Grouping

Do not count highly correlated indicators as independent votes.

Examples:
- RSI, Stoch RSI, CCI, Williams %R are mostly Momentum.
- EMA20, EMA50, SMA50 are mostly Trend.
- ATR, Bollinger width, Keltner width are mostly Volatility.

Each category has a maximum weight. Individual indicators contribute inside the category.

Initial category weights:

- Structure: 20
- Trend: 15
- Volume / Order Flow: 20
- Derivatives: 15
- Momentum: 10
- Volatility: 10
- BTC / Market Context: 5
- News: 5

Total: 100

## Multi-timeframe model

Default hierarchy:

- 4H: macro regime
- 1H: primary trend
- 15m: setup
- 5m: entry
- 1m: optional execution detail

Do not blindly require all timeframes to point in the same direction.
Context matters.

## Anti-Tilt Rules

The Risk Engine must support configurable rules:

- max risk per trade;
- max daily loss;
- max trades per day;
- max consecutive losses;
- cooldown after losses;
- minimum setup score;
- minimum reward/risk ratio;
- no chasing after excessive ATR extension;
- stricter rules after losing streaks;
- warnings when position size increases after losses.

Behavioral controls are a first-class feature, not an add-on.

## News Philosophy

News must be used as context, not as a direct trade trigger.

Classify each event by:

Direction:
-2 strong bearish
-1 bearish
 0 neutral
+1 bullish
+2 strong bullish

Impact:
- LOW
- MEDIUM
- HIGH
- CRITICAL

Scope:
- GLOBAL
- BTC
- ETH
- ALTCOINS
- symbol-specific

Deduplicate multiple articles describing the same event.

## Engineering Rules

- Python backend.
- FastAPI for local API.
- asyncio / WebSocket for realtime ingestion.
- Prefer Polars or Pandas for tabular work.
- DuckDB + Parquet for market history.
- SQLite for settings, journal and app state.
- React + TypeScript for frontend.
- All market calculations must be testable on historical data and realtime data with the same core functions.
- Do not duplicate indicator formulas in multiple modules.
- Use typed models.
- Use structured logging.
- Add tests for all important calculations.
- Never hardcode secrets.
- Never require a Bybit API key for public market scanning.
- If private read-only account integration is added later, request only the minimum permissions necessary.

## Development Workflow

Before major changes:
1. inspect repository;
2. explain proposed architecture briefly;
3. implement one coherent phase;
4. run tests;
5. report what changed;
6. list any known limitations.

Never implement the entire project in one giant pass.

## Phase Order

1. Data Engine
2. Indicator Engine
3. Market Structure
4. Derivatives + Order Flow
5. Pattern Engine
6. Scoring Engine
7. Risk / Anti-Tilt
8. News Engine
9. UI
10. Journal
11. Personal Analytics
12. Backtesting and validation

## Current Phase

Start with Phase 1 only unless explicitly instructed otherwise.

Phase 1 goal:
Build a reliable public Bybit data layer for USDT perpetual futures.

Required Phase 1 features:
- discover active USDT perpetual symbols;
- fetch historical OHLCV;
- subscribe to realtime tickers;
- subscribe to realtime klines;
- normalize timestamps and symbols;
- local candle persistence;
- reconnect handling;
- heartbeat handling;
- rate-limit aware REST access;
- structured logs;
- tests;
- no API key;
- no order execution.

When Phase 1 is complete, stop and report results.
