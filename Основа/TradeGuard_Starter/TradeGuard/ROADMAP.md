# TradeGuard Roadmap

## Phase 1 — Data Engine

Goal:
Reliable public Bybit market data.

Deliver:
- active USDT perpetual discovery;
- REST market client;
- WebSocket ticker stream;
- WebSocket kline stream;
- historical OHLCV downloader;
- normalized internal models;
- reconnect + heartbeat;
- rate-limit-aware requests;
- Parquet persistence;
- tests.

Do not add indicators yet.

## Phase 2 — Indicator Engine

Add:
- EMA / SMA
- RSI
- MACD
- ATR
- Bollinger Bands
- ADX / DMI
- VWAP
- Volume Z-score

Then expand to remaining indicators.

Tests must validate formulas.

## Phase 3 — Market Structure

Add:
- swing highs/lows;
- HH/HL/LH/LL;
- BOS;
- CHOCH;
- support/resistance clustering;
- liquidity levels;
- sweep detection.

## Phase 4 — Derivatives and Order Flow

Add:
- public trade aggregation;
- delta;
- CVD;
- order book imbalance;
- open interest;
- funding;
- long/short ratio;
- liquidations.

## Phase 5 — Pattern Engine

Implement first pattern set:
- Liquidity Sweep
- Breakout + Retest
- False Breakout
- Range Break
- Trend Pullback
- Volume Expansion
- OI Expansion
- Liquidation Reversal
- CVD Divergence
- Momentum Divergence
- S/R Rejection
- Volatility Compression Breakout

## Phase 6 — Scoring Engine

Build:
- MarketScore
- SetupScore
- EntryScore
- final verdict logic
- reasons FOR
- reasons AGAINST

## Phase 7 — Risk / Anti-Tilt

Build:
- position size calculator;
- minimum RR rule;
- max risk per trade;
- max daily loss;
- max trades per day;
- consecutive-loss logic;
- cooldown;
- FOMO detector;
- revenge trading detector;
- overtrading detector.

## Phase 8 — News

Build:
- source adapters;
- deduplication;
- event clustering;
- direction / impact / scope;
- aggregated news bias.

## Phase 9 — Frontend

Build local dashboard.

## Phase 10 — Journal

Store planned and completed trades.

## Phase 11 — Personal Analytics

Analyze user-specific behavior:
- expectancy by setup;
- expectancy by time of day;
- expectancy by trade number;
- performance after losses;
- performance by market regime;
- performance by entry score;
- performance by symbol group.

## Phase 12 — Backtest / Validation

Add:
- replay mode;
- out-of-sample validation;
- strategy statistics;
- MFE / MAE;
- walk-forward analysis.

## Later, optional

- read-only private Bybit account integration;
- Telegram / desktop alerts;
- replay trainer;
- AI explanation layer;
- strategy comparison;
- cloud sync.

No automatic order execution unless the project direction is explicitly changed in the future.
