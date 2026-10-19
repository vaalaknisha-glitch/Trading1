# TradeGuard Roadmap

The original numbered outline below is historical. User-authorized delivery scopes
take precedence: scoring shipped in Phase 5; discipline, position/exit management and
the manual journal shipped in Phase 6. Completion records at the end are authoritative.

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

## Phase 1.5 — Visibility & Infrastructure (implemented)

Public-data developer dashboard; historical backward pagination; atomic Parquet merges;
shared dynamic WebSocket subscriptions; REST/WS/storage status; React + TypeScript
candlestick chart and scanner. See README.md for Windows launch and limitations.
No indicators, signals, scoring or trading added. Phase 2 subsequently completed.


Phase 2 delivers all requested Trend/Momentum/Volatility/Volume calculations, a
typed IndicatorSnapshot, the indicator endpoint and realtime cache, EMA20/50/200
and VWAP overlays, RSI/MACD/Volume panes, grouped value cards, and numerical/causal
tests. See docs/INDICATORS.md and docs/USAGE_RU.md. Phase 3 subsequently completed.


## Phase 3 — Structure, Liquidity and Volume-at-Price (implemented)

Confirmed causal pivots, HH/HL/LH/LL, BOS/CHOCH and protected levels; clustered zones,
prior day/week and equal liquidity; sweeps/false breakouts; conservative range and
extension classification; candle-approximation volume profile (rolling/session/visible,
anchored API); deterministic market state; API, realtime integration, panels and chart
layer toggles. Batch/replay and provisional immutability tests cover the common engine.
Russian references: docs/STRUCTURE.md, docs/VOLUME_PROFILE.md, docs/MARKET_STATE.md.
Phase 3 preserved. Phase 4 subsequently completed; no scoring or execution added.


## Phase 4 - Derivatives and Order Flow (implemented and validated)

Public trade normalization, bounded Delta/CVD aggregation, persisted continuity and gaps, confirmed-pivot CVD divergence, OI/funding/account-ratio histories and descriptive states, full liquidation stream normalization/statistics, snapshot/delta order book with reset/recovery, wall lifecycle, and trade-based Volume Profile alongside candle approximation. Tier 2/3 subscription limits and bounded batched storage are active.

Validation: 93 backend tests pass; TypeScript/Vite build passes. Live BTCUSDT, LSKUSDT and ETHUSDT streams, source quality, changing CVD/book IDs and both profile methods checked. Frontend panels, optional charts and preserved chart view verified. Bybit sequence/depth/history limitations are explicitly documented, not filled with invented data.

Russian guide: docs/PHASE4.md. Machine-readable evidence: docs/phase4-validation.json.

Phase 4 validation is preserved. Phase 5 was subsequently authorized and completed below.

## Phase 5 — Patterns, Evidence Fusion and Decision Engine (complete and validated)

Resumed the existing implementation without restarting it. Delivered 13 typed causal
detectors, ten capped evidence groups, separate Market/Setup/Entry/Reversal Watch/
Reversal Confirmation scores, explicit source quality, MTF conflicts, hard gates,
nine opportunity states, decision/pattern APIs and the top developer decision panel.
The user's Phase 5 scope explicitly includes this scoring foundation; the original
Phase 6 roadmap entry is not a second implementation mandate. The subsequently
authorized Phase 6 discipline scope is recorded below.

Validation: 129 backend tests (93 preserved Phase 1–4 and 36 Phase 5), TypeScript/Vite
build, live BTCUSDT/ETHUSDT/LSKUSDT endpoints, and actual browser panel/chart-view checks
pass. Fixed-window LSK 5m replay: 712 candles, batch/append equality, three prefix checks,
13 extreme-extension gates and seven high-RSI/intact-structure cases. Missing historical
flow/book/liquidations are excluded. No PARABOLIC label is fabricated for this sample.

Russian guides: docs/PHASE5.md, docs/PATTERNS.md, docs/SCORING.md,
docs/DECISION_ENGINE.md. Evidence: docs/phase5-validation.json, docs/phase5-replay.json,
docs/phase5-live.json. Scores are rule agreement, not win probability.

At the Phase 5 boundary no discipline or position features were implemented. Phase 6
was subsequently authorized; news, personal analytics and execution remain out of scope.

Final closeout recheck: 129 tests passed in 15.28s; frontend build passed; documentation/report consistency verified; backend and frontend left running locally.

## Phase 6 — Trader Discipline, Position Manager and Exit Engine (COMPLETE)

Completed from the existing implementation. Independent risk/behavior checks, stop-based
sizing, local profile/session, typed plans and positions, causal thesis/exit evaluation,
MFE/MAE, early-exit review, partial accounting and trailing references are implemented.
SQLite transactions preserve plans, manual/simulation records and duplicate-exit safety.
Unused plans can be reviewed DRAFT → READY without changing identity. English UI strings
are isolated for later localization; no localization or private account sync was added.

Final validation: 167 backend tests passed (129 Phase 1–5 + 38 Phase 6), TypeScript/Vite
0.6.0 build passed. Multiple partials, final close, duplicate requests across restart,
actual/planned entry separation, independent TraderRisk and market scores, all five
protection modes and critical early/confirmed exit cases passed. BTCUSDT paper workflow
was visually verified, including partial/full journal records and real server restart.
LSK 712-candle replay passed; six high-RSI/intact cases did not force an exit. Historical
missing flow/derivatives remain absent; MFE is hypothetical, not realized strategy profit.

Russian guides: docs/PHASE6.md, docs/RISK_MANAGEMENT.md, docs/ANTI_TILT.md,
docs/POSITION_MANAGER.md, docs/EXIT_ENGINE.md, docs/JOURNAL.md.
Evidence: docs/phase6-validation.json, docs/phase6-replay.json, docs/phase6-live.json.

STOP AFTER PHASE 6. No private/read-only account sync, scanner changes, alerts,
localization, news, personal ML, order execution/modification or automatic closing.
