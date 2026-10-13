# TradeGuard

TradeGuard is a local crypto futures decision-support and discipline application.

Its purpose is not to trade automatically. It monitors the market, detects setups,
checks entries, evaluates risk, watches behavioral discipline and records outcomes.

## Main goals

- scan Bybit USDT perpetual markets;
- detect market structure and active formations;
- combine indicators instead of treating them independently;
- use volume, order flow, open interest, funding and liquidation context;
- classify news as bullish / bearish / neutral context;
- calculate setup and entry quality separately;
- detect FOMO and revenge trading;
- maintain a trade journal;
- learn from the user's own historical results.

## High-level flow

Bybit / News
    ↓
Data Engine
    ↓
Indicators / Structure / Order Flow / Derivatives
    ↓
Pattern Engine
    ↓
Scoring Engine
    ↓
Risk + Anti-Tilt
    ↓
Dashboard
    ↓
TRADE / WAIT / SKIP / BLOCK

## Important

TradeGuard must never be treated as a guarantee of profit.

It is designed to improve consistency, data quality and discipline.
