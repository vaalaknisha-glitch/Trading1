# News Engine

News is context, not a trade trigger.

## Event schema

direction:
-2 strong bearish
-1 bearish
 0 neutral
+1 bullish
+2 strong bullish

impact:
LOW
MEDIUM
HIGH
CRITICAL

scope:
GLOBAL
BTC
ETH
ALTCOINS
SYMBOL_SPECIFIC

confidence:
0.0 - 1.0

## Required behavior

- deduplicate repeated articles;
- group articles describing the same event;
- prioritize original/authoritative sources when known;
- decay event relevance over time;
- keep news contribution small in total trading score;
- warn before major scheduled macro events when available.

Example:

News Bias:
SLIGHTLY_BEARISH

Reasons:
- high-impact macro risk event
- negative BTC-specific regulatory headline
- most other headlines neutral

This should not automatically create a SHORT signal.
