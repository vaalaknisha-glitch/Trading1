# Anti-Tilt Design

This module is a core product feature.

## FOMO Detector

Possible inputs:
- distance from VWAP;
- distance from EMA20;
- ATR extension from recent mean;
- number of impulse candles already completed;
- deterioration of reward/risk.

Example output:

DO NOT CHASE

Reason:
The setup was valid earlier, but current price is 2.1 ATR from the reference area.

## Revenge Trading Detector

Possible triggers:
- consecutive losses;
- very short time between trades;
- position size increases after loss;
- repeated re-entry in the same idea;
- violation of planned cooldown.

## Overtrading Detector

Track:
- trades per hour;
- trades per day;
- user-specific expectancy by trade number.

## Hard Rules

Examples:
- daily loss exceeded;
- max consecutive losses exceeded;
- cooldown active;
- minimum RR not met.

These may produce:
TRADE_BLOCKED

## Soft Rules

Examples:
- price extended;
- setup incomplete;
- conflicting market context.

These may produce:
WAIT_FOR_CONFIRMATION
or
WAIT_FOR_BETTER_ENTRY
or
SKIP
