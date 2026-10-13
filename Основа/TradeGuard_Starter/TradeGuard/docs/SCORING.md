# Scoring Model

## Principle

Do not let correlated indicators inflate confidence.

Scores are category-level.

## Initial weights

Structure: 20
Trend: 15
Volume / Order Flow: 20
Derivatives: 15
Momentum: 10
Volatility: 10
Market Context: 5
News: 5

Total: 100

## Separate scores

### MarketScore
How favorable the general environment is for the direction.

### SetupScore
How well the detected setup satisfies its rules.

### EntryScore
Whether the current price is a good entry now.

### TraderRiskScore
Behavioral and risk-management danger.

### NewsBiasScore
Context only. Small weight.

## Example

SetupScore: 89
EntryScore: 43

Interpretation:
The setup is strong, but the current entry is poor.

Possible verdict:
WAIT_FOR_BETTER_ENTRY

## Trader risk override

TraderRiskScore can override technical quality.

Example:
- SetupScore 91
- EntryScore 78
- TraderRiskScore 94

Possible verdict:
TRADE_BLOCKED

Reason:
daily loss / revenge trading / cooldown rule.
