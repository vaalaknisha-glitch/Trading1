"""Capitulation bot (PAPER): one bot, two brains with separate virtual accounts.

RULE brain:  1h dump >= 5 % and thin order book (+-1 % depth / 1h volume below frozen threshold) -> long 4h.
AI brain:    broad signals (|1h move| >= 3 % or 1h volume >= 3x normal) -> gradient boosting predicts the
             4h return from flow features -> long / short / skip. Runs in the shadow on its own account.

Live data: Binance USD-M public REST (no keys), the same source the research and the model were built on.
No orders are sent anywhere. Research: C:\\Trading\\_research\\FINDINGS_2026-10-11.md sections 9-11.
"""
