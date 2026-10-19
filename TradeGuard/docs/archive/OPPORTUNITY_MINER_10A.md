# Historical Opportunity Miner — 10A

Offline ADAUSDT dataset, one row per closed 5-minute candle. No model training,
strategy search, filter selection or live application integration.

From `C:\Trading\TradeGuard` on Windows:

```powershell
.\.venv\Scripts\python -m pytest backend/strategy_lab/opportunity/test_opportunity.py -q
.\.venv\Scripts\python -m backend.strategy_lab.opportunity --mode small
.\.venv\Scripts\python -m backend.strategy_lab.opportunity --mode full
```

The full run requires a successful deterministic pilot with matching label
configuration and code hashes. Label parameters are separate from feature logic:
`--favorable-atr 2 --adverse-atr 1 --horizons 30 60 120`.
These are descriptive defaults, not tuned or recommended trading thresholds.

## Output contract

`data/opportunity_miner/10a/dataset.parquet` is the compact full dataset.
`metadata.json` contains exact ranges, column lists, definitions, missing-value
coverage, label counts, source/code hashes, configuration and dataset checksum.
`checks.json` records focused validation. The `small/` directory holds the pilot.

- `timestamp`: close time of the 5m candle, UTC. Its close is the reference price.
- `f_*`: point-in-time features only. RSI/MACD/ADX and one-source-bar changes,
  ATR/ATR%, EMA20/50/200 relationships, slopes and ATR-normalized distances,
  Bollinger width, volume/SMA20 ratio, Donchian20 and confirmed swing structure
  on 5m/15m/1h. Source-close and swing-confirmation timestamps are retained.
- `f_oi*`: exact historical event-time observations and consecutive 5m change.
- `f_delta_5m`, `f_cvd_utc_day`, buy/sell volumes and trade counts: only fully
  covered historical trade minutes. CVD resets at UTC midnight and is not a
  reconstruction of a live session. Missing days stay null. An empty minute in
  a validated complete archive may genuinely contribute zero.
- `q_*`: input-quality flags and missing numeric feature count. Order book and
  liquidations remain unavailable. Exchange timestamps reconstruct availability;
  historical network arrival times are not known.
- `o_*`: **future outcomes only; never use these as features**. Each horizon has
  LONG/SHORT MFE and MAE in price and snapshot-ATR units, time to extrema, time to
  favorable/adverse barriers and categorical labels. Horizon completeness is
  itself a future-data property and therefore also stays under `o_`.

All 5m rows are preserved, including warmup, losing, neutral, ambiguous and
incomplete examples. No future-based row filtering is performed.

## Label semantics

Defaults: LONG reaches `close + 2 * ATR` before `close - 1 * ATR`; SHORT mirrors
this. ATR is frozen at the snapshot. Outcomes use strictly subsequent closed
1m candles, up to the selected horizon:

- `POSITIVE`: favorable barrier first.
- `NEGATIVE`: adverse barrier first.
- `NEUTRAL`: neither barrier reached.
- `AMBIGUOUS`: both first reached within the same 1m candle; order unknowable.
- `INCOMPLETE`: any missing future minute or unfinished horizon.
- `ATR_UNAVAILABLE`: complete horizon, but snapshot ATR missing/nonpositive.

The two directional labels are independent columns, not buy/sell instructions.
Threshold-hit times are minute-close upper bounds, with 60-second resolution.
MFE/MAE cover the entire horizon, including after a barrier hit. Incomplete
horizons have null numerical outcomes rather than misleading partial extrema.

## Limits

Overlapping outcomes are dependent. There is no fill simulation, spread, fees,
funding cashflow, execution guarantee or fitted strategy. Same-minute path is
unknown. Initial indicators require warmup; the earliest 5m history precedes
the 1m outcome cache. Genuine OI/trade history covers only part of the range.
Structure features are confirmed pivots and their relative progression, not
the entire live structure/decision engine. Missing evidence stays missing.
