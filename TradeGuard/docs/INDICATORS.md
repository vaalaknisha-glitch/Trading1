# Indicator engine — Phase 2

This engine returns numeric measurements only. TREND, MOMENTUM, VOLATILITY and
VOLUME are explicit groups (`IndicatorGroup` / `GROUP_MODELS`). Correlated members
must not later be counted as independent votes. There are no decisions or weights.

## Public Python API

```python
from backend.indicators import IndicatorEngine, calculate_batch
from backend.market.models import Candle

# Same ordered normalized Candle input -> identical snapshots.
historical = calculate_batch(candles)
engine = IndicatorEngine()
for candle in candles:
    current = engine.update(candle)
# Replace the most recent open candle with its latest OHLCV without double-counting:
current = engine.update(updated_current_candle)
```

One engine accepts one symbol/timeframe. Inputs must be chronological. Batch input
must have unique timestamps; realtime accepts replacement of its last timestamp.
Older corrections require a fresh replay. Exact duplicate updates do no work.
Snapshots are immutable Pydantic models with finite numeric fields or `None`.

Non-finite/null OHLCV, inconsistent price bounds, negative volume, mixed markets
and out-of-order input raise `ValueError` before changing state. A null Candle field
normally fails Candle's own validation first. Nullable turnover is unused by this
engine. Missing calendar bars are not fabricated: the pure engine measures the
sequence supplied by its caller. Ensure completeness before analytical use.

## Calculation conventions

All rolling windows include the current candle, use only past/current data, and
require a full window. Periods count candles, not minutes. Population standard
deviation (`ddof=0`) is used for Bollinger Bands and volume Z-score.

| Group | Indicator | Fixed Phase 2 definition |
|---|---|---|
| Trend | EMA 9/20/50/100/200 | SMA seed of first N closes, then alpha=2/(N+1) |
| Trend | SMA 50/200 | Arithmetic mean of N closes |
| Trend | Supertrend | ATR10 (Wilder), multiplier 3, HL2 bands, initially upper band; numeric line only |
| Trend | +DI / −DI | Wilder14 directional movement and TR over changes; first value after 15 candles |
| Trend | ADX | Wilder14 of DX; first value after 28 candles |
| Momentum | RSI14 | Wilder gain/loss averages of 14 close changes; first value after 15 candles |
| Momentum | Stoch RSI | RSI14, stochastic window14, K=SMA3, D=SMA3; scaled 0..100 |
| Momentum | MACD | EMA12−EMA26; signal=EMA9 of MACD; histogram=MACD−signal |
| Momentum | CCI20 | (HLC3−mean HLC3)/(0.015 × mean absolute deviation) |
| Momentum | ROC12 | 100 × (close / close 12 candles ago − 1) |
| Momentum | Williams %R14 | −100 × (highest high−close)/(highest high−lowest low) |
| Momentum | MFI14 | Positive HLC3×volume flows / total directional flows × 100; 14 changes |
| Volatility | ATR14 | Wilder14 of max(high−low, abs(high−previous close), abs(low−previous close)); first TR=high−low |
| Volatility | ATR % | 100×ATR/close |
| Volatility | Bollinger Bands | SMA20 close ± 2 population standard deviations |
| Volatility | BB width | 100×(upper−lower)/middle, in percent |
| Volatility | Keltner | EMA20 close ± 2×Wilder ATR20 |
| Volatility | Donchian20 | Rolling highest high / lowest low, including current candle |
| Volume | Raw / SMA20 | Base-asset volume / arithmetic mean of 20 candle volumes |
| Volume | RVOL20 | Current volume / SMA20 volume, including current candle |
| Volume | Z-score20 | (current volume−SMA20)/population standard deviation20 |
| Volume | OBV | Starts at zero; add/subtract current volume when close rises/falls |
| Volume | CMF20 | Sum(((2×close−high−low)/(high−low))×volume) / sum(volume); flat-range multiplier=0 |
| Volume | VWAP | Cumulative HLC3×volume / cumulative volume; resets at 00:00 UTC |

Undefined denominators produce `null` rather than infinity or fabricated values.
Flat RSI is explicitly 50; only gains -> 100; only losses -> 0. Zero TR gives
+DI=−DI=0; zero total DI gives DX=0. Flat stochastic RSI/CCI/Williams %R, zero total
money flow, zero total volume, and zero volume deviation remain `null`.

`MACD signal` is the mathematical smoothing-line name, not a trading instruction.

## HTTP / realtime contract

`GET /markets/BTCUSDT/indicators?interval=15` returns one `IndicatorSnapshot`.
`GET /markets/BTCUSDT/indicators?interval=15&limit=100` returns an array of up to
100 snapshots in chronological order. Even `limit=1` returns an array. The limit
is 1..1000 and selects output only; it does not shorten the warm-up input.
Supported API intervals: `1`, `5`, `15`, `60`, `240`. The pure engine is timeframe
agnostic, including daily/weekly/monthly normalized candles.

Each snapshot contains:

- `symbol`, `interval`, `timestamp` (UTC candle open), `close`, `confirmed`;
- `bars_processed`, `history_start` (seed/anchor for cumulative/recursive values);
- `vwap_session_complete` (whether the current UTC session began at midnight in the input);
- `trend`, `momentum`, `volatility`, `volume`, each containing named numbers/nulls.

Full example: `docs/indicator_snapshot.example.json` (synthetic linear fixture,
not a market recommendation). Interactive schemas: http://127.0.0.1:8000/docs.
Unknown instruments -> 404; unsupported intervals/limits -> 422; unavailable or
invalid history -> 502. Startup may return 404 until discovery completes.

The existing `/realtime` browser WebSocket also carries an `indicators` member.
It is null before the first indicator HTTP request or after cache invalidation.
Opening a chart initializes its indicator history automatically. Kline events
update the shared cache; ticker events do not invoke indicator calculations.

## Performance and lifecycle

The engine keeps bounded rolling windows (maximum period 200), recursive values,
and a checkpoint before the latest candle. Append/revision cost is bounded by
these windows, independent of total history length. It retains at most 1000 output
snapshots; `calculate_batch` returns the complete caller-requested output list.

The application cache contains at most 16 symbol/timeframe engines, evicting least
recently HTTP-accessed entries. REST seeds 1000 recent candles on first request;
without fresh live events, a later request reseeds after 30 seconds. Seeding runs
in a worker thread, and live events received during seeding are merged afterward.
A realtime gap or older correction invalidates the cache so the dashboard can
reload it. Subscriptions are still owned by the Phase 1.5 subscription manager.

Observed on the development Windows machine: 1000-bar batch ~246 ms; mean current
bar revision ~0.26 ms (1000 revisions). These are measurements, not performance
SLOs or tests with timing thresholds.

## Limitations

- Fixed presets; no user parameter editor, saved indicator state or database of snapshots.
- API uses the latest 1000 Bybit candles, not all locally downloaded Parquet history.
  For complete historical research, pass local normalized Candles to `calculate_batch`.
- Seed history affects recursive values and OBV. Re-seeding/restarting can change
  OBV's zero anchor and slightly change EMA/RSI/ADX values. Compare calculations
  using identical history_start, data, parameters and confirmation status.
- One-minute history may start after UTC midnight. VWAP then represents the partial
  session and is explicitly labeled. The flag is a session-start marker, not proof
  of gap-free upstream data. For weekly/monthly bars this is a candle-level UTC-day
  convention; it cannot reconstruct intraday VWAP from aggregated OHLCV.
- Current candles are provisional: their indicators and relative volume change
  until close. No partial-candle volume extrapolation is applied.
- Float64 arithmetic; no claim of exact parity with every exchange/vendor's seeds,
  session timezone, warm-up policy, or alternative Keltner/Supertrend defaults.
- Dashboard history initially shows 500 candles. No scroll-back history loading,
  replay/backtesting UI, notifications, pattern engine or trade actions.
- Single backend worker; original Phase 1.5 storage/network limitations still apply.

Formula references consulted: [ADX](https://www.tradingview.com/support/solutions/43000589099-average-directional-index-adx/),
[Supertrend](https://www.tradingview.com/support/solutions/43000634738-supertrend/),
[Stochastic RSI](https://www.tradingview.com/support/solutions/43000502333-stochastic-rsi-stoch-rsi/).
Chart panes use the [official Lightweight Charts API](https://tradingview.github.io/lightweight-charts/tutorials/how_to/panes).
