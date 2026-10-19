export type Ticker = {
  symbol: string; timestamp: string; last_price: number; change_24h: number | null;
  volume_24h: number | null; turnover_24h: number | null;
};
export type Candle = { timestamp: string; open: number; high: number; low: number; close: number };
export type IndicatorSnapshot = {
  symbol: string; interval: string; timestamp: string; close: number; confirmed: boolean;
  bars_processed: number; history_start: string; vwap_session_complete: boolean;
  trend: Record<'ema_9'|'ema_20'|'ema_50'|'ema_100'|'ema_200'|'sma_50'|'sma_200'|'supertrend'|'adx'|'plus_di'|'minus_di', number | null>;
  momentum: Record<'rsi'|'stoch_rsi_k'|'stoch_rsi_d'|'macd'|'macd_signal'|'macd_histogram'|'cci'|'roc'|'williams_r'|'mfi', number | null>;
  volatility: Record<'atr'|'atr_percent'|'bb_upper'|'bb_middle'|'bb_lower'|'bb_width'|'keltner_upper'|'keltner_middle'|'keltner_lower'|'donchian_high'|'donchian_low', number | null>;
  volume: Record<'volume'|'volume_sma'|'relative_volume'|'volume_zscore'|'obv'|'cmf'|'vwap', number | null>;
};
