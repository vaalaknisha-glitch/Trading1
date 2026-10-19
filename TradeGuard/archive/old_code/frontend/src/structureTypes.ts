export type Swing = {id:string;side:string;price:number;pivot_timestamp:string;confirmation_timestamp:string;classification:string|null;confirmed:boolean};
export type StructureEvent = {id:string;type:string;timestamp:string;confirmation_timestamp:string;direction:string|null;side:string|null;level:number|null;classification:string|null;pivot_timestamp:string|null;confirmed:boolean};
export type Zone = {id:string;lower_bound:number;upper_bound:number;center:number;touches:number;reactions:number;role:string;strength:number;first_seen:string;last_seen:string;broken:boolean;role_flips:number};
export type LiquidityLevel = {id:string;type:string;side:string;price:number;known_since:string;touches:number};
export type ProfileSummary = {method:string;poc:number|null;vah:number|null;val:number|null;nearest_hvn:number|null;nearest_lvn:number|null;price_vs_poc:string|null;price_vs_value_area:string|null;distance_to_poc_atr:number|null};
export type StructureSnapshot = {
  symbol:string;interval:string;timestamp:string;status:string;confirmed_candle_timestamp:string|null;history_start:string;bars_processed:number;
  trend_state:string;structure_state:string;market_phase:string;last_hh:Swing|null;last_hl:Swing|null;last_lh:Swing|null;last_ll:Swing|null;
  protected_high:Swing|null;protected_low:Swing|null;last_bos:StructureEvent|null;last_choch:StructureEvent|null;
  support_zones:Zone[];resistance_zones:Zone[];previous_day_high:number|null;previous_day_low:number|null;previous_week_high:number|null;previous_week_low:number|null;
  equal_highs:LiquidityLevel[];equal_lows:LiquidityLevel[];liquidity_levels:LiquidityLevel[];recent_events:StructureEvent[];recent_liquidity_events:StructureEvent[];
  active_range:{range_high:number;range_low:number;range_mid:number;width_atr:number|null;confidence:number}|null;
};
export type Distance = {reference:number|null;absolute:number|null;percent:number|null;atr:number|null};
export type MarketState = {symbol:string;interval:string;timestamp:string;status:string;trend_state:string;structure_state:string;market_phase:string;
 momentum_state:string;volatility_state:string;volume_state:string;extension_state:string;regime:string;reasons:string[];
 structure:StructureSnapshot;volume_profile:ProfileSummary;price_position:Record<string,Distance|string>};
export type VolumeProfile = {method:string;profile:string;bins:{lower:number;upper:number;center:number;volume:number}[];poc:number|null;vah:number|null;val:number|null;
 hvns:number[];lvns:number[];total_volume:number;profile_start:string|null;profile_end:string|null;confirmed:boolean;complete:boolean};
