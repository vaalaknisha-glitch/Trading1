import {useAppLanguage,formatMarketState,marketTooltip} from './appStrings';
import type {MarketState} from './structureTypes';
const n=(v:number|null|undefined)=>v==null?'—':v.toLocaleString(undefined,{maximumFractionDigits:6});
export function StructurePanel({state,error}:{state:MarketState|null;error:string}) {
 const {lang,tr}=useAppLanguage();const display=(value:string)=>formatMarketState(value,lang);
 if(!state)return <section className="structure-section"><h2>{tr('Market Structure')}</h2><p className={error?'error':'indicator-note'}>{error||tr('Loading confirmed structure…')}</p></section>;
 const s=state.structure,p=state.volume_profile;
 const event=(e:typeof s.last_bos)=>e?`${display(e.type)} ${display(e.direction??e.side??'')} · ${n(e.level)} · ${new Date(e.confirmation_timestamp).toLocaleString()}`:'—';
 const row=(label:string,value:string)=><div className="indicator-row" key={label+value}><span>{marketTooltip(label,lang)?<abbr tabIndex={0} title={marketTooltip(label,lang)}>{tr(label)}</abbr>:tr(label)}</span><strong>{display(value)}</strong></div>;
 return <section className="structure-section"><div className="indicator-heading"><h2>{tr('Market Structure')} · {state.symbol}</h2><small>{display(state.status)} {tr('view · events are CONFIRMED')}</small></div>
 {error&&<p className="error">{error}</p>}<p className="indicator-note">{tr('Last confirmed candle')}: {s.confirmed_candle_timestamp?new Date(s.confirmed_candle_timestamp).toLocaleString():'—'}. {tr('Pivot labels appear at confirmation, not at the earlier pivot.')}</p>
 <div className="indicator-grid"><article className="indicator-card"><h3>{tr('Market state')}</h3>
 {Object.entries({Trend:state.trend_state,Structure:state.structure_state,'Market phase':state.market_phase,Momentum:state.momentum_state,Volatility:state.volatility_state,Volume:state.volume_state,Extension:state.extension_state,Regime:state.regime}).map(([k,v])=>row(k,v))}
 <small>{state.reasons.join('; ')}</small></article>
 <article className="indicator-card"><h3>{tr('Structure')}</h3>{row('Last HH',n(s.last_hh?.price))}{row('Last HL',n(s.last_hl?.price))}{row('Last LH',n(s.last_lh?.price))}{row('Last LL',n(s.last_ll?.price))}{row('Protected high',n(s.protected_high?.price))}{row('Protected low',n(s.protected_low?.price))}{row('Latest BOS',event(s.last_bos))}{row('Latest CHOCH',event(s.last_choch))}</article>
 <article className="indicator-card"><h3>{tr('Liquidity')}</h3>{row('PDH',n(s.previous_day_high))}{row('PDL',n(s.previous_day_low))}{row('PWH',n(s.previous_week_high))}{row('PWL',n(s.previous_week_low))}{row('EQH',s.equal_highs.slice(-3).map(l=>n(l.price)).join(' / ')||'—')}{row('EQL',s.equal_lows.slice(-3).map(l=>n(l.price)).join(' / ')||'—')}{row('Latest sweep',event(s.recent_liquidity_events.at(-1)??null))}</article>
 <article className="indicator-card"><h3>{tr('Rolling volume profile')}</h3>{row('POC',n(p.poc))}{row('VAH',n(p.vah))}{row('VAL',n(p.val))}{row('Nearest HVN',n(p.nearest_hvn))}{row('Nearest LVN',n(p.nearest_lvn))}{row('Price / POC',p.price_vs_poc??'—')}{row('Price / value area',p.price_vs_value_area??'—')}<small>{display(p.method)} · {tr('200 bars')}</small></article></div>
 <details className="structure-details"><summary>{tr('Zones, range and price distances')}</summary><div className="indicator-grid"><article className="indicator-card"><h3>{tr('Support / Resistance')}</h3>{Array.from(new Map([...s.support_zones,...s.resistance_zones].map(z=>[z.id,z])).values()).sort((a,b)=>b.strength-a.strength).slice(0,10).map(z=>row(display(z.role),`${n(z.lower_bound)} – ${n(z.upper_bound)} · ${z.touches} ${tr('pivots')} · ${tr('flips')} ${z.role_flips}`))}</article>
 <article className="indicator-card"><h3>{tr('Range')}</h3>{row('Low',n(s.active_range?.range_low))}{row('High',n(s.active_range?.range_high))}{row('Width / ATR',n(s.active_range?.width_atr))}<small>{tr('Range confidence describes rule coverage, not trade probability.')}</small></article>
 <article className="indicator-card"><h3>{tr('Price distances / ATR')}</h3>{Object.entries(state.price_position).filter(([,v])=>typeof v!=='string').map(([k,v])=>row(k,n((v as {atr:number|null}).atr)))}</article></div></details>
 </section>;
}
