import {useAppLanguage} from './appStrings';
type ExchangePosition={symbol:string;side:string;position_idx:number;size:number;avg_entry_price:number|null;mark_price:number|null;unrealized_pnl:number|null;leverage:number|null;liquidation_price:number|null;take_profit:number|null;stop_loss:number|null};
type Observation={identity:string;scope:string;first_observed_at:string;excursions_since:string;last_observed_at:string;observation_gap:boolean;samples:number;mfe_absolute:number|null;mae_absolute:number|null;mfe_percent:number|null;mae_percent:number|null};
type Advisory={interval:string;original_thesis:string;structure:string;thesis:string;early_exit_risk:string;exit_advisory:string;current_R:number|null;opposite_structure_warning:boolean|null;invalidation_level:number|null;invalidation_source:string|null;distance_to_invalidation_percent:number|null;important_levels:number[];reasons:string[];warnings:string[]};
export type ObservedPositions={status:string;synced_at:string|null;private_position_stream_status:string;positions:{exchange_position:ExchangePosition;observation:Observation;advisory:Advisory;data_quality:Record<string,string>}[]};
const value=(n:number|null|undefined)=>n==null?'—':n.toLocaleString(undefined,{maximumFractionDigits:8});

export function ExchangePositions({data}:{data:ObservedPositions|null}){
 const {tr,st}=useAppLanguage();
 return <div className="trader-panel">
  <strong>{tr('OPEN POSITIONS')} · {tr('READ ONLY')} · {st(data?.status??'UNAVAILABLE')}</strong>
  <small> · {tr('POSITION SYNC')} · {data?.private_position_stream_status==='LIVE'?st('LIVE'):`${data?.status==='LIVE'?tr('REST FALLBACK')+' · ':''}${st(data?.private_position_stream_status??'UNAVAILABLE')}`}</small>
  {data?.status==='LIVE'&&data.positions.length===0&&<p>{tr('No open USDT positions.')}</p>}
  {data&&data.status!=='LIVE'&&<p className="error">{tr('Exchange sync')}: {st(data.status)}. {tr('Any positions below are last known snapshots, not confirmed open.')}</p>}
  {data?.positions.map(({exchange_position:p,observation:o,advisory:a,data_quality:q})=><details key={o.identity}>
   <summary>{p.symbol} · {st(p.side)} / {p.position_idx} · {tr('Entry')} {value(p.avg_entry_price)} · {tr('Mark')} {value(p.mark_price)} · {tr('UPnL')} {value(p.unrealized_pnl)} · {st(q.exchange_position)}</summary>
   <p><strong>{tr('EXCHANGE POSITION')} · {tr('READ ONLY')} · BYBIT_POSITION</strong><br/>{tr('READ ONLY — TradeGuard cannot modify this position.')}</p>
   <div className="table-scroll"><table><tbody>
    {([
     ['Size',value(p.size)],['Leverage',value(p.leverage)],['Liquidation price',value(p.liquidation_price)],
     ['TP / SL',`${value(p.take_profit)} / ${value(p.stop_loss)}`],
     ['Observed MFE',`${value(o.mfe_percent)}% · ${value(o.mfe_absolute)} ${tr('price units')}`],
     ['Observed MAE',`${value(o.mae_percent)}% · ${value(o.mae_absolute)} ${tr('price units')}`],
     ['Current R',value(a.current_R)],['Structure (15m)',a.structure],
     ['Current structure thesis',a.thesis],['Original entry thesis',a.original_thesis],
     ['Early Exit Risk (if closing fully)',a.early_exit_risk],['Exit advisory',a.exit_advisory],
     ['Opposite confirmed structure',a.opposite_structure_warning==null?'UNKNOWN':a.opposite_structure_warning?'WARNING':'No event since observation'],
     ['Invalidation',`${value(a.invalidation_level)} · ${a.invalidation_source??'UNAVAILABLE'}`],
     ['Distance to invalidation',a.distance_to_invalidation_percent==null?'—':`${value(a.distance_to_invalidation_percent)}%`],
     ['Relevant levels',a.important_levels.length?a.important_levels.map(value).join(' · '):'—']
    ] as [string,string][]).map(([label,text])=><tr key={label}><th>{tr(label)}</th><td>{st(tr(text))}</td></tr>)}
   </tbody></table></div>
   <p>MFE/MAE: <strong>{o.scope}</strong> · {tr('since')} {new Date(o.excursions_since).toLocaleString()} · {o.samples} {tr('mark samples')} · {o.observation_gap?st('GAPPED'):tr('sampled REST observation')}<br/>{tr('Last observed')}: {new Date(o.last_observed_at).toLocaleString()}</p>
   <p>{tr('R uses the current usable SL/structure distance, not an unknown initial trade risk. No original entry thesis is inferred.')}</p>
   <strong>{tr('Data quality')}</strong><ul>{Object.entries(q).map(([name,state])=><li key={name}>{name}: <strong>{st(state)}</strong></li>)}</ul>
   <strong>{tr('Reasons / limitations')}</strong><ul>{[...a.reasons,...a.warnings].map((reason,i)=><li key={i}>{reason}</li>)}</ul>
  </details>)}
 </div>;
}
