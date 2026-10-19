import {useAppLanguage} from './appStrings';
type Fill={exec_id:string;symbol:string;side:string|null;exec_qty:number|null;exec_price:number|null;exec_fee:number|null;fee_currency:string|null;is_maker:boolean|null;exec_time:string|null};
export type Executions={status:string;reconciliation_status:string;coverage:string;executions:Fill[]};
const value=(n:number|null)=>n==null?'—':n.toLocaleString(undefined,{maximumFractionDigits:8});
export function RecentExecutions({data}:{data:Executions|null}){
 const {tr,st}=useAppLanguage();
 return <details className="trader-panel"><summary>{tr('RECENT EXECUTIONS')} · {tr('READ ONLY')} · {tr('EXECUTION SYNC')} · {st(data?.status??'UNAVAILABLE')}</summary>
  <small>REST: {st(data?.reconciliation_status??'UNAVAILABLE')} · {st(data?.coverage??'UNAVAILABLE')} · {tr('Recent cached fills only; no local journal entries.')}</small>
  {!data?.executions.length&&<p>{data?.reconciliation_status==='OK'?tr('No executions in the observed recent window.'):tr('Execution history unavailable / initializing.')}</p>}
  {!!data?.executions.length&&<div className="table-scroll"><table><thead><tr>{['Symbol','Side','Qty','Price','Fee','Maker/Taker','Time'].map(x=><th key={x}>{tr(x)}</th>)}</tr></thead>
   <tbody>{data.executions.map(e=><tr key={e.exec_id}><td>{e.symbol}</td><td>{st(e.side??'—')}</td><td>{value(e.exec_qty)}</td><td>{value(e.exec_price)}</td><td>{value(e.exec_fee)} {e.fee_currency??'—'}</td><td>{e.is_maker==null?'—':e.is_maker?tr('Maker'):tr('Taker')}</td><td>{e.exec_time?new Date(e.exec_time).toLocaleString():'—'}</td></tr>)}</tbody></table></div>}
 </details>;
}
