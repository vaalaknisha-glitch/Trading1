import {useAppLanguage} from './appStrings';
type Order={order_id:string;symbol:string;side:string|null;order_type:string|null;order_status:string|null;price:number|null;qty:number|null;cum_exec_qty:number|null;leaves_qty:number|null;avg_price:number|null;trigger_price:number|null;take_profit:number|null;stop_loss:number|null;reduce_only:boolean|null;stop_order_type:string|null;observation_status:string};
export type Orders={status:string;reconciliation_status:string;coverage:string;orders:Order[]};
const value=(n:number|null)=>n==null?'—':n.toLocaleString(undefined,{maximumFractionDigits:8});
export function RecentOrders({data}:{data:Orders|null}){
 const {tr,st}=useAppLanguage();
 return <details className="trader-panel"><summary>{tr('ORDERS')} · {tr('READ ONLY')} · {tr('ORDER SYNC')} · {st(data?.status??'UNAVAILABLE')}</summary>
  <small>REST: {st(data?.reconciliation_status??'UNAVAILABLE')} · {st(data?.coverage??'UNAVAILABLE')} · {tr('Last known order states; executions remain the source of fills.')}</small>
  {!data?.orders.length&&<p>{data?.reconciliation_status==='OK'?tr('No current or observed recent orders.'):tr('Orders unavailable / initializing.')}</p>}
  {!!data?.orders.length&&<div className="table-scroll"><table><thead><tr>{['Symbol','Type','Side','Status','Price','Qty','Filled','Remaining','Avg fill','Trigger','TP','SL','Reduce Only'].map(x=><th key={x}>{tr(x)}</th>)}</tr></thead>
  <tbody>{data.orders.map(o=><tr key={o.order_id}><td>{o.symbol}</td><td>{st(o.order_type??'—')} {st(o.stop_order_type??'')}</td><td>{st(o.side??'—')}</td><td>{st(o.order_status??'—')}{o.observation_status!=='OBSERVED'&&<strong> · {st(o.observation_status)} ({tr('current state unknown')})</strong>}</td>{[o.price,o.qty,o.cum_exec_qty,o.leaves_qty,o.avg_price,o.trigger_price,o.take_profit,o.stop_loss].map((v,i)=><td key={i}>{value(v)}</td>)}<td>{o.reduce_only==null?'—':o.reduce_only?tr('Yes'):tr('No')}</td></tr>)}</tbody></table></div>}
 </details>;
}
