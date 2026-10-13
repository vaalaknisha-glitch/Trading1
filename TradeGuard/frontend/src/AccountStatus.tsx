import {useAppLanguage} from './appStrings';
import {useEffect,useState} from 'react';
import {ExchangePositions,type ObservedPositions} from './ExchangePositions';
import {RecentExecutions,type Executions} from './RecentExecutions';
import {RecentOrders,type Orders} from './RecentOrders';
type Status={status:string;environment:string;read_only_verified:boolean;last_successful_check:string|null;error_message:string|null};
type Summary={status:string;total_equity_usd:number|null;total_available_balance_usd:number|null;total_perp_unrealized_pnl:number|null;synced_at:string|null;error_message:string|null};
const value=(n:number|null|undefined)=>n==null?'—':n.toLocaleString(undefined,{maximumFractionDigits:8});
export function AccountStatus(){
 const {tr,st}=useAppLanguage();
 const [status,setStatus]=useState<Status|null>(null);
 const [executions,setExecutions]=useState<Executions|null>(null);
 const [orders,setOrders]=useState<Orders|null>(null);
 const [summary,setSummary]=useState<Summary|null>(null),[positions,setPositions]=useState<ObservedPositions|null>(null);
 useEffect(()=>{let active=true;let timer:ReturnType<typeof setTimeout>;const controller=new AbortController();
  async function get(path:string){const r=await fetch('/api/account/'+path,{signal:controller.signal});if(!r.ok)throw Error();return r.json();}
  async function poll(){try{const [s,p]:[Summary,ObservedPositions]=await Promise.all([get('summary'),get('positions/observed')]);const state:Status=await get('status');if(active){setStatus(state);setSummary(s);setPositions(p);}}catch{if(active){setStatus(null);setSummary(null);setPositions(null);}}try{const e:Executions=await get('executions');if(active)setExecutions(e);}catch{if(active)setExecutions(null);}try{const o:Orders=await get('orders');if(active)setOrders(o);}catch{if(active)setOrders(null);}finally{if(active)timer=setTimeout(poll,5000);}}
  void poll();return()=>{active=false;controller.abort();clearTimeout(timer);};},[]);
 return <section className="panel"><strong>{tr('BYBIT ACCOUNT')}</strong> · {tr('READ ONLY')} · {status?.environment??'—'} · {st(status?.status??'UNAVAILABLE')} · {st(status?.read_only_verified?'VERIFIED':'NOT VERIFIED')}
 {status?.last_successful_check&&<small> · {tr('Last check')}: {new Date(status.last_successful_check).toLocaleString()}</small>}
 {status?.error_message&&<p className="error">{status.error_message}</p>}
 <p>{tr('Wallet')}: {st(summary?.status??'UNAVAILABLE')} · {tr('Equity USD')}: {value(summary?.total_equity_usd)} · {tr('Available USD')}: {value(summary?.total_available_balance_usd)} · {tr('Perp UPL USD')}: {value(summary?.total_perp_unrealized_pnl)}</p>
 <ExchangePositions data={positions}/>
 <RecentExecutions data={executions}/>
 <RecentOrders data={orders}/>
 </section>;
}
