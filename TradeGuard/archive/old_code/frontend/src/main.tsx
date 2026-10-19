import {LanguageProvider,useAppLanguage} from './appStrings';
import React, {useEffect, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {MarketChart} from './MarketChart';
import {DecisionPanel} from './DecisionPanel';
import {TraderPanel} from './TraderPanel';
import {ShadowPanel} from './ShadowPanel';
import {AccountStatus} from './AccountStatus';
import type {Ticker} from './types';
import './style.css';
type Status={api:string;rest:{status:string;error:string|null;latency_ms:number|null};websocket:{status:string;active_subscriptions:number;latency_ms:number|null;last_market_update:number|null;error:string|null};storage:{status:string;candle_count:number|null;latest_candle_timestamp:string|null;error:string|null}};
const number=(n:number|null|undefined)=>n==null?'—':n.toLocaleString(undefined,{maximumFractionDigits:8});
const date=(s:string|number|null|undefined)=>s?new Date(s).toLocaleString():'—';
async function get<T,>(path:string, signal?:AbortSignal):Promise<T>{const r=await fetch('/api'+path,{signal});if(!r.ok)throw Error(`${r.status}: ${await r.text()}`);return r.json();}
function Badge({name,value}:{name:string;value:string}){const {st}=useAppLanguage();return <span className={'badge '+(value==='online'?'good':'bad')}>{name} · {st(value)}</span>}
function App(){
 const {tr,st,tf}=useAppLanguage();
 const [symbols,setSymbols]=useState<string[]>([]),[search,setSearch]=useState(''),[symbol,setSymbol]=useState('BTCUSDT'),[interval,setIntervalValue]=useState('15');
 const [tickers,setTickers]=useState<Ticker[]>([]),[ticker,setTicker]=useState<Ticker|null>(null),[status,setStatus]=useState<Status|null>(null),[online,setOnline]=useState(false),[error,setError]=useState('');
 useEffect(()=>{let active=true;let timer:ReturnType<typeof setTimeout>;async function poll(){try{const [s,i,t]=await Promise.all([get<Status>('/system/status'),get<{symbol:string}[]>('/markets/instruments'),get<Ticker[]>('/markets/tickers')]);if(active){setStatus(s);setSymbols(i.map(x=>x.symbol).sort());setTickers(t);setOnline(true);setError('');}}catch(e){if(active){setOnline(false);setError(String(e));}}finally{if(active)timer=setTimeout(poll,3000);}}void poll();return()=>{active=false;clearTimeout(timer);};},[]);
 const current=ticker?.symbol===symbol?ticker:tickers.find(t=>t.symbol===symbol);const filtered=symbols.filter(s=>s.includes(search.toUpperCase()));const bySymbol=new Map(tickers.map(t=>[t.symbol,t]));
 return <main><header><div><h1>TRADE<span>GUARD</span></h1><small>{tr('DEVELOPER DASHBOARD / PHASE 6')}</small></div><div><Badge name="Bybit REST" value={online?status?.rest.status??'connecting':'unknown'}/><Badge name="WebSocket" value={online?status?.websocket.status??'connecting':'unknown'}/></div></header>
 {error&&<p className="error">{tr('API unavailable')} · {error}</p>}
 <section className="toolbar"><input aria-label={tr('Search symbols')} placeholder={tr('Search USDT perpetuals…')} value={search} onChange={e=>setSearch(e.target.value)}/><select aria-label={tr('Market')} value={symbol} onChange={e=>setSymbol(e.target.value)}>{!filtered.includes(symbol)&&<option>{symbol}</option>}{filtered.map(s=><option key={s}>{s}</option>)}</select><div>{[['1','1m'],['5','5m'],['15','15m'],['60','1h'],['240','4h']].map(([v])=><button key={v} className={v===interval?'selected':''} onClick={()=>setIntervalValue(v)}>{tf(v)}</button>)}</div></section>
 <section className="metrics"><div><small>{symbol}</small><strong>{number(current?.last_price)}</strong></div><div><small>{tr('24H CHANGE')}</small><strong>{number(current?.change_24h)}%</strong></div><div><small>{tr('24H VOLUME')}</small><strong>{number(current?.volume_24h)}</strong></div><div><small>{tr('LAST UPDATE')}</small><strong className="timestamp">{date(current?.timestamp)}</strong></div></section>
 <DecisionPanel symbol={symbol} setupInterval={interval}/>
 <TraderPanel symbol={symbol} interval={interval}/>
 <AccountStatus/>
 <ShadowPanel/>
 <div className="layout"><section className="panel">{symbols.includes(symbol)?<MarketChart symbol={symbol} interval={interval} onTicker={setTicker}/>:<p>{tr('Waiting for active instruments from Bybit…')}</p>}</section><aside className="panel"><h2>{tr('System')}</h2><Badge name="API" value={online?'online':'offline'}/><dl><dt>REST</dt><dd>{st(online?status?.rest.status:'unknown')}</dd><dt>WebSocket</dt><dd>{st(online?status?.websocket.status:'unknown')}</dd><dt>{tr('Active subscriptions')}</dt><dd>{status?.websocket.active_subscriptions??'—'}</dd><dt>{tr('Market update')}</dt><dd>{date(status?.websocket.last_market_update)}</dd><dt>{tr('Receive delay, ms *')}</dt><dd>{number(status?.websocket.latency_ms)}</dd><dt>{tr('Storage')}</dt><dd>{st(status?.storage.status??'—')}</dd><dt>{tr('Stored candles')}</dt><dd>{number(status?.storage.candle_count)}</dd><dt>{tr('Latest candle (open)')}</dt><dd>{date(status?.storage.latest_candle_timestamp)}</dd></dl><small>{tr('* Local receive time minus exchange timestamp; clocks may differ.')}</small>{[status?.rest.error,status?.websocket.error,status?.storage.error].filter(Boolean).map((e,i)=><p className="error" key={i}>{e}</p>)}</aside></div>
 <section className="panel scanner"><h2>Market scanner <small>{filtered.length} USDT perpetuals · ticker data only</small></h2><div className="table-scroll"><table><thead><tr>{['Symbol','Price','24h change','24h turnover (USDT)','24h volume','Last update'].map(x=><th key={x}>{x}</th>)}</tr></thead><tbody>{filtered.map(s=>{const t=bySymbol.get(s);return <tr key={s} onClick={()=>setSymbol(s)} className={s===symbol?'active':''}><td><button onClick={()=>setSymbol(s)}>{s}</button></td><td>{number(t?.last_price)}</td><td className={(t?.change_24h??0)>=0?'positive':'negative'}>{number(t?.change_24h)}%</td><td>{number(t?.turnover_24h)}</td><td>{number(t?.volume_24h)}</td><td>{date(t?.timestamp)}</td></tr>;})}</tbody></table></div></section><footer>Public market data · No API keys · Times shown in your local timezone · Charts by <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">TradingView Lightweight Charts™</a></footer></main>;
}
createRoot(document.getElementById('root')!).render(<React.StrictMode><LanguageProvider><App/></LanguageProvider></React.StrictMode>);
