import {useAppLanguage} from './appStrings';
import {evidenceLabel,evidenceState,evidenceTip} from './evidenceStrings';
import {useEffect,useRef,useState} from 'react';

import {createChart,LineSeries,HistogramSeries,ColorType,type UTCTimestamp,type IChartApi,type ISeriesApi} from 'lightweight-charts';



type Stats={value:number|null;change_percent:number|null;change_5m:number|null;change_15m:number|null;change_1h:number|null;change_4h:number|null;zscore:number|null;percentile:number|null;state:string;intensity:string};

type Wall={side:string;price:number;notional:number;relative_size:number;distance_percent:number;lifetime:number;status:string;change_state:string};

type Book={valid:boolean;data_quality:string;state:string;reason:string|null;best_bid:number|null;best_ask:number|null;spread_percent:number|null;windows:{percent:number;bid_depth:number;ask_depth:number;imbalance:number|null;complete:boolean}[];walls:Wall[]};

type Bucket={timestamp:string;buy_volume:number;sell_volume:number;delta:number;notional_delta:number;delta_percent:number|null;cvd:number;complete:boolean};

type Flow={data_quality:string;data_continuity:string;observed_since:string|null;last_trade:string|null;gaps:number;session_complete:boolean;bucket:Bucket|null;current_cvd:number|null;rolling_cvd:number|null;cvd_change_1m:number|null;cvd_change_5m:number|null;cvd_change_15m:number|null;aggression_state:string;cvd_state:string;latest_cvd_divergence:{direction:string;timestamp:string}|null;book:Book;error:string|null};

type LiqBucket={timestamp:string;long_notional:number;short_notional:number};

type Liq={data_quality:string;windows:Record<string,LiqBucket>;state:string;zscore:number|null;imbalance:number|null;intensity:string;series:LiqBucket[];clusters:{classification:string;notional:number;count:number;lower:number;upper:number}[]};

type Derivatives={timestamp:string;data_quality:Record<string,string>;oi:Stats;funding:Stats;current_oi:number|null;current_funding:number|null;long_ratio:number|null;short_ratio:number|null;long_short_ratio:number|null;positioning_state:string;price_oi_state:string;participation_state:string;funding_trend:string;seconds_until_funding:number|null;liquidations:Liq;errors:Record<string,string>};

type Point={timestamp:string;value:number};

const n=(v:number|null|undefined,d=3)=>v==null?'—':v.toLocaleString(undefined,{maximumFractionDigits:d});

const pct=(v:number|null|undefined)=>v==null?'—':n(v*100)+'%';

const time=(s:string|null|undefined)=>s?new Date(s).toLocaleTimeString():'—';



function EvidenceChart({title,rows,kind,quality}:{title:string;quality:string;rows:{timestamp:string;value:number}[];kind:'line'|'histogram'}){

 const {lang}=useAppLanguage();const tr=(v:string)=>evidenceLabel(v,lang);
 const ref=useRef<HTMLDivElement>(null);

 const chartRef=useRef<IChartApi|null>(null),seriesRef=useRef<ISeriesApi<'Line'|'Histogram'>|null>(null),fitted=useRef(false);

 useEffect(()=>{

  if(!ref.current)return;

  const chart=createChart(ref.current,{autoSize:true,height:155,layout:{background:{type:ColorType.Solid,color:'#101823'},textColor:'#93a5ba'},grid:{vertLines:{color:'#1c2938'},horzLines:{color:'#1c2938'}},timeScale:{timeVisible:true,secondsVisible:false}});

  const series=kind==='line'?chart.addSeries(LineSeries,{color:'#69b8e5',lineWidth:2}):chart.addSeries(HistogramSeries);

  chartRef.current=chart;seriesRef.current=series;fitted.current=false;

  return()=>{seriesRef.current=null;chartRef.current=null;chart.remove();};

 },[kind]);

 useEffect(()=>{

  const series=seriesRef.current;if(!series)return;

  series.setData(rows.map(r=>({time:Date.parse(r.timestamp)/1000 as UTCTimestamp,value:r.value,color:r.value>=0?'#35b99c':'#dc7c90'})));

  if(rows.length&&!fitted.current){chartRef.current?.timeScale().fitContent();fitted.current=true;}

 },[rows,kind]);

 return <div className="evidence-chart"><small>{tr(title)}  /  {quality}</small><div ref={ref}/>{!rows.length&&<small>{tr('Waiting for observed data')}</small>}</div>;

}



export function EvidencePanel({symbol,interval}:{symbol:string;interval:string}){

 const {lang}=useAppLanguage();const tr=(v:string)=>evidenceLabel(v,lang),st=(v:string)=>evidenceState(v,lang);
 const labelText=(label:string,value?:string)=>evidenceTip(label,lang,value)?<abbr tabIndex={0} title={evidenceTip(label,lang,value)}>{tr(label)}</abbr>:tr(label);
 const [flow,setFlow]=useState<Flow|null>(null),[der,setDer]=useState<Derivatives|null>(null);

 const [bars,setBars]=useState<Bucket[]>([]),[oi,setOi]=useState<Point[]>([]),[error,setError]=useState('');

 const [toggles,setToggles]=useState({cvd:false,delta:false,oi:false,liquidations:false,book:false});

 const [window,setWindow]=useState('');

 const derivativeInterval=interval==='1'?'5':interval;

 useEffect(()=>{

  let disposed=false,running=false;const abort=new AbortController();

  setFlow(null);setDer(null);setBars([]);setOi([]);setError('');let slow=0;

  async function get<T>(path:string):Promise<T>{const r=await fetch('/api/markets/'+symbol+path,{signal:abort.signal});if(!r.ok)throw Error(await r.text());return r.json();}

  async function load(){

   if(disposed||running)return;running=true;

   try{

    const current=await get<Flow>(`/orderflow?interval=${interval}&book=${toggles.book}${window?'&window='+window:''}`);

    if(!disposed){setFlow(current);setError('');}

    if(toggles.cvd||toggles.delta){const values=await get<Bucket[]>(`/cvd?interval=${interval}&limit=300`);if(!disposed)setBars(values);}

    if(Date.now()-slow>10000){

     const derivatives=await get<Derivatives>(`/derivatives?interval=${derivativeInterval}`);

     if(!disposed)setDer(derivatives);

     if(toggles.oi){const history=await get<Point[]>(`/open-interest?interval=${derivativeInterval}`);if(!disposed)setOi(history);}

     slow=Date.now();

    }else if(toggles.liquidations){const liq=await get<Liq>('/liquidations');if(!disposed)setDer(d=>d?{...d,liquidations:liq}:d);}

   }catch(e){if(!disposed){setError(String(e));setFlow(null);setDer(null);}}

   finally{running=false;}

  }

  void load();const timer=setInterval(()=>void load(),2000);

  return()=>{disposed=true;abort.abort();clearInterval(timer);};

 },[symbol,interval,derivativeInterval,toggles,window]);

 const row=(label:string,value:string)=><div className="indicator-row" key={label}><span>{labelText(label,value)}</span><strong>{st(value)}</strong></div>;

 const book=flow?.book,liquidations=der?.liquidations;

 const wall=(side:string)=>book?.walls.filter(w=>w.side===side&&w.status==='PERSISTENT').sort((a,b)=>a.distance_percent-b.distance_percent)[0];

 return <section className="evidence-section">

  <div className="indicator-heading"><h2>{labelText('Derivatives & Order Flow')} · {symbol}</h2><small>{st(flow?.data_quality??'INITIALIZING')} · {tr('continuity')} {st(flow?.data_continuity??'INITIALIZING')}</small></div>

  <p className="indicator-note">{tr('Observed public data since')} {flow?.observed_since?new Date(flow.observed_since).toLocaleString():'—'} · {tr('last trade')} {time(flow?.last_trade)} · {tr('gaps')} {flow?.gaps??0}. CVD {tr(flow?.session_complete?'full observed UTC session':'partial observed UTC session')}. {tr('Missing history is not zero flow.')}</p>

  <div className="overlay-controls">{([['cvd','CVD'],['delta','Delta'],['oi','Open Interest'],['liquidations','Liquidations'],['book','Order Book']] as const).map(([k,label])=><label key={k}><input type="checkbox" checked={toggles[k]} onChange={e=>setToggles(t=>({...t,[k]:e.target.checked}))}/>{tr(label)}</label>)}

   <select aria-label={tr('Trade aggregation window')} value={window} onChange={e=>setWindow(e.target.value)}><option value="">{tr('Selected timeframe')}</option>{['1s','5s','1m','5m','15m','1h'].map(w=><option key={w}>{w}</option>)}</select>

  </div>

  {error&&<p className="error">{tr('Evidence unavailable')}: {error}</p>}

  <div className="indicator-grid evidence-grid">

   <div className="indicator-card"><h3>{labelText('Derivatives')} · {st(der?.data_quality.oi??'INITIALIZING')}</h3>

    <small>{tr('Current ticker')}: {st(der?.data_quality.current_ticker??'INITIALIZING')}  /  {tr('OI history')}: {st(der?.data_quality.oi??'INITIALIZING')}</small>

    {row('Open Interest',n(der?.current_oi??der?.oi.value))}{row('OI change / sample',der?.oi.change_percent==null?'—':n(der.oi.change_percent)+'%')}{row('OI state',der?`${st(der.oi.state)} / ${st(der.oi.intensity)}`:'—')}{row('OI Z-score',n(der?.oi.zscore))}

    <small>{tr('Funding history')}: {st(der?.data_quality.funding??'INITIALIZING')}  /  {tr('current ticker')}: {st(der?.data_quality.current_ticker??'INITIALIZING')}</small>{row('Funding',pct(der?.current_funding??der?.funding.value))}{row('Funding state',der?.funding.state??'—')}{row('Funding percentile',n(der?.funding.percentile))}<small>{tr('Account ratio')}: {st(der?.data_quality.ratio??'INITIALIZING')}</small>{row('Long / Short accounts',`${pct(der?.long_ratio)} / ${pct(der?.short_ratio)}`)}{row('Price / OI',der?.price_oi_state??'—')}

    <details><summary>{tr('History & quality')}</summary>{row('OI 5m / 15m %',`${n(der?.oi.change_5m)} / ${n(der?.oi.change_15m)}`)}{row('OI 1h / 4h %',`${n(der?.oi.change_1h)} / ${n(der?.oi.change_4h)}`)}{row('Funding trend',der?.funding_trend??'—')}{row('Next funding, min',n(der?.seconds_until_funding==null?null:der.seconds_until_funding/60,1))}{row('Crowding',der?.positioning_state??'—')}<small>{JSON.stringify(der?.data_quality??{})}</small>{Object.entries(der?.errors??{}).map(([k,v])=><p className="error" key={k}>{k}: {v}</p>)}</details>

   </div>

   <div className="indicator-card"><h3>{labelText('Order flow')} · {st(flow?.data_quality??'INITIALIZING')}</h3><small>{tr(flow?.bucket?.complete?'Current window observed from its start':'Partial / initializing aggregation window')}</small>

    {row('Aggressive buy volume',n(flow?.bucket?.buy_volume))}{row('Aggressive sell volume',n(flow?.bucket?.sell_volume))}{row('Delta',n(flow?.bucket?.delta))}{row('Delta notional',n(flow?.bucket?.notional_delta))}{row('Session CVD',n(flow?.current_cvd))}{row('CVD direction',flow?.cvd_state??'—')}{row('Aggression',flow?.aggression_state??'—')}{row('CVD divergence',flow?.latest_cvd_divergence?.direction??'—')}

    <details><summary>{tr('CVD horizons')}</summary>{row('Observed rolling CVD',n(flow?.rolling_cvd))}{row('1m / 5m / 15m',`${n(flow?.cvd_change_1m)} / ${n(flow?.cvd_change_5m)} / ${n(flow?.cvd_change_15m)}`)}<small>{tr('Closed UTC minute windows. Warm-up or observation gaps return —.')}</small></details>

   </div>

   <div className="indicator-card"><h3>{labelText('Liquidations')} · {st(liquidations?.data_quality??'INITIALIZING')}</h3>

    {row('Long / 1m USDT',n(liquidations?.windows['1m']?.long_notional))}{row('Short / 1m USDT',n(liquidations?.windows['1m']?.short_notional))}{row('Long / 5m USDT',n(liquidations?.windows['5m']?.long_notional))}{row('Short / 5m USDT',n(liquidations?.windows['5m']?.short_notional))}{row('Imbalance',n(liquidations?.imbalance))}{row('Z-score',n(liquidations?.zscore))}{row('State',liquidations?.state??'—')}

    <details><summary>{tr('Statistical clusters')}</summary>{liquidations?.clusters.length?liquidations.clusters.map((c,i)=><small key={i}>{st(c.classification)} · {c.count} {tr('events')} · {n(c.notional)} USDT · {n(c.lower)}–{n(c.upper)}</small>):<small>{tr('No confirmed statistical cluster in observed data')}</small>}</details>

   </div>

   <div className="indicator-card"><h3>{labelText('Order book')} · {st(book?.data_quality??'INITIALIZING')}</h3>

    {!toggles.book&&<small>{tr('Enable Order Book to subscribe (limited Tier 3).')}</small>}

    {row('Spread',pct(book?.spread_percent==null?null:book.spread_percent/100))}{row('Best bid / ask',`${n(book?.best_bid,8)} / ${n(book?.best_ask,8)}`)}{row('State',book?.state??'—')}

    {book?.windows.map(w=><div key={w.percent}>{row(`${w.percent}% bid / ask depth`,`${n(w.bid_depth,0)} / ${n(w.ask_depth,0)}`)}{row('Imbalance '+w.percent+'%',n(w.imbalance))}{!w.complete&&<small>{tr('Partial depth: subscribed levels do not cover this window')}</small>}</div>)}

    {row('Persistent bid wall',wall('BID')?`${n(wall('BID')!.price,8)} / ${n(wall('BID')!.lifetime,0)}s`:'—')}{row('Persistent ask wall',wall('ASK')?`${n(wall('ASK')!.price,8)} / ${n(wall('ASK')!.lifetime,0)}s`:'—')}

    {toggles.book&&<details><summary>{tr('Wall lifecycle')}</summary>{book?.walls.map((w,i)=><small key={i}>{w.side} {n(w.price)} · {n(w.relative_size)}× {tr('median')} · {st(w.change_state)} · {n(w.lifetime,0)}s</small>)}<small>{book?.reason}</small></details>}

   </div>

  </div>

  {toggles.cvd&&<EvidenceChart quality={`${st(flow?.data_quality??'UNAVAILABLE')} / ${st(flow?.data_continuity??'INITIALIZING')} / ${tr('observed session')}`} title="Observed session CVD / base asset" kind="line" rows={bars.map(b=>({timestamp:b.timestamp,value:b.cvd}))}/>}

  {toggles.delta&&<EvidenceChart quality={`${st(flow?.data_quality??'UNAVAILABLE')} / ${st(flow?.data_continuity??'INITIALIZING')}`} title="Aggressive Delta / base asset" kind="histogram" rows={bars.map(b=>({timestamp:b.timestamp,value:b.delta}))}/>}

  {toggles.oi&&<EvidenceChart quality={st(der?.data_quality.oi??'UNAVAILABLE')} title="Open Interest / historical samples" kind="line" rows={oi}/>}

  {toggles.liquidations&&<EvidenceChart quality={`${st(liquidations?.data_quality??'UNAVAILABLE')} / ${tr('observed events, partial history')}`} title="Liquidations / USDT · net long minus short observed notional" kind="histogram" rows={(liquidations?.series??[]).map(b=>({timestamp:b.timestamp,value:b.long_notional-b.short_notional}))}/>}

 </section>;

}

