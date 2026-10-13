import {useAppLanguage} from './appStrings';
import {useEffect, useRef, useState} from 'react';

import {createChart, CandlestickSeries, LineSeries, HistogramSeries, ColorType, type UTCTimestamp} from 'lightweight-charts';

import type {Candle, IndicatorSnapshot, Ticker} from './types';

import {EvidencePanel} from './EvidencePanel';
import {IndicatorPanel} from './IndicatorPanel';

import {StructurePanel} from './StructurePanel';

import {StructureOverlay,type ChartHandles,type Toggles} from './StructureOverlay';

import type {MarketState,VolumeProfile} from './structureTypes';



async function get<T>(path: string, signal: AbortSignal): Promise<T> {

  const response = await fetch('/api'+path, {signal});

  if (!response.ok) throw Error(`${response.status}: ${await response.text()}`);

  return response.json();

}

const timestamp = (value: string) => Date.parse(value)/1000 as UTCTimestamp;



export function MarketChart({symbol, interval, onTicker}: {symbol: string; interval: string; onTicker: (ticker: Ticker)=>void}) {
 const {tr,st,tf}=useAppLanguage();

  const container = useRef<HTMLDivElement>(null);

  const [error, setError] = useState('');

  const [stream, setStream] = useState('connecting');

  const [snapshot, setSnapshot] = useState<IndicatorSnapshot|null>(null);

  const [handles,setHandles]=useState<ChartHandles|null>(null);

  const [marketState,setMarketState]=useState<MarketState|null>(null);

  const [structureError,setStructureError]=useState('');

  const [profile,setProfile]=useState<VolumeProfile|null>(null);

  const [profileError,setProfileError]=useState('');

  const [profileMode,setProfileMode]=useState('rolling');
  const [profileMethod,setProfileMethod]=useState('candle_approximation');

  const [toggles,setToggles]=useState<Toggles>({ema:true,vwap:true,swings:false,structure:false,sr:false,liquidity:false,profile:false});

  useEffect(()=>{

    setProfile(null);setProfileError('');

    if(!handles||!toggles.profile)return;

    let disposed=false;let pending:ReturnType<typeof setTimeout>;let active:AbortController|undefined;

    async function load(){

      if(disposed)return;

      active?.abort();active=new AbortController();

      let path=`/markets/${symbol}/volume-profile?interval=${interval}&profile=${profileMode}&bins=40&method=${profileMethod}`;

      if(profileMode==='visible'){

        const range=handles!.chart.timeScale().getVisibleRange();if(!range)return;

        path+=`&start=${encodeURIComponent(new Date(Number(range.from)*1000).toISOString())}&end=${encodeURIComponent(new Date(Number(range.to)*1000).toISOString())}`;

      }

      try{const result=await get<VolumeProfile>(path,active.signal);if(!disposed){setProfile(result);setProfileError('');}}

      catch(e){if(!disposed&&!(e instanceof DOMException&&e.name==='AbortError'))setProfileError(String(e));}

    }

    const changed=()=>{clearTimeout(pending);pending=setTimeout(()=>void load(),400);};

    if(profileMode==='visible')handles.chart.timeScale().subscribeVisibleTimeRangeChange(changed);

    void load();const timer=setInterval(()=>void load(),5000);

    return()=>{disposed=true;active?.abort();clearTimeout(pending);clearInterval(timer);if(profileMode==='visible'&&!handles.disposed)handles.chart.timeScale().unsubscribeVisibleTimeRangeChange(changed);};

  },[handles,symbol,interval,profileMode,profileMethod,toggles.profile]);

  useEffect(() => {

    let disposed = false, ready = false, loading = false, lastAttempt = 0;

    let socket: WebSocket | undefined;

    let reconnect: ReturnType<typeof setTimeout>;

    const abort = new AbortController();

    setError(''); setStream('connecting'); setSnapshot(null);setMarketState(null);setStructureError('');

    const chart = createChart(container.current!, {

      autoSize:true, height:780,

      layout:{background:{type:ColorType.Solid,color:'#101823'},textColor:'#93a5ba',attributionLogo:true,

        panes:{separatorColor:'#34455c',separatorHoverColor:'#52718d'}},

      grid:{vertLines:{color:'#1a2635'},horzLines:{color:'#1a2635'}},timeScale:{timeVisible:true},

    });

    const candles = chart.addSeries(CandlestickSeries, {upColor:'#2ac5a2',downColor:'#f16e7c',borderVisible:false,wickUpColor:'#2ac5a2',wickDownColor:'#f16e7c'});

    const line = (title:string,color:string,pane=0) => chart.addSeries(LineSeries, {title,color,lineWidth:1,priceLineVisible:false},pane);

    const ema20=line('EMA20','#f2c572'), ema50=line('EMA50','#67b7ff'), ema200=line('EMA200','#c39bff'), vwap=line('VWAP','#f68dcb');

    const liveHandles={chart,series:candles,ema:[ema20,ema50,ema200],vwap,disposed:false};
    setHandles(liveHandles);

    const rsi=line('RSI14','#b8a2ff',1);

    const macd=line('MACD','#67b7ff',2), signal=line('MACD signal','#f2c572',2);

    const histogram=chart.addSeries(HistogramSeries,{title:'MACD histogram',priceLineVisible:false},2);

    const volume=chart.addSeries(HistogramSeries,{title:'Volume',priceFormat:{type:'volume'},priceLineVisible:false,color:'#3f9d92'},3);

    [0.52, 0.16, 0.18, 0.14].forEach((weight, index) => chart.panes()[index].setStretchFactor(weight));

    const fields = [

      {series:ema20, value:(s:IndicatorSnapshot)=>s.trend.ema_20},

      {series:ema50, value:(s:IndicatorSnapshot)=>s.trend.ema_50},

      {series:ema200, value:(s:IndicatorSnapshot)=>s.trend.ema_200},

      {series:vwap, value:(s:IndicatorSnapshot)=>s.volume.vwap},

      {series:rsi, value:(s:IndicatorSnapshot)=>s.momentum.rsi},

      {series:macd, value:(s:IndicatorSnapshot)=>s.momentum.macd},

      {series:signal, value:(s:IndicatorSnapshot)=>s.momentum.macd_signal},

    ];

    const bars=new Map<number,Candle>(), snapshots=new Map<number,IndicatorSnapshot>();

    let lastBar=0, lastSnapshot=0;

    const point=(time:UTCTimestamp,value:number|null)=>value==null?{time}:{time,value};

    function applySnapshot(s:IndicatorSnapshot) {

      if(s.symbol!==symbol || s.interval!==interval) return;

      const time=timestamp(s.timestamp);

      snapshots.set(time,s);

      if(!ready || time<lastSnapshot) return;

      for(const f of fields) f.series.update(point(time,f.value(s)));

      const h=s.momentum.macd_histogram;

      histogram.update(h==null?{time}:{time,value:h,color:h>=0?'#2ac5a2':'#f16e7c'});

      volume.update(point(time,s.volume.volume));

      lastSnapshot=time; setSnapshot(s);

    }

    async function history() {

      if(loading || disposed) return;

      loading=true; lastAttempt=Date.now();

      try {

        const [rows, values] = await Promise.all([

          get<Candle[]>(`/markets/${symbol}/klines?interval=${interval}&limit=500`,abort.signal),

          get<IndicatorSnapshot[]>(`/markets/${symbol}/indicators?interval=${interval}&limit=500`,abort.signal),

        ]);

        if(disposed) return;

        // Preserve live updates arriving while REST is in flight; replace old REST bars on reconnect.

        const liveBars=new Map(bars), liveSnapshots=new Map(snapshots);

        bars.clear(); snapshots.clear();

        for(const c of rows) bars.set(timestamp(c.timestamp),c);

        for(const s of values) snapshots.set(timestamp(s.timestamp),s);

        const newestBar=rows.at(-1) ? timestamp(rows.at(-1)!.timestamp) : 0;

        const newestSnapshot=values.at(-1) ? timestamp(values.at(-1)!.timestamp) : 0;

        for(const [t,c] of liveBars) if(t>=newestBar) bars.set(t,c);

        for(const [t,s] of liveSnapshots) if(t>=newestSnapshot) snapshots.set(t,s);

        const sortedBars=Array.from(bars.entries()).sort((a,b)=>a[0]-b[0]);

        const sortedSnapshots=Array.from(snapshots.entries()).sort((a,b)=>a[0]-b[0]);

        candles.setData(sortedBars.map(([time,c])=>({...c,time:time as UTCTimestamp})));

        for(const f of fields) f.series.setData(sortedSnapshots.map(([time,s])=>point(time as UTCTimestamp,f.value(s))));

        histogram.setData(sortedSnapshots.map(([time,s])=>s.momentum.macd_histogram==null?{time:time as UTCTimestamp}:{time:time as UTCTimestamp,value:s.momentum.macd_histogram,color:s.momentum.macd_histogram>=0?'#2ac5a2':'#f16e7c'}));

        volume.setData(sortedSnapshots.map(([time,s])=>point(time as UTCTimestamp,s.volume.volume)));

        lastBar=sortedBars.at(-1)?.[0]??0; lastSnapshot=sortedSnapshots.at(-1)?.[0]??0;

        setSnapshot(sortedSnapshots.at(-1)?.[1]??null);

        if(!ready) chart.timeScale().fitContent();

        ready=true; setError('');

      } catch(e) {if(!disposed) setError(String(e));}

      finally {loading=false;}

    }

    let structureLoading=false,structureAttempt=0;

    async function loadStructure(){

      if(structureLoading||disposed)return;

      structureLoading=true;structureAttempt=Date.now();

      try{const value=await get<MarketState>(`/markets/${symbol}/market-state?interval=${interval}`,abort.signal);if(!disposed){setMarketState(value);setStructureError('');}}

      catch(e){if(!disposed)setStructureError(String(e));}

      finally{structureLoading=false;}

    }

    function connect() {

      if(disposed) return;

      socket=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/api/realtime?symbol=${symbol}&interval=${interval}`);

      socket.onopen=()=>{setStream('online');void history();void loadStructure();};

      socket.onmessage=e=>{
        if(disposed)return;

        const message=JSON.parse(e.data);

        if(message.ticker) onTicker(message.ticker);

        if(message.candle) {

          const c:Candle=message.candle, time=timestamp(c.timestamp);

          bars.set(time,c);

          if(ready && time>=lastBar) {candles.update({...c,time});lastBar=time;}

        }

        if(message.indicators) applySnapshot(message.indicators);

        if(message.structure?.market_state){setMarketState(message.structure.market_state);setStructureError('');}

        else if(Date.now()-structureAttempt>5000)void loadStructure();

        if((!ready || !message.indicators) && Date.now()-lastAttempt>5000) void history();

        // Bound browser-side merge buffers; chart series keep the current viewing session.

        if(bars.size>1500) bars.delete(bars.keys().next().value!);

        if(snapshots.size>1500) snapshots.delete(snapshots.keys().next().value!);

      };

      socket.onclose=()=>{if(!disposed){setStream('offline');reconnect=setTimeout(connect,2000);}};

      socket.onerror=()=>socket?.close();

    }

    connect();

    return()=>{disposed=true;liveHandles.disposed=true;abort.abort();clearTimeout(reconnect);socket?.close();setHandles(null);chart.remove();};

  },[symbol,interval,onTicker]);

  return <><div className="chart-label"><span>{symbol} / {tf(interval)} · OHLC</span><span>{tr('Dashboard stream')} · {st(stream)}</span></div>

    <div className="chart-legend"><span style={{color:'#f2c572'}}>EMA20</span><span style={{color:'#67b7ff'}}>EMA50</span><span style={{color:'#c39bff'}}>EMA200</span><span style={{color:'#f68dcb'}}>VWAP · {tr('UTC day')}</span><small>{tr('Lower panes: RSI / MACD / Volume')}</small></div>

    <div className="overlay-controls">{([['ema','EMA'],['vwap','VWAP'],['swings','Swings'],['structure','Structure'],['sr','Support / Resistance'],['liquidity','Liquidity'],['profile','Volume Profile']] as const).map(([key,label])=><label key={key}><input type="checkbox" checked={toggles[key]} onChange={e=>setToggles(t=>({...t,[key]:e.target.checked}))}/>{tr(label)}</label>)}</div>

    {toggles.profile&&<div className="profile-controls"><select aria-label={tr('Volume Profile mode')} value={profileMode} onChange={e=>setProfileMode(e.target.value)}><option value="rolling">{tr('Rolling  /  200 bars')}</option><option value="session">{tr('UTC day / Session')}</option><option value="visible">{tr('Visible range')}</option></select><select aria-label={tr('Volume Profile method')} value={profileMethod} onChange={e=>setProfileMethod(e.target.value)}><option value="candle_approximation">CANDLE</option><option value="trade_based">TRADES</option></select><small>{profileMethod==='trade_based'?'TRADE_BASED':'CANDLE_APPROXIMATION'} / {profile?.confirmed?'CONFIRMED':'PROVISIONAL'}{profile&&!profile.complete?'  /  partial history':''}  /  horizontal volume by price</small></div>}

    {error&&<p className="error">Data: {error}</p>}{profileError&&toggles.profile&&<p className="error">Profile: {profileError}</p>}

    <div className="market-chart-wrap"><div className="market-chart" ref={container}/><StructureOverlay handles={handles} snapshot={marketState?.structure??null} profile={profile} toggles={toggles}/></div>

    <EvidencePanel symbol={symbol} interval={interval}/>
    <StructurePanel state={marketState} error={structureError}/><IndicatorPanel snapshot={snapshot}/></>;

}

