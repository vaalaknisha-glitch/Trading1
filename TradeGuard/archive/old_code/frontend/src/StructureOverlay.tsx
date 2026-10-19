import {useEffect,useState} from 'react';
import {createSeriesMarkers,type IChartApi,type ISeriesApi,type UTCTimestamp,type SeriesMarker} from 'lightweight-charts';
import type {StructureSnapshot,VolumeProfile} from './structureTypes';
export type ChartHandles={disposed:boolean;chart:IChartApi;series:ISeriesApi<'Candlestick'>;ema:ISeriesApi<'Line'>[];vwap:ISeriesApi<'Line'>};
export type Toggles={ema:boolean;vwap:boolean;swings:boolean;structure:boolean;sr:boolean;liquidity:boolean;profile:boolean};
type Rect={id:string;x:number;y:number;width:number;height:number;color:string};
type Label={id:string;x:number;y:number;end:number;text:string;color:string};
const epoch=(s:string)=>Date.parse(s)/1000 as UTCTimestamp;
export function StructureOverlay({handles,snapshot,profile,toggles}:{handles:ChartHandles|null;snapshot:StructureSnapshot|null;profile:VolumeProfile|null;toggles:Toggles}) {
 const [geometry,setGeometry]=useState<{rects:Rect[];labels:Label[];width:number;height:number}>({rects:[],labels:[],width:0,height:0});
 useEffect(()=>{
  if(!handles||handles.disposed)return;
  const {chart,series}=handles;
  handles.ema.forEach(s=>s.applyOptions({visible:toggles.ema}));handles.vwap.applyOptions({visible:toggles.vwap});
  const markers=createSeriesMarkers(series,[]);
  if(snapshot){
   const candleData=series.data();const first=Number(candleData[0]?.time??Infinity),last=Number(candleData.at(-1)?.time??-Infinity);
   const events=snapshot.recent_events.filter(e=>((toggles.swings&&e.type.startsWith('SWING_'))||(toggles.structure&&['BOS','CHOCH'].includes(e.type)))&&Number(epoch(e.timestamp))>=first&&Number(epoch(e.timestamp))<=last).slice(-80);
   const values:SeriesMarker<UTCTimestamp>[]=events.map(e=>({time:epoch(e.timestamp),position:e.side==='HIGH'?'aboveBar':'belowBar',shape:e.type.startsWith('SWING_')?'circle':'square',color:e.type==='CHOCH'?'#ffba6b':e.type==='BOS'?'#73c5fa':'#b0c3dc',text:e.type.startsWith('SWING_')?e.classification??(e.side==='HIGH'?'SH':'SL'):e.type,size:.7}));
   markers.setMarkers(values.sort((a,b)=>Number(a.time)-Number(b.time)));
  }
  let previous='';
  function draw(){
   if(handles!.disposed)return;
   const width=chart.timeScale().width(),height=chart.panes()[0]?.getHeight()??0;
   const rects:Rect[]=[],labels:Label[]=[];
   const visible=chart.timeScale().getVisibleRange();
   const knownX=(iso:string)=>{
    if(!visible)return width;
    const t=epoch(iso);if(Number(t)<=Number(visible.from))return 0;if(Number(t)>Number(visible.to))return width;
    return Number(chart.timeScale().timeToCoordinate(t)??width);
   };
   if(snapshot&&toggles.sr){
    const close=Number(series.data().at(-1)&&'close' in series.data().at(-1)!?(series.data().at(-1) as {close:number}).close:0);
    const zones=Array.from(new Map([...snapshot.support_zones,...snapshot.resistance_zones].map(z=>[z.id,z])).values()).sort((a,b)=>Math.abs(a.center-close)-Math.abs(b.center-close)).slice(0,6);
    for(const z of zones){const y1=series.priceToCoordinate(z.upper_bound),y2=series.priceToCoordinate(z.lower_bound),x=knownX(z.first_seen);
     if(y1!=null&&y2!=null&&x<width)rects.push({id:z.id,x,y:Math.min(y1,y2),width:width-x,height:Math.max(2,Math.abs(y2-y1)),color:z.role==='SUPPORT'?'#39c4a32b':z.role==='RESISTANCE'?'#ed8f9f2b':'#b4a5f02b'});
    }
   }
   if(snapshot&&toggles.liquidity)for(const l of snapshot.liquidity_levels.filter(l=>['PDH','PDL','PWH','PWL','EQH','EQL'].includes(l.type)).slice(-12)){
    const y=series.priceToCoordinate(l.price),x=knownX(l.known_since);if(y!=null&&x<width)labels.push({id:l.id,x,y,end:width,text:l.type,color:'#95b9db'});
   }
   if(profile&&toggles.profile){
    const maximum=Math.max(...profile.bins.map(b=>b.volume),0);
    for(const [i,b] of profile.bins.entries()){
     const top=series.priceToCoordinate(b.upper),bottom=series.priceToCoordinate(b.lower);
     if(top==null||bottom==null||!maximum)continue;
     const barWidth=130*b.volume/maximum;
     rects.push({id:'vp'+i,x:width-barWidth,y:Math.min(top,bottom),width:barWidth,height:Math.max(1,Math.abs(bottom-top)-1),color:b.center===profile.poc?'#f1c36cb0':'#679edc66'});
    }
    for(const [label,p] of [['POC',profile.poc],['VAH',profile.vah],['VAL',profile.val]] as const){if(p==null)continue;const y=series.priceToCoordinate(p);if(y!=null)labels.push({id:label,x:Math.max(0,width-135),y,end:width,text:label,color:label==='POC'?'#f1c36c':'#b5ccee'});}
   }
   const next={rects,labels,width,height};const encoded=JSON.stringify(next);if(encoded!==previous){previous=encoded;setGeometry(next);}
  }
  draw();const timer=setInterval(draw,150);
  return()=>{clearInterval(timer);if(!handles!.disposed)markers.detach();};
 },[handles,snapshot,profile,toggles]);
 return <svg className="structure-overlay" width={geometry.width} height={geometry.height} aria-hidden="true">
  {geometry.rects.map(r=><rect key={r.id} x={r.x} y={r.y} width={r.width} height={r.height} fill={r.color}/>)}
  {geometry.labels.map(l=><g key={l.id}><line x1={l.x} y1={l.y} x2={l.end} y2={l.y} stroke={l.color} strokeDasharray="4 4" opacity=".75"/><text x={Math.max(l.x+3,l.end-145)} y={l.y-3} fill={l.color} fontSize="10">{l.text}</text></g>)}
 </svg>;
}
