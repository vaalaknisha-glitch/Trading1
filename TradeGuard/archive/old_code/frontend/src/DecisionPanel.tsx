import {useEffect,useState} from 'react';
import {useAppLanguage} from './appStrings';
import {decisionText,stateLabel,timeframe,termTips,reasonText,reasonRows,interpretation,type Language} from './decisionStrings';
type Pattern={id:string;pattern_type:string;direction:string;state:string;stage:string;quality:number|null};
type Decision={symbol:string;timestamp:string;direction:string;opportunity_state:string;market_score:number|null;setup_score:number|null;entry_score:number|null;entry_state:string;reversal_watch_score:number|null;reversal_confirmation_score:number|null;reversal_stage:string;confidence:string;classification_confidence:number;data_quality:{state:string;coverage:number;disabled:Record<string,string>};evidence_for:string[];evidence_against:string[];waiting_for:string[];hard_gates:{code:string;effect:string;reason:string}[];detected_patterns:Pattern[];invalidation_level:number|null;important_levels:number[];multi_timeframe_context:{alignment:string;dominant_timeframe:string|null;entry_timeframe_state:string;missing:string[];frames:Record<string,{direction:string;regime:string}>};score_details:Record<string,{coverage:number;explanation:string;missing_groups:string[]}>};
const n=(v:number|null|undefined)=>v==null?'—':v.toLocaleString(undefined,{maximumFractionDigits:1});
function Tip({text}:{text:string}){return <span className="decision-tip" tabIndex={0} aria-label={text}>ⓘ<span role="tooltip">{text}</span></span>;}
function Terms({text,lang}:{text:string;lang:Language}){return <>{text.split(/\b(BOS|CHOCH|CVD|OI|RVOL|ATR|EMA|VWAP|POC|VAH|VAL)\b/g).map((part,i)=>termTips[lang][part]?<abbr key={i} title={termTips[lang][part]}>{part}</abbr>:part)}</>;}
export function DecisionPanel({symbol,setupInterval}:{symbol:string;setupInterval:string}){
 const {lang,setLang}=useAppLanguage();const t=decisionText[lang];
 const [data,setData]=useState<Decision|null>(null),[error,setError]=useState('');
 const [entryInterval,setEntryInterval]=useState('5');
 useEffect(()=>{
  let disposed=false,running=false;const abort=new AbortController();setData(null);setError('');
  async function load(){if(disposed||running)return;running=true;try{
   const response=await fetch(`/api/markets/${symbol}/decision?setup_interval=${setupInterval}&entry_interval=${entryInterval}`,{signal:abort.signal});
   if(!response.ok)throw Error(await response.text());const value:Decision=await response.json();
   if(!disposed){setData(value);setError('');}
  }catch(e){if(!disposed){setData(null);setError(String(e));}}finally{running=false;}}
  void load();const timer=setInterval(()=>void load(),5000);return()=>{disposed=true;abort.abort();clearInterval(timer);};
 },[symbol,setupInterval,entryInterval]);
 const tone=data&&['STRONG_SETUP','VALID_SETUP'].includes(data.opportunity_state)?'support':data&&['SKIP','NO_ENTRY'].includes(data.opportunity_state)?'blocked':'waiting';
 return <section className={`panel decision-panel ${tone}`} aria-label={t.title} lang={lang}>
  <div className="decision-heading"><h2>{t.title} · {symbol}</h2><div className="decision-controls"><div aria-label="RU / EN">{(['ru','en'] as const).map(l=><button type="button" key={l} aria-pressed={lang===l} className={lang===l?'selected':''} onClick={()=>{setLang(l);}}>{l.toUpperCase()}</button>)}</div><label>{t.entryTimeframe} <Tip text={t.timeframeTip}/><select aria-label={t.entryTimeframe} value={entryInterval} onChange={e=>setEntryInterval(e.target.value)}>{['1','5','15','60','240'].map(i=><option key={i} value={i}>{timeframe(i)}</option>)}</select></label></div></div>
  {!data?<p className={error?'error':'indicator-note'} title={error||undefined}>{error?t.unavailable:t.loading}</p>:<>
   <div className="decision-heading"><strong className="decision-state">{stateLabel(data.opportunity_state,lang)}</strong><span>{t.direction}: {stateLabel(data.direction,lang)} · {t.entry}: {stateLabel(data.entry_state,lang)}</span></div>
   <div aria-label={t.gates}>{data.hard_gates.map(g=><p key={g.code} className="error"><strong title={g.code}>{stateLabel(g.code,lang)} → {stateLabel(g.effect,lang)}</strong>: <Terms text={reasonText(g.reason,lang)} lang={lang}/></p>)}</div>
   <div className="decision-scores">{([
    ['market',data.market_score,t.marketTip],['setup',data.setup_score,t.setupTip],['entry',data.entry_score,t.entryTip],['watch',data.reversal_watch_score,t.watchTip],['confirm',data.reversal_confirmation_score,t.confirmTip],
   ] as const).map(([key,value,tip])=><div key={key}><small>{t[key]} <Tip text={tip}/></small><strong>{n(value)}{value==null?'':' / 100'}</strong><p className="decision-interpretation">{interpretation(key,value,data.entry_state,lang)}</p></div>)}</div>
   <p className="indicator-note">{t.reversalNote}</p>
   <p className="indicator-note">{t.quality}: {stateLabel(data.data_quality.state,lang)} · {t.sources} {n(data.data_quality.coverage*100)}% · {t.confidence}: {stateLabel(data.confidence,lang)} ({n(data.classification_confidence)}/100). {t.scoreNote} {t.updated} {new Date(data.timestamp).toLocaleTimeString(lang)}.</p>
   <div className="decision-reasons">{[[t.for,data.evidence_for],[t.against,data.evidence_against],[t.waiting,data.waiting_for]].map(([label,rows])=><div key={String(label)}><h3>{label}</h3><ul>{(rows as string[]).length?reasonRows(rows as string[],lang).map((r,i)=><li key={i}><Terms text={r} lang={lang}/></li>):<li>{t.empty}</li>}</ul></div>)}</div>
   <details><summary>{t.details}</summary>
    <p>{t.progression}: {stateLabel(data.reversal_stage,lang)} · MTF: {stateLabel(data.multi_timeframe_context.alignment,lang)} · {t.dominant}: {data.multi_timeframe_context.dominant_timeframe?timeframe(data.multi_timeframe_context.dominant_timeframe):'—'} · {t.entryStructure}: {stateLabel(data.multi_timeframe_context.entry_timeframe_state,lang)}</p>
    {Object.entries(data.multi_timeframe_context.frames).map(([i,f])=><small key={i}>{timeframe(i)}: {stateLabel(f.direction,lang)} / {stateLabel(f.regime,lang)}　</small>)}
    <p>{t.invalidation}: {data.invalidation_level??'—'} · {t.levels}: {data.important_levels.join(', ')||'—'}</p>
    {Object.entries(data.score_details).map(([key,s])=><p key={key}>{key==='market'?t.market:key==='setup'?t.setup:key==='entry'?t.entry:key}: {t.coverage} {n(s.coverage*100)}% · <Terms text={reasonText(s.explanation,lang)} lang={lang}/>{s.missing_groups.length?` · ${t.missing}: ${s.missing_groups.map(g=>stateLabel(g,lang)).join(', ')}`:''}</p>)}
    <div className="table-scroll"><table><thead><tr>{[t.pattern,t.direction,t.state,t.stage,t.match].map(label=><th key={label}>{label}</th>)}</tr></thead><tbody>{data.detected_patterns.map(p=><tr key={p.id}><td>{stateLabel(p.pattern_type,lang)}</td><td>{stateLabel(p.direction,lang)}</td><td>{stateLabel(p.state,lang)}</td><td><Terms text={stateLabel(p.stage,lang)||'—'} lang={lang}/></td><td>{n(p.quality)}</td></tr>)}</tbody></table></div>
   </details>
  </>}
 </section>;
}
