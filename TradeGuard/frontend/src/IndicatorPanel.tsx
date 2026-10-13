import {useAppLanguage,marketTooltip} from './appStrings';
import type {IndicatorSnapshot} from './types';
const format = (n: number | null) => n == null ? '—' : n.toLocaleString(undefined, {maximumFractionDigits: 6});
const labels: Record<string, string> = {
  ema_9:'EMA 9',ema_20:'EMA 20',ema_50:'EMA 50',ema_100:'EMA 100',ema_200:'EMA 200',
  sma_50:'SMA 50',sma_200:'SMA 200',supertrend:'Supertrend (10,3)',adx:'ADX 14',plus_di:'+DI 14',minus_di:'−DI 14',
  rsi:'RSI 14',stoch_rsi_k:'Stoch RSI K',stoch_rsi_d:'Stoch RSI D',macd:'MACD',macd_signal:'MACD signal line',
  macd_histogram:'MACD histogram',cci:'CCI 20',roc:'ROC 12 (%)',williams_r:'Williams %R 14',mfi:'MFI 14',
  atr:'ATR 14',atr_percent:'ATR %',bb_upper:'BB upper',bb_middle:'BB middle',bb_lower:'BB lower',bb_width:'BB width (%)',
  keltner_upper:'Keltner upper',keltner_middle:'Keltner middle',keltner_lower:'Keltner lower',donchian_high:'Donchian high',donchian_low:'Donchian low',
  volume:'Volume',volume_sma:'Volume SMA 20',relative_volume:'RVOL 20',volume_zscore:'Volume Z-score 20',obv:'OBV',cmf:'CMF 20',vwap:'VWAP (UTC day)',
};
export function IndicatorPanel({snapshot}: {snapshot: IndicatorSnapshot | null}) {
  const {lang,tr}=useAppLanguage();
  if (!snapshot) return <p className="indicator-note">{tr('Waiting for indicator history…')}</p>;
  const groups = [
    {key:'trend' as const, title:'Trend', primary:['ema_20','ema_50','ema_200','adx']},
    {key:'momentum' as const, title:'Momentum', primary:['rsi','macd','macd_signal','macd_histogram']},
    {key:'volatility' as const, title:'Volatility', primary:['atr','atr_percent','bb_width']},
    {key:'volume' as const, title:'Volume', primary:['volume_zscore','relative_volume','vwap']},
  ];
  return <div className="indicator-section"><div className="indicator-heading"><h2>{tr('Indicators')} · {snapshot.symbol}</h2>
    <small>{new Date(snapshot.timestamp).toLocaleString()} · {tr(snapshot.confirmed?'Closed candle':'Live candle · provisional')}</small></div>
    <div className="indicator-grid">{groups.map(group => {
      const values: Record<string, number | null> = snapshot[group.key];
      const row = (key: string) => <div className="indicator-row" key={key}><span>{marketTooltip(key,lang)?<abbr tabIndex={0} title={marketTooltip(key,lang)}>{labels[key]??key}</abbr>:tr(labels[key]??key)}</span><strong>{format(values[key])}</strong></div>;
      return <section className="indicator-card" key={group.key}><h3>{tr(group.title)}</h3>{group.primary.map(row)}
        <details><summary>{tr(`All ${group.title.toLowerCase()} values`)}</summary>{Object.keys(values).filter(k=>!group.primary.includes(k)).map(row)}</details></section>;
    })}</div><p className="indicator-note">{tr('— = insufficient history or undefined denominator.')} {snapshot.bars_processed} {tr('bars processed.')}
      {!snapshot.vwap_session_complete && ' '+tr('VWAP uses a partial UTC session.')} {tr('Groups contain related measurements, not independent votes.')}</p></div>;
}
