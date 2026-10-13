"""Point-in-time context features. Pure transformation, no model/trading writes."""
from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any, get_args

import numpy as np

from backend.patterns.models import PatternType

VERSION = 'MARKET_CONTEXT_V1'
PATTERNS = get_args(PatternType)
CROSS_FIELDS = ('f_5m_return_atr_3','f_5m_return_atr_12','f_5m_rvol_12',
                'f_5m_rsi','f_5m_adx','f_5m_macd_hist_atr','f_5m_ema20_above_50',
                'f_15m_return_atr_3','f_15m_rsi','f_15m_ema20_above_50',
                'f_1h_return_atr_3','f_1h_rsi','f_1h_ema20_above_50')
GROUP_FIELDS = {
    'oi': ['units','notional_close_usdt','change_5m','change_15m','change_60m','zscore_2h'],
    'funding': ['rate_as_reported','mark_index_premium','minutes_to_payment'],
    'account_ratio': ['long_short','long_fraction','short_fraction','change_5m'],
    'flow': ['cvd_units','delta_5m_units','volume_5m_units','delta_fraction_5m','trade_count_5m','cvd_session_age_minutes',
             'profile_vwap_distance_atr','profile_poc_distance_atr','profile_largest_bin_fraction'],
    'book': [f'{field}_{window}' for window in ('025','05') for field in ('imbalance','bid_usdt','ask_usdt')]
            + ['largest_bid_usdt','largest_ask_usdt','bid_wall_distance_close','ask_wall_distance_close'],
    'liquidations': ['observed_total_1h_usdt','long_observed_5m_usdt','short_observed_5m_usdt'],
    'patterns': [f'{p.lower()}_{f}' for p in PATTERNS for f in
                 ('count','bullish','bearish','confirmed','developing','quality_max','invalidation_distance_atr')],
    'cross_btc': [f.removeprefix('f_') for f in CROSS_FIELDS]+['relative_return_atr_3'],
    'cross_eth': [f.removeprefix('f_') for f in CROSS_FIELDS]+['relative_return_atr_3'],
}
EXTRA_NAMES = [f'e_{g}_{f}' for g,fields in GROUP_FIELDS.items() for f in fields]


def numeric(value):
    try:
        if isinstance(value,bool):return None
        v=float(value)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None


def timestamp(value):
    n=numeric(value)
    if n is not None:return n/1000 if n>1e11 else n
    try:return datetime.fromisoformat(str(value).replace('Z','+00:00')).timestamp()
    except (TypeError,ValueError):return None


def fresh(stamp,asof,age):
    t=timestamp(stamp)
    return t is not None and numeric(asof) is not None and 0<=asof-t<=age


@dataclass
class Observation:
    symbol: str
    candle_closed_at: float
    available_at: float
    price: float
    core: dict[str,Any]
    context: dict[str,Any]
    source: str = 'DECISION_LOG'

    def validate(self):
        if not self.symbol or not fresh(self.candle_closed_at,self.available_at,90):
            raise ValueError('Missing/future/stale core observation')
        if numeric(self.price) is None or self.price<=0:raise ValueError('Invalid price')
        if any(n.startswith('o_') for n in self.core):raise ValueError('Outcome feature forbidden')


@dataclass
class FeatureSnapshot:
    symbol: str
    candle_closed_at: float
    available_at: float
    entry_not_before: float
    values: dict[str,float|None]
    quality: dict[str,dict]
    source: str
    version: str = VERSION


def build(observation: Observation, cross: dict[str,Observation]|None=None):
    """Sources must have been received by available_at, never just dated earlier."""
    o=observation;o.validate();t=o.available_at;ctx=o.context
    values={n:None for n in EXTRA_NAMES}
    quality={g:dict(state='UNAVAILABLE') for g in GROUP_FIELDS}

    def put(g,f,v):values[f'e_{g}_{f}']=numeric(v)
    def status(g,state,**details):quality[g]=dict(state=state,**details)
    derivatives=ctx.get('derivatives') or {}

    def rest(key,age=600):
        item=derivatives.get(key) or {}
        # Legacy envelopes were stamped before REST requests. Their enclosing
        # decision receipt is the conservative availability bound. Source time
        # still determines freshness; new records include received_at explicitly.
        received=item.get('received_at',o.available_at)
        if timestamp(received) is None or timestamp(received)>t:return None
        if not fresh(derivatives.get('observed_at'),t,age):return None
        return item.get('data') if item.get('quality')=='REST_OBSERVED' else None

    oi=rest('oi')
    if isinstance(oi,dict) and fresh(oi.get('time'),t,600):
        n=numeric(oi.get('openInterest'))
        if n is not None and n>0:
            put('oi','units',n);put('oi','notional_close_usdt',n*o.price);status('oi','OBSERVED')
    history=rest('oi_history')
    if isinstance(history,list):
        # Never pull a history point with a timestamp later than this observation.
        h=sorted({timestamp(r.get('timestamp')):numeric(r.get('sumOpenInterest')) for r in history
                  if timestamp(r.get('timestamp')) is not None and timestamp(r.get('timestamp'))<=t
                  and numeric(r.get('sumOpenInterest')) is not None and numeric(r.get('sumOpenInterest'))>0}.items())
        if h and fresh(h[-1][0],t,600):
            ht,last=h[-1];mapping=dict(h)
            for minutes in (5,15,60):
                old=mapping.get(ht-minutes*60)
                if old:put('oi',f'change_{minutes}m',last/old-1)
            prior=[mapping.get(ht-i*300) for i in range(1,25)]
            if all(v is not None for v in prior) and np.std(prior)>0:
                put('oi','zscore_2h',(last-float(np.mean(prior)))/float(np.std(prior)))
            status('oi','OBSERVED',history_timestamp=ht)
    funding=rest('funding')
    if isinstance(funding,dict) and fresh(funding.get('time'),t,600):
        put('funding','rate_as_reported',funding.get('lastFundingRate'))
        mark,index=numeric(funding.get('markPrice')),numeric(funding.get('indexPrice'))
        if mark is not None and index and index>0:put('funding','mark_index_premium',mark/index-1)
        payment=timestamp(funding.get('nextFundingTime'))
        if payment is not None and payment>=t:put('funding','minutes_to_payment',(payment-t)/60)
        status('funding','OBSERVED',semantics='premiumIndex lastFundingRate observed now; not future settlement')
    ratios=rest('account_ratio',900)
    if isinstance(ratios,list):
        h=sorted((r for r in ratios if timestamp(r.get('timestamp')) is not None and timestamp(r['timestamp'])<=t),key=lambda r:timestamp(r['timestamp']))
        if h and fresh(h[-1]['timestamp'],t,900):
            latest=h[-1]
            for field,key in [('long_short','longShortRatio'),('long_fraction','longAccount'),('short_fraction','shortAccount')]:put('account_ratio',field,latest.get(key))
            if len(h)>1 and timestamp(latest['timestamp'])-timestamp(h[-2]['timestamp'])==300:
                a,b=numeric(latest.get('longShortRatio')),numeric(h[-2].get('longShortRatio'))
                if a is not None and b and b>0:put('account_ratio','change_5m',a/b-1)
            status('account_ratio','OBSERVED')

    flow=ctx.get('flow') or {}
    if fresh(flow.get('last'),t,60):
        continuous=flow.get('quality')=='OBSERVATION_ONLY'
        if continuous:
            put('flow','cvd_units',flow.get('cvd'))
            start=timestamp(flow.get('started'))
            if start is not None and start<=t:put('flow','cvd_session_age_minutes',(t-start)/60)
        if flow.get('quality') in ('OBSERVATION_ONLY','GAPPED') and flow.get('delta_quality')=='OBSERVED_WINDOW':
            put('flow','delta_5m_units',flow.get('delta_5m'))
            put('flow','trade_count_5m',flow.get('trade_count_5m'))
            total=numeric(flow.get('volume_5m'))
            if total is not None and total>=0:
                put('flow','volume_5m_units',total)
                delta=numeric(flow.get('delta_5m'))
                if total>0 and delta is not None:put('flow','delta_fraction_5m',delta/total)
            profile=flow.get('profile_summary') or {}
            for field in ('profile_vwap_distance_atr','profile_poc_distance_atr','profile_largest_bin_fraction'):
                put('flow',field,profile.get(field))
        status('flow','OBSERVED' if continuous else 'GAPPED',delta_quality=flow.get('delta_quality'))
    elif flow:status('flow','STALE')

    book=ctx.get('book') or {}
    if book.get('quality')=='SAMPLED_SNAPSHOT' and fresh(book.get('observed_at'),t,60):
        full=0
        for key,label in [('0.0025','025'),('0.005','05')]:
            w=(book.get('windows') or {}).get(key,{})
            if w.get('quality')=='SNAPSHOT':
                full+=1
                for field,source in [('imbalance','imbalance'),('bid_usdt','bid_notional'),('ask_usdt','ask_notional')]:put('book',f'{field}_{label}',w.get(source))
        for side in ('bid','ask'):
            wall=book.get('largest_'+side)
            if isinstance(wall,(list,tuple)) and len(wall)==2:
                p,q=map(numeric,wall)
                if p is not None and q is not None and p>0 and q>0:
                    put('book',f'largest_{side}_usdt',p*q)
                    put('book',f'{side}_wall_distance_close',p/o.price-1)
        status('book','SAMPLED_SNAPSHOT' if full==2 else 'PARTIAL',complete_windows=full,
               wall_persistence='UNAVAILABLE')
    elif book:status('book','STALE')

    liquidations=ctx.get('liquidations') or {}
    if liquidations.get('quality')=='PARTIAL':
        # Binance sampled liquidation stream is never labelled complete.
        received=liquidations.get('observed_at',ctx.get('observed_at'))
        if fresh(received,t,60):
            value=numeric(liquidations.get('observed_notional'))
            ready=liquidations.get('window_ready_1h') is True
            if value is not None and (value>0 or ready):put('liquidations','observed_total_1h_usdt',value)
            if liquidations.get('window_ready_5m') is True:
                for side in ('long','short'):put('liquidations',f'{side}_observed_5m_usdt',(liquidations.get('by_side_5m') or {}).get(side.upper()))
            status('liquidations','PARTIAL',source='SAMPLED_EXCHANGE_STREAM',zero_requires_observed_window=True)

    patterns=ctx.get('patterns')
    if isinstance(patterns,list):
        groups={p:[] for p in PATTERNS};rejected=0
        for p in patterns:
            stamp=timestamp(p.get('timestamp'));confirmed=timestamp(p.get('confirmed_at'))
            if p.get('pattern_type') not in groups or stamp is None or stamp>o.candle_closed_at:
                rejected+=1;continue
            if p.get('state')=='CONFIRMED' and (confirmed is None or confirmed>o.candle_closed_at):
                rejected+=1;continue
            if (p.get('data_quality') or {}).get('state')=='UNUSABLE':rejected+=1;continue
            groups[p['pattern_type']].append(p)
        atr=numeric(o.core.get('f_5m_atr_fraction'))
        atr=atr*o.price if atr is not None and atr>0 else None
        for name,ps in groups.items():
            # The current candle-only detector receives no derivative/flow inputs.
            # An absent derivative pattern is NOT an observed negative example.
            if name in ('OI_EXPANSION','CVD_DIVERGENCE','LIQUIDATION_REVERSAL') and not ps:continue
            prefix=name.lower()+'_'
            for field,value in [('count',len(ps)),('bullish',sum(p.get('direction')=='BULLISH' for p in ps)),
                  ('bearish',sum(p.get('direction')=='BEARISH' for p in ps)),('confirmed',sum(p.get('state')=='CONFIRMED' for p in ps)),
                  ('developing',sum(p.get('state') in ('DEVELOPING','CONFIRMING') for p in ps))]:
                # If invalid/future records were supplied, absence is not known.
                if ps or not rejected:put('patterns',prefix+field,value)
            scores=[numeric(p.get('quality')) for p in ps];scores=[v for v in scores if v is not None]
            if scores:put('patterns',prefix+'quality_max',max(scores))
            levels=[numeric(p.get('invalidation_level')) for p in ps];levels=[v for v in levels if v is not None]
            if levels and atr:put('patterns',prefix+'invalidation_distance_atr',min(abs(o.price-v)/atr for v in levels))
        status('patterns','PARTIAL',rejected=rejected,derivative_detectors='UNAVAILABLE',
               note='Detector state/quality, not calibrated win probability')
    for symbol,group in [('BTCUSDT','cross_btc'),('ETHUSDT','cross_eth')]:
        other=(cross or {}).get(symbol)
        if other and fresh(other.candle_closed_at,other.available_at,90) and other.available_at<=t and fresh(other.candle_closed_at,t,600):
            for name in CROSS_FIELDS:put(group,name.removeprefix('f_'),other.core.get(name))
            own,ref=numeric(o.core.get('f_5m_return_atr_3')),numeric(other.core.get('f_5m_return_atr_3'))
            if own is not None and ref is not None:put(group,'relative_return_atr_3',own-ref)
            status(group,'OBSERVED',candle_closed_at=other.candle_closed_at,available_at=other.available_at)
    return FeatureSnapshot(o.symbol,o.candle_closed_at,t,math.ceil(t/60)*60,
                           values,quality,o.source)
