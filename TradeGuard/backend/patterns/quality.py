"""Quality is assessed before evidence or scores; absence has no neutral vote."""
from .models import EvidenceQuality


def assess(frame,config):
    s=frame.market.structure;f=frame.flow;d=frame.derivatives
    sources={};disabled={}
    def source(name,ok,reason):
        sources[name]='READY' if ok else reason
        if not ok:disabled[name]=reason
    source('candles',s.bars_processed>=config.min_history and frame.history_contiguous,'INSUFFICIENT_HISTORY' if s.bars_processed<config.min_history else 'GAPPED')
    source('structure',frame.candle.confirmed and s.status=='CONFIRMED','PROVISIONAL_STRUCTURE')
    flow_reason=('UNAVAILABLE' if not f else 'FUTURE' if f.timestamp>frame.timestamp else 'STALE' if (frame.timestamp-f.timestamp).total_seconds()>120 else str(f.data_continuity) if f.data_continuity!='COMPLETE' else str(f.data_quality) if f.data_quality!='LIVE' else 'PARTIAL' if not f.bucket or not f.bucket.complete or f.bucket.delta_percent is None or f.cvd_change_5m is None else 'READY')
    source('order_flow',flow_reason=='READY',flow_reason)
    # Exchange book time can lead the local clock in live operation. Replay must
    # still reject evidence newer than its as-of time, even if labelled LIVE.
    book_as_of=frame.live_book_as_of or frame.timestamp
    book_reason=(
        'UNAVAILABLE' if not f or not f.book.valid or f.book.timestamp is None
        else 'FUTURE' if frame.live_book_as_of is None and (f.timestamp>frame.timestamp or f.book.timestamp>frame.timestamp)
        else 'STALE' if (book_as_of-f.timestamp).total_seconds()>120 or (book_as_of-f.book.timestamp).total_seconds()>120
        else str(f.book.data_quality) if f.book.data_quality!='LIVE'
        else 'PARTIAL' if not f.book.windows or not f.book.windows[0].complete
        else 'READY'
    )
    source('orderbook',book_reason=='READY',book_reason)
    for name in ['oi','funding','ratio']:
        reason=('UNAVAILABLE' if not d else 'FUTURE' if d.timestamp>frame.timestamp else 'STALE' if (frame.timestamp-d.timestamp).total_seconds()>120 else str(d.data_quality.get(name,'UNAVAILABLE')))
        stamp=getattr(d,name+'_timestamp',None)
        if stamp and stamp>frame.timestamp:reason='FUTURE'
        value=(d.oi.value if name=='oi' else d.funding.value if name=='funding' else d.long_short_ratio) if d else None
        if reason=='LIVE' and value is None:reason='PARTIAL'
        if name=='funding' and d and d.current_funding is not None and d.data_quality.get('current_ticker')!='LIVE':reason='STALE'
        source(name,reason=='LIVE',reason)
    liquidation_reason=('UNAVAILABLE' if not d else 'FUTURE' if d.timestamp>frame.timestamp else 'STALE' if (frame.timestamp-d.timestamp).total_seconds()>120 else str(d.liquidations.data_quality) if d.liquidations.data_quality!='LIVE' else 'PARTIAL' if not d.liquidations.complete else 'READY')
    source('liquidations',liquidation_reason=='READY',liquidation_reason)
    source('mtf',bool(frame.mtf.frames) and not frame.mtf.missing,'PARTIAL')
    ready=len(sources)-len(disabled);coverage=ready/len(sources)
    state='UNUSABLE' if 'candles' in disabled else 'DEGRADED' if 'structure' in disabled else 'COMPLETE' if not disabled else 'GOOD' if coverage>=.8 else 'PARTIAL' if coverage>=.4 else 'DEGRADED'
    return EvidenceQuality(state=state,coverage=coverage,sources=sources,disabled=disabled,reasons=tuple(f'{k}: {v}' for k,v in disabled.items()))
