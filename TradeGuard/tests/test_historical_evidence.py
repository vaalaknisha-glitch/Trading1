import asyncio
import gzip
import json
from datetime import datetime, timedelta, timezone
import pytest
from backend.shadow.replay.historical import (
    aggregate_archive, fetch_series, grid_coverage, load_evidence, size_guard, write_json,
)
from backend.derivatives.models import Observation
from backend.shadow.replay.engine import causal

START = datetime(2026, 9, 20, tzinfo=timezone.utc)


def cache(tmp_path):
    write_json(tmp_path/'request.json', dict(symbol='ADAUSDT', start=START.isoformat(), end=(START+timedelta(days=3)).isoformat()))
    for k in ('oi', 'ratio', 'funding_settlement'):
        write_json(tmp_path/(k+'.json'), [Observation(timestamp=START+timedelta(minutes=n), value=100+n if k=='oi' else .6 if k=='ratio' else .001, secondary=.4 if k=='ratio' else None).model_dump(mode='json') for n in (0, 5, 10, 15)])
    return tmp_path


def test_pagination_filters_and_no_progress():
    class Client:
        async def request(self, endpoint, params):
            upper=params['endTime']; lower=params['startTime']
            return {'list': [{'timestamp': str(t), 'openInterest': '123'} for t in sorted(range(int(START.timestamp()*1000), int((START+timedelta(minutes=30)).timestamp()*1000)+1, 300000), reverse=True) if lower<=t<=upper][:2]}
    rows=asyncio.run(fetch_series(Client(), 'oi', 'ADAUSDT', START, START+timedelta(minutes=30)))
    assert len(rows)==7
    assert [r['timestamp'] for r in rows]==sorted(r['timestamp'] for r in rows)
    class Bad:
        async def request(self,*args): return {'list':[{'timestamp':'1','openInterest':'123'}]}
    with pytest.raises(ValueError): asyncio.run(fetch_series(Bad(),'oi','ADAUSDT',START,START))


def test_gaps_and_funding_not_promoted(tmp_path):
    root=cache(tmp_path)
    evidence, audit=load_evidence(root,'ADAUSDT',START,START+timedelta(minutes=20))
    assert evidence[0].derivatives.current_oi==105
    assert evidence[-1].derivatives.current_oi is None
    assert evidence[-1].derivatives.data_quality['oi']=='UNAVAILABLE'
    for row in evidence:
        assert row.derivatives.current_funding is None
        assert row.derivatives.data_quality['funding']=='UNAVAILABLE'
        assert row.derivatives.liquidations.data_quality=='UNAVAILABLE'
        assert row.flow.bucket is None and row.flow.current_cvd is None
        assert not row.flow.book.valid
        assert causal(row.model_dump(),row.known_at)
    assert audit['oi']['coverage_percent']==75
    assert audit['oi']['largest_gap_seconds']==300


def test_archive_delta_cvd_dedup_no_future_and_missing_days(tmp_path):
    root=cache(tmp_path); path=tmp_path/'trades.gz'
    header='timestamp,symbol,side,size,price,trdMatchID\n'
    lines=[f'{START.timestamp()+60},ADAUSDT,Buy,3,2,a\n', f'{START.timestamp()+60},ADAUSDT,Buy,3,2,a\n', f'{START.timestamp()+120},ADAUSDT,Sell,1,2,b\n', f'{START.timestamp()+360},ADAUSDT,Buy,900,2,c\n']
    text=header+''.join(lines)
    with gzip.open(path,'wt',newline='') as f:f.write(text)
    day=aggregate_archive(path,'ADAUSDT','2026-09-20',len(text.encode()))
    assert day['duplicates']==1
    write_json(root/'minutes'/'2026-09-20.json',day)
    evidence,_=load_evidence(root,'ADAUSDT',START,START+timedelta(minutes=10))
    assert evidence[0].flow.bucket.delta==2
    assert evidence[0].flow.current_cvd==2
    assert evidence[1].flow.current_cvd==902
    assert evidence[0].flow.bucket.delta_percent==50
    assert evidence[0].flow.data_quality=='STALE'  # last trade >30s old, same live freshness rule
    again,_=load_evidence(root,'ADAUSDT',START,START+timedelta(minutes=5))
    assert again[0]==evidence[0]  # batch/prefix identical, no look-ahead
    missing,_=load_evidence(root,'ADAUSDT',START+timedelta(days=1,minutes=5),START+timedelta(days=1,minutes=10))
    assert missing[0].flow.current_cvd is None
    assert missing[0].flow.data_continuity=='GAPPED'


def test_missing_oi_sample_does_not_bridge_statistics(tmp_path):
    root=cache(tmp_path)
    rows=[Observation(timestamp=START+timedelta(minutes=n),value=100+n).model_dump(mode='json') for n in (0,5,15)]
    write_json(root/'oi.json',rows)
    evidence,_=load_evidence(root,'ADAUSDT',START,START+timedelta(minutes=15))
    assert evidence[1].derivatives.current_oi is None
    assert evidence[2].derivatives.oi.samples==1
    assert evidence[2].derivatives.oi.change is None


def test_archive_validation_and_stop_rule(tmp_path):
    for c,e in [(2_000_000_001,1),(1,5_000_000_001),(0,1)]:
        with pytest.raises(ValueError):size_guard([dict(available=True,compressed=c,extracted=e)])
    size_guard([dict(available=True,compressed=1,extracted=1)])
    path=tmp_path/'bad.gz'
    text='timestamp,symbol,side,size,price,trdMatchID\n0,ADAUSDT,Buy,3,2,a\n'
    with gzip.open(path,'wt') as f:f.write(text)
    with pytest.raises(ValueError):aggregate_archive(path,'ADAUSDT','2026-09-20',1000)


def test_cache_scope_and_gap_statistics(tmp_path):
    root=cache(tmp_path)
    with pytest.raises(ValueError):load_evidence(root,'BTCUSDT',START,START+timedelta(minutes=5))
    rows=[Observation(timestamp=START+timedelta(minutes=n),value=1) for n in [5,20]]
    report=grid_coverage(rows,START,START+timedelta(minutes=20),300)
    assert report['largest_gap_seconds']==600
    assert report['coverage_percent']==50
