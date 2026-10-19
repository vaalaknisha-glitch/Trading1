import json
from datetime import datetime,timezone

import polars as pl
import pytest

from scripts.download_research_data import (SPECS,HOUR,ROOT,download_one,empty,load,missing_ranges,
    uncovered,report_one,universe,validate_output,years_before)
from backend.market.normalizer import normalize_klines

START=1_700_002_800_000 # exact UTC hourly boundary
START=(START//HOUR)*HOUR
ITEM=dict(symbol='TESTUSDT',launch_time=START,funding_interval_minutes=480)


class Fake:
    def __init__(self):self.calls=[];self.fail_at=None
    async def get_klines(self,symbol,interval,*,start,end,limit):
        self.calls.append((start,end))
        if len(self.calls)==self.fail_at:raise ConnectionError('interrupted')
        step=int(interval)*60_000
        rows=[[str(t),'1','2','.5','1.5','4','6'] for t in range(start,end+1,step)]
        return normalize_klines(list(reversed(rows))+rows[:1],symbol=symbol,interval=interval)


@pytest.mark.asyncio
async def test_bounded_pages_sorted_unique_and_cached_resume(tmp_path):
    client=Fake();spec=SPECS[0];end=START+1002*HOUR
    r=await download_one(client,tmp_path,ITEM,spec,START,end)
    assert len(client.calls)==2 and r['rows']==1002 and r['missing_rows']==0
    path=tmp_path/'TESTUSDT_klines_1h.parquet';frame=pl.read_parquet(path)
    assert frame['timestamp'].is_sorted() and frame['timestamp'].n_unique()==1002
    await download_one(client,tmp_path,ITEM,spec,START,end)
    assert len(client.calls)==2
    # Interior damage is repaired, not only the newest tail.
    frame.filter(pl.col('timestamp')!=START+20*HOUR).write_parquet(path)
    await download_one(client,tmp_path,ITEM,spec,START,end+HOUR)
    assert len(client.calls)==4
    assert load(path,spec,'TESTUSDT').height==1003


@pytest.mark.asyncio
async def test_interrupted_page_keeps_completed_data(tmp_path):
    client=Fake();client.fail_at=2;spec=SPECS[0];end=START+1002*HOUR
    with pytest.raises(ConnectionError):await download_one(client,tmp_path,ITEM,spec,START,end)
    assert pl.read_parquet(tmp_path/'TESTUSDT_klines_1h.parquet').height==1000
    client.fail_at=None
    result=await download_one(client,tmp_path,ITEM,spec,START,end)
    assert result['pages_requested']==1 and result['rows']==1002


@pytest.mark.asyncio
async def test_funding_backwards_checkpoint_and_variable_cadence(tmp_path):
    class Funding:
        def __init__(self):self.calls=[]
        async def request(self,path,params):
            self.calls.append(params.copy())
            stamps=[START+i*HOUR for i in range(405) if params['startTime']<=START+i*HOUR<=params['endTime']]
            return {'list':[dict(fundingRateTimestamp=str(t),fundingRate='-.0001') for t in sorted(stamps,reverse=True)[:200]]}
    client=Funding();spec=SPECS[2]
    r=await download_one(client,tmp_path,ITEM,spec,START,START+405*HOUR)
    assert len(client.calls)==3 and r['rows']==405 and r['missing_rows'] is None
    await download_one(client,tmp_path,ITEM,spec,START,START+405*HOUR)
    assert len(client.calls)==3
    await download_one(client,tmp_path,ITEM,spec,START,START+410*HOUR)
    assert len(client.calls)==4


@pytest.mark.asyncio
async def test_oi_cursor_and_native_units(tmp_path):
    class OI:
        async def request(self,path,params):
            assert params['intervalTime']=='1h'
            if not params.get('cursor'):return {'list':[dict(timestamp=str(START+HOUR),openInterest='12')],'nextPageCursor':'next'}
            return {'list':[dict(timestamp=str(START),openInterest='10')],'nextPageCursor':''}
    r=await download_one(OI(),tmp_path,ITEM,SPECS[3],START,START+2*HOUR)
    assert r['rows']==2
    df=pl.read_parquet(tmp_path/'TESTUSDT_oi_1h.parquet')
    assert df['open_interest'].to_list()==[10,12]
    assert df['single_open_interest'].null_count()==2


@pytest.mark.asyncio
async def test_no_future_or_out_of_range_data_accepted(tmp_path):
    class Bad(Fake):
        async def get_klines(self,*args,**kwargs):
            return await super().get_klines(*args,**{**kwargs,'end':kwargs['end']+HOUR})
    with pytest.raises(ValueError,match='outside'):await download_one(Bad(),tmp_path,ITEM,SPECS[0],START,START+HOUR)


@pytest.mark.asyncio
async def test_universe_uses_usdt_turnover_and_freezes_selection(tmp_path):
    class Markets:
        def __init__(self):self.calls=0
        async def request(self,path,params):
            self.calls+=1
            if path.endswith('instruments-info'):
                return dict(list=[dict(symbol=s,status='Trading',contractType=t,quoteCoin='USDT',settleCoin='USDT',launchTime=str(START))
                    for s,t in [('AUSDT','LinearPerpetual'),('BUSDT','LinearPerpetual'),('CUSDT','LinearFutures')]])
            return dict(list=[dict(symbol='AUSDT',turnover24h='100',volume24h='99999'),
                dict(symbol='BUSDT',turnover24h='200',volume24h='1'),dict(symbol='CUSDT',turnover24h='900')])
    client=Markets();selected=await universe(client,tmp_path,2)
    assert [r['symbol'] for r in selected]==['BUSDT','AUSDT']
    assert await universe(client,tmp_path,2)==selected and client.calls==2


def test_listing_period_and_closed_candles():
    r=report_one(empty(SPECS[0]),ITEM,SPECS[0],START-HOUR,START+HOUR+HOUR//2)
    assert r['expected_rows']==2 and r['unavailable_before_listing']==1 and r['missing_rows']==1


def test_ranges_dates_and_write_isolation():
    assert missing_ranges([START,START+2*HOUR],START,START+4*HOUR,HOUR)==[(START+HOUR,START+2*HOUR),(START+3*HOUR,START+4*HOUR)]
    assert uncovered(0,10,[[2,4],[4,6],[8,12]])==[(0,2),(6,8)]
    end=int(datetime(2024,2,29,tzinfo=timezone.utc).timestamp()*1000)
    assert datetime.fromtimestamp(years_before(end,3)/1000,timezone.utc).date().isoformat()=='2021-02-28'
    with pytest.raises(ValueError):validate_output(ROOT/'data/multi_market/research')

