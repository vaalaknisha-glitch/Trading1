import json
import numpy as np
import pytest
from backend.ada_bot.sequence_learning.continuous import connect,record,resolve,statistics,pending_indices,forecast_kind,fetch


def test_only_new_fully_matured_rows_train():
    t=np.arange(1000)*300.; y=np.ones((1000,3,3));y[120]=np.nan
    idx=pending_indices(t,y,t[100],t[200])
    assert idx[0]==101 and idx[-1]==128 and 120 not in idx
    assert np.all(t[idx]+21600<=t[200])


def test_journal_immutable_backfill_separate_and_outcomes_delayed(tmp_path):
    path=tmp_path/'j.sqlite';db=connect(path)
    r=np.ones((3,3));p=np.array([.6,.5,.4])
    record(db,300,301,'LIVE','v1',r,p,r,p)
    record(db,300,302,'LIVE','v2',r*2,p*0,r,p)
    record(db,600,1000,'BACKFILL','v1',r,p,r,p)
    db.close();db=connect(path)
    assert db.execute('select model from forecasts where t=300').fetchone()[0]=='v1'
    times=np.array([300.,600.]);y=np.ones((2,3,3))
    resolve(db,times,y,21899)
    assert statistics(db)['matured_live']==0
    assert statistics(db)['brier_live'] is None
    resolve(db,times,y,21900)
    s=statistics(db)
    assert s['matured_live']==1 and s['backfill_predictions']==1
    np.testing.assert_allclose(s['brier_live'],[.16,.25,.36])


def test_late_predictions_not_presented_as_live():
    assert forecast_kind(300,301)=='LIVE'
    assert forecast_kind(300,321)=='BACKFILL'
    assert forecast_kind(300,299)=='BACKFILL'


@pytest.mark.asyncio
async def test_closed_minutes_only_and_restart_dedup(tmp_path):
    db=connect(tmp_path/'j.sqlite')
    class Feed:
        async def get(self,path,params):
            assert path=='/fapi/v1/klines'
            return [[t*1000,1,1,1,1,10,0,0,2,5,0,0] for t in (60,120,180)]
    last=await fetch(Feed(),db,0,181)
    assert last==120 and db.execute('select count(*) from minutes').fetchone()[0]==2
    assert await fetch(Feed(),db,last,181)==last
