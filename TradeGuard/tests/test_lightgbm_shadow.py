import json
import sqlite3

import numpy as np

from backend.multi_market.lightgbm_shadow import collect

T=1_800_000_000.


class Constant:
    def __init__(self,value):self.value=value
    def predict(self,x):return np.full(len(x),self.value)


def test_live_forecasts_deduplicate_and_do_not_write_source():
    source=sqlite3.connect(':memory:');log=sqlite3.connect(':memory:')
    source.execute('CREATE TABLE observations(symbol TEXT,candle REAL,available REAL,entry_after REAL,price REAL,source TEXT,vector BLOB)')
    log.execute('CREATE TABLE forecasts(symbol TEXT,candle REAL,recorded REAL,body TEXT,PRIMARY KEY(symbol,candle))')
    vector=np.asarray([3,np.nan],dtype='<f4').tobytes()
    source.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?)',('TESTUSDT',T,T+10,T+60,100,'DECISION_LOG',vector))
    source.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?)',('TESTUSDT',T,T+20,T+60,100,'LIVE_CAPTURE',vector))
    source.commit();source.execute('PRAGMA query_only=ON')
    models={side:(side+'_LGBM_EXTENDED',dict(side=side,names=['f_x','e_oi'],models=[Constant(.2),Constant(1),Constant(-2)],
        columns=[0,1],threads=1,contract=dict(minutes=60))) for side in ('LONG','SHORT')}
    before=source.total_changes
    result=collect(source,log,models,T+30)
    assert result['written']==1
    assert result['fresh_forecasts'][0]['available_at']==T+20
    assert result['fresh_forecasts'][0]['forecasts']['LONG']['missing_features']==1
    assert result['fresh_forecasts'][0]['forecasts']['SHORT']['status']=='RESEARCH_ONLY'
    assert collect(source,log,models,T+35)['written']==0
    assert collect(source,log,models,T+61)['fresh_forecasts']==[]
    assert collect(source,log,models,T+9)['fresh_forecasts']==[]
    assert source.total_changes==before
    body=json.loads(log.execute('SELECT body FROM forecasts').fetchone()[0])
    assert body['recorded_at']<=body['forecast_for_entry_at']
    assert body['status']=='RESEARCH_ONLY_NOT_AN_ORDER'

