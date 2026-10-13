import copy
import numpy as np
import pytest
from backend.ada_bot import cross_market as c
from backend.ada_bot.night_search import read


def test_daily_coverage_and_taker_validation():
    day=1758931200
    rows=[[int((day+i*60)*1000),'1','1.1','.9','1','100',0,0,10,'40'] for i in range(1440)]
    c.validate_day(rows, day)
    with pytest.raises(ValueError): c.validate_day(rows[:-1],day)
    bad=copy.deepcopy(rows);bad[9][9]='101'
    with pytest.raises(ValueError): c.validate_day(bad,day)


def test_target_identity_injection_scoped(tmp_path,monkeypatch):
    original_root=c.feature_module.ROOT; original_candle=c.feature_module.Candle
    monkeypatch.setattr(c,'HOME',tmp_path/'HBAR')
    def prepare(folder,notify):
        assert c.feature_module.ROOT==tmp_path/'HBAR'
        candle=c.feature_module.Candle(symbol='ADAUSDT',interval='5',timestamp=1759190400000,
                                      open=1,high=1,low=1,close=1,volume=1,turnover=1)
        assert candle.symbol=='HBARUSDT'
        return {},{'source':'old'}
    monkeypatch.setattr(c.feature_module,'prepare',prepare)
    _,manifest=c.prepare_target(tmp_path)
    assert manifest['symbol']=='HBARUSDT'
    assert c.feature_module.ROOT==original_root and c.feature_module.Candle is original_candle


def test_seed_fitness_recomputed_and_restart_not_repeated(tmp_path,monkeypatch):
    g={'entry':[], 'exit':[]}
    seeds={'source_symbol':'ADAUSDT','source_generation':1429,'source_evaluated':45730,
           'parents':[{'genome':g,'folds':[{'marked_net_pct':99999}]}]}
    data={'times':np.arange(100)*300}
    metric=dict(closed_trades=25,net_bps_per_closed_trade=-1,mark_drawdown_pct=2,
                mean_hold_hours=3,marked_net_pct=-2)
    calls=[]
    def evaluate(*args): calls.append(args[3:]); return metric
    monkeypatch.setattr(c.engine,'evaluate',evaluate)
    assert c.import_seeds(tmp_path,data,{'features':[]},seeds,lambda _:None)
    db=c.engine.connect(tmp_path);state=c.engine.get_state(db);db.close()
    assert state['evaluated']==1 and all(f['marked_net_pct']==-2 for f in state['parents'][0]['folds'])
    assert len(calls)==4
    assert c.import_seeds(tmp_path,data,{'features':[]},seeds,lambda _:None)
    assert len(calls)==4
    assert read(tmp_path/'seed_validation.json')['imported_source_fitness'] is False
