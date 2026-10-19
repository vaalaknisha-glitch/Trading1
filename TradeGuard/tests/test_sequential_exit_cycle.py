from types import SimpleNamespace
from pathlib import Path
import numpy as np
from backend.multi_market import sequential_exit_cycle as m
from backend.multi_market.config import Settings
from backend.multi_market.paper_exit_router import write_json


def test_successor_uses_activated_teacher_and_ignores_stale_unused_caches(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'HOME',tmp_path)
    old=tmp_path/'old';root=tmp_path/'paper_exit';version='a'*64
    write_json(old/'manifest.json',dict(sources=[dict(end=100000.)]))
    (root/'versions').mkdir(parents=True)
    (root/'versions'/(version+'.joblib')).write_bytes(b'activated sequential model')
    router=SimpleNamespace(enabled=True,error=None,settings=Settings(),root=root,
        activation=dict(experiment=str(old),version=version),control=dict(enabled=True,pending_root=str(old)),
        policy=lambda v:SimpleNamespace(bundle=dict(meta=dict(observed_until=100.))))
    folder=tmp_path/'candles';folder.mkdir()
    for name,end in [('A',400000),('B',400000),('STALE',1000)]:
        np.save(folder/(name+'.npy'),np.array([[end-60.,1,1,1,1]]))
    out=m.prepare_next(router)
    assert out is not None
    assert (out/'teacher.joblib').read_bytes()==b'activated sequential model'
    import json
    inv=json.loads((out/'source_inventory.json').read_text())
    assert inv['files']==['A.npy','B.npy'] and inv['previous_experiment_end']==100000.
    assert m.prepare_next(router)==out  # Interrupted successor resumes its own directory.
    write_json(out/'progress.json',dict(state='ERROR'))
    assert m.prepare_next(router) is None


def test_fresh_period_required_before_automatic_retraining(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'HOME',tmp_path)
    old=tmp_path/'old';write_json(old/'manifest.json',dict(sources=[dict(end=100000.)]))
    router=SimpleNamespace(enabled=True,error=None,settings=Settings(),root=tmp_path/'paper_exit',
        activation=dict(experiment=str(old),version='a'*64),control=dict(pending_root=str(old)),
        policy=lambda v:SimpleNamespace(bundle=dict(meta=dict(observed_until=100.))))
    folder=tmp_path/'candles';folder.mkdir()
    np.save(folder/'A.npy',np.array([[100000.,1,1,1,1]]))
    assert m.prepare_next(router) is None
    assert router.control['pending_root']==str(old)


def test_rejected_successor_waits_a_day_of_new_data(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'HOME',tmp_path)
    old=tmp_path/'old';write_json(old/'manifest.json',dict(sources=[dict(end=100000.)]))
    root=tmp_path/'paper_exit';(root/'versions').mkdir(parents=True);(root/'versions'/('a'*64+'.joblib')).write_bytes(b'm')
    router=SimpleNamespace(enabled=True,error=None,settings=Settings(),root=root,
        activation=dict(experiment=str(old),version='a'*64),
        control=dict(pending_root=str(old),last_rejected=dict(data_end=400000.)),
        policy=lambda v:SimpleNamespace(bundle=dict(meta=dict(observed_until=100.))))
    folder=tmp_path/'candles';folder.mkdir()
    for name in ('A','B'):np.save(folder/(name+'.npy'),np.array([[400000.+3600,1,1,1,1]]))
    assert m.prepare_next(router) is None
    for name in ('A','B'):np.save(folder/(name+'.npy'),np.array([[400000.+86400,1,1,1,1]]))
    assert m.prepare_next(router) is not None
