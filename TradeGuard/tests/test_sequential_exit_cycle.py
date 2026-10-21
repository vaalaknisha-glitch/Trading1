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
    for name,end in [('A',700000),('B',700000),('STALE',1000)]:
        np.save(folder/(name+'.npy'),np.array([[end-60.,1,1,1,1]]))
    out=m.prepare_next(router)
    assert out is not None
    assert (out/'teacher.joblib').read_bytes()==b'activated sequential model'
    import json
    inv=json.loads((out/'source_inventory.json').read_text())
    assert inv['files']==['A.npy','B.npy'] and inv['previous_experiment_end']==100000.
    assert m.prepare_next(router)==out  # Interrupted successor resumes its own directory.
    write_json(out/'progress.json',dict(state='ERROR',error='MemoryError: boom'))
    assert m.prepare_next(router) is None
    # A failed cycle no longer blocks retraining: it is recorded as rejected and the active model stays the teacher.
    rejected=json.loads((out/'rejected.json').read_text())
    assert rejected['reason']=='TRAINING_ERROR' and rejected['error']=='MemoryError: boom' and rejected['data_end']==700000.
    assert router.control['pending_root']==str(old) and router.control['last_rejected']==rejected
    assert json.loads((root/'control.json').read_text())['pending_root']==str(old)
    for name in ('A','B'):np.save(folder/(name+'.npy'),np.array([[700000.+86400,1,1,1,1]]))
    again=m.prepare_next(router)
    assert again is not None and again!=out and router.control['pending_root']==str(again)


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
        control=dict(pending_root=str(old),last_rejected=dict(data_end=700000.)),
        policy=lambda v:SimpleNamespace(bundle=dict(meta=dict(observed_until=100.))))
    folder=tmp_path/'candles';folder.mkdir()
    for name in ('A','B'):np.save(folder/(name+'.npy'),np.array([[700000.+3600,1,1,1,1]]))
    assert m.prepare_next(router) is None
    for name in ('A','B'):np.save(folder/(name+'.npy'),np.array([[700000.+86400,1,1,1,1]]))
    assert m.prepare_next(router) is not None


def test_rule_exit_keeps_last_model_as_training_teacher(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'HOME',tmp_path)
    old=tmp_path/'old';write_json(old/'manifest.json',dict(sources=[dict(end=100000.)]))
    root=tmp_path/'paper_exit';(root/'versions').mkdir(parents=True);(root/'versions'/('b'*64+'.joblib')).write_bytes(b'teacher')
    used=[]
    router=SimpleNamespace(enabled=True,error=None,settings=Settings(),root=root,
        activation=dict(experiment=str(old),version='RULE',mode='RULE',teacher_version='b'*64),control=dict(pending_root=str(old)),
        policy=lambda v:used.append(v) or SimpleNamespace(bundle=dict(meta=dict(observed_until=100.))))
    folder=tmp_path/'candles';folder.mkdir()
    # Two days of fresh data are not enough for the audit; three are.
    for name in ('A','B'):np.save(folder/(name+'.npy'),np.array([[259300.+2*86400+21600,1,1,1,1]]))
    assert m.prepare_next(router) is None
    for name in ('A','B'):np.save(folder/(name+'.npy'),np.array([[259300.+m.AUDIT_DAYS*86400+21600,1,1,1,1]]))
    out=m.prepare_next(router)
    assert out.name.endswith('_'+'b'*12) and (out/'teacher.joblib').read_bytes()==b'teacher' and set(used)=={'b'*64}
