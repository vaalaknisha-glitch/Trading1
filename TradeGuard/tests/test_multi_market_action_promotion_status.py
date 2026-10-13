import json
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from backend.multi_market import action_learning as learning
from backend.multi_market import entry_gate
from backend.multi_market.store import Store


def model(value):
    return DummyRegressor(strategy='constant',constant=value).fit([[0]], [value])


@pytest.fixture
def training_run(tmp_path,monkeypatch):
    model_path=tmp_path/'policy.joblib';report_path=tmp_path/'status.json'
    db_path=tmp_path/'state.sqlite'
    store=Store(db_path)
    store.db.execute('CREATE TABLE policy_episodes(id TEXT)');store.db.commit();store.db.close()
    monkeypatch.setattr(learning,'DIRECTORY',tmp_path)
    monkeypatch.setattr(learning,'MODEL',model_path)
    monkeypatch.setattr(learning,'REPORT',report_path)
    monkeypatch.setattr(learning,'Store',lambda:Store(db_path))
    monkeypatch.setattr(learning,'time',SimpleNamespace(time=lambda:10000.))

    def arrays(count,start):
        result={}
        for head in ('entry','hold'):
            opened=np.arange(count,dtype=float)+start
            result.update({head+'_x':opened[:,None],head+'_y':np.zeros(count),
                head+'_opened':opened,head+'_end':opened+.5})
        return result

    meta=dict(names=['f_x'],core_names=['f_x'],sources=[],contract={},fidelity='test')
    monkeypatch.setattr(learning,'prepare_history',lambda c:(arrays(10,0),meta))
    monkeypatch.setattr(learning,'live_arrays',lambda store:arrays(400,100))
    # These tests isolate promotion dates; the economic gate has its own tests.
    audit=SimpleNamespace(support=lambda:{'ready':True},signal_times=np.array([9999.]),asof=10000.)
    monkeypatch.setattr(entry_gate,'prepare',lambda *a:audit)
    monkeypatch.setattr(entry_gate,'consume',lambda *a:None)

    def run(passed,old_meta,gate_pass=True,audit_time=9999.,ready=True,cadence_due=True):
        audit.signal_times=np.array([audit_time])
        audit.support=lambda:{'ready':ready}
        monkeypatch.setattr(entry_gate,'evaluate',lambda *a:dict(passed=gate_pass,reasons=[] if gate_pass else ['NONPOSITIVE_SELECTED_NET_R']))
        old=dict(entry=model(1),hold=model(2),meta=old_meta,names=['f_x'])
        joblib.dump(old,model_path)
        if not cadence_due:
            marker=Store(db_path)
            try:marker.set('action_last_attempt_rows',400)
            finally:marker.db.close()
        sequence=iter([('entry',3),('hold',4)] if ready else [('hold',4)])
        run.cuts={}
        def fit(*args):
            head,value=next(sequence)
            run.cuts[head]=args[4]
            return model(value),{'passed':passed[head]}
        monkeypatch.setattr(learning,'fit_head',fit)
        learning.run()
        return joblib.load(model_path),json.loads(report_path.read_text(encoding='utf8'))
    return run


def test_rejected_candidates_keep_active_heads_and_their_promotion_dates(training_run):
    bundle,status=training_run({'entry':False,'hold':False},
        {'created':200.,'head_promoted_at':{'entry':100.,'hold':200.}})
    assert bundle['entry'].predict([[0]]).tolist()==[1]
    assert bundle['hold'].predict([[0]]).tolist()==[2]
    assert status['state']=='CANDIDATE_REJECTED'
    assert status['entry_active'] and status['hold_active']
    assert status['head_promoted_at']=={'entry':100.,'hold':200.}
    assert status['created']==200.
    assert status['last_attempt_at']==10000.
    assert status['promoted_heads']==[]


def test_partial_promotion_dates_only_the_replaced_head(training_run):
    bundle,status=training_run({'entry':True,'hold':False},
        {'created':200.,'head_promoted_at':{'entry':100.,'hold':200.}})
    assert bundle['entry'].predict([[0]]).tolist()==[3]
    assert bundle['hold'].predict([[0]]).tolist()==[2]
    assert status['state']=='PROMOTED'
    assert status['head_promoted_at']=={'entry':10000.,'hold':200.}
    assert status['created']==status['last_attempt_at']==10000.
    assert status['promoted_heads']==['entry']


def test_legacy_attempt_time_is_not_reused_as_a_promotion_date(training_run):
    bundle,status=training_run({'entry':False,'hold':False},{'created':9000.})
    assert status['head_promoted_at']=={'entry':None,'hold':None}
    assert status['created'] is None
    assert status['last_attempt_at']==10000.
    assert bundle['entry'].predict([[0]]).tolist()==[1]


def test_better_mse_cannot_promote_entry_with_failed_net_return_gate(training_run):
    bundle,status=training_run({'entry':True,'hold':False},
        {'created':200.,'head_promoted_at':{'entry':100.,'hold':200.}},gate_pass=False)
    assert bundle['entry'].predict([[0]]).tolist()==[1]
    assert status['heads']['entry']['predictive_passed']
    assert not status['heads']['entry']['passed']
    assert status['heads']['entry']['gate']['reasons']==['NONPOSITIVE_SELECTED_NET_R']
    assert status['head_promoted_at']['entry']==100.


def test_entry_training_cut_cannot_advance_into_fresh_audit(training_run):
    training_run({'entry':True,'hold':False},{},audit_time=150.)
    assert training_run.cuts['entry']==150.
    assert training_run.cuts['hold']>150.


def test_collecting_fresh_audit_keeps_entry_and_trains_hold_as_before(training_run):
    bundle,status=training_run({'entry':False,'hold':False},
        {'created':100.,'head_promoted_at':{'entry':100.,'hold':None}},ready=False)
    assert list(training_run.cuts)==['hold']
    assert bundle['entry'].predict([[0]]).tolist()==[1]
    assert status['head_promoted_at']['entry']==100.
    assert status['state']=='COLLECTING_ENTRY_AUDIT'
    assert status['heads']['entry']['gate']['reasons']==['INSUFFICIENT_FRESH_SUPPORT']


def test_collection_status_is_published_without_retraining_or_changing_dates(training_run):
    bundle,status=training_run({'entry':False,'hold':False},
        {'created':100.,'last_attempt_at':200.,'head_promoted_at':{'entry':100.,'hold':None}},ready=False,cadence_due=False)
    assert training_run.cuts=={}
    assert bundle['entry'].predict([[0]]).tolist()==[1]
    assert status['head_promoted_at']['entry']==100.
    assert status['last_attempt_at']==200.
    assert status['entry_gate_pending']['state']=='COLLECTING_FRESH_AUDIT'


def test_legacy_ready_status_reports_rejection_without_rewriting_file(tmp_path,monkeypatch):
    report=tmp_path/'status.json'
    legacy=dict(state='READY',created=9000.,heads={'entry':{'passed':False},'hold':{'passed':False}},
        entry_active=True,hold_active=True)
    original=json.dumps(legacy);report.write_text(original,encoding='utf8')
    monkeypatch.setattr(learning,'REPORT',report)
    status=learning.Policy().status()
    assert status['state']=='CANDIDATE_REJECTED'
    assert status['last_attempt_at']==9000.
    assert status['created'] is None
    assert status['head_promoted_at']=={'entry':None,'hold':None}
    assert status['entry_active'] and status['hold_active']
    assert report.read_text(encoding='utf8')==original
