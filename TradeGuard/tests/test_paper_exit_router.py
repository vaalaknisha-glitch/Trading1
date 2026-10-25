import hashlib
import json
from types import SimpleNamespace
import joblib
import numpy as np
import pytest
from backend.multi_market.paper_exit_router import PaperExitRouter,write_json,digest
from backend.multi_market.config import Settings
from backend.multi_market.dynamic_exit import ACTIONS
from backend.multi_market.exit_learning import ExitPolicy
from backend.multi_market.experience import new_episode
from backend.multi_market.store import dump


class Constant:
    def __init__(self,value):self.value=value
    def predict(self,x):return np.full(len(x),self.value)


def bundle(action='KEEP'):
    c=Settings()
    return dict(names=['f_5m_atr_fraction'],models={a:Constant(1 if a==action else -1) for a in ACTIONS[:-1]},
                meta=dict(created=100.,active=False,observed_until=100.,
                          contract={k:c.model_dump()[k] for k in ('initial_atr','trail_atr','reward_r','max_hold_hours','fee','slippage')}))


def setup(tmp_path):
    root=tmp_path/'router';experiment=tmp_path/'experiment';experiment.mkdir()
    legacy=ExitPolicy();legacy.bundle=bundle()
    write_json(root/'control.json',dict(enabled=True,pending_root=str(experiment)))
    return root,experiment,legacy


def candidate(experiment,b=None):
    b=b or bundle('PROTECT')
    manifest=dict(version='FORCE_ACTION_THEN_REDECIDE_5M_V2',names=b['names'])
    protocol=hashlib.sha256(dump(manifest).encode()).hexdigest()
    write_json(experiment/'manifest.json',manifest)
    joblib.dump(b,experiment/'candidate.joblib')
    sha=digest(experiment/'candidate.joblib')
    write_json(experiment/'candidate.json',dict(sha256=sha,protocol_sha256=protocol))
    write_json(experiment/'summary.json',dict(state='EVALUATED_NOT_DEPLOYED',candidate_sha256=sha,
        protocol_sha256=protocol,audit=dict(pairs=184,candidate_mean_r=-.1,time_groups=36,utc_days=3,difference_r=0.,
        candidate_minus_rule_r=.1,candidate_minus_rule_se=.02,teacher_minus_rule_r=0.,teacher_minus_rule_se=.02)))


def audit(path,**values):
    value=json.loads((path/'summary.json').read_text());value['audit'].update(values);write_json(path/'summary.json',value)


def position():
    return new_episode('X','LONG',100,100,1,0,Settings(),{})


def test_disabled_and_waiting_do_not_change_legacy_or_pinned_positions(tmp_path):
    root,experiment,legacy=setup(tmp_path)
    p=position();r=PaperExitRouter(legacy,Settings(),tmp_path/'disabled')
    assert not r.load({'X':p}) and 'exit_policy_version' not in p
    r=PaperExitRouter(legacy,Settings(),root)
    assert r.load({'X':p}) and r.status()['state']=='WAITING'
    assert p['exit_policy_mode']=='LEGACY'
    assert r.decide({'f_5m_atr_fraction':.01},p,100,300,1)['action']=='KEEP'


def test_real_positions_never_use_unaudited_legacy_fallback(tmp_path):
    root,experiment,legacy=setup(tmp_path);f={'f_5m_atr_fraction':.01}
    disabled=PaperExitRouter(legacy,Settings(),tmp_path/'disabled');p=position()
    assert disabled.decide(f,p,100,300,1)['action']=='KEEP'  # PAPER unchanged
    assert disabled.decide(f,p,100,300,1,research=False) is None  # REAL: legacy failed its audit -> rule-based exit
    r=PaperExitRouter(legacy,Settings(),root);r.load({});p=position();r.pin(p)  # no activation yet: legacy pin
    assert p['exit_policy_mode']=='LEGACY'
    assert r.decide(f,p,100,300,1)['action']=='KEEP' and r.decide(f,p,100,300,1,research=False) is None
    candidate(experiment);r.load({});p=position();r.pin(p)  # an activated sequential version is used as pinned
    assert p['exit_policy_mode']=='SEQUENTIAL_PAPER' and r.decide(f,p,100,300,1,research=False)['action']=='PROTECT'


def test_activate_only_new_positions_and_restore_immutable_old_versions(tmp_path):
    root,experiment,legacy=setup(tmp_path);candidate(experiment)
    old=position();r=PaperExitRouter(legacy,Settings(),root)
    assert r.load({'X':old})
    assert r.status()['state']=='SEQUENTIAL_PAPER'
    new=position();r.pin(new)
    assert new['exit_policy_version']!=old['exit_policy_version']
    assert new['exit_policy_mode']=='SEQUENTIAL_PAPER'
    assert r.decide({},old,100,300,1)['action']=='KEEP'
    assert r.decide({},new,100,300,1)['action']=='PROTECT'
    legacy.bundle=bundle('RIDE')
    restored=PaperExitRouter(legacy,Settings(),root);restored.load({'X':old,'Y':new})
    assert restored.decide({},old,100,300,1)['action']=='KEEP'
    assert restored.decide({},new,100,300,1)['action']=='PROTECT'
    assert legacy.bundle['models']['RIDE'].value==1  # PAPER never overwrote REAL/legacy.


@pytest.mark.parametrize('fault',['hash','contract','incomplete','invalidated','protocol'])
def test_bad_candidates_never_activate(tmp_path,fault):
    root,experiment,legacy=setup(tmp_path)
    b=bundle('PROTECT')
    if fault=='contract':b['meta']['contract']['fee']=.002
    candidate(experiment,b)
    if fault=='hash':(experiment/'candidate.joblib').write_bytes(b'bad')
    if fault=='invalidated':write_json(experiment/'validation_rejection.json',{})
    if fault in ('incomplete','protocol'):
        path=experiment/'summary.json';value=json.loads(path.read_text())
        if fault=='incomplete':value['audit']['pairs']=0
        else:value['protocol_sha256']='wrong'
        write_json(path,value)
    r=PaperExitRouter(legacy,Settings(),root);p=position();r.load({'X':p})
    assert r.status()['state']=='ERROR' and not r.activation
    assert p['exit_policy_mode']=='LEGACY'


def test_missing_pinned_policy_does_not_silently_switch_model(tmp_path):
    root,experiment,legacy=setup(tmp_path);candidate(experiment)
    r=PaperExitRouter(legacy,Settings(),root);r.load({})
    p=position();p['exit_policy_version']='0'*64
    assert r.decide({},p,100,300,1) is None
    assert r.error


@pytest.mark.parametrize('difference,activates',[(-.01,False),(0.,False),(.02,True)])
def test_successor_replaces_active_model_only_if_better(tmp_path,difference,activates):
    root,experiment,legacy=setup(tmp_path);candidate(experiment)
    r=PaperExitRouter(legacy,Settings(),root);r.load({})
    first=r.activation['version']
    successor=tmp_path/'cycles'/'5000_abc';successor.mkdir(parents=True)
    candidate(successor,bundle('RIDE'))
    audit(successor,difference_r=difference,teacher_minus_rule_r=.1)  # the active model beats the rule
    write_json(root/'control.json',dict(enabled=True,pending_root=str(successor)))
    r.load({});p=position();r.pin(p)
    assert (r.activation['version']!=first)==activates and r.error is None
    assert r.decide({},p,100,300,1)['action']==('RIDE' if activates else 'PROTECT')
    if not activates:
        control=json.loads((root/'control.json').read_text())
        assert control['pending_root']==str(experiment) and control['last_rejected']['data_end']==5000.
        assert r.status()['last_rejected']['reason']=='NOT_BETTER_THAN_ACTIVE'


def successor(tmp_path,root,name='5000_abc',action='RIDE',**values):
    path=tmp_path/'cycles'/name;path.mkdir(parents=True)
    candidate(path,bundle(action));audit(path,**values)
    write_json(root/'control.json',dict(enabled=True,pending_root=str(path)))
    return path


def test_rule_exit_replaces_model_that_does_not_beat_it(tmp_path):
    root,experiment,legacy=setup(tmp_path);candidate(experiment)
    r=PaperExitRouter(legacy,Settings(),root);r.load({})
    first=r.activation['version'];old=position();r.pin(old)
    cycle=successor(tmp_path,root,candidate_minus_rule_r=.03,teacher_minus_rule_r=.01)  # both within 2 errors of the rule
    r.load({});new=position();r.pin(new)
    assert r.status()['state']=='RULE' and r.activation['teacher_version']==first
    assert new['exit_policy_version']=='RULE' and new['exit_policy_mode']=='RULE'
    assert r.decide({},new,100,300,1) is None and r.decide({},new,100,300,1,research=False) is None and r.error is None
    assert r.decide({},old,100,300,1)['action']=='PROTECT'  # open positions keep their model
    assert json.loads((root/'control.json').read_text())['pending_root']==str(cycle)
    # A later candidate that beats the rule takes over again.
    successor(tmp_path,root,'9000_abc','EXTEND',candidate_minus_rule_r=.1,teacher_minus_rule_r=-.2)
    r.load({});p=position();r.pin(p)
    assert r.activation['mode']=='SEQUENTIAL_PAPER' and r.decide({},p,100,300,1)['action']=='EXTEND'


def test_rule_stays_when_candidate_does_not_beat_it(tmp_path):
    root,experiment,legacy=setup(tmp_path);candidate(experiment)
    r=PaperExitRouter(legacy,Settings(),root);r.load({})
    successor(tmp_path,root,candidate_minus_rule_r=0.,teacher_minus_rule_r=0.);r.load({})
    successor(tmp_path,root,'9000_abc',candidate_minus_rule_r=.03,teacher_minus_rule_r=.5)
    r.load({});p=position();r.pin(p)
    assert r.activation['version']=='RULE' and r.status()['last_rejected']['reason']=='NOT_BETTER_THAN_RULE'


@pytest.mark.parametrize('values,reason',[(dict(utc_days=1,time_groups=13),'AUDIT_TOO_SHORT'),(None,'NO_RULE_COMPARISON')])
def test_unproven_audits_change_nothing(tmp_path,values,reason):
    root,experiment,legacy=setup(tmp_path);candidate(experiment)
    r=PaperExitRouter(legacy,Settings(),root);r.load({});first=r.activation['version']
    path=successor(tmp_path,root,**(values or {}))
    if values is None:
        value=json.loads((path/'summary.json').read_text())
        for k in ('candidate_minus_rule_r','candidate_minus_rule_se','teacher_minus_rule_r','teacher_minus_rule_se'):value['audit'].pop(k)
        write_json(path/'summary.json',value)
    r.load({})
    assert r.activation['version']==first and r.status()['last_rejected']['reason']==reason and r.error is None


def test_real_positions_keep_last_ai_model_while_paper_uses_rule(tmp_path):
    root,experiment,legacy=setup(tmp_path);candidate(experiment)
    r=PaperExitRouter(legacy,Settings(),root);r.load({});first=r.activation['version']
    real=position();r.pin(real,real=True)
    assert real['exit_policy_version']==first  # AI active: REAL and PAPER share the model
    successor(tmp_path,root,candidate_minus_rule_r=.03,teacher_minus_rule_r=.01);r.load({})
    paper,real=position(),position();r.pin(paper);r.pin(real,real=True)
    assert paper['exit_policy_version']=='RULE' and r.decide({},paper,100,300,1) is None
    assert real['exit_policy_version']==first and real['exit_policy_mode']=='SEQUENTIAL_PAPER'
    assert r.decide({},real,100,300,1,research=False)['action']=='PROTECT'
    models=r.status()['models']  # panel labels
    assert models['paper']['mode']=='RULE' and models['real']=={'mode':'SEQUENTIAL_PAPER','version':first[:7],'created':100.}
    # A candidate that beats the rule drives both again.
    successor(tmp_path,root,'9000_abc','EXTEND',candidate_minus_rule_r=.1,teacher_minus_rule_r=-.2);r.load({})
    paper,real=position(),position();r.pin(paper);r.pin(real,real=True)
    assert paper['exit_policy_version']==real['exit_policy_version']==r.activation['version']
