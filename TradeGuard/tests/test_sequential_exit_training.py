import copy
import json
import sqlite3
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

from backend.multi_market import sequential_exit_training as m
from backend.multi_market.config import Settings


def test_planned_keeps_entire_episode_and_teacher_cutoff_together():
    times = np.arange(0, 12 * 86400, 7200, dtype=float)
    market = SimpleNamespace(times=times, minutes=np.array([[0.], [times[-1]+7200.]]))
    c = Settings(max_hold_hours=6)
    meta = dict(sampling_seconds=7200, teacher_cutoff=4*86400, audit_cut=8*86400)
    train = market.times[m.planned(market, c, meta, 'TRAIN')]
    audit = market.times[m.planned(market, c, meta, 'AUDIT')]
    assert np.all(train > meta['teacher_cutoff'])
    assert np.all(train+6*3600 < meta['audit_cut'])
    assert np.all(audit >= meta['audit_cut'])
    assert not set(train) & set(audit)
    assert meta['audit_cut']-7200 not in train


def test_resume_matches_uninterrupted_and_freezes_before_audit(tmp_path, monkeypatch):
    meta = dict(settings=Settings().model_dump(), sources=[dict(file='X.npy')],
                limitations=[], fidelity='fixture', created=0)
    events = []
    monkeypatch.setattr(m, 'freeze', lambda root:meta)
    monkeypatch.setattr(m, 'verify', lambda *args:None)
    monkeypatch.setattr(m, 'BatchedPolicy', lambda bundle:bundle)
    monkeypatch.setattr(m, 'load_market', lambda *args:SimpleNamespace(times=np.array([0., 100.])))
    monkeypatch.setattr(m, 'planned', lambda market,c,meta,stage:[0] if stage=='TRAIN' else [1])

    def labels(*args, **kw):
        events.append('label')
        return dict(states=[])

    def candidate(root, *args):
        events.append('freeze')
        return 'candidate', dict(sha256='x', protocol_sha256='y')

    def episode(*args, **kw):
        assert 'freeze' in events
        events.append('audit')
        return dict(reward=1 if args[4]=='candidate' else -1)

    monkeypatch.setattr(m, 'episode_labels', labels)
    monkeypatch.setattr(m, 'candidate', candidate)
    monkeypatch.setattr(m, 'episode', episode)
    for name in ('resumed','full'):
        root = tmp_path/name
        root.mkdir()
        joblib.dump('teacher', root/'teacher.joblib')
    m.run(tmp_path/'resumed', max_jobs=1)
    assert events == ['label']
    m.run(tmp_path/'resumed')
    assert events.count('label') == 2
    assert events.index('freeze') < events.index('audit')
    previous = list(events)
    m.run(tmp_path/'resumed')
    assert events == previous  # Completed run neither fits nor evaluates twice.
    m.run(tmp_path/'full')
    a = json.loads((tmp_path/'resumed/summary.json').read_text())
    b = json.loads((tmp_path/'full/summary.json').read_text())
    assert a['audit'] == b['audit'] and a['counts'] == b['counts']
    assert a['audit']['difference_r'] == 2 and not a['deployed']
    meta['changed'] = True
    with pytest.raises(ValueError, match='protocol mismatch'):
        m.run(tmp_path/'resumed')


def test_unavailable_labels_are_not_zero_filled(tmp_path, monkeypatch):
    meta = dict(settings=Settings().model_dump(), sources=[dict(file='X.npy')])
    monkeypatch.setattr(m, 'freeze', lambda root:meta)
    monkeypatch.setattr(m, 'verify', lambda *args:None)
    monkeypatch.setattr(m, 'BatchedPolicy', lambda bundle:bundle)
    monkeypatch.setattr(m, 'load_market', lambda *args:SimpleNamespace(times=np.array([0., 100.])))
    monkeypatch.setattr(m, 'planned', lambda *args:[0,1])
    def missing(*args, **kw):
        raise m.IncompletePath('missing quotes')
    monkeypatch.setattr(m, 'episode_labels', missing)
    joblib.dump({}, tmp_path/'teacher.joblib')
    m.run(tmp_path, max_jobs=1)
    with sqlite3.connect(tmp_path/'checkpoint.sqlite') as db:
        status, body = db.execute('select status,body from jobs').fetchone()
    assert status == 'UNAVAILABLE'
    assert json.loads(body) == {'reason':'missing quotes'}


def test_candidate_ignores_audit_rows_and_is_immutable_after_freeze(tmp_path, monkeypatch):
    import backend.multi_market.action_learning as learning
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE jobs(stage,symbol,opened,side,status,body)')
    data = [dict(x=[float(i)], y=[float(i)]*4, opened=float(i), end=float(i+.5)) for i in range(500)]
    db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?)', ('TRAIN','X',0,'LONG','COMPLETE',json.dumps(dict(states=data))))
    poisoned = copy.deepcopy(data)
    for r in poisoned:r['x'] = [99999.]
    db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?)', ('AUDIT','X',1000,'LONG','COMPLETE',json.dumps(dict(states=poisoned))))
    calls = []
    def fit(x,y,opened,ends,cut):
        assert x.max() == 499 and ends.max() < 500
        assert cut == 350
        calls.append(True)
        return 'model', dict(passed=True)
    monkeypatch.setattr(learning, 'fit_head', fit)
    meta = dict(target='sequential',teacher_sha256='teacher',names=['x'],settings=Settings().model_dump())
    bundle, info = m.candidate(tmp_path, db, meta, 'protocol')
    assert len(calls) == 4 and not info['deployed'] and info['observed_until']==499.5
    m.candidate(tmp_path, db, meta, 'protocol')
    assert len(calls)==4
    (tmp_path/'candidate.joblib').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Candidate checkpoint changed'):
        m.candidate(tmp_path, db, meta, 'protocol')
    db.close()


def test_protocol_detects_dependency_settings_and_data_changes(tmp_path, monkeypatch):
    (tmp_path/'sources').mkdir()
    (tmp_path/'teacher.joblib').write_bytes(b'teacher')
    (tmp_path/'sources/X.npy').write_bytes(b'data')
    (tmp_path/'settings.json').write_text('{}')
    deps = dict(replay='a')
    monkeypatch.setattr(m, 'dependencies', lambda:deps)
    meta = dict(version=m.VERSION,dependencies=dict(deps),settings={},
                teacher_sha256=m.sha(tmp_path/'teacher.joblib'),
                sources=[dict(file='X.npy',sha256=m.sha(tmp_path/'sources/X.npy'))])
    m.verify(tmp_path, meta)
    deps['replay']='b'
    with pytest.raises(ValueError, match='protocol/code'):
        m.verify(tmp_path, meta)
    deps['replay']='a'
    (tmp_path/'settings.json').write_text('{"risk":2}')
    with pytest.raises(ValueError, match='settings'):
        m.verify(tmp_path, meta)
    (tmp_path/'settings.json').write_text('{}')
    (tmp_path/'sources/X.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='source'):
        m.verify(tmp_path, meta)


def test_audit_compares_with_rule_exit_clips_outliers_and_counts_time_groups():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE jobs(stage TEXT,symbol TEXT,opened REAL,side TEXT,status TEXT,body TEXT)')
    rows = []
    for g in range(4):
        for side, (t, c, r) in zip(('LONG', 'SHORT'), ((.1, .3, 0.), (-.1, .1, 0.))):
            if g == 3 and side == 'LONG':
                t = -77896.  # near-zero ATR episode
            rows.append(('AUDIT', 'X', g * 7200., side, 'COMPLETE',
                         json.dumps(dict(teacher=dict(reward=t), candidate=dict(reward=c + g * .01), rule=dict(reward=r)))))
    db.executemany('INSERT INTO jobs VALUES (?,?,?,?,?,?)', rows)
    info = dict(protocol_sha256='p', sha256='s')
    a = m.summarize(db, dict(limitations=[], fidelity=''), info)['audit']
    assert a['time_groups'] == 4 and a['utc_days'] == 1 and a['teacher_mean_r'] >= -m.CLIP_R
    assert a['rule_mean_r'] == 0. and a['candidate_minus_rule_r'] == pytest.approx(.2 + .015)
    # Clustered over the 4 entry times: candidate group means .2,.21,.22,.23.
    assert a['candidate_minus_rule_se'] == pytest.approx(np.std([.2, .21, .22, .23], ddof=1) / 2)
    assert m.RulePolicy().decide_many({}, [{}, {}], 1, 0, 1) == [dict(action='KEEP')] * 2
