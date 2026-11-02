import pytest
"""Owner 1.11 (plan «путь к $1500», stage 3): the yearly entry AI (scalp_year), on a small synthetic store."""
import json
import numpy as np
from backend.vivaly.bars import BarStore, C
from backend.vivaly.config import Settings
from vivaly_defaults import PLAN_1_11, defaults
from backend.vivaly import scalp, scalp_year, train
from test_vivaly import walk


def test_year_run_month_models_report_and_model(tmp_path, monkeypatch):
    monkeypatch.setattr(scalp, 'FOLDER', tmp_path / 'models' / 'scalp')          # no working model: vs_working says so
    monkeypatch.setattr(scalp, 'ROUNDS', 20)
    monkeypatch.setattr(scalp_year, 'FOLDER', tmp_path / 'models' / 'scalp_year')
    monkeypatch.setattr(scalp_year, 'REPORT', tmp_path / 'scalp_year.json')
    monkeypatch.setattr(scalp_year, 'REQUEST', tmp_path / 'year_request')
    monkeypatch.setattr(train, 'PROGRESS', tmp_path / 'train_progress.json')
    monkeypatch.setattr(scalp_year, 'YEAR_DAYS', 4)
    monkeypatch.setattr(scalp_year, 'YEAR_EVERY_MIN', 10)
    monkeypatch.setattr(scalp_year, 'YEAR_PARTS', 3)
    monkeypatch.setattr(scalp_year, 'EMBARGO_DAYS', 0)
    (tmp_path / 'year_request').write_text('x')
    store = BarStore(tmp_path / 'bars')
    syms = ['BTCUSDT', 'ETHUSDT'] + [f'C{i}USDT' for i in range(5)]
    for k, sym in enumerate(syms):
        t, x = walk(7 * 1440, seed=k + 11)
        x[:, C['spread_bps']] = 2.0
        store.write(sym, t, x)
    with defaults({'entry_mode': 'scalp15'}):
        s = Settings(history_days=2)
        r = scalp_year.run(s, store, now=int(t[-1]) + 60, universe=syms)
    assert r.get('error') is None and r['rows'] > 0
    assert not (tmp_path / 'year_request').exists()                    # asked once
    assert [m['part'] for m in r['months']] == [1, 2, 3]
    for m in r['months']:
        assert m['learned_rows'] < r['rows'] and m['rows'] > 0           # never learned its own part
        assert set(m['thresholds']) == {str(x) for x in scalp_year.YEAR_THRESHOLDS}
        assert m['sensor']['rows'] == m['rows']
    assert r['year']['rows'] == sum(m['rows'] for m in r['months'])
    assert r['vs_working'].get('error')                                # no model in work in this store
    folder = tmp_path / 'models' / 'scalp_year' / r['model']
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    assert (folder / 'entry.txt').exists() and meta['parts'] == 3 and meta['names'][-2:] == scalp.ENTRY_EXTRA
    z = np.load(folder / 'oof.npz')
    assert len(z['oof']) == r['rows'] and np.isfinite(z['oof'][np.isfinite(z['stop'])]).all()
    assert json.loads((tmp_path / 'scalp_year.json').read_text(encoding='utf8'))['model'] == r['model']


def test_sensor_rule_four():
    best = np.arange(100, dtype=float)
    net = np.where(best >= 80, 0.5, np.where(best < 20, -0.2, 0.0))
    got = scalp_year.sensor(best, net)
    assert got['top'] == 0.5 and got['bottom'] == -0.2 and got['ok'] is True
    assert scalp_year.sensor(best[:10], net[:10])['ok'] is None


def test_year_against_working_model(tmp_path, monkeypatch):
    """The working model (scalp.champions) and the last part's year model on the same rows after its training."""
    monkeypatch.setattr(scalp, 'ROUNDS', 20)
    monkeypatch.setattr(train, 'PROGRESS', tmp_path / 'train_progress.json')
    store = BarStore(tmp_path / 'bars')
    syms = ['BTCUSDT', 'ETHUSDT'] + [f'C{i}USDT' for i in range(4)]
    for k, sym in enumerate(syms):
        t, x = walk(5 * 1440, seed=k + 21)
        x[:, C['spread_bps']] = 2.0
        store.write(sym, t, x)
    with defaults({'entry_mode': 'scalp15'}):
        s = Settings(history_days=2)
        data = scalp.Data(store, syms, None, int(t[-1]) - 2 * 86400, int(t[-1]) - 1200, s.model_copy(update=dict(scalp_every_min=10)))
        X, y, names = data.training(np.ones(len(data.time), bool), np.random.default_rng(1))
        model = scalp.fit(X, y, names)
        since = float(data.time.min() + 86400)
        monkeypatch.setattr(scalp, 'champions', lambda: {7: dict(entry=model, names=names, version='v9', since=since)})
        got = scalp_year.vs_working(data, (model, names), s.model_copy(update=dict(scalp_days=[7])), 0)
    assert got.get('error') is None and got['version'] == 'v9' and got['since'] == since
    assert got['working']['rows'] == got['year']['rows'] > 0 and got['working']['sensor'] == got['year']['sensor']


@pytest.mark.parametrize('old', [True, False])     # owner 2.11: the 1.11 rules and «1 к 3» (no evaluator, no exit AI)
def test_year_model_goes_live_all_new(tmp_path, monkeypatch, old):
    """Owner 1.11 20:13 PC: the year model trades, the evaluator and the exit AI learn anew on its candidates, numbers
    from v1; the hourly training goes on and its champion rule keeps the year model (marked year_entry)."""
    for mod, name in ((scalp, 'FOLDER'), (scalp_year, 'FOLDER')):
        monkeypatch.setattr(mod, name, tmp_path / 'models' / ('scalp' if mod is scalp else 'scalp_year'))
    monkeypatch.setattr(scalp, 'REPORT', tmp_path / 'scalp_training.json')
    monkeypatch.setattr(scalp, 'HISTORY', tmp_path / 'scalp_history.jsonl')
    monkeypatch.setattr(scalp_year, 'REPORT', tmp_path / 'scalp_year.json')
    monkeypatch.setattr(scalp_year, 'REQUEST', tmp_path / 'year_request')
    monkeypatch.setattr(scalp_year, 'LIVE_REQUEST', tmp_path / 'year_live_request')
    monkeypatch.setattr(train, 'PROGRESS', tmp_path / 'train_progress.json')
    monkeypatch.setattr(scalp, 'EXIT_DAYS', 2)
    monkeypatch.setattr(scalp, 'EXIT_MIN_TRADES', 300)
    monkeypatch.setattr(scalp, 'ROUNDS', 20)
    monkeypatch.setattr(scalp_year, 'YEAR_DAYS', 5)
    monkeypatch.setattr(scalp_year, 'YEAR_EVERY_MIN', 10)
    monkeypatch.setattr(scalp_year, 'YEAR_PARTS', 2)
    monkeypatch.setattr(scalp_year, 'EMBARGO_DAYS', 0)
    store = BarStore(tmp_path / 'bars')
    syms = ['BTCUSDT', 'ETHUSDT'] + [f'C{i}USDT' for i in range(6)]
    for k, sym in enumerate(syms):
        t, x = walk(7 * 1440, seed=k + 31)
        x[:, C['spread_bps']] = 2.0
        store.write(sym, t, x)
    now = int(t[-1]) + 60
    with defaults(dict(PLAN_1_11, entry_mode='scalp15') if old else {'entry_mode': 'scalp15'}):
        s = Settings(history_days=2, scalp_test_hours=24, scalp_min_pred_pct=-1.0, scalp_days=[1])
        r0 = scalp.run(s, store, now=now, universe=syms)
        r0b = scalp.run(s, store, now=now, universe=syms)
        assert r0b['version'] == 'v2' and r0b.get('year_entry') is None
        yr = scalp_year.run(s, store, now=now, universe=syms)
        (tmp_path / 'year_live_request').write_text('x')
        # owner 1.11 21:10 PC: the S threshold out of reach (like the year model at -0.2): the evaluator still learns,
        # its check trades are the candidates from scalp_eval_floor_pct
        r = scalp_year.go_live(s.model_copy(update=dict(scalp_min_pred_pct=50.0, scalp_eval_floor_pct=-1.0)), store, now=now,
                               universe=syms)
        if old:
            assert r['test_exit'].get('trades') and r['evaluator'].get('new') is not None
        assert not (tmp_path / 'year_live_request').exists()               # asked once
        assert r.get('error') is None and r['version'] == 'v1' and r['year_entry'] == yr['model']
        assert r['champion'][1]['kept'] is False and r['rollback']['entry'] == {}
        if old:
            assert r['exit_champion']['kept'] is False and r['evaluator']['kept'] is False
        m = scalp.load()
        assert m['meta']['year_entry'] == yr['model'] and (m['eval'] is not None and m['exit'] is not None or not old)
        assert m['entries'][1].num_trees() == scalp_year.latest()[0].num_trees()
        assert m['prev']['entry'] == {} and m['version'] == 'v1'
        # the next hourly training: the year model kept as champion (unbeatable margin) stays marked, numbers go on
        r2 = scalp.run(s.model_copy(update=dict(scalp_champion_margin_pct=100.0)), store, now=now, universe=syms)
        assert r2['version'] == 'v2' and r2['champion'][1]['kept'] and r2['year_entry'] == yr['model']
        assert r0['version'] == 'v1'


def test_check_end_of_year_model_owner_1_11_audit_o1():
    # saved since 1.11: taken as it is
    assert scalp.check_end_of(dict(check_end=1000.0, since=5e6), dict(year_entry='x')) == 1000.0
    # the year model in work before it was saved: its start time minus EXIT_DAYS + 1 days (later than its real end)
    since = 100 * 86400.0
    assert scalp.check_end_of(dict(since=since), dict(year_entry='20261101_180000')) == since - (scalp.EXIT_DAYS + 1) * 86400
    # a 7-day model saved before 1.11: unknown, it never predicts the whole window
    assert scalp.check_end_of(dict(since=since), dict()) is None
