"""Owner 1.11 (plan «путь к $1500», stage 3): the yearly entry AI (scalp_year), on a small synthetic store."""
import json
import numpy as np
from backend.vivaly.bars import BarStore, C
from backend.vivaly.config import Settings
from vivaly_defaults import defaults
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
