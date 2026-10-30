"""Месячная история (owner 30.10.2026): scripts/month_replay.py replays the bot's chain without seeing ahead."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import month_replay as mr  # noqa: E402
from backend.vivaly.bars import BarStore, C  # noqa: E402
from backend.vivaly import scalp, train, universe  # noqa: E402
from test_vivaly import walk  # noqa: E402


def test_cut_store_has_no_minute_after_the_cut(tmp_path):
    t, x = walk(3 * 1440)
    BarStore(tmp_path).write('AUSDT', t, x)
    cut = int(t[2000])
    store = mr.CutStore(tmp_path, cut)
    tt, raw = store.load('AUSDT', int(t[0]), int(t[-1]) + 60)
    assert tt[-1] == cut - 60 and len(tt) == 2000 and np.isfinite(raw[:, C['close']]).all()
    assert len(store.load('AUSDT', cut + 600, cut + 6000)[0]) == 0
    import pickle                                       # the training processes get the cut too
    assert pickle.loads(pickle.dumps(store)).cut == cut


def test_clock_names_the_training_by_replayed_time():
    c = mr.Clock()
    c.set(1_790_000_000)
    assert abs(c.time() - 1_790_000_000) < 5 and c.strftime('%Y', c.gmtime()) == '2026'
    c.now = None
    assert c.time() > 1_790_000_000 + 1e6


def test_shared_entry_reuses_entry_fits_and_never_the_exit_fit(monkeypatch):
    fits = []
    monkeypatch.setattr(scalp, 'fit', lambda X, y, names: fits.append(1) or f'model{len(fits)}')

    class FakeData:
        span = (0, 1)

        def __init__(self, *a):
            self.made = a

        def training(self, mask, rng, live_min=None):
            return 'X', np.zeros(5), ['a']
    monkeypatch.setattr(scalp, 'Data', FakeData)
    mask = np.array([True, False, True])
    with mr.SharedEntry() as shared:
        d1, d2 = (scalp.Data('s', [], None, 0, 9, type('S', (), dict(scalp_every_min=4))) for _ in 'ab')
        assert d1 is d2
        got = [scalp.fit(*d1.training(mask, None)) for _ in 'ab']
        assert got == ['model1', 'model1'] and len(fits) == 1
        assert scalp.fit('X', np.zeros(5), ['exit']) == 'model2' and scalp.fit('X', np.zeros(5), ['exit']) == 'model3'
        shared.reset()
        assert scalp.fit(*d1.training(mask, None)) == 'model4'
    assert scalp.Data is FakeData


def test_clock_frozen_gives_every_variant_the_same_seed():
    c = mr.Clock()
    c.frozen = True
    c.set(1_790_000_000)
    assert c.time() == 1_790_000_000


def test_book_places_one_coin_and_pause():
    b = mr.Book('O7', 2, 900)
    assert b.free(0, 'A')
    b.take(0, 'A', 10, {})
    assert not b.free(60, 'A') and b.free(60, 'B')
    b.take(60, 'B', 10, {})
    assert not b.free(120, 'C')                        # two places taken
    assert not b.free(600 + 60, 'A') and b.free(600 + 901, 'A')     # A closed at 600, paused 900 s


def test_month_replay_end_to_end(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    store = BarStore(home / 'bars')
    syms = ['BTCUSDT', 'ETHUSDT'] + [f'C{i}USDT' for i in range(6)]
    for k, sym in enumerate(syms):
        t, x = walk(8 * 1440, seed=k + 3)
        x[:, C['spread_bps']] = 2.0
        store.write(sym, t, x)
    day0 = int(t[0]) // 86400
    (home / 'universe_history.json').write_text(json.dumps(dict(days={str(d): syms for d in range(day0, day0 + 9)})))
    for name in ('FOLDER', 'REPORT', 'HISTORY', 'PAPER_DB', 'KEEP', 'time'):
        monkeypatch.setattr(scalp, name, getattr(scalp, name))
    monkeypatch.setattr(train, 'PROGRESS', train.PROGRESS)
    monkeypatch.setattr(train, 'LOAD_SHARE', train.LOAD_SHARE)
    monkeypatch.setattr(universe, 'PATH', universe.PATH)
    monkeypatch.setattr(mr, 'JOURNAL', tmp_path / 'journal.jsonl')
    monkeypatch.setattr(mr, 'LIVE_LOCK', tmp_path / 'train.lock')
    monkeypatch.setattr(scalp, 'EXIT_DAYS', 2)
    monkeypatch.setattr(scalp, 'EXIT_MIN_TRADES', 300)
    monkeypatch.setattr(scalp, 'ROUNDS', 20)
    monkeypatch.setattr(scalp, 'EVAL_MIN_CARDS', 40)
    monkeypatch.setattr(scalp, 'EXIT_GATE_MIN_ROWS', 200)
    start = (day0 + 6) * 86400
    month = f"{mr._time.strftime('%Y-%m-%d', mr._time.gmtime(start))}:{mr._time.strftime('%Y-%m-%d', mr._time.gmtime(start + 86400))}"
    out = tmp_path / 'run'
    sets = ['history_days=3', 'scalp_test_hours=24', 'scalp_days=[1, 2]', 'scalp_eval_floor_pct=-5', 'scalp_eval_min_pct=-5',
            'scalp_min_pred_pct=-5']
    argv = ['--month', month, '--home', str(home), '--out', str(out), '--train-every-h', '12', '--warm', '1', '--cap-min', '300',
            '--label', 'тест'] + sum((['--set', s] for s in sets), [])
    assert mr.main(argv) == 0
    blocks = json.loads((out / 'blocks.json').read_text(encoding='utf8'))
    assert [b['t'] for b in blocks] == [start - 12 * 3600, start, start + 12 * 3600]
    assert all(b['version'] for b in blocks)
    # no training saw its future: every check window ends before the training's own moment
    reports = [json.loads(line) for line in (out / 'training_history.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(r['test'][1] < b['t'] for r, b in zip(reports, blocks))
    assert sorted(p.name for p in (out / 'models').iterdir() if p.is_dir())[0][:11] == \
        mr._time.strftime('%Y%m%d-%H', mr._time.gmtime(blocks[0]['t']))
    s = json.loads((out / 'summary.json').read_text(encoding='utf8'))
    assert set(s['accounts']) == {'O1', 'O2', 'R', 'O_all'} and s['overrides']['scalp_days'] == [1, 2]
    with (out / 'trades.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == sum(a['trades'] for n, a in s['accounts'].items() if n != 'O_all')
    for r in rows:                                      # trades only inside the month, held 1..240 min, a known end
        assert start <= float(r['opened']) < start + 86400 and 1 <= int(r['minutes']) <= 300
        assert r['reason'] in ('AI_EXIT', 'STOP', 'CAP_300') and float(r['eval_pct']) > -5
        assert r['reason'] != 'AI_EXIT' or int(r['minutes']) >= scalp.EXIT_MIN_CLOSE_MIN
    for acc in ('O1', 'O2', 'R'):                       # one trade per coin at a time on every account
        mine = sorted((float(r['opened']), r['symbol'], int(r['minutes'])) for r in rows if r['account'] == acc)
        for i, (t0, sym, m) in enumerate(mine):
            assert all(o >= t0 + m * 60 + 900 for o, s2, _ in mine[i + 1:] if s2 == sym)
    assert (out / 'otchet.md').read_text(encoding='utf8').startswith('# Месячная история: тест')
    assert json.loads((tmp_path / 'journal.jsonl').read_text(encoding='utf8'))['label'] == 'тест'
    # the comparison week by week (the same run: never «better»)
    assert 'B не лучше' in mr.compare(out, out)
    # owner 30.10: the same trainings, trades closed at minute 240 (only the trading is counted again)
    out2 = tmp_path / 'run240'
    assert mr.main(['--month', month, '--home', str(home), '--out', str(out2), '--from-trainings', str(out),
                    '--hold-limit-min', '240'] + sum((['--set', s] for s in sets), [])) == 0
    assert not (out2 / 'models').exists() or not any((out2 / 'models').iterdir())
    with (out2 / 'trades.csv').open(encoding='utf8') as f:
        rows2 = list(csv.DictReader(f))
    assert rows2 and all(int(r['minutes']) <= 240 and r['reason'] in ('AI_EXIT', 'STOP', 'TIME_240') for r in rows2)
    early = lambda rs: {(r['account'], r['opened'], r['symbol']) for r in rs if int(r['minutes']) < 200}
    assert early(rows) & early(rows2)                  # the same entries up to where the holds differ
    text = mr.compare(out, out2)
    assert 'без лимита времени' in text and 'закрытие на 240 мин' in text
