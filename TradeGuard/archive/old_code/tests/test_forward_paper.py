import json
import numpy as np
import pytest
from backend.ada_bot.forward_paper.features import Features
from backend.ada_bot.forward_paper.paper import Paper, FEE, SLIP
from backend.ada_bot.forward_paper.__main__ import SOURCE, collect
from backend.ada_bot.evolution.features import build
from backend.ada_bot.evolution.space import rule_mask
from tests.test_volume_learning import sample


@pytest.fixture
def genome():
    return json.loads(SOURCE.read_text())['selected']['genome']


def snap(t=300):
    return dict(timestamp=t, close=1., f_5m_atr_fraction=.01,
                f_5m_confirmed_low_distance_atr=2.)


def test_incremental_features_and_rules_match_research(genome):
    a = sample(7200)
    rng = np.random.default_rng(42)
    a[:, 5] = rng.uniform(100, 2000, len(a))
    a[:, 6] = rng.uniform(20, 200, len(a))
    times, x, names, _ = build(a)
    engine = Features(); rows = []; entries = []; exits = []
    for row in a:
        if engine.append(row):
            rows.append(engine.latest)
            entries.append(engine.matches(genome['entry']))
            exits.append(engine.matches(genome['exit']))
    used = {atom['feature'] for key in ('entry', 'exit') for group in genome[key] for atom in group}
    used |= {'f_5m_atr_fraction', 'f_5m_confirmed_low_distance_atr'}
    assert [r['timestamp'] for r in rows] == list(times)
    for name in used:
        np.testing.assert_allclose(np.array([r.get(name) for r in rows], dtype=float),
                                   x[:, names.index(name)], equal_nan=True, rtol=1e-10, atol=1e-10)
    assert entries == list(rule_mask(x, names, genome['entry'], times))
    assert exits == list(rule_mask(x, names, genome['exit'], times))


def test_closed_hour_future_independence_and_missing():
    a = sample(4000); b = a.copy(); b[3500:, 1:5] *= 1.1
    outputs = []
    for data in (a, b):
        f = Features(); out = []
        for r in data:
            if f.append(r): out.append(f.latest)
        outputs.append(out)
    assert outputs[0][:700] == outputs[1][:700]
    assert outputs[0][0].get('f_1h_donchian_low_distance_atr') is None
    assert outputs[0][0]['f_5m_atr_fraction'] is None
    # An unfinished hour cannot alter the carried hour context.
    affected = [r for r in outputs[0] if a[3500, 0] < r['timestamp'] < a[3500, 0]//3600*3600+3600]
    for r in affected:
        other = next(v for v in outputs[1] if v['timestamp'] == r['timestamp'])
        assert {k:v for k,v in r.items() if k.startswith('f_1h_')} == {k:v for k,v in other.items() if k.startswith('f_1h_')}


def test_missing_minute_rejected():
    f = Features(); a = sample(3); f.append(a[0])
    with pytest.raises(ValueError, match='GAP'): f.append(a[2])


def test_frozen_genome_cannot_change(tmp_path, genome):
    genome['stop_atr'] = 3
    with pytest.raises(ValueError, match='MISMATCH'): Paper(tmp_path/'p.sqlite', genome, 0)


def test_no_retroactive_entry_or_stale_quote(tmp_path, genome):
    p = Paper(tmp_path/'p.sqlite', genome, 300)
    p.tick(301, 1., 1.001, 301, snap(), entry=True)
    assert p.state['position'] is None
    p.tick(601, 1., 1.001, 570, snap(600), entry=True)
    assert p.state['position'] is None and p.state['continuity'] == 'GAPPED'


def test_pause_missing_and_delayed_signal_block_entries(tmp_path, genome):
    p = Paper(tmp_path/'p.sqlite', genome, 0)
    p.tick(301, 1, 1.001, 301, snap(), entry=True, paused=True)
    assert p.state['position'] is None
    p.state['last_quote'] = 599
    p.tick(601, 1, 1.001, 601, dict(snap(600), f_5m_atr_fraction=None), entry=True)
    assert p.state['position'] is None
    p.state['last_quote'] = 930
    p.tick(931, 1, 1.001, 931, snap(900), entry=True)
    assert p.state['position'] is None


def test_stop_costs_persistence_and_no_duplicate(tmp_path, genome):
    path = tmp_path/'p.sqlite'; p = Paper(path, genome, 0)
    p.tick(301, 1., 1.001, 301, snap(), entry=True)
    entry = 1.001*(1+SLIP)
    assert p.state['position']['entry'] == entry
    assert p.state['position']['stop'] == pytest.approx(entry-.04)
    p.tick(303, .94, .941, 303, paused=True)
    trade = p.status()['recent_trades'][0]
    ratio = .94*(1-SLIP)/entry
    assert trade['net_return'] == pytest.approx(ratio-1-FEE*(1+ratio))
    assert trade['reason'] == 'STOP'
    p.db.close(); p = Paper(path, genome, 304)
    assert p.state['closed_trades'] == 1
    p.tick(305, 1., 1.001, 305, snap(), entry=True)
    assert p.state['position'] is None
    assert p.state['closed_trades'] == 1


def test_restart_position_marks_observation_gap(tmp_path, genome):
    path = tmp_path/'p.sqlite'; p = Paper(path, genome, 0)
    p.tick(301, 1, 1.001, 301, snap(), entry=True)
    p.db.close(); p = Paper(path, genome, 1000)
    assert p.state['position']['observation_gap'] is True
    p.tick(1001, .9, .901, 1001)
    assert p.status()['recent_trades'][0]['observation_gap'] is True


def test_target_before_rule_exit_and_pause_still_manages(tmp_path, genome):
    p = Paper(tmp_path/'p.sqlite', genome, 0)
    p.tick(301, 1, 1.001, 301, snap(), entry=True)
    target = p.state['position']['target']; p.state['last_quote'] = 599
    p.tick(601, 1.1, 1.101, 601, snap(600), leave=True, paused=True)
    t = p.status()['recent_trades'][0]
    assert t['reason'] == 'TARGET'
    assert t['exit'] == pytest.approx(target*(1-SLIP))


def test_trail_is_closed_bar_only_and_never_widens(tmp_path, genome):
    p = Paper(tmp_path/'p.sqlite', genome, 0)
    p.tick(301, 1, 1.001, 301, snap(), entry=True)
    pos = p.state['position']; pos['target'] = 2.; pos['peak'] = 1.2
    initial = pos['stop']
    p.tick(303, 1.1, 1.101, 303)
    assert pos['stop'] == initial
    p.state['last_quote'] = 599
    p.tick(601, 1.1, 1.101, 601, dict(snap(600), close=1.1))
    assert p.state['position']['stop'] > initial


@pytest.mark.asyncio
async def test_collector_excludes_open_minute_and_caches(tmp_path):
    import sqlite3
    a = sample(65); engine = Features()
    for row in a[:60]: engine.append(row)
    class Feed:
        async def get(self, path, params):
            assert path == '/fapi/v1/klines'
            return [[r[0]*1000, *r[1:6], 0, 0, r[6], r[7], 0, 0] for r in a[60:]]
    db = sqlite3.connect(tmp_path/'m.sqlite')
    db.execute('CREATE TABLE minutes(timestamp REAL PRIMARY KEY,value TEXT)')
    await collect(Feed(), engine, db, a[63,0]+10)
    assert engine.last_minute == a[62,0]
    assert db.execute('SELECT count(*) FROM minutes').fetchone()[0] == 3
