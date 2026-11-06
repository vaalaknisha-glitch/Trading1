"""Owner 06.11 04:02 PC: real follows the strategies ticked in the panel, any number of them (RealSettings.strategy 'some'
+ strategies); one tick stays the old single choice, no tick = «Авто»."""
from types import SimpleNamespace

from backend.vivaly import engine as engine_mod
from backend.vivaly.config import Settings
from backend.vivaly.real import RealSettings


def eng(limits, settings=None, **on):
    rules = dict(wick=None, ladder=None, cascade=None, premium=None, spotopen=None, majors=None, fundshort=None)
    rules.update({k: object() for k, v in on.items() if v})
    return SimpleNamespace(settings=settings or Settings(scalp_ai=False), real=SimpleNamespace(limits=limits), **rules)


def test_settings_keep_the_ticks():
    r = RealSettings(strategy='some', strategies=['wick', 'majors', 'wick', 'bad name!', 'x' * 30])
    assert r.strategy == 'some' and r.strategies == ['wick', 'majors', 'x' * 20]
    assert RealSettings().strategies == [] and RealSettings(**r.model_dump()) == r


def test_some_takes_only_the_ticked_running_strategies():
    e = eng(RealSettings(strategy='some', strategies=['wick', 'majors', 'spotopen']), wick=True, majors=True, ladder=True,
            fundshort=True)
    assert engine_mod.real_strategy(e) == 'some'
    assert engine_mod.real_follows(e, 'wick') and engine_mod.real_follows(e, 'majors')
    assert not engine_mod.real_follows(e, 'ladder') and not engine_mod.real_follows(e, 'fundshort')
    assert not engine_mod.real_follows(e, 'spotopen')            # ticked, but it does not run


def test_some_ignores_the_auto_flags():
    e = eng(RealSettings(strategy='some', strategies=['majors']), settings=Settings(scalp_ai=False, majors_in_auto=False),
            majors=True, wick=True)
    assert engine_mod.real_follows(e, 'majors')
    e.real.limits = RealSettings(strategy='auto')
    assert not engine_mod.real_follows(e, 'majors') and engine_mod.real_follows(e, 'wick')


def test_none_of_the_ticked_runs_means_no_real_entries_not_auto():
    e = eng(RealSettings(strategy='some', strategies=['spotopen']), wick=True)
    assert engine_mod.real_strategy(e) == 'none' and not engine_mod.real_follows(e, 'wick')


def test_single_choice_unchanged():
    e = eng(RealSettings(strategy='wick'), wick=True, majors=True)
    assert engine_mod.real_follows(e, 'wick') and not engine_mod.real_follows(e, 'majors')
