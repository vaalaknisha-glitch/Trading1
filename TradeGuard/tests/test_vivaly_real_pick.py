"""Owner 06.11 04:02 PC: real follows the strategies ticked in the panel, any number of them (RealSettings.strategy 'some'
+ strategies); one tick stays the old single choice, no tick = «Авто»."""
from types import SimpleNamespace

from backend.vivaly import engine as engine_mod
from backend.vivaly.config import Settings
from backend.vivaly.real import RealSettings


def eng(limits, settings=None, **on):
    rules = dict(wick=None, cascade=None, fundshort=None, urovni=None, stakan=None)
    rules.update({k: object() for k, v in on.items() if v})
    return SimpleNamespace(settings=settings or Settings(scalp_ai=False), real=SimpleNamespace(limits=limits), **rules)


def test_settings_keep_the_ticks():
    r = RealSettings(strategy='some', strategies=['wick', 'urovni', 'wick', 'bad name!', 'x' * 30, 'majors'])
    assert r.strategy == 'some' and r.strategies == ['wick', 'urovni', 'x' * 20]     # 10.11: a removed tick is dropped
    assert RealSettings().strategies == [] and RealSettings(**r.model_dump()) == r


def test_some_takes_only_the_ticked_running_strategies():
    e = eng(RealSettings(strategy='some', strategies=['wick', 'urovni', 'stakan']), wick=True, urovni=True, cascade=True,
            fundshort=True)
    assert engine_mod.real_strategy(e) == 'some'
    assert engine_mod.real_follows(e, 'wick') and engine_mod.real_follows(e, 'urovni')
    assert not engine_mod.real_follows(e, 'cascade') and not engine_mod.real_follows(e, 'fundshort')
    assert not engine_mod.real_follows(e, 'stakan')              # ticked, but it does not run


def test_some_ignores_the_auto_flags():
    e = eng(RealSettings(strategy='some', strategies=['urovni']), settings=Settings(scalp_ai=False, urovni_in_auto=False),
            urovni=True, wick=True)
    assert engine_mod.real_follows(e, 'urovni')
    e.real.limits = RealSettings(strategy='auto')
    assert not engine_mod.real_follows(e, 'urovni') and engine_mod.real_follows(e, 'wick')


def test_none_of_the_ticked_runs_means_no_real_entries_not_auto():
    e = eng(RealSettings(strategy='some', strategies=['stakan']), wick=True)
    assert engine_mod.real_strategy(e) == 'none' and not engine_mod.real_follows(e, 'wick')


def test_single_choice_unchanged():
    e = eng(RealSettings(strategy='wick'), wick=True, urovni=True)
    assert engine_mod.real_follows(e, 'wick') and not engine_mod.real_follows(e, 'urovni')


def test_removed_strategies_fall_back_to_auto_and_lose_their_tick():
    """Owner 10.11 23:30 PC: Y, Z, M, E, Q removed; a saved choice of one becomes «Авто», a tick of one is dropped.
    Owner 11.11 15:25 PC: E («emashort») is back — its choice and its tick stay."""
    for k in ('ladder', 'spotopen', 'majors', 'urovni_st_dv', 'premium', 'pump'):
        assert RealSettings(strategy=k).strategy == 'auto'
    assert RealSettings(strategy='emashort').strategy == 'emashort'
    r = RealSettings(strategy='some', strategies=['stakan', 'wick', 'urovni_st', 'urovni', 'urovni_dv', 'urovni_sr', 'emashort', 'majors'])
    assert r.strategies == ['stakan', 'wick', 'urovni_st', 'urovni', 'urovni_dv', 'urovni_sr', 'emashort']
