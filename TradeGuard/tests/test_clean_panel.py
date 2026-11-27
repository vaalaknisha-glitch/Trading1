"""Owner 19.11.2026 («Очистить пульт под новые стратегии»): every old strategy is conserved — nothing runs, nothing shows,
and real can never open a trade for a conserved strategy, whatever the panel choice or a saved setting says."""
import asyncio

import pytest

from backend.vivaly import config, real
from backend.vivaly.config import Settings
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import Real, RealSettings

pytestmark = pytest.mark.clean_panel

OLD = ('scalp', 'contra', 'wick', 'cascade', 'fundshort', 'urovni', 'urovni_st', 'urovni_dv', 'urovni_wz', 'urovni_sr',
       'emashort', 'stakan', 'stakan_fade',
       'treug', 'kanal', 'stakan3', 'podzhatie', 'lozhnyj',   # owner 27.11 00:44 PC: T6 / KN / S3 / PZ / LP / LP2 conserved too
       'ns29')                                                 # owner 27.11 11:22 PC: «Нейросеть НС-29» (NS29) conserved too


def test_every_old_strategy_is_conserved():
    assert set(OLD) <= config.CONSERVED
    assert config.REAL_ACTIVE == set()              # owner 27.11 00:44 PC: T6 / KN / S3 conserved; 11:22 PC «Нейросеть НС-29» too
    assert config.CLEAN_SINCE == 1795039200.0       # 2026-11-19 00:00 PC


def test_saved_settings_cannot_switch_a_conserved_strategy_on():
    # every switch on, as an old saved kv 'settings' could hold it
    s = Settings(wick=True, cascade=True, fundshort=True, urovni=True, urovni_st=True, urovni_dv=True, urovni_wz=True,
                 urovni_sr=True, emashort=True, stakan=True, fade=True, scalp_ai=True, treug=True, kanal=True, stakan3=True,
                 podzhatie=True, lozhnyj=True, ns29=True)
    assert not any(f() for f in (s.wick_on, s.cascade_on, s.funding_on, s.urovni_on, s.urovni_st_on, s.urovni_dv_on,
                                 s.urovni_wz_on, s.urovni_sr_on, s.ema_on, s.stakan_on, s.fade_on, s.treug_on, s.kanal_on,
                                 s.stakan3_on, s.podz_on, s.lozhnyj_on, s.ns29_on))
    assert s.ai_off()
    assert not Settings(entry_mode='contra').contra()
    assert Settings().rules_since == config.CLEAN_SINCE


def test_paper_opens_no_account(tmp_path):
    p = Paper(Store(tmp_path / 'v.sqlite'), Settings())
    assert set(p.accounts) == set()      # owner 27.11 00:44 PC: T6, KN, S3, PZ, LP, LP2 conserved; 11:22 PC NS29 too


def test_real_choice_of_a_conserved_strategy_is_dropped():
    r = RealSettings(strategy='some', strategies=['fundshort', 'urovni_st', 'urovni', 'wick'])
    assert r.strategies == []
    assert RealSettings(strategy='wick').strategy == 'auto'
    assert RealSettings(strategy='scalp').strategy == 'auto'
    assert RealSettings(strategy='stakan3').strategy == 'auto'       # owner 27.11: the saved real choice of 26.11 was stakan3
    assert RealSettings(strategy='some', strategies=['treug', 'kanal', 'stakan3']).strategies == []
    assert RealSettings(strategy='ns29').strategy == 'auto'          # owner 27.11 11:22 PC: «Нейросеть НС-29» conserved
    assert RealSettings(strategy='some', strategies=['ns29']).strategies == []


@pytest.mark.parametrize('name', OLD + (None, 'new_unknown'))
def test_real_refuses_every_strategy_outside_the_real_list(name):
    assert not real.real_allowed(dict(strategy=name) if name else {})


def test_real_never_sends_an_order_for_a_conserved_strategy(tmp_path):
    r = Real(Settings(), path=tmp_path / 'real.sqlite')
    sent = []

    class Client:
        async def call(self, *a, **k):
            sent.append(a)
            raise AssertionError('no request may reach Binance')

    r.client, r.armed = Client(), True
    r.limits = RealSettings(active_bots=5, strategy='auto')
    for name in OLD:
        assert not asyncio.run(r.enter('ABCUSDT', 'LONG', 2.0, dict(strategy=name)))
    assert sent == []
    assert {x['reason'] for x in r.skipped} == {real.TEXT['STRATEGY_NOT_ACTIVE']}


def test_real_tab_counts_from_the_clean_panel(tmp_path):
    r = Real(Settings(), path=tmp_path / 'real.sqlite')
    assert r.since == config.CLEAN_SINCE


def test_engine_real_rules_empty():
    from types import SimpleNamespace
    from backend.vivaly import engine
    eng = SimpleNamespace(settings=Settings(scalp_ai=True), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert engine.real_rules(eng) == []
    assert engine.real_strategy(eng) in ('auto', 'none')
    assert not any(engine.real_follows(eng, k) for k in OLD)


def test_every_real_strategy_button_has_its_option_owner_22_11():
    """Owner 22.11 18:46 PC: one tick + «Сохранить» saved «Авто» (real followed nothing): the hidden select #rcStrat had no
    option for the ticked strategy, its value became empty and the panel sent 'scalp' (conserved -> 'auto')."""
    import re
    from pathlib import Path
    html = (Path(__file__).parents[1] / 'backend' / 'panel' / 'panel.html').read_text(encoding='utf8')
    menu = html[html.index('id="rcStratMenu"'):html.index('id="rcStratEmpty"')]
    keys = re.findall(r'<button data-v="(\w+)" role="option">', menu)
    sel = re.search(r'<select id="rcStrat" hidden>(.*?)</select>', html).group(1)
    opts = re.findall(r'<option value="(\w+)">', sel)
    assert set(keys) <= set(opts), set(keys) - set(opts)     # owner 27.11: no strategy for real now, the list is empty
    for k in keys:                                     # and the backend keeps that one strategy as chosen
        assert k in config.REAL_ACTIVE and RealSettings(strategy=k).strategy == k
