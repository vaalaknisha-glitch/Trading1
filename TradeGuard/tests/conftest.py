def pytest_configure(config):
    config.addinivalue_line('markers', 'new_defaults: run with the settings defaults of the owner 1.11 plan')
    config.addinivalue_line('markers', 'rr_defaults: run with the settings defaults of the owner 2.11 strategy «1 к 3»')
    config.addinivalue_line('markers', 'clean_panel: run with the owner 19.11 conservation (config.CONSERVED, REAL_ACTIVE)')


import pytest


@pytest.fixture(autouse=True)
def _old_strategies_live(request, monkeypatch):
    """Owner 19.11: every old strategy is conserved in production (config.CONSERVED). Their code stays and its tests keep
    checking it as if they ran (and real may take them); tests marked clean_panel check the conservation itself."""
    if request.node.get_closest_marker('clean_panel'):
        return
    from backend.vivaly import config
    monkeypatch.setattr(config, 'CONSERVED', frozenset())
    monkeypatch.setattr(config, 'REAL_ACTIVE', frozenset({
        'scalp', 'contra', 'wick', 'cascade', 'fundshort', 'urovni', 'urovni_st', 'urovni_dv', 'urovni_wz', 'urovni_sr',
        'emashort', 'stakan', 'stakan_fade', 'knife', 'pump', 'storm', 'premium', 'ladder', 'spotopen', 'majors',
        'urovni_st_dv', 'treug', 'kanal', 'stakan3', 'ns29'}))   # owner 27.11: the three of 20–22.11 + «Нейросеть НС-29» that real could take
    monkeypatch.setattr(config, 'CLEAN_SINCE', 0.0)
    from backend.vivaly import real
    monkeypatch.setattr(real, 'real_allowed', lambda decision: True)   # old tests: AI decisions carry no strategy name
