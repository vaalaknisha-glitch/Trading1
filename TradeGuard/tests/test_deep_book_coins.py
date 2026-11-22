"""Owner 10.11 21:12 PC: «давай расширим до 100 монет самых активных» — the full-book recorder (deep_book.py) keeps FIXED plus
the bot's whole coin list (universe.json), re-read every 10 minutes, with the connections for FIXED_MAX coins opened at the
start so the list can grow without a restart."""
from types import SimpleNamespace

from backend.vivaly import deep_book


def test_fixed_coins_is_fixed_plus_the_bot_list_latin_listed_capped():
    bot = ['AAAUSDT', 'BTCUSDT', '牛来USDT', 'BBBUSDT', 'CCCUSDT']
    got = deep_book.fixed_coins(listed=None, bot=bot, model=[])        # 22.11: not the PC's real model list
    assert got[:len(deep_book.FIXED)] == list(deep_book.FIXED)             # FIXED first, in its order
    assert got[len(deep_book.FIXED):] == ['AAAUSDT', 'BBBUSDT', 'CCCUSDT']  # then the bot's list without repeats / non-Latin
    listed = {'BTCUSDT', 'AAAUSDT'}
    assert deep_book.fixed_coins(listed=listed, bot=bot, model=[]) == ['BTCUSDT', 'AAAUSDT']   # only what Binance trades now
    assert deep_book.fixed_coins(listed=None, bot=bot, limit=3, model=[]) == list(deep_book.FIXED[:3])
    assert deep_book.FIXED_MAX >= len(deep_book.FIXED) + 80                 # room for the bot's ~100 coins


def test_groups_cover_fixed_max_and_idle_groups_fill_as_the_list_grows():
    r = SimpleNamespace(fixed=list(deep_book.FIXED), movers=SimpleNamespace(slots=['ZZZUSDT']))
    r.parts = lambda: deep_book.Recorder.parts(r)
    parts = deep_book.Recorder.parts(r)
    assert (parts - 1) * deep_book.STREAMS_PER_CONNECTION >= deep_book.FIXED_MAX
    groups = [deep_book.Recorder.group(r, p) for p in range(parts)]
    assert sum(groups[:-1], []) == r.fixed and groups[-1] == ['ZZZUSDT']    # fixed in groups, the last = dynamic slots
    assert [] in groups[:-1]                                                # spare connections idle until the list grows
    r.fixed = r.fixed + [f'C{i}USDT' for i in range(deep_book.FIXED_MAX - len(r.fixed))]
    groups = [deep_book.Recorder.group(r, p) for p in range(parts)]
    assert sum(groups[:-1], []) == r.fixed and all(groups[:-1])            # every fixed group busy at FIXED_MAX


def test_model_coins_come_before_the_bot_list(tmp_path):
    """22.11 (thread «Проверить запись стакана в боте»): the «Стакан v3» model's coins (its signals file lists them) are
    fixed coins, before the bot's list, so the cap never cuts one of them."""
    (tmp_path / 'stakan3').mkdir()
    (tmp_path / 'stakan3' / 'signals.json').write_text('{"syms": ["MMMUSDT", "BTCUSDT", "NNNUSDT"], "rows": []}', encoding='utf8')
    assert deep_book.model_coins(tmp_path) == ['MMMUSDT', 'BTCUSDT', 'NNNUSDT']
    assert deep_book.model_coins(tmp_path / 'nothing') == []
    got = deep_book.fixed_coins(listed=None, bot=['AAAUSDT', 'NNNUSDT'], model=deep_book.model_coins(tmp_path))
    assert got[len(deep_book.FIXED):] == ['MMMUSDT', 'NNNUSDT', 'AAAUSDT']
    cap = len(deep_book.FIXED) + 2
    assert deep_book.fixed_coins(listed=None, bot=['AAAUSDT'], model=['MMMUSDT', 'NNNUSDT'], limit=cap)[-2:] == ['MMMUSDT', 'NNNUSDT']
    assert deep_book.FIXED_MAX >= len(deep_book.FIXED) + 104 + 10        # FIXED + the whole model + room


def test_a_coin_keeps_its_place_when_others_come_and_go():
    """22.11: one coin in or out no longer shifts every later coin to another connection (all of them synced again)."""
    old = deep_book.slot_layout([], ['A', 'B', 'C', 'D'], size=6)
    assert old == ['A', 'B', 'C', 'D', None, None]
    new = deep_book.slot_layout(old, ['A', 'X', 'C', 'D', 'Y', 'Z'], size=6)
    assert new == ['A', 'X', 'C', 'D', 'Y', 'Z']                           # B's place went to X, the others stayed
    assert deep_book.slot_layout(new, ['C', 'Q'], size=6) == ['Q', None, 'C', None, None, None]   # Q in the first free place
    full = deep_book.slot_layout([], ['A', 'B'], size=1)
    assert full == ['A']                                                  # no room: the rest waits


def test_refresh_reconnects_only_the_group_that_changed(monkeypatch, tmp_path):
    monkeypatch.setattr(deep_book, 'OUT', tmp_path / 'deep_book')
    monkeypatch.setattr(deep_book, 'data_root', lambda: tmp_path)
    import asyncio
    rec = deep_book.Recorder()
    coins = [f'C{i:03d}USDT' for i in range(60)]
    rec.set_fixed(coins)
    for p in range(rec.parts()):
        for kind in ('depth', 'trades'):
            rec.changed[f'{kind}{p}'] = asyncio.Event()
    before = [rec.group(p) for p in range(rec.parts() - 1)]
    new = coins[:5] + coins[6:] + ['NEWUSDT']                             # coin 5 out (group 0), a new coin in
    monkeypatch.setattr(deep_book, 'fixed_coins', lambda listed=None: list(new))
    assert rec.refresh_fixed()
    after = [rec.group(p) for p in range(rec.parts() - 1)]
    changed = [p for p in range(len(before)) if before[p] != after[p]]
    assert changed == [0] and 'NEWUSDT' in after[0] and 'C005USDT' not in after[0]
    assert [p for p in range(rec.parts()) if rec.changed[f'depth{p}'].is_set()] == [0]


def test_writer_thread_writes_what_was_handed_over(tmp_path):
    import numpy as np
    w = deep_book.Writer(tmp_path)
    for k in range(3):
        r = np.zeros(1, deep_book.DTYPE)[0]
        r['t'] = 1_800_000_000 + k
        w.add('AUSDT', r)
    assert w.hand_over(force=True) and w.wait(10) and w.pending == 0
    got = np.fromfile(next((tmp_path / 'AUSDT').glob('*.f32')), deep_book.DTYPE)
    assert len(got) == 3 and w.written == 3 and w.error is None
