"""Owner 10.11 21:12 PC: «давай расширим до 100 монет самых активных» — the full-book recorder (deep_book.py) keeps FIXED plus
the bot's whole coin list (universe.json), re-read every 10 minutes, with the connections for FIXED_MAX coins opened at the
start so the list can grow without a restart."""
from types import SimpleNamespace

from backend.vivaly import deep_book


def test_fixed_coins_is_fixed_plus_the_bot_list_latin_listed_capped():
    bot = ['AAAUSDT', 'BTCUSDT', '牛来USDT', 'BBBUSDT', 'CCCUSDT']
    got = deep_book.fixed_coins(listed=None, bot=bot)
    assert got[:len(deep_book.FIXED)] == list(deep_book.FIXED)             # FIXED first, in its order
    assert got[len(deep_book.FIXED):] == ['AAAUSDT', 'BBBUSDT', 'CCCUSDT']  # then the bot's list without repeats / non-Latin
    listed = {'BTCUSDT', 'AAAUSDT'}
    assert deep_book.fixed_coins(listed=listed, bot=bot) == ['BTCUSDT', 'AAAUSDT']   # only what Binance trades now
    assert deep_book.fixed_coins(listed=None, bot=bot, limit=3) == list(deep_book.FIXED[:3])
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
