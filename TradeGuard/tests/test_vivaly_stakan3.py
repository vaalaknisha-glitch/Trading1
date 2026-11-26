"""Owner 22.11.2026 17:43 PC «Стакан v3: 104 монеты» (stakan3.py, engine stakan3_*, real s3_*): the PC service writes the
signals, the bot keeps / withdraws / places the limits like the research sim (v3sim.run) and exits by the ladder of the
research (v3book100.sim_ladder): equal parts by limit at the levels, BE / pull-up, ½ at BE, emergency stop 9 %, 24 h."""
import asyncio
import json
import os
import random
from types import SimpleNamespace

import pytest

from backend.vivaly import config, engine as engine_mod, real as real_mod, stakan3
from backend.vivaly.config import Settings
from backend.vivaly.engine import Engine
from backend.vivaly.paper import Paper, Store
from backend.vivaly.real import RealSettings

SYM = 'ABCUSDT'


def sim_ladder(h1, l1, c1, jf, side, e, lv, stop_px, be, pull, rescue, rescue_dd, hold, be_off):
    """v3book100.sim_ladder of the research without the fees: (pnl % of the entry, exit minute, kind)."""
    nlv = len(lv)
    cur, done, pnl, k, w, madv, resc = stop_px, 0.0, 0.0, 0, 1.0 / nlv, 0.0, False
    je = min(len(h1), jf + hold)
    bep = e * (1 + side * be_off / 100)
    for j in range(jf, je):
        lo, hi = l1[j], h1[j]
        if (lo <= cur) if side > 0 else (hi >= cur):
            return pnl + (1 - done) * (cur - e) / e * 100 * side, j, -1 if cur == stop_px else 2
        if j > jf:
            while k < nlv and ((side > 0 and hi >= lv[k]) or (side < 0 and lo <= lv[k])):
                pnl += w * (lv[k] - e) / e * 100 * side
                done += w
                k += 1
                if be == 1 and k == 1:
                    cur = max(cur, bep) if side > 0 else min(cur, bep)
                if pull == 1 and k >= 2:
                    cur = max(cur, lv[k - 2]) if side > 0 else min(cur, lv[k - 2])
            if k >= nlv:
                return pnl, j, 1
            if rescue == 1 and not resc and k == 0 and madv >= rescue_dd:
                if (side > 0 and hi >= bep) or (side < 0 and lo <= bep):
                    pnl += 0.5 * (bep - e) / e * 100 * side
                    done += 0.5
                    resc = True
                    w = (1 - done) / nlv
        ad = (e - lo) if side > 0 else (hi - e)
        madv = max(madv, ad)
    j = je - 1
    return pnl + (1 - done) * (c1[j] - e) / e * 100 * side, j, 3 if resc else 0


def live_ladder(h1, l1, c1, jf, side, e, lv, plan, buf, hold):
    """The bot's way: the stop checked first (the paper's own), then stakan3.minute at the close of the minute."""
    dec = dict(side_n=side, lv=lv, plan=plan, buf=buf)
    L = stakan3.ladder_state(dec, e, jf * 60)
    stop = e * (1 - side * stakan3.ESTOP_PCT / 100)
    first = stop
    pnl, left = 0.0, 1.0
    for j in range(jf, min(len(h1), jf + hold)):
        if (l1[j] <= stop) if side > 0 else (h1[j] >= stop):
            return pnl + left * (stop - e) / e * 100 * side, j, -1 if stop == first else 2
        for a in stakan3.minute(L, j * 60, h1[j], l1[j], stop, thr=0.0):
            if a[0] == 'stop':
                stop = a[1]
                continue
            pnl += a[2] * (a[1] - e) / e * 100 * side
            left -= a[2]
            if a[0] == 'part' and a[3] == 'LEVEL_%d' % len(lv):
                return pnl, j, 1
    j = min(len(h1), jf + hold) - 1
    return pnl + left * (c1[j] - e) / e * 100 * side, j, 3 if L['resc'] else 0


@pytest.mark.parametrize('plan', [0, 1, 2])
def test_minute_ladder_equals_the_research_sim(plan):
    """400 random walks per plan: the bot's minute-by-minute ladder gives the research sim_ladder's result exactly."""
    rnd = random.Random(7 + plan)
    pl = stakan3.PLANS[plan]
    for _ in range(400):
        side = rnd.choice((1, -1))
        e = 100.0
        buf = rnd.uniform(0.2, 1.0)
        n = rnd.randint(1, 4)
        lv = [e + side * buf * (i + 1) * rnd.uniform(0.8, 1.6) for i in range(n)]
        lv = sorted(lv, reverse=side < 0)
        c, H, Lo, C = e, [], [], []
        for _j in range(300):
            o = c
            c = o + rnd.gauss(0, 0.35)
            H.append(max(o, c) + abs(rnd.gauss(0, 0.2)))
            Lo.append(min(o, c) - abs(rnd.gauss(0, 0.2)))
            C.append(c)
        jf = 3
        want = sim_ladder(H, Lo, C, jf, side, e, lv, e * (1 - side * 0.09), pl['be'], pl['pull'], pl['rescue'], 3 * buf, 240,
                          stakan3.BE_OFF)
        got = live_ladder(H, Lo, C, jf, side, e, lv, plan, buf, 240)
        assert got[1:] == want[1:] and got[0] == pytest.approx(want[0], abs=1e-9)


def test_level_needs_the_price_through():
    L = stakan3.ladder_state(dict(side_n=1, lv=[101.0, 102.0], plan=0, buf=0.5), 100.0, 0)
    assert stakan3.minute(L, 60, 101.02, 100.5, 91.0) == []                     # 0.02 % past: not yet
    assert stakan3.minute(L, 120, 101.04, 100.5, 91.0) == [('part', 101.0, 0.5, 'LEVEL_1')]


def test_best_row_and_keeps():
    rows = [dict(sym=SYM, side=1, entry=1.0, buf=0.01, nlv=2, lv=[1.02, 1.03], ev=[-0.1, 0.2, 0.1]),
            dict(sym=SYM, side=-1, entry=1.1, buf=0.01, nlv=1, lv=[1.05], ev=[0.3, -0.2, 0.0]),
            dict(sym=SYM, side=1, entry=0.9, buf=0.01, nlv=1, lv=[0.95], ev=[-0.5, -0.1, -0.2])]
    r, p = stakan3.best_row(rows)
    assert r['side'] == -1 and p == 0
    assert stakan3.best_row(rows[2:]) is None                                   # nothing with an expected R > 0
    assert stakan3.keeps(rows, 1, 1.0012, 0.01, 1)                              # within 0.15 zone, plan 1 still > 0
    assert not stakan3.keeps(rows, 1, 1.002, 0.01, 1)                           # 0.2 zone away
    assert not stakan3.keeps(rows, 1, 1.0, 0.01, 0)                             # its plan is no longer > 0
    assert not stakan3.keeps(rows, -1, 1.0, 0.01, 1)                            # the other side


def signals(tmp_path, rows, now, T):
    path = tmp_path / 'stakan3' / 'signals.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(T=T, made=now - 20, model='2026-11-22', coins=1, syms=[SYM], cand=5, rows=rows,
                                    plans=['a', 'b', 'c'], sec=20)))
    return path


def make(tmp_path, armed=False, strategy='stakan3', strategies=None, now=1_795_400_000):
    s = Settings()
    store = Store(tmp_path / 'v.sqlite')
    paper = Paper(store, s)
    k = stakan3.Live(store, s, path=tmp_path / 'stakan3' / 'signals.json')
    entered, withdrawn = [], []

    async def enter(sym, side, stop_pct, decision):
        entered.append((sym, side, stop_pct, decision))
        return True

    async def withdraw_own(cids):
        withdrawn.append(set(cids))
    real = SimpleNamespace(armed=armed, limits=RealSettings(strategy=strategy, strategies=strategies or []),
                           free_slots=lambda: 1, state=dict(positions={}, intents={}), enter=enter, error=lambda exc: None,
                           save=lambda: None, withdraw_own=withdraw_own)
    quotes = {SYM: dict(bid=1.02, ask=1.0201, t=now)}
    eng = SimpleNamespace(settings=s, paper=paper, stakan3=k, real=real, errors={}, store=store, universe=[SYM],
                          feed=SimpleNamespace(quotes=quotes, now=lambda: now), rings={})
    for name in ('stakan3_cycle', 'stakan3_keep', 'stakan3_coin', 'stakan3_real_intents', 'minute_stakan3'):
        setattr(eng, name, getattr(Engine, name).__get__(eng))
    return s, eng, paper, k, entered, withdrawn


ROW = dict(sym=SYM, side=1, entry=1.0, buf=0.01, nlv=3, lv=[1.01, 1.02, 1.03], ev=[0.1, 0.4, 0.2], kind='lvl')


def test_paper_limit_kept_then_withdrawn(tmp_path):
    now = 1_795_400_000
    T = now // 900 * 900
    s, eng, paper, k, entered, _ = make(tmp_path, armed=True, strategy='auto', now=now)
    signals(tmp_path, [ROW], now, T)
    assert k.read(now)
    asyncio.run(eng.stakan3_cycle(now))
    p = paper.positions['S3'][SYM]
    d = p['decision']
    assert p['pending'] and p['limit'] == 1.0 and p['stop'] == pytest.approx(0.91) and p['expires'] == now + 4 * 3600
    assert d['strategy'] == 'stakan3' and d['plan'] == 1 and d['no_take'] and d['hold_min'] == 1440
    assert d['fill_through'] == 0.0003 and d['lv'] == [1.01, 1.02, 1.03]
    assert entered == []                                                        # «Авто» does not take it
    near = dict(ROW, entry=1.001, ev=[-0.1, 0.05, -0.1])                        # 0.1 zone away, plan 1 still > 0: kept
    signals(tmp_path, [near], now + 900, T + 900)
    assert k.read(now + 900)
    asyncio.run(eng.stakan3_cycle(now + 900))
    assert paper.positions['S3'][SYM] is p
    signals(tmp_path, [dict(near, ev=[0.3, -0.1, 0.2])], now + 1800, T + 1800)  # plan 1 no longer > 0: withdrawn
    assert k.read(now + 1800)
    eng.feed.quotes[SYM] = dict(bid=1.02, ask=1.0201, t=now + 1800)
    asyncio.run(eng.stakan3_cycle(now + 1800))
    assert SYM not in paper.positions['S3'] or paper.positions['S3'][SYM] is not p
    assert paper.positions['S3'][SYM]['decision']['plan'] == 0                  # the free coin takes the best again


def test_old_file_is_not_traded(tmp_path):
    now = 1_795_400_000
    s, eng, paper, k, entered, _ = make(tmp_path, now=now)
    path = signals(tmp_path, [ROW], now - 2000, now // 900 * 900)
    assert not k.read(now)


def test_paper_ladder_parts_be_and_last_level(tmp_path):
    now = 1_795_400_000
    T = now // 900 * 900
    s, eng, paper, k, _, _ = make(tmp_path, now=now)
    signals(tmp_path, [ROW], now, T)
    k.read(now)
    asyncio.run(eng.stakan3_cycle(now))
    p = paper.positions['S3'][SYM]
    paper.pending('S3', SYM, p, 0.9996, 0.9997, now + 10)                     # traded 0.04 % past the limit: filled
    assert not p['pending']
    q0 = p['qty']
    t0 = int(p['opened']) // 60 * 60
    eng.minute_stakan3(SYM, t0, 1.02, 0.99, now + 60)                            # the fill minute: only the adverse move
    assert p['qty'] == q0 and 's3' in p
    eng.minute_stakan3(SYM, t0 + 60, 1.0105, 0.995, now + 120)                   # level 1: a third by limit, stop to BE
    assert p['qty'] == pytest.approx(q0 * 2 / 3) and p['stop'] == pytest.approx(1.001)
    eng.minute_stakan3(SYM, t0 + 120, 1.0205, 1.005, now + 180)                  # level 2: stop pulled to level 1
    assert p['qty'] == pytest.approx(q0 / 3) and p['stop'] == pytest.approx(1.01)
    eng.minute_stakan3(SYM, t0 + 180, 1.0305, 1.015, now + 240)                  # level 3 closes the rest
    assert SYM not in paper.positions['S3']
    tr, = paper.store.trades('S3')
    assert tr['reason'] == 'LEVEL_3' and len(tr['parts']) == 2
    assert tr['gross'] == pytest.approx(q0 / 3 * (0.01 + 0.02 + 0.03), rel=1e-9)


def test_real_when_ticked_only(tmp_path):
    now = 1_795_400_000
    T = now // 900 * 900
    s, eng, paper, k, entered, withdrawn = make(tmp_path, armed=True, strategy='some', strategies=['stakan3'], now=now)
    signals(tmp_path, [ROW], now, T)
    k.read(now)
    asyncio.run(eng.stakan3_cycle(now))
    (sym, side, stop_pct, d), = entered
    assert side == 'LONG' and d['limit_price'] == 1.0 and d['stop_before_liq'] and d['hold_min'] == 1440
    assert d['limit_s'] == 4 * 3600 and not d.get('owner_stop')
    eng.real.state['intents']['c1'] = dict(symbol=SYM, ctx=dict(decision=d))
    signals(tmp_path, [], now + 900, T + 900)
    k.read(now + 900)
    asyncio.run(eng.stakan3_cycle(now + 900))
    assert withdrawn == [{'c1'}]


def test_settings_account_and_real_list():      # owner 27.11: conserved in production; checked as if live (conftest)
    s = Settings()
    assert s.stakan3 and s.stakan3_on() and not s.stakan3_in_auto and s.stakan3_positions == 30
    a = s.stakan3_account()
    assert (a.name, a.margin, a.leverage, a.max_positions) == ('S3', 100.0, 10, 30)
    assert 'S3' in Paper(Store(':memory:'), s).accounts and 'S3' in Paper.FIXED
    assert 'stakan3' in config.REAL_ACTIVE and real_mod.real_allowed(dict(strategy='stakan3'))
    assert RealSettings(strategy='some', strategies=['stakan3']).strategies == ['stakan3']
    eng = SimpleNamespace(settings=s, stakan3=object(), real=SimpleNamespace(limits=RealSettings(strategy='auto')))
    assert 'stakan3' in engine_mod.real_rules(eng) and not engine_mod.real_follows(eng, 'stakan3')
    eng.real.limits = RealSettings(strategy='some', strategies=['stakan3'])
    assert engine_mod.real_follows(eng, 'stakan3')


class Client:
    def __init__(self):
        self.sent, self.status = [], {}

    async def call(self, method, path, params=None, signed=True):
        q = dict(params or {})
        self.sent.append((method, path, q))
        if method == 'POST' and path == '/fapi/v1/order':
            self.open_ids.add(q.get('newClientOrderId'))
        if method == 'DELETE' and path == '/fapi/v1/order':
            self.open_ids.discard(q.get('origClientOrderId'))
        if method == 'GET' and path == '/fapi/v1/openOrders':
            return [dict(clientOrderId=c) for c in self.open_ids if self.status.get(c, 'NEW') == 'NEW']
        if method == 'GET' and path == '/fapi/v1/order':
            return dict(status=self.status.get(q['origClientOrderId'], 'NEW'), executedQty='0')
        return {}

    @property
    def open_ids(self):
        return self.__dict__.setdefault('_open', set())


def test_real_ladder_of_takes_and_be(tmp_path):
    """Real: after the fill a reduce-only post-only limit at every level (equal parts, the last one the rest); a filled
    first level moves the stop to BE (protect() places it again), the second pulls it to the first level."""
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    r.client = Client()
    dec = dict(target='scalp15', strategy='stakan3', no_take=True, side_n=1, lv=[1.01, 1.02, 1.03], plan=1, buf=0.01)
    p = dict(symbol=SYM, side='LONG', qty='100', entry=1.0, tick='0.0001', step='1', position_side='BOTH', opened=1_795_400_000,
             stop=0.91, worst=1.0, decision=dec, exchange_stop='x')
    r.state['positions'][SYM] = p
    asyncio.run(r.s3_place(p))
    posts = [q for m, path, q in r.client.sent if m == 'POST']
    assert [(q['price'], q['quantity'], q['timeInForce'], q['reduceOnly']) for q in posts] == \
        [('1.01', '33', 'GTX', 'true'), ('1.02', '33', 'GTX', 'true'), ('1.03', '34', 'GTX', 'true')]
    r.client.status[p['s3_rungs'][0]['cid']] = 'FILLED'
    r.client.sent.clear()
    asyncio.run(r.s3_sync(p, 67.0))
    assert p['qty'] == '67' and p['stop'] == pytest.approx(1.001) and 'exchange_stop' not in p and p['s3']['k'] == 1
    assert not [q for m, path, q in r.client.sent if m == 'POST']               # the other two orders stay as they are
    # owner 23.11 (up to 30 real trades): one openOrders per coin, a query by client ID only for the take that left the book
    asks = [q for m, path, q in r.client.sent if m == 'GET' and path == '/fapi/v1/order']
    assert [q['origClientOrderId'] for q in asks] == [p['s3_rungs'][0]['cid']]
    assert sum(1 for m, path, q in r.client.sent if path == '/fapi/v1/openOrders') == 1
    r.client.status[p['s3_rungs'][1]['cid']] = 'FILLED'
    asyncio.run(r.s3_sync(p, 34.0))
    assert p['stop'] == pytest.approx(1.01) and p['s3']['k'] == 2


def test_real_takes_kept_when_open_orders_fails(tmp_path):
    """openOrders refused: every waiting take is asked by its client ID, as before 23.11 (nothing is lost)."""
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    r.client = Client()
    dec = dict(target='scalp15', strategy='stakan3', no_take=True, side_n=1, lv=[1.01, 1.02, 1.03], plan=1, buf=0.01)
    p = dict(symbol=SYM, side='LONG', qty='100', entry=1.0, tick='0.0001', step='1', position_side='BOTH', opened=1_795_400_000,
             stop=0.91, worst=1.0, decision=dec, exchange_stop='x')
    r.state['positions'][SYM] = p
    asyncio.run(r.s3_place(p))
    base = r.client.call

    async def call(method, path, params=None, signed=True):
        if path == '/fapi/v1/openOrders':
            raise real_mod.LiveError(-1003, 'too many requests')
        return await base(method, path, params, signed)
    r.client.call = call
    r.client.status[p['s3_rungs'][0]['cid']] = 'FILLED'
    r.client.sent.clear()
    asyncio.run(r.s3_sync(p, 67.0))
    assert p['s3']['k'] == 1 and p['stop'] == pytest.approx(1.001)
    assert len([q for m, path, q in r.client.sent if m == 'GET' and path == '/fapi/v1/order']) == 3


def test_coin_the_service_could_not_compute_keeps_its_limit(tmp_path):
    """22.11 18:45 PC: Binance limited the service (429 / 418); a coin with an error in the file is not «no longer wanted»."""
    now = 1_795_400_000
    T = now // 900 * 900
    s, eng, paper, k, _, _ = make(tmp_path, now=now)
    signals(tmp_path, [ROW], now, T)
    k.read(now)
    asyncio.run(eng.stakan3_cycle(now))
    p = paper.positions['S3'][SYM]
    path = tmp_path / 'stakan3' / 'signals.json'
    path.write_text(json.dumps(dict(T=T + 900, made=now + 880, syms=[SYM], rows=[], errors={SYM: 'binance wait'})))
    assert k.read(now + 900)
    asyncio.run(eng.stakan3_cycle(now + 900))
    assert paper.positions['S3'][SYM] is p


def test_e3_filter_shown_in_status(tmp_path):
    """owner 22.11 22:24 PC: the panel shows the E3 filter of the service (threshold, removed last cycle and today)"""
    now = 1_795_400_000
    T = now // 900 * 900
    s, eng, paper, k, entered, _ = make(tmp_path, now=now)
    path = tmp_path / 'stakan3' / 'signals.json'
    path.parent.mkdir(exist_ok=True)
    for i, skipped in enumerate((3, 5)):
        path.write_text(json.dumps(dict(T=T + 900 * i, made=now + 900 * i - 20, version='s3-3', model='2026-11-22', coins=1,
                                        syms=[SYM], cand=9, rows=[ROW], plans=['a', 'b', 'c'], sec=20,
                                        e3=dict(file='2026-11-22', thr=0.15, skipped=skipped), e3_skipped=[])))
        os.utime(path, (now + i, now + i))
        assert k.read(now + 900 * i)
    st = k.status()
    assert st['service'] == 's3-3' and st['e3'] == dict(file='2026-11-22', thr=0.15, skipped=5)
    assert list(k.e3_day.values()) == [{'skip': 8, 'pass': 2, 'cycles': 2}]       # one PC day, both cycles
    # owner 22.11 (thread «Проверить пульт на баги»): a restart keeps «за сегодня» and does not count the same file twice
    k2 = stakan3.Live(k.store, s, path=path)
    assert list(k2.e3_day.values()) == [{'skip': 8, 'pass': 2, 'cycles': 2}]
    assert k2.read(now + 900)
    assert list(k2.e3_day.values()) == [{'skip': 8, 'pass': 2, 'cycles': 2}]
    path.write_text(json.dumps(dict(T=T + 1800, made=now + 1800 - 20, coins=1, syms=[SYM], cand=9, rows=[ROW], plans=['a'], sec=1)))
    os.utime(path, (now + 5, now + 5))
    assert k.read(now + 1800)
    assert k.status()['e3'] is None                                             # a service without the filter: «выключен»


def test_free_places_go_to_the_best_expected_r_not_alphabet(tmp_path):
    """Owner 22.11 (thread «Проверить пульт на баги после выкладок»): with one place left the coin with the best expected R
    gets it (paper S3 and real), not the first one in the alphabet (real took 1000BONK, paper only A..E coins)."""
    now = 1_795_400_000
    T = now // 900 * 900
    s, eng, paper, k, entered, _ = make(tmp_path, armed=True, strategy='stakan3', now=now)
    paper.accounts['S3'].max_positions = 1
    weak = dict(ROW, sym='AAAUSDT', ev=[0.05, 0.1, 0.02])
    best = dict(ROW, sym='ZZZUSDT', ev=[0.2, 0.9, 0.3])
    for sym in ('AAAUSDT', 'ZZZUSDT'):
        eng.feed.quotes[sym] = dict(bid=1.02, ask=1.0201, t=now)
    signals(tmp_path, [weak, best], now, T)
    assert k.read(now)
    asyncio.run(eng.stakan3_cycle(now))
    assert list(paper.positions['S3']) == ['ZZZUSDT']
    assert [e[0] for e in entered][:1] == ['ZZZUSDT']



def _closed(tmp_path, fills, cids):
    """A «Стакан v3» short closed on Binance; the closing orders carry these client IDs (by order ID)."""
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    c = Client()
    r.client = c
    dec = dict(target='scalp15', strategy='stakan3', no_take=True, side_n=1, lv=[0.99, 0.98], plan=1, buf=0.01)
    p = dict(symbol=SYM, side='SHORT', qty='100', entry=1.0, tick='0.0001', step='1', position_side='BOTH', account='REAL',
             opened=1_795_400_000, stop=1.09, worst=1.0, decision=dec, exchange_stop='x', entry_order_id=1, margin=10.0,
             be_on=False, guard='vv-s-abc')
    r.state['positions'][SYM] = p
    asyncio.run(r.s3_place(p))
    base = c.call
    t0 = p['opened'] * 1000
    rows = [dict(orderId=1, side='SELL', qty='100', price='1.0', commission='0', commissionAsset='USDT', realizedPnl='0', time=t0)]
    rows += [dict(orderId=o, side='BUY', qty=q, price=px, commission='0', commissionAsset='USDT',
                  realizedPnl=str(round(float(q) * (1 - float(px)), 6)), time=t0 + 60_000 * (k + 1)) for k, (o, q, px) in enumerate(fills)]

    async def call(method, path, params=None, signed=True):
        if path == '/fapi/v1/userTrades':
            return rows
        if path == '/fapi/v1/income':
            return []
        if method == 'GET' and path == '/fapi/v1/order' and 'orderId' in (params or {}):
            if params['orderId'] not in cids:
                raise real_mod.LiveError(-2013, 'Order does not exist')
            return dict(orderId=params['orderId'], clientOrderId=cids[params['orderId']], status='FILLED')
        return await base(method, path, params, signed)
    c.call = call
    asyncio.run(r.book_close(p, p['opened'] + 300))
    (t,) = r.store.trades('REAL')
    return t


def test_real_closed_by_its_last_take_is_booked_as_take(tmp_path):
    """Owner 23.11 18:47 PC («А кем закрыта если не ботом?»): ADA / AAVE / XLM shorts closed by the bot's own ladder takes
    (client IDs vv-s3t…) were booked «закрыта не ботом». Now: «тейк»."""
    t = _closed(tmp_path, [(11, '50', '0.99'), (12, '50', '0.98')], {11: 'vv-s3t1-aa', 12: 'vv-s3t2-bb'})
    assert t['reason'] == 'TAKE' and t['pnl'] > 0


def test_real_exchange_stop_after_a_take_is_a_stop(tmp_path):
    """23.11 15:58 PC ENA / PENGU / XPL: the bot's exchange stop (vv-s-…) filled 0.4 % before its level in a squeeze, after
    a take: a stop, not «закрыта не ботом» (the average exit of all fills is far from the stop)."""
    t = _closed(tmp_path, [(11, '30', '0.99'), (13, '70', '1.085')], {11: 'vv-s3t1-aa', 13: 'vv-s-abc'})
    assert t['reason'] == 'STOP' and t['pnl'] < 0


def test_real_closed_in_the_binance_app_stays_not_by_the_bot(tmp_path):
    """23.11 03:27 PC AAVE / PEPE / BONK / SHIB: closed on the Binance site (web_…) near the entry: «закрыта не ботом»."""
    t = _closed(tmp_path, [(14, '100', '0.995')], {14: 'web_vOfs549wXcaQJwqX2ttQ'})
    assert t['reason'] == 'EXCHANGE_CLOSE'


def test_real_liquidation_and_unknown_order(tmp_path):
    """Binance liquidation (autoclose-…) = «ликвидация»; when Binance does not answer the order query: the old rule."""
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    assert _closed(tmp_path / 'a', [(15, '100', '1.095')], {15: 'autoclose-1795400000'})['reason'] == 'LIQUIDATION'
    assert _closed(tmp_path / 'b', [(16, '100', '0.97')], {})['reason'] == 'EXCHANGE_CLOSE'
