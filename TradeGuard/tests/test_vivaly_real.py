import asyncio
import time
import pytest
from fastapi.testclient import TestClient
from backend.vivaly.binance import LiveError
from backend.vivaly import real as real_mod
from backend.vivaly.config import Settings
from vivaly_defaults import OLD, defaults


@pytest.fixture(autouse=True)
def goals_mode():
    """These tests cover the entry / exit goals, switched off by «Скальп 15» (owner 28.10): run them in 'goals' mode, with
    the rules before the owner's 1.11 plan (vivaly_defaults.OLD)."""
    with defaults(dict(OLD, entry_mode='goals'), real_pause=900):
        yield


class Fake:
    """Minimal Binance USDT-M: one coin, market orders fill at the book, algo stops are stored."""

    def __init__(self):
        self.price = 100.0
        self.amt = 0.0
        self.orders, self.algos, self.fills, self.calls = {}, {}, [], []
        self.side = None
        self.foreign_position = False
        self.hedge = False

    async def clock(self):
        pass

    def fill_limit(self, cid):
        """Owner 1.11 stage 1c: the resting limit order cid fills at its price."""
        o = self.orders[cid]
        params, price = o['params'], float(o['params']['price'])
        q = float(params['quantity']) * (1 if params['side'] == 'BUY' else -1)
        closing = self.amt != 0
        if not closing:
            self.side, self.entry = ('LONG' if q > 0 else 'SHORT'), price
        pnl = 0.0 if not closing else (price - self.entry) * -q
        self.amt += q
        o.update(status='FILLED', executedQty=params['quantity'], avgPrice=str(price))
        self.fills.append(dict(orderId=o['orderId'], side=params['side'], qty=params['quantity'], price=str(price),
                               commission=str(abs(q) * price * 0.0002), commissionAsset='USDT', realizedPnl=str(pnl),
                               time=int(time.time() * 1000), positionSide=params['positionSide']))

    def fill_part(self, cid, qty):
        """1.11: the resting limit take cid fills only qty (it stays open for the rest)."""
        o = self.orders[cid]
        params, price = o['params'], float(o['params']['price'])
        q = qty * (1 if params['side'] == 'BUY' else -1)
        self.amt = round(self.amt + q, 9)
        o['executedQty'] = str(float(o['executedQty']) + qty)
        self.fills.append(dict(orderId=o['orderId'], side=params['side'], qty=str(qty), price=str(price),
                               commission=str(qty * price * 0.0002), commissionAsset='USDT',
                               realizedPnl=str((price - self.entry) * -q), time=int(time.time() * 1000),
                               positionSide=params['positionSide']))

    async def close(self):
        pass

    async def call(self, method, path, params=None, signed=True):
        params = params or {}
        self.calls.append((method, path, dict(params)))
        if path == '/fapi/v1/accountConfig':
            return {'canTrade': True}
        if path == '/fapi/v1/positionSide/dual':
            return {'dualSidePosition': self.hedge}
        if path == '/fapi/v1/multiAssetsMargin':
            return {'multiAssetsMargin': False}
        if path == '/fapi/v1/exchangeInfo':
            return {'symbols': [{'symbol': 'ABCUSDT', 'status': 'TRADING', 'quoteAsset': 'USDT', 'filters': [
                {'filterType': 'LOT_SIZE', 'stepSize': '0.001', 'minQty': '0.001', 'maxQty': '1000'},
                {'filterType': 'PRICE_FILTER', 'tickSize': '0.01'}, {'filterType': 'MIN_NOTIONAL', 'notional': '5'}]}]}
        if path == '/fapi/v1/ticker/bookTicker':
            return {'bidPrice': str(self.price), 'askPrice': str(self.price)}
        if path == '/fapi/v3/account':
            return {'availableBalance': '50'}
        if path == '/fapi/v1/leverageBracket':
            return [{'symbol': params['symbol'], 'brackets': [{'notionalCap': 50000, 'maintMarginRatio': 0.01}]}]
        if path == '/fapi/v1/marginType':
            raise LiveError(-4046)
        if path == '/fapi/v1/leverage':
            return {'leverage': params['leverage'], 'maxNotionalValue': '1000000'}
        if path in ('/fapi/v1/order', '/fapi/v1/algoOrder') and method == 'POST':
            assert params['positionSide'] == ('BOTH' if not self.hedge else ('LONG' if self.side == 'LONG' or path.endswith('order') and not self.amt and params['side'] == 'BUY' else 'SHORT'))
            if self.hedge and 'reduceOnly' in params:
                raise LiveError(-1106)
        if path == '/fapi/v1/order' and method == 'POST' and params.get('type') == 'LIMIT':
            # owner 1.11 stage 1c: a post-only limit rests until fill_limit()
            oid = len(self.orders) + 1
            self.orders[params['newClientOrderId']] = dict(orderId=oid, status='NEW', executedQty='0', avgPrice='0',
                                                           updateTime=1_790_000_000_000, params=dict(params))
            return dict(self.orders[params['newClientOrderId']])
        if path == '/fapi/v1/order' and method == 'DELETE':
            o = self.orders.get(params.get('origClientOrderId'))
            if not o or o['status'] != 'NEW':
                raise LiveError(-2011)
            o['status'] = 'CANCELED'
            return dict(o)
        if path == '/fapi/v1/order' and method == 'POST':
            q = float(params['quantity']) * (1 if params['side'] == 'BUY' else -1)
            closing = self.amt != 0
            if not closing:
                self.side = 'LONG' if q > 0 else 'SHORT'
            self.amt += q
            oid = len(self.orders) + 1
            pnl = 0.0 if not closing else (self.price - self.entry) * -q
            if not closing:
                self.entry = self.price
            self.orders[params['newClientOrderId']] = dict(orderId=oid, status='FILLED', executedQty=params['quantity'],
                                                           avgPrice=str(self.price), updateTime=1_790_000_000_000)
            self.fills.append(dict(orderId=oid, side=params['side'], qty=params['quantity'], price=str(self.price),
                                   commission=str(abs(q) * self.price * 0.0005), commissionAsset='USDT', realizedPnl=str(pnl), time=int(time.time() * 1000),
                                   positionSide=params['positionSide']))
            return self.orders[params['newClientOrderId']]
        if path == '/fapi/v1/order' and method == 'GET':
            if 'orderId' in params:
                return next(o for o in self.orders.values() if o['orderId'] == params['orderId'])
            return self.orders[params['origClientOrderId']]
        if path == '/fapi/v1/algoOrder' and method == 'POST':
            self.algos[params['clientAlgoId']] = params
            return {'algoStatus': 'NEW'}
        if path == '/fapi/v1/algoOrder' and method == 'DELETE':
            self.algos.pop(params['clientAlgoId'], None)
            return {}
        if path == '/fapi/v3/positionRisk':
            ps = 'BOTH' if not self.hedge else self.side
            rows = [{'symbol': 'ABCUSDT', 'positionSide': ps, 'positionAmt': str(self.amt), 'unRealizedProfit': '0',
                     'entryPrice': str(getattr(self, 'entry', 0) if self.amt else 0)}]
            if self.hedge:
                rows.append({'symbol': 'ABCUSDT', 'positionSide': 'SHORT' if ps == 'LONG' else 'LONG', 'positionAmt': '0'})
            if self.foreign_position:
                rows.append({'symbol': 'XYZUSDT', 'positionAmt': '1', 'unRealizedProfit': '0'})
            return rows
        if path == '/fapi/v1/openOrders':
            return [dict(clientOrderId=k, orderId=o['orderId'], symbol='ABCUSDT') for k, o in self.orders.items() if o['status'] == 'NEW']
        if path == '/fapi/v1/openAlgoOrders':
            return [{'clientAlgoId': k, 'symbol': v['symbol']} for k, v in self.algos.items()]
        if path == '/fapi/v1/userTrades':
            return [f for f in self.fills if f['time'] >= params.get('startTime', 0)
                    and params.get('orderId', f['orderId']) == f['orderId']]
        if path == '/fapi/v1/income':
            return [{'income': '-0.01', 'asset': 'USDT'}]
        raise AssertionError(path)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    # owner 19.11: no break-even on top of a strategy's own exit any more (the always-on protection is removed)
    fake = Fake()
    monkeypatch.setattr(real_mod, 'Client', lambda key, secret: fake)
    monkeypatch.setattr(real_mod.keystore, 'saved', lambda: False)
    monkeypatch.setattr(real_mod.keystore, 'available', lambda: False)
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    return r, fake


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize('hedge', [False, True])
def test_entry_has_exchange_stop_then_breakeven_then_close_books_trade(setup, hedge):
    r, fake = setup
    fake.hedge = hedge

    async def go():
        await r.connect('k', 's')
        assert not r.armed                       # connecting never enables entries
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        p = r.state['positions']['ABCUSDT']
        assert float(p['qty']) == 0.1 and len(fake.algos) == 1
        (stop,) = fake.algos.values()
        assert float(stop['triggerPrice']) == 98.0 and stop['side'] == 'SELL'
        assert stop.get('reduceOnly') == (None if hedge else 'true') and stop['positionSide'] == ('LONG' if hedge else 'BOTH')
        assert not await r.enter('ABCUSDT', 'LONG', 2.0, {})     # one trade per coin / 1 active bot
        r.on_quote('ABCUSDT', 102.1, 102.1, 1.0)               # +1R: no break-even any more (owner 19.11)
        assert not r.be_tasks and not p['be_on'] and len(fake.algos) == 1
        (stop,) = fake.algos.values()
        assert float(stop['triggerPrice']) == 98.0            # the strategy's own stop stays
        fake.price = 99.0
        await r.ai_close('ABCUSDT')
        assert fake.amt == 0
        await r.reconcile()
        assert not r.state['positions'] and not fake.algos
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'AI_EXIT' and t['pnl'] < 0 and t['funding'] == pytest.approx(-0.01)
        assert 850 < r.state['pauses']['ABCUSDT'] - time.time() <= 900  # owner 28.10: 15 min after a loss too
        assert not await r.enter('ABCUSDT', 'LONG', 2.0, {})
        assert r.skipped[-1]['reason'] == real_mod.TEXT['COIN_PAUSED']
    run(go())


def test_losing_model_change_close_keeps_real_on_and_the_coin_free(setup):
    """Owner 28.10: a trade closed because a new entry model took over neither stops real nor pauses the coin."""
    r, fake = setup

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=1, active_bots=1, stop_after_stop=True))
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm1'})
        fake.price = 99.0
        await r.ai_close('ABCUSDT', 'MODEL_CHANGE')
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'MODEL_CHANGE' and t['pnl'] < 0 and r.armed
        assert 'ABCUSDT' not in r.state['pauses']
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm2'})
    run(go())


def test_profitable_close_still_blocks_the_coin_for_15_minutes(setup):
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        fake.price = 101.0
        await r.ai_close('ABCUSDT')
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['pnl'] > 0
        left = r.state['pauses']['ABCUSDT'] - time.time()
        assert 800 < left <= 900                                 # 15 min after any close
        assert not await r.enter('ABCUSDT', 'LONG', 2.0, {})
        assert r.skipped[-1]['reason'] == real_mod.TEXT['COIN_PAUSED']
    run(go())


def test_stop_beyond_liquidation_is_skipped_not_reduced(setup):
    r, fake = setup

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=20, active_bots=3))
        await r.connect('k', 's')
        await r.arm(True)
        assert not await r.enter('ABCUSDT', 'SHORT', 4.5, {})
        assert r.skipped[-1]['reason'] == real_mod.TEXT['STOP_BEYOND_LIQUIDATION']
        assert not any(c[1] == '/fapi/v1/order' for c in fake.calls)
        assert await r.enter('ABCUSDT', 'SHORT', 0.9, {})
        assert float(r.state['positions']['ABCUSDT']['qty']) == 2.0   # 10 USDT x 20 at 100
    run(go())


def test_settings_only_when_stopped_and_flat(setup):
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        with pytest.raises(LiveError):
            await r.configure(dict(margin_usdt=5, leverage=1, active_bots=1))
        await r.arm(False)
        with pytest.raises(ValueError):
            await r.configure(dict(margin_usdt=5, leverage=1, active_bots=31))      # owner 23.11: up to 30 (was 10)
        await r.configure(dict(margin_usdt=6, leverage=10, active_bots=30))
        assert r.limits.active_bots == 30 and r.free_slots() == 30
        await r.configure(dict(margin_usdt=5, leverage=2, active_bots=2))
        assert r.limits.leverage == 2
    run(go())


def test_foreign_position_blocks_start(setup):
    r, fake = setup
    fake.foreign_position = True

    async def go():
        await r.connect('k', 's')
        with pytest.raises(LiveError):
            await r.arm(True)
        assert not r.armed
    run(go())


def hand_position(fake, amt=-0.2, at=None):
    """A position opened in the Binance app (or by the bot whose answer got lost): no record in the bot."""
    fake.amt, fake.entry, fake.side = amt, fake.price, 'LONG' if amt > 0 else 'SHORT'
    fake.fills.append(dict(orderId=99, side='BUY' if amt > 0 else 'SELL', qty=str(abs(amt)), price=str(fake.price),
                           commission='0.01', commissionAsset='USDT', realizedPnl='0',
                           time=int((at or time.time() - 600) * 1000), positionSide='BOTH'))


def test_position_without_record_is_adopted_stopped_and_closed_by_the_exit_ai(setup):
    """Owner 29.10: the key is the bot's only; INITUSDT stayed open on Binance without a record and without a stop.
    Owner 19.11 05:48 PC: a position opened by hand keeps the owner's own orders, gets only the emergency stop just before
    the liquidation (not the «Скальп 15» stop) and the take of the rule (from that rule's stop)."""
    r, fake = setup
    r.stop_hint = lambda sym: 3.0
    seen = []
    r.on_adopt = seen.append
    opened = time.time() - 600
    hand_position(fake, -0.2, opened)
    fake.algos['manual-1'] = dict(symbol='ABCUSDT', triggerPrice='110', quantity='0.2')    # a stop set by hand

    async def go():
        await r.connect('k', 's')
        p = r.state['positions']['ABCUSDT']
        emergency = r.settings.ladder_stop_pct(r.limits.leverage, 0.01)
        assert p['side'] == 'SHORT' and float(p['qty']) == 0.2 and p['entry'] == 100.0
        assert p['stop_pct'] == pytest.approx(emergency, abs=0.01)
        assert p['opened'] == pytest.approx(opened, abs=0.01) and p['entry_order_id'] == 99 and p['opened_known']
        d = p['decision']
        assert d['adopted'] and d['owner_stop'] and d['rule_stop_pct'] == 3.0 and d['target'] == real_mod.ADOPT_TARGET
        assert d['fixed_take_pct'] == r.adopt_take_pct(3.0) and d['t'] == p['opened'] and seen == ['ABCUSDT']
        assert 'manual-1' in fake.algos                       # the owner's own stop stays
        ours = [a for k, a in fake.algos.items() if k != 'manual-1']
        assert len(ours) == 1 and ours[0]['side'] == 'BUY'
        assert float(ours[0]['triggerPrice']) == pytest.approx(100 * (1 + emergency / 100), abs=0.01)
        await r.arm(True)                                     # the owner's stop on his own position does not block start
        assert r.armed and r.free_slots() == 0
        fake.price = 98.0
        await r.ai_close('ABCUSDT')
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'AI_EXIT' and t['adopted'] and t['pnl'] > 0 and t['exit'] == 98.0
        assert any(e == 'REAL_ADOPTED' for e in kinds(r)) and 'REAL_ADOPT_ORDERS_CANCELLED' not in kinds(r)
    run(go())


def kinds(r):
    return [row[0] for row in r.store.db.execute('SELECT kind FROM events')]


def test_adopted_position_without_known_opening_counts_as_old_and_stop_stays_inside_liquidation(setup):
    r, fake = setup
    hand_position(fake, 0.3, time.time() - 3 * 86400)        # older than the fills the bot looks at

    async def go():
        await r.connect('k', 's')
        p = r.state['positions']['ABCUSDT']
        assert not p['opened_known'] and time.time() - p['opened'] >= real_mod.ADOPT_LOOKBACK_S - 5
        assert p['decision']['rule_stop_pct'] == r.settings.scalp_stop_max_pct      # no history: the widest rule stop
        assert p['decision']['owner_stop'] and p['stop_pct'] == r.settings.ladder_stop_pct(r.limits.leverage, 0.01)
    run(go())
    assert real_mod.Real.adopt_stop_pct(r, 'ABCUSDT', 100.0, {'liquidationPrice': '95'}) == 4.0
    # the emergency stop never beyond the exchange's liquidation price (minus costs and the gap)
    pct = run(r.adopt_emergency_pct('ABCUSDT', 100.0, {'liquidationPrice': '91'}, 10, 1000.0))
    assert pct == pytest.approx(9 - r.settings.round_trip_cost() * 100 - r.settings.ladder_liq_gap_pct, abs=0.001)


def test_position_taken_over_before_the_fix_moves_to_the_emergency_stop_and_keeps_its_take(setup):
    """Owner 19.11 (TRUMP 05:35 PC): a hand position taken over with the «Скальп 15» stop gets the emergency stop at the
    next sync; its take stays."""
    r, fake = setup
    r.stop_hint = lambda sym: 3.0
    hand_position(fake, -0.2, time.time() - 600)

    async def go():
        await r.connect('k', 's')
        p = r.state['positions']['ABCUSDT']
        p['decision'].pop('owner_stop')                       # as it was taken over before the fix
        p['decision'].pop('fixed_take_pct')
        p['stop_pct'], p['stop'] = 3.0, 103.0
        p['take_pct'] = 9.0
        await r.reconcile()
        p = r.state['positions']['ABCUSDT']
        emergency = r.settings.ladder_stop_pct(r.limits.leverage, 0.01)
        assert p['decision']['owner_stop'] and p['decision']['fixed_take_pct'] == 9.0 and p['take_pct'] == 9.0
        assert p['stop_pct'] == pytest.approx(emergency, abs=0.01) and p['stop'] > 103.0
        assert 'REAL_ADOPTED_REFIT' in kinds(r)
        await r.reconcile()                                   # once only
        assert kinds(r).count('REAL_ADOPTED_REFIT') == 1
    run(go())


def test_position_resized_by_hand_is_followed_not_stopped(setup):
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        fake.amt += 0.05                                      # added by hand in the app
        await r.reconcile()
        p = r.state['positions']['ABCUSDT']
        assert r.armed and not p.get('uncertain') and float(p['qty']) == pytest.approx(0.15) and p['resized']
        (stop,) = fake.algos.values()
        assert float(stop['quantity']) == pytest.approx(0.15) and float(stop['triggerPrice']) == 98.0
        await r.arm(True)
        assert r.armed
    run(go())


def test_entry_answer_without_fill_price_is_asked_again(setup, monkeypatch):
    """29.10 15:57 PC INITUSDT: the order's answer had no avgPrice -> FILL_PRICE_UNKNOWN, no record, no stop."""
    r, fake = setup
    call = fake.call

    async def no_price(method, path, params=None, signed=True):
        out = await call(method, path, params, signed)
        if path == '/fapi/v1/order' and method == 'POST' and not r.state['positions']:
            out = dict(out, avgPrice='0.00')
        return out
    monkeypatch.setattr(fake, 'call', no_price)

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        p = r.state['positions']['ABCUSDT']
        assert p['entry'] == 100.0 and r.armed and len(fake.algos) == 1
    run(go())


def test_engine_stop_for_a_taken_over_position_is_the_scalp15_rule():
    from types import SimpleNamespace
    from backend.vivaly import scalp
    from backend.vivaly.engine import Engine
    assert real_mod.ADOPT_TARGET == scalp.TARGET          # the exit AI manages the trade
    atr = [0.01]
    stub = SimpleNamespace(rings={'ABCUSDT': None}, settings=Settings(),
                           market_row=lambda sym: (['m15_atr_14'], atr, 0.0, 0))
    assert Engine.adopt_stop_pct(stub, 'ABCUSDT') == pytest.approx(2.0)      # 2 x ATR15
    atr[0] = 0.2
    assert Engine.adopt_stop_pct(stub, 'ABCUSDT') == pytest.approx(10.0)     # at most 10 %
    assert Engine.adopt_stop_pct(stub, 'XYZUSDT') is None                    # no history yet


def test_real_buttons_only_from_this_pc():
    from backend.vivaly.service import app
    c = TestClient(app, base_url='http://127.0.0.1:8800')
    assert c.post('/api/real/arm', json={'on': True}, headers={'Origin': 'https://evil.example'}).status_code == 403
    assert TestClient(app, base_url='http://evil.example:8800').post('/api/real/arm', json={'on': True}).status_code == 403
    assert c.post('/api/real/entry_days', json={'days': 7}, headers={'Origin': 'https://evil.example'}).status_code == 403
    assert c.post('/api/real/entry_days', json={'days': '7'}).status_code == 422
    assert c.post('/api/real/close_one', json={'symbol': 'AUSDT'}, headers={'Origin': 'https://evil.example'}).status_code == 403
    assert c.post('/api/training/pause', json={'on': True}, headers={'Origin': 'https://evil.example'}).status_code == 403
    pre = c.options('/api/real/arm', headers={'Origin': 'http://127.0.0.1:8790', 'Access-Control-Request-Method': 'POST'})
    assert pre.status_code == 204 and pre.headers['access-control-allow-origin'] == 'http://127.0.0.1:8790'


def test_margin_mode_and_stop_after_stop(setup):
    """Owner 26.10: cross margin on request; «после стопа: остановить бота» switches entries off after a losing stop."""
    r, fake = setup

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=1, active_bots=1, margin_mode='CROSSED', stop_after_stop=True))
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        assert ('POST', '/fapi/v1/marginType', {'symbol': 'ABCUSDT', 'marginType': 'CROSSED'}) in fake.calls
        fake.price = 97.9                         # the exchange stop fires
        await fake.call('POST', '/fapi/v1/order', dict(symbol='ABCUSDT', side='SELL', quantity='0.1',
                                                       positionSide='BOTH', newClientOrderId='stop1'))
        fake.algos.clear()
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'STOP' and t['pnl'] < 0
        assert not r.armed and 'после стопа' in r.note
    run(go())


def test_rejected_entry_pauses_coin_and_keeps_real_on(setup):
    r, fake = setup
    real_call = fake.call

    async def call(method, path, params=None, signed=True):
        if path == '/fapi/v1/order' and method == 'POST':
            raise LiveError(-2019)              # margin is insufficient
        return await real_call(method, path, params, signed)

    fake.call = call

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert not await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        assert r.armed and not r.state['intents'] and not r.state['positions']
        assert r.state['pauses']['ABCUSDT'] > 0
        assert r.skipped[-1]['reason'] == real_mod.TEXT['ORDER_REJECTED']
    run(go())


def test_reconcile_puts_exchange_stop_back_in_line_with_breakeven(setup):
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        p = r.state['positions']['ABCUSDT']
        p['stop'], p['be_on'] = p['be_stop'], True      # e.g. state saved before the exchange confirmed
        await r.reconcile()
        (stop,) = fake.algos.values()
        assert float(stop['triggerPrice']) > 100
    run(go())


def test_losing_exit_ai_close_also_stops_after_stop(setup):
    """Owner 27.10: the bot kept trading after a losing exit-AI close; «после стопа» counts any losing bot close."""
    r, fake = setup

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=1, active_bots=1, stop_after_stop=True))
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        fake.price = 99.0
        await r.ai_close('ABCUSDT')
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'AI_EXIT' and t['pnl'] < 0
        assert not r.armed and 'после стопа' in r.note and not r.store.get('entries_on')
    run(go())


def test_restart_resumes_entries_only_if_they_were_on(setup, tmp_path):
    """Owner 27.10: after a scanner restart real comes back by itself when it was on; an open trade is managed anyway."""
    r, fake = setup

    async def restart():
        await r.shutdown()
        again = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
        await again.connect('k', 's')
        assert not again.armed and 'ведётся до закрытия' in again.note
        await again.resume()
        return again

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        again = await restart()
        assert again.armed and 'включена снова' in again.note
        assert 'ABCUSDT' in again.state['positions']
        await again.arm(False)
        r2 = again
        await r2.shutdown()
        third = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
        await third.connect('k', 's')
        await third.resume()
        assert not third.armed                    # the owner stopped entries before the restart
    run(go())


def test_stop_while_scanner_was_down_blocks_resume(setup, tmp_path):
    r, fake = setup

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=1, active_bots=1, stop_after_stop=True))
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        await r.shutdown()
        fake.price = 97.9                         # the exchange stop fires while the scanner is off
        await fake.call('POST', '/fapi/v1/order', dict(symbol='ABCUSDT', side='SELL', quantity='0.1',
                                                       positionSide='BOTH', newClientOrderId='stop1'))
        fake.algos.clear()
        again = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
        await again.connect('k', 's')
        await again.resume()
        assert not again.armed and 'после стопа' in again.note
    run(go())


def test_start_does_not_override_a_stop_the_sync_just_found(setup):
    """Audit 27.10: arm() syncs first; a losing stop booked there must not be overridden by the same start."""
    r, fake = setup

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=1, active_bots=1, stop_after_stop=True))
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        qty = r.state['positions']['ABCUSDT']['qty']
        fake.price = 97.9                         # the exchange stop fires, the scanner has not synced yet
        await fake.call('POST', '/fapi/v1/order', dict(symbol='ABCUSDT', side='SELL', quantity=qty,
                                                       positionSide='BOTH', newClientOrderId='stop1'))
        fake.algos.clear()
        with pytest.raises(LiveError):
            await r.arm(True)                     # e.g. resume() after a restart, or a second press
        assert not r.armed and not r.store.get('entries_on') and 'после стопа' in r.note
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'STOP'
        await r.arm(True)                         # the owner saw the note and starts again: now it works
        assert r.armed
    run(go())


def test_close_from_outside_is_not_booked_as_a_stop(setup):
    """Audit 27.10: a trade closed in the Binance app ended in profit far from the stop: «закрыта не ботом», not «стоп»."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        qty = r.state['positions']['ABCUSDT']['qty']
        fake.price = 101.0
        await fake.call('POST', '/fapi/v1/order', dict(symbol='ABCUSDT', side='SELL', quantity=qty,
                                                       positionSide='BOTH', newClientOrderId='byhand'))
        fake.algos.clear()
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'EXCHANGE_CLOSE' and t['pnl'] > 0
    run(go())


def _offline(fake):
    """Makes the fake exchange unreachable while fake.down is True (no internet)."""
    fake.down = False
    call = fake.call

    async def maybe(method, path, params=None, signed=True):
        if fake.down:
            raise LiveError('NETWORK', f'ConnectError, {method} {path}')
        return await call(method, path, params, signed)
    fake.call = maybe


async def _loop_for(r, seconds):
    task = asyncio.create_task(r.loop(wait=0.01))
    await asyncio.sleep(seconds)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


def test_lost_internet_pauses_entries_and_they_come_back_by_themselves(setup):
    """Owner 27.10: internet off for 10 minutes with the PC on -> real goes on by itself afterwards."""
    r, fake = setup
    _offline(fake)

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        fake.down = True
        await _loop_for(r, 0.1)                   # syncs fail: entries pause, but stay wanted
        assert not r.armed and r.store.get('entries_on') and r.link_down and 'Нет связи' in r.note
        fake.down = False
        await _loop_for(r, 0.1)
        assert r.armed and r.link_down is None and 'обрыва связи' in r.note
    run(go())


def test_losing_stop_during_the_outage_still_stops_the_bot(setup):
    r, fake = setup
    _offline(fake)

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=1, active_bots=1, stop_after_stop=True))
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        qty = r.state['positions']['ABCUSDT']['qty']
        fake.down = True
        await _loop_for(r, 0.1)
        fake.down = False
        fake.price = 97.9                         # the exchange stop fired while the link was down
        await fake.call('POST', '/fapi/v1/order', dict(symbol='ABCUSDT', side='SELL', quantity=qty,
                                                       positionSide='BOTH', newClientOrderId='stop1'))
        fake.algos.clear()
        await _loop_for(r, 0.1)
        assert not r.armed and not r.store.get('entries_on') and 'после стопа' in r.note and r.link_down is None
    run(go())


def test_saved_key_is_connected_again_when_the_internet_comes_back(setup, monkeypatch, tmp_path):
    """PC rebooted, the scanner started before the internet: the saved key is retried until it connects."""
    r, fake = setup
    _offline(fake)
    monkeypatch.setattr(real_mod.keystore, 'saved', lambda: True)
    monkeypatch.setattr(real_mod.keystore, 'load', lambda: ('k', 's'))

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        await r.shutdown()
        again = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
        again.RETRY_NET_S = 0
        fake.down = True
        await _loop_for(again, 0.1)
        assert again.client is None and 'пробую снова' in again.note
        fake.down = False
        await _loop_for(again, 0.1)
        assert again.client is not None and again.armed
        await again.disconnect()                  # the owner's «Отключить» is final: no reconnect
        await _loop_for(again, 0.1)
        assert again.client is None and not again.armed
    run(go())


def test_ip_rate_limit_retries_the_saved_key_soon_not_in_10_min_22_11(setup, monkeypatch, tmp_path):
    """Owner 22.11 19:01 PC: Binance -1003 (the PC's IP over its weight) refused the saved key and real waited 10 min with
    «Запустить» grey long after the limit was over. A rate limit is retried after 1 min (or Binance's Retry-After)."""
    _, fake = setup
    monkeypatch.setattr(real_mod.keystore, 'saved', lambda: True)
    monkeypatch.setattr(real_mod.keystore, 'load', lambda: ('k', 's'))
    limited = {'on': True, 'ra': None}
    call = fake.call

    async def maybe(method, path, params=None, signed=True):
        if limited['on']:
            raise LiveError(-1003, status=429, retry_after=limited['ra'])
        return await call(method, path, params, signed)
    fake.call = maybe

    async def go():
        r = real_mod.Real(Settings(), path=tmp_path / 'real1.sqlite')
        r.RETRY_LIMIT_S = 0                         # the test does not wait the real minute
        await _loop_for(r, 0.05)
        assert r.client is None and 'временно ограничил' in r.note and 'через 1 мин' in r.note
        limited['on'] = False                       # the limit is over: the next try connects by itself
        await _loop_for(r, 0.1)
        assert r.client is not None
        assert LiveError(-1003).rate_limited and LiveError(418, status=418).rate_limited
        assert not LiveError(-2015).rate_limited and not LiveError('NETWORK').rate_limited
        limited['on'], limited['ra'] = True, '300'  # a ban with Retry-After 300 s: wait it out, do not hammer Binance
        r2 = real_mod.Real(Settings(), path=tmp_path / 'real2.sqlite')
        await _loop_for(r2, 0.05)
        assert r2.client is None and 'через 5 мин' in r2.note
        await r.disconnect()
    run(go())


def half_exits(fake, times):
    """Exit market orders fill only half of the asked quantity (`times` of them)."""
    real_call, left = fake.call, [times]

    async def call(method, path, params=None, signed=True):
        if path == '/fapi/v1/order' and method == 'POST' and fake.amt and left[0]:
            left[0] -= 1
            params = dict(params, quantity=real_mod.quantize(float(params['quantity']) / 2, '0.001'))
        return await real_call(method, path, params, signed)

    fake.call = call


def test_partly_filled_close_sends_the_rest_at_market(setup):
    """Owner 27.10: after a close order filled in part, the rest is closed at market, nothing stays open."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        half_exits(fake, 1)
        fake.price = 101.0
        await r.ai_close('ABCUSDT')
        assert fake.amt == 0
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'AI_EXIT' and t['pnl'] > 0 and r.armed
    run(go())


def test_close_left_in_part_keeps_a_stop_for_the_rest_and_finishes_on_sync(setup):
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        half_exits(fake, 3)                      # three orders in a row fill only half
        await r.ai_close('ABCUSDT')
        p = r.state['positions']['ABCUSDT']
        assert fake.amt > 0 and float(p['qty']) == pytest.approx(fake.amt) and not p.get('closing')
        (stop,) = fake.algos.values()
        assert float(stop['quantity']) == pytest.approx(fake.amt)      # the exchange stop covers exactly the rest
        p['closing'] = True                      # e.g. the scanner stopped right there: the next sync closes the rest
        await r.reconcile()
        assert fake.amt == pytest.approx(0) and r.armed
        fake.amt = 0.0                           # float noise of the fake exchange
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'AI_EXIT'
    run(go())


def test_trailing_exit_ai_moves_the_exchange_stop_only_tighter(setup):
    """Owner 27.10 (step 2): the trailing exit AI moves the stop on the exchange; the old stop is replaced, a move
    back is ignored, a later quote never loosens it, and a stop hit is booked as TRAIL."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        await r.trail('ABCUSDT', 99.5)
        (algo,) = fake.algos.values()
        p = r.state['positions']['ABCUSDT']
        assert float(algo['triggerPrice']) == 99.5 and p['trailed'] and p['stop'] == 99.5
        await r.trail('ABCUSDT', 99.0)                       # looser: ignored
        await r.trail('ABCUSDT', 99.501)                     # tiny move: waits for a bigger one
        assert float(next(iter(fake.algos.values()))['triggerPrice']) == 99.5
        await r.trail('ABCUSDT', 100.5)                      # past break-even (entry + fees)
        r.on_quote('ABCUSDT', 102.1, 102.1, 1.0)             # +1R: no break-even (owner 19.11), the trailing stop stays
        assert not r.be_tasks
        (algo,) = fake.algos.values()
        assert float(algo['triggerPrice']) == 100.5
        fake.price = 100.5                                   # the exchange stop fires
        await fake.call('POST', '/fapi/v1/order', dict(symbol='ABCUSDT', side='SELL', quantity=p['qty'],
                                                       positionSide='BOTH', newClientOrderId='trail1'))
        fake.algos.clear()
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'TRAIL' and t['pnl'] > 0
    run(go())


def test_order_not_visible_yet_is_asked_again_and_real_stays_on(setup, monkeypatch):
    """28.10 GRASS: the close filled, the GET right after it said -2013 (Binance did not show the order yet) and new
    real entries were stopped. Now a fresh order's -2013 is asked again for a few seconds."""
    r, fake = setup
    real_call = fake.call
    misses = []

    async def call(method, path, params=None, signed=True):
        if path == '/fapi/v1/order' and method == 'GET' and fake.amt == 0 and len(misses) < 2:
            misses.append(1)
            raise LiveError(-2013)
        r = await real_call(method, path, params, signed)
        if path == '/fapi/v1/order' and method == 'POST' and fake.amt == 0:
            return dict(r, status='NEW')         # 29.10: a non-final answer is still asked by its client ID
        return r

    fake.call = call
    monkeypatch.setattr(real_mod, 'ORDER_LOOKUP_WAITS', (0, 0, 0, None))

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        await r.ai_close('ABCUSDT')
        assert len(misses) == 2 and fake.amt == 0 and r.armed and not r.state['intents']
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'AI_EXIT' and r.armed
    run(go())


def test_owner_actions_and_settings_go_to_the_events_log(setup):
    """Owner 29.10: «Запустить», «Остановить», refused starts, new settings, «Закрыть все» are written down."""
    r, fake = setup

    def kinds():
        return [k for (k,) in r.store.db.execute('SELECT kind FROM events ORDER BY id')]

    async def go():
        await r.configure(dict(margin_usdt=30, leverage=5, active_bots=1, stop_after_stop=True))
        await r.configure(dict(margin_usdt=30, leverage=5, active_bots=1, stop_after_stop=True))   # same: not logged
        with pytest.raises(LiveError):
            await r.arm(True)                           # no key yet
        await r.connect('k', 's')
        await r.arm(True)
        await r.arm(False)
        await r.close_all()
        await r.resume()                                # entries were switched off: nothing, not an owner action
        assert kinds() == ['REAL_SETTINGS', 'REAL_ARM_REFUSED', 'REAL_CONNECTED', 'REAL_ARM', 'REAL_DISARM', 'REAL_CLOSE_ALL']
        body = r.store.db.execute("SELECT body FROM events WHERE kind='REAL_SETTINGS'").fetchone()[0]
        assert '"leverage": 5' in body and '"leverage": 1' in body
        r.store.set('entries_on', True)
        await r.resume()
        assert kinds()[-1] == 'REAL_RESUMED'            # resume is logged as itself, not as the owner's start
    run(go())


def test_entry_asks_the_exchange_once_per_coin_and_records_quote_and_delay(setup):
    """Owner 29.10: faster entry. Margin mode + leverage confirmed once are reused; the final POST answer is used without
    a GET; the quote the bot saw, the slippage and the seconds after the signal are kept with the trade."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        fake.calls.clear()
        t0 = time.time() - 5
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm', 't': t0})
        paths = [(m, p) for m, p, _ in fake.calls]
        assert ('POST', '/fapi/v1/leverage') in paths and ('GET', '/fapi/v1/order') not in paths
        p = r.state['positions']['ABCUSDT']
        q = p['entry_quote']
        assert q['ask'] == 100.0 and q['slip_pct'] == 0 and q['after_signal_s'] >= 5 and q['prep_s'] >= 0
        assert q['filled_after_signal_s'] is not None
        await r.ai_close('ABCUSDT')
        await r.reconcile()
        r.state['pauses'].clear()
        fake.calls.clear()
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        paths = [(m, p) for m, p, _ in fake.calls]
        assert ('POST', '/fapi/v1/leverage') not in paths and ('POST', '/fapi/v1/marginType') not in paths
        await r.ai_close('ABCUSDT')
        await r.reconcile()
        await r.arm(False)
        await r.configure(dict(margin_usdt=10, leverage=2, active_bots=1))       # new settings: asked again
        await r.arm(True)
        r.state['pauses'].clear()
        fake.calls.clear()
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        assert ('POST', '/fapi/v1/leverage', {'symbol': 'ABCUSDT', 'leverage': 2}) in fake.calls
    run(go())


def test_exit_checks_are_kept_with_the_real_trade(setup):
    """Owner 29.10: every exit-AI check of a real trade (minute, value, quote, action) stays with the closed trade."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        for m in range(1, 80):
            r.exit_seen('ABCUSDT', m, 0.5, 100.0, 100.1, 'HOLD')
        r.exit_seen('ABCUSDT', 80, -0.2, 100.0, 100.1, 'AI_EXIT')
        r.exit_seen('XYZUSDT', 1, 0.1, 1, 1, 'HOLD')          # no such trade: ignored
        await r.ai_close('ABCUSDT')
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        log = t['exit_log']
        assert len(log) == real_mod.EXIT_LOG_MAX and log[-1] == dict(log[-1], m=80, v=-0.2, a='AI_EXIT', bid=100.0)
        assert 'exit_log' not in r.status()['trades'][0]      # the panel's status stays small
    run(go())


def test_entry_version_choice_works_while_trading(setup, tmp_path):
    """Owner 30.10: the version of the entry AI real takes is changed while trading, only next entries use it: open trades
    stay, the choice survives a restart, the start value is 30 days, 0 = every version."""
    r, fake = setup

    async def go():
        assert r.entry_days == 30 and r.status()['entry_days'] == 30
        await r.connect('k', 's')
        await r.arm(True)
        r.state['positions']['AUSDT'] = dict(symbol='AUSDT', side='LONG')
        await r.set_entry_days(7)
        assert r.armed and list(r.state['positions']) == ['AUSDT'] and r.status()['entry_days'] == 7
        assert real_mod.Real(Settings(), path=tmp_path / 'real.sqlite').entry_days == 7
        await r.set_entry_days(0)
        assert real_mod.Real(Settings(), path=tmp_path / 'real.sqlite').entry_days == 0
        with pytest.raises(LiveError):
            await r.set_entry_days(5)
        assert r.entry_days == 0
        del r.state['positions']['AUSDT']
    run(go())


def test_one_trade_closed_by_its_own_button(setup):
    """Owner 30.10: one trade closes at market; entries stay on and the other trades are not touched."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {})
        with pytest.raises(LiveError):
            await r.close_one('XYZUSDT')
        await r.close_one('ABCUSDT')
        assert r.armed and r.state['positions'].get('ABCUSDT', {}).get('close_reason', 'MANUAL_CLOSE') == 'MANUAL_CLOSE'
        assert [c for c in fake.calls if c[0] == 'POST' and c[1] == '/fapi/v1/order'][-1][2]['side'] == 'SELL'
        kinds = [k for (k,) in r.store.db.execute('SELECT kind FROM events ORDER BY id')]
        assert 'REAL_CLOSE_ONE' in kinds and 'REAL_CLOSE_ALL' not in kinds and 'REAL_DISARM' not in kinds
    run(go())


def test_real_take_and_ladder_like_paper_owner_1_11(setup, tmp_path):
    """Owner 1.11 plan stage 1b: a «Скальп 15» real trade gets the same take and ladder as paper (ladder.py): the exchange
    stop moves to break-even +0.02 % after costs from +0.28 %, the take closes it at market."""
    _, fake = setup
    r = real_mod.Real(Settings(scalp_take_min_pct=0.28, scalp_limit_entry=False, scalp_limit_take=False), path=tmp_path / 'r2.sqlite')

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 4.0, {'model': 'm', 'target': 'scalp15'})
        p = r.state['positions']['ABCUSDT']
        assert p['take_pct'] == 1.0 and p['ladder']
        e = p['entry']
        r.on_quote('ABCUSDT', e * 1.003, e * 1.003, time.time())
        await asyncio.gather(*list(r.be_tasks.values()))
        (stop,) = fake.algos.values()
        assert p['rung'] == 1 and p['be_on'] and float(stop['triggerPrice']) > e
        fake.price = e * 1.0101                # owner 1.11 21:41 PC: a ladder trade has no take, it stays open
        r.on_quote('ABCUSDT', fake.price, fake.price, time.time())
        await asyncio.gather(*list(r.be_tasks.values()))
        assert fake.amt != 0 and not r.store.trades('REAL')
        fake.price = e * 1.014                 # past the 2nd step: the exchange stop locks +0.07 % or trails
        r.on_quote('ABCUSDT', fake.price, fake.price, time.time())
        await asyncio.gather(*list(r.be_tasks.values()))
        (stop,) = fake.algos.values()
        assert p['rung'] >= 2 and float(stop['triggerPrice']) > e * 1.0007
    run(go())


def test_real_limit_entry_and_limit_take_owner_1_11(setup, tmp_path, monkeypatch):
    """Owner 1.11 plan stage 1c: a «Скальп 15» real entry is a post-only limit at the bid (long) living 60 s; filled -> booked
    with the maker fee, the exchange stop and a resting reduce-only limit take; the take's fill closes the trade (TAKE).
    Not filled in time -> cancelled, a miss (limits.Misses)."""
    from backend.vivaly import limits
    from backend.vivaly.paper import Store
    _, fake = setup
    monkeypatch.setattr(real_mod, 'PAUSE_AFTER_CLOSE_S', 0)
    monkeypatch.setattr(real_mod, 'PAUSE_AFTER_LOSS_S', 0)
    s = Settings(scalp_take_min_pct=0.28, scalp_limit_entry=True, scalp_limit_take=True)
    r = real_mod.Real(s, path=tmp_path / 'r3.sqlite')
    r.misses = limits.Misses(Store(tmp_path / 'm.sqlite'), s)

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert not await r.enter('ABCUSDT', 'LONG', 0.4, {'model': 'm', 'target': 'scalp15'})   # placed, not filled yet
        (cid,) = [k for k in r.state['intents']]
        o = fake.orders[cid]['params']
        assert o['type'] == 'LIMIT' and o['timeInForce'] == 'GTX' and float(o['price']) == 100.0
        assert r.free_slots() == 0 and not await r.enter('ABCUSDT', 'LONG', 4.0, {'target': 'scalp15'})
        await r.reconcile()                                   # the waiting limit is left alone, its fill not adopted
        assert cid in r.state['intents'] and fake.orders[cid]['status'] == 'NEW'
        fake.fill_limit(cid)
        await r.watchers[cid]
        p = r.state['positions']['ABCUSDT']
        assert p['fee_in'] == s.maker_fee and p['entry'] == 100.0 and len(fake.algos) == 1
        tp = fake.orders[p['take_order']]['params']
        assert tp['type'] == 'LIMIT' and tp['side'] == 'SELL' and float(tp['price']) == 100.28 and tp.get('reduceOnly') == 'true'
        await r.ensure_exclusive()                            # the bot's own orders do not count as foreign
        fake.price = 100.28
        r.on_quote('ABCUSDT', 100.3, 100.31, time.time())   # past the take: the order on Binance fills, no market close
        assert not r.be_tasks or all(not t.get_coro().__name__ == 'ai_close' for t in r.be_tasks.values())
        await asyncio.gather(*list(r.be_tasks.values()))
        fake.fill_limit(p['take_order'])
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'TAKE' and t['pnl'] > 0 and not fake.algos
        assert r.misses.stats['REAL']['placed'] == 1 and r.misses.stats['REAL']['filled'] == 1
        # a limit that never fills: cancelled at its expiry, a miss
        fake.price = 100.0
        assert not await r.enter('ABCUSDT', 'LONG', 4.0, {'model': 'm', 'target': 'scalp15'})
        (cid2,) = list(r.state['intents'])
        r.state['intents'][cid2]['expires'] = time.time()
        await r.watchers[cid2]
        assert fake.orders[cid2]['status'] == 'CANCELED' and not r.state['positions'] and not r.state['intents']
        assert r.misses.stats['REAL']['missed'] == 1
    run(go())


def test_real_tab_counts_from_plan_start_and_today_from_pc_midnight(tmp_path):
    # owner 1.11 (card «С запуска плана 1.11»): trades before the plan's start leave the tab, they stay in the base
    r = real_mod.Real(Settings(), path=tmp_path / 'real.sqlite')
    now = time.time()
    for i, opened in enumerate((now - 5 * 86400, now - 600)):
        r.store.add_trade(dict(account='REAL', symbol=f'C{i}USDT', side='LONG', opened=opened, closed=opened + 300,
                               pnl=1.0, fees=0.1, funding=0.0, reason='TAKE'))
    assert len(r.status()['trades']) == 2
    r.since = now - 3600
    st = r.status()
    assert [t['symbol'] for t in st['trades']] == ['C1USDT'] and st['summary']['all']['trades'] == 1
    lt = time.localtime(now)
    assert real_mod.day_start(now) == int(now) - (lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)


def test_partial_fill_of_own_take_is_not_a_resize_and_places_no_second_take(setup, tmp_path, monkeypatch):
    """1.11 live ALT: Binance filled the bot's break-even limit take in parts; the bot took each part for a change by hand
    and sent a second take for the rest, refused (-2022) every sync. Now the part is followed and the order left alone."""
    from backend.vivaly import limits
    from backend.vivaly.paper import Store
    _, fake = setup
    s = Settings(scalp_take_min_pct=0.28, scalp_limit_entry=True, scalp_limit_take=True)
    r = real_mod.Real(s, path=tmp_path / 'r4.sqlite')
    r.misses = limits.Misses(Store(tmp_path / 'm.sqlite'), s)

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        await r.enter('ABCUSDT', 'LONG', 0.4, {'model': 'm', 'target': 'scalp15'})
        (cid,) = list(r.state['intents'])
        fake.fill_limit(cid)
        await r.watchers[cid]
        p = r.state['positions']['ABCUSDT']
        take, qty = p['take_order'], float(p['qty'])
        posted = sum(1 for m, path, prm in fake.calls if m == 'POST' and prm.get('type') == 'LIMIT')
        fake.fill_part(take, round(qty * 0.4, 3))
        await r.reconcile()
        p = r.state['positions']['ABCUSDT']
        assert p['take_order'] == take and not p.get('resized') and abs(float(p['qty']) - (qty - round(qty * 0.4, 3))) < 1e-9
        assert sum(1 for m, path, prm in fake.calls if m == 'POST' and prm.get('type') == 'LIMIT') == posted
        ev = [e for e in r.store.db.execute("SELECT kind FROM events").fetchall()]
        assert ('REAL_TAKE_PARTIAL',) in ev and ('REAL_POSITION_RESIZED',) not in ev
        await r.reconcile()                                   # nothing more to do while the rest waits
        assert sum(1 for m, path, prm in fake.calls if m == 'POST' and prm.get('type') == 'LIMIT') == posted
        fake.fill_part(take, float(p['qty']))
        await r.reconcile()
        (t,) = r.store.trades('REAL')
        assert t['reason'] == 'TAKE' and not r.state['positions']
    run(go())


def test_cascade_long_caps_its_own_leverage(setup):
    """Owner 4.11 00:54 PC «Каскадный лонг»: the -8.5 % stop does not fit inside a 20x liquidation, so its trade goes in at
    decision['max_leverage'] (10x) with the owner's margin; other trades keep the owner's leverage."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        await r.configure(dict(margin_usdt=10, leverage=20, active_bots=2))
        await r.arm(True)
        fake.calls.clear()
        assert not await r.enter('ABCUSDT', 'LONG', 8.5, {'model': 'm'})       # 20x: stop beyond liquidation
        fake.calls.clear()
        assert await r.enter('ABCUSDT', 'LONG', 8.5, {'model': None, 'strategy': 'cascade', 'max_leverage': 10})
        assert ('POST', '/fapi/v1/leverage', {'symbol': 'ABCUSDT', 'leverage': 10}) in fake.calls
        assert ('POST', '/fapi/v1/leverage', {'symbol': 'ABCUSDT', 'leverage': 20}) not in fake.calls
    run(go())


def test_wick_at_10x_caps_the_20_pct_stop_before_liquidation(setup):
    """Owner 5.11 20:12 PC «Шпильки W на 10x»: −20 % is beyond liquidation at 10x; with stop_cap_liq the trade opens with
    the emergency stop just before this coin's liquidation instead of being skipped."""
    r, fake = setup

    async def go():
        await r.configure(dict(margin_usdt=10, leverage=10, active_bots=3))
        await r.connect('k', 's')
        await r.arm(True)
        assert not await r.enter('ABCUSDT', 'LONG', 20.0, dict(strategy='wick'))
        assert r.skipped[-1]['reason'] == real_mod.TEXT['STOP_BEYOND_LIQUIDATION']
        assert await r.enter('ABCUSDT', 'LONG', 20.0, dict(strategy='wick', stop_cap_liq=True))
        p = r.state['positions']['ABCUSDT']
        assert 5 < p['stop_pct'] < 9.5 and r.stop_ok(p['stop_pct'], 0.004, 10)
    run(go())


def test_no_always_on_breakeven_paper_and_real(tmp_path, monkeypatch):
    """Owner 19.11.2026 02:49 PC: the always-on protection («Защита, которая работает всегда»: break-even at +0.3 %, the
    stop behind the book, FLOW_SLOW) is removed. Neither real nor paper moves a stop to break-even on its own — same logic."""
    from backend.vivaly.paper import Paper, Store
    fake = Fake()
    monkeypatch.setattr(real_mod, 'Client', lambda key, secret: fake)
    monkeypatch.setattr(real_mod.keystore, 'saved', lambda: False)
    monkeypatch.setattr(real_mod.keystore, 'available', lambda: False)
    s = Settings()
    assert not hasattr(s, 'book_exit') and not hasattr(s, 'be_delay_s')
    r = real_mod.Real(s, path=tmp_path / 'real.sqlite')

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert await r.enter('ABCUSDT', 'LONG', 2.0, {'model': 'm'})
        p = r.state['positions']['ABCUSDT']
        t0 = float(p['opened'])
        for dt in (1, 10, 300, 3600):
            r.on_quote('ABCUSDT', 105.0, 105.0, t0 + dt)          # +5 %, far past +0.3 % and +1R
        assert not r.be_tasks and not p['be_on'] and p['stop'] == 98.0
        assert not hasattr(r, 'breakeven')
    run(go())
    paper = Paper(Store(tmp_path / 'paper.sqlite'), s)
    q = paper.open('A', 'ABCUSDT', 'LONG', 100.0, 100.0, 2.0, 0.0, {})
    assert q and not q.get('pending')
    stop = q['stop']
    for dt in (1, 10, 300, 3600):
        assert paper.tick('ABCUSDT', 105.0, 105.0, float(dt)) == []
    assert not q['be_on'] and q['stop'] == stop


def test_strategy_withdrawal_racing_the_limit_expiry_keeps_real_on_owner_21_11(setup, tmp_path):
    """Owner 21.11 «реал сам выключается»: at 17:55:01 (TRUMPUSDT) and 21:30:01 (PUMPUSDT) PC a «Канал» / «Треугольник»
    withdrawal of a waiting limit and the limit's own watch_limit at its expiry (the same 5-minute boundary) both resolved
    the order; the loser hit KeyError(cid) and Engine's real.error() switched entries off. Now the strategy withdraws under
    the lock and an order already settled is skipped: one miss, entries stay on."""
    from backend.vivaly import limits
    from backend.vivaly.paper import Store
    _, fake = setup
    s = Settings(scalp_take_min_pct=0.28, scalp_limit_entry=True, scalp_limit_take=True)
    r = real_mod.Real(s, path=tmp_path / 'r21.sqlite')
    r.misses = limits.Misses(Store(tmp_path / 'm.sqlite'), s)

    async def go():
        await r.connect('k', 's')
        await r.arm(True)
        assert not await r.enter('ABCUSDT', 'LONG', 4.0, {'model': 'm', 'target': 'scalp15'})
        (cid,) = list(r.state['intents'])
        r.state['intents'][cid]['expires'] = time.time()
        await asyncio.gather(r.watchers[cid], r.withdraw_own({cid}), r.withdraw_own({cid}))
        assert r.armed and r.store.get('entries_on') and not r.state['intents']
        assert fake.orders[cid]['status'] == 'CANCELED'
        assert await r.resolve(cid) is None and await r.settle(cid, {'executedQty': '0'}) is None   # gone: no KeyError
        assert r.armed
    run(go())


def test_waiting_limit_entry_does_not_block_the_start_23_11(setup):
    """Owner 23.11 (thread «Проверить пульт на баги после выкладок»): after Restart-Vivaly real did not come back on
    («UNRESOLVED_ORDER») because a «Стакан v3» limit entry (lives up to 4 h) was still waiting on Binance. A resting limit
    is a known order: the start goes on; an order of unknown result still blocks it."""
    r, fake = setup

    async def go():
        await r.connect('k', 's')
        now = time.time()
        r.state['intents']['vv-el-wait'] = dict(kind='entry', symbol='ABCUSDT', created=now, ctx={}, limit=True,
                                                expires=now + 3600)
        await r.arm(True)
        assert r.armed and 'vv-el-wait' in r.state['intents']
        r.disarm()
        r.state['intents']['vv-x-unknown'] = dict(kind='entry', symbol='ABCUSDT', created=now, ctx={})
        r.resolve = lambda cid: asyncio.sleep(0)            # its result is still unknown
        with pytest.raises(LiveError):
            await r.arm(True)
        assert not r.armed
    run(go())


def test_waiting_limits_poll_slower_when_many_23_11():
    """owner 23.11 03:04 PC: up to 30 real trades; 30 waiting limits must not ask Binance 1200 times a minute"""
    from backend.vivaly.real import watch_every
    assert watch_every(1.5, 1) == watch_every(1.5, 4) == 1.5           # few limits: as before
    assert 30 * 60 / watch_every(1.5, 30) <= 170                         # all 30 together ~160 queries a minute
    assert watch_every(1.5, 100) == 15.0
