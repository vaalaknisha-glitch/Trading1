from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import sqlite3
import pytest
from backend.market.models import Candle
from backend.market.storage import ParquetCandleStore
from backend.strategy_lab.models import Costs
from backend.strategy_lab.evaluator import trade_costs
from backend.strategy_lab.dynamic.models import StrategyV2, parse_strategy
from backend.strategy_lab.dynamic.providers import ConfirmedLevels, ConfirmedLevel
from backend.strategy_lab.dynamic.evaluator import DynamicEvaluator, open_position, process_bar

T = datetime(2026, 1, 1, tzinfo=timezone.utc)
ZERO = dict(maker_fee_bps_per_side=0, taker_fee_bps_per_side=0, slippage_bps_per_side=0)


def strategy(direction='LONG', stop=None, profit=None, management=None, costs=None):
    return StrategyV2(schema_version='STRATEGY_LAB_V2', id='technical-fixture', name='TEST ONLY', direction=direction,
        signal_timeframe='5m', execution_timeframe='1m',
        entry_conditions=[dict(timeframe='5m', left_source='close', operator='GT', value=0)],
        initial_stop_policy=stop or dict(kind='FIXED_PERCENT', percent=1),
        profit_policy=profit or dict(kind='NO_HARD_TARGET'), management_policy=management or {}, execution_policy=costs or ZERO)


class Evidence:
    def __init__(self, atr=1, levels=()):
        self.value = atr
        self.levels = ConfirmedLevels(levels)
    def atr(self, tf, at): return self.value
    def ema(self, tf, period, at): return 101


def bar(i=0, open=100, high=100.5, low=99.5, close=100, interval='1'):
    return Candle(symbol='ADAUSDT', interval=interval, timestamp=T+timedelta(minutes=i),
                  open=open, high=high, low=low, close=close, volume=10)


def level(kind='SUPPORT', price=98, minute=0):
    return ConfirmedLevel(id=str(price), kind=kind, price=price, formed_at=T-timedelta(minutes=5), confirmed_at=T+timedelta(minutes=minute))


def tick(p,c,s,e): process_bar(p,c,c.timestamp+timedelta(minutes=1),s,e)


def test_v2_serialization_and_legacy_json():
    s=strategy()
    assert parse_strategy(s.model_dump_json()).model_dump_json()==s.model_dump_json()
    legacy=Path('backend/strategy_lab/fixtures/long.json').read_text()
    v1=parse_strategy(legacy)
    explicit=json.loads(legacy)|{'schema_version':'STRATEGY_LAB_V1'}
    assert parse_strategy(explicit)==v1
    with pytest.raises(ValueError):parse_strategy(json.loads(legacy)|{'schema_version':'UNKNOWN'})


def test_saved_v1_bit_exact():
    saved=json.loads(Path('data/strategy_lab/9a-fixture/result.json').read_text())
    store=ParquetCandleStore('data/shadow_replay_60d/candles')
    candles={tf:[Candle.model_validate(r) for r in store.read('ADAUSDT',interval).to_dicts()]
             for tf,interval in [('5m','5'),('15m','15')]}
    actual=DynamicEvaluator(candles).evaluate(saved['strategy'],saved['start'],saved['end'])
    assert actual==saved


@pytest.mark.parametrize('direction,expected',[('LONG',96),('SHORT',104)])
def test_atr_stop(direction,expected):
    s=strategy(direction,stop=dict(kind='ATR_MULTIPLE',atr_multiple=2));e=Evidence(2)
    p=open_position(s,e,T,T,100)
    assert p.initial_stop==expected and p.initial_risk==4 and p.initial_risk_atr_ratio==2


@pytest.mark.parametrize('kind,expected',[('STRUCTURE',98),('STRUCTURE_ATR_BUFFER',97),('HYBRID_MAX_DISTANCE',96)])
def test_structure_stops(kind,expected):
    s=strategy(stop=dict(kind=kind,atr_buffer=.5,atr_multiple=2));e=Evidence(2,[level()])
    assert open_position(s,e,T,T,100).initial_stop==expected


def test_structure_future_and_missing_rejected():
    s=strategy(stop=dict(kind='STRUCTURE'))
    for e in (Evidence(),Evidence(levels=[level(minute=1)]),Evidence(levels=[level(price=101)])):
        with pytest.raises(ValueError):open_position(s,e,T,T,100)
    assert open_position(s,Evidence(levels=[level(minute=1)]),T+timedelta(minutes=1),T+timedelta(minutes=1),100).initial_stop==98


@pytest.mark.parametrize('direction,target',[('LONG',102),('SHORT',98)])
def test_r_target(direction,target):
    assert open_position(strategy(direction,profit=dict(kind='R_MULTIPLE_TARGET',value=2)),Evidence(),T,T,100).hard_target==target


def test_atr_and_structure_targets_frozen():
    e=Evidence(2,[level('RESISTANCE',103),level('RESISTANCE',101,minute=1)])
    s=strategy(profit=dict(kind='ATR_MULTIPLE_TARGET',value=3))
    p=open_position(s,e,T,T,100);e.value=10
    assert p.hard_target==106
    assert open_position(strategy(profit=dict(kind='STRUCTURE_TARGET')),e,T,T,100).hard_target==103
    assert open_position(strategy(),e,T,T,100).hard_target is None


def test_be_ambiguity_frozen_r_and_never_widens():
    s=strategy(management=dict(break_even=dict(enabled=True,activation_r=1)))
    e=Evidence();p=open_position(s,e,T,T,100)
    tick(p,bar(high=101.2,low=99.5,close=100.5),s,e)
    assert p.status=='OPEN' and p.current_stop==100 and p.initial_risk==1
    assert p.break_even_active and not p.break_even_armed
    assert any(x.kind=='AMBIGUOUS_EVENT' for x in p.exit_events)
    assert not p.tighten(99,T+timedelta(minutes=1),'TEST')
    tick(p,bar(1,open=100.2,high=100.3,low=99.9,close=100),s,e)
    assert p.status=='CLOSED' and p.realized_gross_R==0 and p.initial_risk==1


@pytest.mark.parametrize('direction,close,high,low,expected',[('LONG',102,103,99.5,101),('SHORT',98,100.5,97,99)])
def test_atr_trail_only_tightens(direction,close,high,low,expected):
    s=strategy(direction,management=dict(trailing=dict(enabled=True,activation_r=1,atr_multiple=1)))
    e=Evidence();p=open_position(s,e,T,T,100)
    tick(p,bar(high=high,low=low,close=close),s,e)
    assert p.current_stop==expected and p.trailing_active
    assert any(x.kind=='AMBIGUOUS_EVENT' for x in p.exit_events)
    e.value=10
    c=bar(1,open=close,high=close+.2,low=close-.2,close=close)
    tick(p,c,s,e)
    assert p.current_stop==expected


def test_structure_and_ema_trailing():
    s=strategy(management=dict(trailing=dict(enabled=True,kind='STRUCTURE',activation_r=0)))
    e=Evidence(levels=[level(price=99),level(price=101,minute=2)])
    p=open_position(s,e,T,T,100)
    tick(p,bar(high=102.5,low=99.5,close=102),s,e);assert p.current_stop==99
    tick(p,bar(1,open=102,high=103,low=101.5,close=102),s,e);assert p.current_stop==101
    s=strategy(management=dict(trailing=dict(enabled=True,kind='EMA',activation_r=0,atr_buffer=.5)))
    p=open_position(s,e,T,T,100);tick(p,bar(high=103,low=99.5,close=102),s,e)
    assert p.current_stop==100.5


@pytest.mark.parametrize('direction',[ 'LONG','SHORT'])
def test_partials_and_per_fill_costs(direction):
    s=strategy(direction,management=dict(partials=[dict(trigger='R_MULTIPLE',value=1,close_fraction=.5)]),
               costs=dict(taker_fee_bps_per_side=10,slippage_bps_per_side=5))
    e=Evidence();p=open_position(s,e,T,T,100);side=p.side
    assert p.realized_net_R<0
    first=101 if side==1 else 99
    tick(p,bar(high=101.2 if side==1 else 100.5,low=99.5 if side==1 else 98.8,close=first),s,e)
    assert p.remaining_quantity==.5 and p.partial_rules_triggered==[0]
    stop=99 if side==1 else 101
    tick(p,bar(1,open=100,high=100.5 if side==1 else 102,low=98 if side==1 else 99.5),s,e)
    expected=[trade_costs(100,x,1,direction,s.execution_policy) for x in (first,stop)]
    assert p.realized_net_R==pytest.approx(sum(x['net_R']*.5 for x in expected))
    assert p.fees_R==pytest.approx(sum(x['fees_R']*.5 for x in expected))
    assert p.slippage_R==pytest.approx(sum(x['slippage_R']*.5 for x in expected))
    assert p.status=='CLOSED' and p.initial_risk==1


def test_multiple_partials_and_excursions():
    s=strategy(management=dict(partials=[dict(trigger='R_MULTIPLE',value=1,close_fraction=.5),
        dict(trigger='FIXED_PERCENT',value=2,close_fraction=.5)]))
    e=Evidence();p=open_position(s,e,T,T,100)
    tick(p,bar(high=101.2,low=99.5,close=101),s,e)
    assert p.mfe_R==pytest.approx(1.2) and p.mae_R==.5
    tick(p,bar(1,open=101,high=105,low=100,close=103),s,e)
    assert p.partial_rules_triggered==[0,1] and p.remaining_quantity==0
    assert p.realized_gross_R==1.5 and p.mfe_R==2 # excludes unknown post-fill high=105


def test_partial_validation():
    with pytest.raises(ValueError):strategy(management=dict(partials=[dict(trigger='R_MULTIPLE',value=1,close_fraction=.6)]*2))
    s=strategy(management=dict(partials=[dict(trigger='R_MULTIPLE',value=2,close_fraction=.5),dict(trigger='R_MULTIPLE',value=1,close_fraction=.5)]))
    with pytest.raises(ValueError):open_position(s,Evidence(),T,T,100)


def test_time_stop_next_open():
    s=strategy(management=dict(max_bars=1));e=Evidence();p=open_position(s,e,T,T,100)
    tick(p,bar(),s,e);assert p.time_exit_pending and p.status=='OPEN'
    tick(p,bar(1,open=100.3,high=100.5,low=100,close=100.3),s,e)
    assert p.status=='CLOSED' and p.exit_events[-1].reason=='TIME_STOP'
    assert p.exit_events[-1].timestamp==(T+timedelta(minutes=1)).isoformat()


@pytest.mark.parametrize('direction',[ 'LONG','SHORT'])
def test_active_stop_priority(direction):
    s=strategy(direction,profit=dict(kind='R_MULTIPLE_TARGET',value=2));e=Evidence();p=open_position(s,e,T,T,100)
    tick(p,bar(high=103,low=97),s,e)
    assert p.realized_gross_R==-1
    assert p.exit_events[-1].reason=='STOP_AMBIGUOUS'


def data():
    return {'1m':[bar(i,high=100.5,low=99.5) for i in range(60)],
            '5m':[bar(i,interval='5') for i in range(0,60,5)]}


def test_5m_signal_1m_entry_no_internal_history_and_determinism():
    d=data();d['1m'][1]=bar(1,high=1000)
    s=strategy(management=dict(max_bars=2));before=s.model_dump_json()
    engine=DynamicEvaluator(d);a=engine.evaluate(s,T,T+timedelta(minutes=20))
    assert a==engine.evaluate(s,T,T+timedelta(minutes=20))
    first=a['closed_trades'][0]
    assert first['entry_at']==(T+timedelta(minutes=5)).isoformat()
    assert first['mfe_R']==.5 and first['mae_R']==.5
    assert s.model_dump_json()==before
    times=[e['timestamp'] for e in first['exit_events']];assert times==sorted(times)


def test_1m_signal_and_future_atr_prefix():
    d=data();s=strategy(stop=dict(kind='ATR_MULTIPLE',atr_multiple=2),management=dict(trailing=dict(enabled=True,activation_r=0)))
    s=s.model_copy(update={'signal_timeframe':'1m','entry_conditions':tuple(c.model_copy(update={'timeframe':'1m'}) for c in s.entry_conditions)})
    a=DynamicEvaluator(d).evaluate(s,T,T+timedelta(minutes=30))
    changed=deepcopy(d)
    for i in range(30,60):changed['1m'][i]=bar(i,high=1000,low=1)
    assert a==DynamicEvaluator(changed).evaluate(s,T,T+timedelta(minutes=30))
    assert a['open_position']['entry_at']==(T+timedelta(minutes=14)).isoformat()
    assert a['open_position']['initial_risk']==2


def test_unsupported_and_isolation(monkeypatch):
    def forbidden(*a,**k):raise AssertionError('No live/account access')
    monkeypatch.setattr(socket,'socket',forbidden);monkeypatch.setattr(sqlite3,'connect',forbidden)
    e=DynamicEvaluator(data())
    with pytest.raises(NotImplementedError):e.evaluate(strategy(management=dict(opposite_signal_exit=True)),T,T+timedelta(minutes=10))
    assert e.evaluate(strategy(),T,T+timedelta(minutes=10))['open_position']['status']=='OPEN'


def test_short_break_even_and_signal_time_stop():
    s=strategy('SHORT',management=dict(break_even=dict(enabled=True,activation_r=1,offset_bps=1)))
    e=Evidence();p=open_position(s,e,T,T,100)
    tick(p,bar(high=100.5,low=98.5,close=99),s,e)
    assert p.current_stop==99.99 and p.break_even_active
    assert not p.tighten(100,T+timedelta(minutes=1),'TEST')
    s=strategy(management=dict(max_bars=1,time_stop_basis='SIGNAL'));p=open_position(s,e,T,T,100)
    for i in range(4):tick(p,bar(i),s,e)
    assert not p.time_exit_pending
    tick(p,bar(4),s,e);assert p.time_exit_pending


def test_atr_partial_and_invalid_risk():
    s=strategy(management=dict(partials=[dict(trigger='ATR_MULTIPLE',value=.5,close_fraction=1)]))
    e=Evidence(2);p=open_position(s,e,T,T,100)
    assert p.partial_prices==[101]
    tick(p,bar(high=101.5,low=99.5,close=101),s,e)
    assert p.status=='CLOSED' and p.realized_gross_R==1
    with pytest.raises(ValueError):open_position(strategy(stop=dict(kind='ATR_MULTIPLE',atr_multiple=2)),Evidence(0),T,T,100)


def test_three_synthetic_fixtures():
    from backend.strategy_lab.dynamic.fixtures import definitions,candles
    data,start,end=candles();e=DynamicEvaluator(data)
    results=[e.evaluate(s,start,end) for s in definitions()]
    assert all(len(r['closed_trades'])==1 for r in results)
    assert results[0]['closed_trades'][0]['exit_events'][-1]['reason']=='HARD_TARGET'
    assert results[1]['closed_trades'][0]['break_even_active']
    assert results[1]['closed_trades'][0]['trailing_active']
    assert results[2]['closed_trades'][0]['partial_rules_triggered']==[0]


def test_old_stop_be_activation_same_bar_is_adverse():
    s=strategy(management=dict(break_even=dict(enabled=True,activation_r=1)))
    e=Evidence();p=open_position(s,e,T,T,100)
    tick(p,bar(high=102,low=98),s,e)
    assert p.status=='CLOSED' and p.realized_gross_R==-1
    assert p.exit_events[-1].reason=='STOP_AMBIGUOUS'
    assert not p.break_even_active


@pytest.mark.parametrize('direction,target',[('LONG',101),('SHORT',99)])
def test_fixed_percent_target_execution(direction,target):
    s=strategy(direction,profit=dict(kind='FIXED_PERCENT_TARGET',value=1))
    e=Evidence();p=open_position(s,e,T,T,100)
    assert p.initial_risk==1 and p.hard_target==target
    tick(p,bar(high=102 if direction=='LONG' else 100.5,
               low=99.5 if direction=='LONG' else 98,close=target),s,e)
    assert p.status=='CLOSED' and p.realized_gross_R==1
    assert p.exit_events[-1].reason=='HARD_TARGET'
