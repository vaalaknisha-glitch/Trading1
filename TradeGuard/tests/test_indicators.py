"""Numerical fixtures and causal/revision contracts for every indicator family."""
from datetime import datetime, timedelta, timezone
from math import sin, sqrt
import json
import pytest
from backend.market.models import Candle
from backend.indicators import IndicatorEngine, calculate_batch
from backend.indicators.models import GROUP_MODELS, IndicatorGroup


def candles(count=250, *, varied=False, interval='1'):
    start=datetime(2026,1,1,tzinfo=timezone.utc)
    result=[]
    for i in range(count):
        close=100+sin(i*.37)*7+i*.03 if varied else i+1.0
        result.append(Candle(symbol='BTCUSDT',interval=interval,timestamp=start+timedelta(minutes=i),
                             open=close,high=close+1,low=close-1,close=close,volume=i+1.0))
    return result


def test_linear_series_all_known_values():
    snapshot=calculate_batch(candles())[-1]
    trend=snapshot.trend
    for n in (9,20,50,100,200):
        assert getattr(trend,f'ema_{n}')==pytest.approx(250-(n-1)/2)
    assert trend.sma_50==225.5
    assert trend.sma_200==150.5
    assert trend.adx==100
    assert trend.plus_di==50
    assert trend.minus_di==0
    assert trend.supertrend==244
    momentum=snapshot.momentum
    assert momentum.rsi==100
    assert momentum.stoch_rsi_k is None and momentum.stoch_rsi_d is None
    assert momentum.macd==pytest.approx(7)
    assert momentum.macd_signal==pytest.approx(7)
    assert momentum.macd_histogram==pytest.approx(0,abs=1e-10)
    assert momentum.cci==pytest.approx(126.66666666666667)
    assert momentum.roc==pytest.approx((250/238-1)*100)
    assert momentum.williams_r==pytest.approx(-100/15)
    assert momentum.mfi==100
    volatility=snapshot.volatility
    sigma=sqrt(33.25)  # Population variance of twenty consecutive integers.
    assert volatility.atr==2
    assert volatility.atr_percent==.8
    assert volatility.bb_middle==240.5
    assert volatility.bb_upper==pytest.approx(240.5+2*sigma)
    assert volatility.bb_lower==pytest.approx(240.5-2*sigma)
    assert volatility.bb_width==pytest.approx(400*sigma/240.5)
    assert volatility.keltner_middle==240.5
    assert volatility.keltner_upper==244.5
    assert volatility.keltner_lower==236.5
    assert volatility.donchian_high==251
    assert volatility.donchian_low==230
    volume=snapshot.volume
    assert volume.volume==250
    assert volume.volume_sma==240.5
    assert volume.relative_volume==pytest.approx(250/240.5)
    assert volume.volume_zscore==pytest.approx(9.5/sigma)
    assert volume.obv==31374
    assert volume.cmf==0
    assert volume.vwap==pytest.approx(167)
    assert snapshot.vwap_session_complete


def test_wilder_rsi_reference_and_recursive_step():
    # Classic Wilder 14-change example; first average gain=.238571..., loss=.1.
    prices=[44.34,44.09,44.15,43.61,44.33,44.83,45.10,45.42,45.84,46.08,45.89,46.03,45.61,46.28,46.28,46.00]
    rows=[c.model_copy(update={'open':p,'high':p+1,'low':p-1,'close':p}) for c,p in zip(candles(len(prices)),prices)]
    result=calculate_batch(rows)
    assert result[13].momentum.rsi is None
    assert result[14].momentum.rsi==pytest.approx(70.464135021097,abs=1e-10)
    assert result[15].momentum.rsi==pytest.approx(66.249618553555,abs=1e-10)


def test_warmup_boundaries():
    result=calculate_batch(candles(210,varied=True))
    for n in (9,20,50,100,200):
        assert getattr(result[n-2].trend,f'ema_{n}') is None
        assert getattr(result[n-1].trend,f'ema_{n}') is not None
    assert result[12].volatility.atr is None
    assert result[13].volatility.atr is not None
    assert result[13].trend.plus_di is None
    assert result[14].trend.plus_di is not None
    assert result[26].trend.adx is None
    assert result[27].trend.adx is not None
    assert result[24].momentum.macd is None
    assert result[25].momentum.macd is not None
    assert result[32].momentum.macd_signal is None
    assert result[33].momentum.macd_signal is not None
    assert result[28].momentum.stoch_rsi_k is None
    assert result[29].momentum.stoch_rsi_k is not None
    assert result[30].momentum.stoch_rsi_d is None
    assert result[31].momentum.stoch_rsi_d is not None
    first=result[0]
    assert all(x is None for x in first.trend.model_dump().values())
    assert all(x is None for x in first.momentum.model_dump().values())
    assert all(x is None for x in first.volatility.model_dump().values())
    assert calculate_batch([])==[]


def test_no_lookahead_every_snapshot_and_group():
    data=candles(330,varied=True)
    prefix=calculate_batch(data[:230])
    full=calculate_batch(data)
    assert prefix==full[:230]
    # An extreme future bar must not revise already returned immutable snapshots.
    engine=IndicatorEngine()
    for c in data[:230]:engine.update(c)
    before=list(engine.snapshots)
    engine.update(data[230].model_copy(update={'high':1e6,'close':1e6}))
    assert list(engine.snapshots)[:-1]==before


def test_live_append_revision_and_duplicate_equal_batch():
    data=candles(260,varied=True)
    batch=calculate_batch(data)
    engine=IndicatorEngine()
    for c,expected in zip(data,batch):
        assert engine.update(c)==expected
    last=data[-1]
    revisions=[last.model_copy(update={'close':last.close+.5,'volume':900,'confirmed':False}),
               last.model_copy(update={'close':last.close-.5,'volume':1100,'confirmed':False}),last]
    for c in revisions:
        assert engine.update(c)==calculate_batch(data[:-1]+[c])[-1]
    saved=engine.update(last)
    assert engine.update(last) is saved
    assert len(engine.snapshots)==len(data)
    next_c=candles(261,varied=True)[-1]
    assert engine.update(next_c)==calculate_batch(data+[next_c])[-1]


@pytest.mark.parametrize('field,value',[('close',float('nan')),('volume',float('inf')),('open',None),('volume',-1),('high',0)])
def test_bad_input_does_not_poison_state(field,value):
    data=candles(30)
    engine=IndicatorEngine()
    for c in data[:-1]:engine.update(c)
    with pytest.raises(ValueError):engine.update(data[-1].model_copy(update={field:value}))
    assert engine.update(data[-1])==calculate_batch(data)[-1]


def test_order_identity_and_json_contract():
    data=candles(2)
    engine=IndicatorEngine()
    engine.update(data[1])
    with pytest.raises(ValueError):engine.update(data[0])
    with pytest.raises(ValueError):engine.update(data[1].model_copy(update={'symbol':'ETHUSDT'}))
    with pytest.raises(ValueError):engine.update(data[1].model_copy(update={'interval':'5'}))
    with pytest.raises(ValueError):calculate_batch([data[0],data[0]])
    snapshot=calculate_batch(candles(220,varied=True))[-1]
    json.dumps(snapshot.model_dump(mode='json'),allow_nan=False)
    assert set(GROUP_MODELS)==set(IndicatorGroup)


def test_flat_zero_volume_and_zero_price_are_explicit():
    data=[c.model_copy(update={'open':0,'high':0,'low':0,'close':0,'volume':0}) for c in candles(220)]
    s=calculate_batch(data)[-1]
    assert s.trend.adx==0 and s.momentum.rsi==50
    assert s.momentum.stoch_rsi_k is None
    assert s.momentum.cci is None and s.momentum.williams_r is None and s.momentum.mfi is None
    assert s.momentum.roc is None
    assert s.volatility.atr==0 and s.volatility.atr_percent is None and s.volatility.bb_width is None
    assert s.volume.volume_sma==0
    assert s.volume.relative_volume is None and s.volume.volume_zscore is None
    assert s.volume.vwap is None and s.volume.cmf is None and s.volume.obv==0
    json.dumps(s.model_dump(mode='json'),allow_nan=False)


def test_session_vwap_and_revision_across_midnight():
    rows=candles(3)
    start=datetime(2026,1,1,23,58,tzinfo=timezone.utc)
    rows=[c.model_copy(update={'timestamp':start+timedelta(minutes=i)}) for i,c in enumerate(rows)]
    result=calculate_batch(rows)
    assert not result[0].vwap_session_complete
    assert result[1].volume.vwap==pytest.approx(5/3)
    assert result[2].volume.vwap==3 and result[2].vwap_session_complete
    engine=IndicatorEngine()
    for c in rows:engine.update(c)
    changed=rows[-1].model_copy(update={'close':3.5,'volume':100})
    assert engine.update(changed)==calculate_batch(rows[:-1]+[changed])[-1]


def test_stoch_rsi_and_money_flow_against_direct_windows():
    rows=candles(100,varied=True)
    output=calculate_batch(rows)
    # Reconstruct the last five raw stochastic samples from public RSI values.
    raw=[]
    for i in range(95,100):
        window=[s.momentum.rsi for s in output[i-13:i+1]]
        raw.append(100*(window[-1]-min(window))/(max(window)-min(window)))
    assert output[-1].momentum.stoch_rsi_k==pytest.approx(sum(raw[-3:])/3)
    assert output[-1].momentum.stoch_rsi_d==pytest.approx(sum(sum(raw[j:j+3])/3 for j in range(3))/3)
    pos=neg=0
    for i in range(86,100):
        c,p=rows[i],rows[i-1]
        tp=(c.high+c.low+c.close)/3
        previous=(p.high+p.low+p.close)/3
        if tp>previous:pos+=tp*c.volume
        elif tp<previous:neg+=tp*c.volume
    assert output[-1].momentum.mfi==pytest.approx(100*pos/(pos+neg))


def test_bounded_realtime_state_and_all_timeframes():
    rows=candles(300,varied=True)
    engine=IndicatorEngine(retain=10)
    for c in rows:engine.update(c)
    assert len(engine.snapshots)==10
    assert max(len(w) for w in engine._state.windows.values())<=200
    expected=engine.snapshots[-1]
    for interval in ['1','5','15','60','240','D','W','M']:
        s=calculate_batch(c.model_copy(update={'interval':interval}) for c in rows)[-1]
        assert s.trend==expected.trend and s.momentum==expected.momentum
        assert s.volatility==expected.volatility and s.volume==expected.volume


def test_atr_dmi_and_supertrend_react_to_price_gaps():
    data=candles(30)
    up=candles(31)[-1].model_copy(update={'open':50,'high':51,'low':49,'close':50})
    down=candles(32)[-1].model_copy(update={'open':1,'high':2,'low':0,'close':1})
    result=calculate_batch(data+[up,down])
    # First gap TR=21; prior Wilder ATR=2 and +DM average=1.
    assert result[-2].volatility.atr==pytest.approx(47/14)
    assert result[-2].trend.plus_di==pytest.approx(3300/47)
    assert result[-2].trend.minus_di==0
    assert result[-2].trend.adx==100
    assert result[-2].trend.supertrend==pytest.approx(38.3)
    # Next TR=50, ATR10=8.51: the Supertrend line switches to 1+3*8.51.
    assert result[-1].trend.supertrend==pytest.approx(26.53)
    assert result[-1].volatility.atr==pytest.approx(((47/14)*13+50)/14)
    assert result[-1].trend.minus_di>result[-1].trend.plus_di
    assert result[-1].trend.adx<100


def test_obv_down_up_and_cmf_nonzero():
    data=[c.model_copy(update={'open':10,'high':12,'low':8,'close':11,'volume':10}) for c in candles(20)]
    s=calculate_batch(data)[-1]
    assert s.volume.cmf==.5
    down=candles(21)[-1].model_copy(update={'open':10,'high':12,'low':8,'close':9,'volume':20})
    up=candles(22)[-1].model_copy(update={'open':10,'high':12,'low':8,'close':10,'volume':5})
    s=calculate_batch(data+[down,up])[-1]
    assert s.volume.obv==-15
    assert s.volume.cmf==pytest.approx((18*5-10)/(18*10+20+5))
