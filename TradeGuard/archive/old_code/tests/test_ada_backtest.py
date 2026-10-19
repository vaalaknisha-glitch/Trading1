import math
import pytest
from backend.ada_bot import backtest as bt

LOT=dict(tick=.0001,step=1,min_qty=1,max_qty=100000,min_notional=5)

def rows():
    data=[]
    for i in range(4380):
        p=.5+.003*math.sin(i/13)+.000001*i
        data.append([86400000+i*60000,p,p+.001,p-.001,p+.0002,100+i%20,0,50])
    return data

def test_aggregate_uses_full_closed_groups():
    r=rows()[:16];a=bt.aggregate(r,15)
    assert len(a)==1
    assert list(a)==[86400+900]
    assert a[86400+900].close==r[14][4]

def test_missing_minutes_abort():
    r=rows();del r[100]
    with pytest.raises(ValueError,match='MINUTE_GAP'):bt.simulate(r,345600,349200,LOT)

def test_deterministic_and_live_configuration_unchanged():
    a=bt.simulate(rows(),345600,349200,LOT)
    b=bt.simulate(rows(),345600,349200,LOT)
    assert a==b
    assert a[0]['config']['fee_rate']==.0005
    assert a[0]['fidelity']=='OHLC_APPROXIMATION'
    assert a[0]['config']['max_hold_seconds']==21600

def test_future_changes_do_not_change_past_decisions(monkeypatch):
    base=bt.Policy;record=[]
    class Checked(base):
        def feed(self,tf,candles,now):
            assert all(c.timestamp.timestamp()+int(tf)*60<=now for c in candles)
            super().feed(tf,candles,now)
        def decision(self,now):
            d=super().decision(now)
            if now<347400:record.append(d)
            return d
    monkeypatch.setattr(bt,'Policy',Checked)
    r=rows();bt.simulate(r,345600,349200,LOT);before=record[:];record.clear()
    for row in r:
        if row[0]//1000>=347400:
            for col in (1,2,3,4):row[col]*=1.02
    bt.simulate(r,345600,349200,LOT)
    assert record==before
