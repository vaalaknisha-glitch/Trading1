"""Actual trade allocation, reusing the Phase 3 value-area/node conventions."""
from collections import defaultdict
from backend.market.models import Candle
from backend.structure.volume_profile import calculate_profile
from .models import TradeProfile, TradeBin


def trade_profile(trades, *, bins=40, value_area=.7, profile='rolling', start=None, end=None, complete=False):
    rows=[t for t in trades if (start is None or t.timestamp>=start) and (end is None or t.timestamp<=end)]
    if not rows: return TradeProfile(profile=profile,value_area_fraction=value_area)
    amounts=defaultdict(lambda:[0.,0.])
    for t in rows: amounts[t.price][0 if t.taker_side=='BUY' else 1]+=t.size
    first=min(t.timestamp for t in rows); last=max(t.timestamp for t in rows)
    candles=[Candle(symbol=rows[0].symbol,interval='1',timestamp=first,open=p,high=p,low=p,close=p,volume=sum(v)) for p,v in amounts.items()]
    # Flat candles allocate each exact execution price to one bin, with no low/high spreading.
    base=calculate_profile(candles,bins=bins,value_area=value_area,profile='anchored',start=first)
    buy=[0.]*len(base.bins); sell=[0.]*len(base.bins)
    low=base.bins[0].lower; step=base.bins[0].upper-low
    for price,volumes in amounts.items():
        i=min(len(buy)-1,max(0,int((price-low)/step))) if step else 0
        buy[i]+=volumes[0]; sell[i]+=volumes[1]
    output=[]
    for i,b in enumerate(base.bins):
        total=buy[i]+sell[i]; delta=buy[i]-sell[i]
        output.append(TradeBin(lower=b.lower,upper=b.upper,center=b.center,volume=total,total_volume=total,
            buy_volume=buy[i],sell_volume=sell[i],delta=delta,delta_percent=100*delta/total if total else None))
    return TradeProfile(profile=profile,bins=output,poc=base.poc,vah=base.vah,val=base.val,hvns=list(base.hvns),lvns=list(base.lvns),
        total_volume=base.total_volume,profile_start=first,profile_end=last,value_area_fraction=value_area,
        confirmed=False,complete=complete)
