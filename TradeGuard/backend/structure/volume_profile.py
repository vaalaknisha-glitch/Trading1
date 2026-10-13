"""Volume-by-price approximation, separable from any future trade-based allocator."""
from collections.abc import Sequence
from datetime import datetime
from math import fsum
from backend.market.models import Candle
from .models import PriceBin, VolumeProfile, ProfileSummary


def calculate_profile(candles:Sequence[Candle], *, bins=40,value_area=.7,profile='rolling',bars=200,
                      start:datetime|None=None,end:datetime|None=None,hvn_factor=1.2,lvn_factor=.5) -> VolumeProfile:
    if not 2<=bins<=200 or not 0<value_area<=1:raise ValueError('Invalid bins or value area')
    if profile not in {'rolling','visible','session','anchored'}:raise ValueError('Unknown profile mode')
    if profile in {'visible','anchored'} and start is None:raise ValueError('Profile start is required')
    if profile=='visible' and end is None:raise ValueError('Visible profile end is required')
    if start is not None and end is not None and start>end:raise ValueError('start must precede end')
    rows=list(candles)
    if profile=='rolling':rows=rows[-bars:]
    elif profile=='session' and rows:rows=[c for c in rows if c.timestamp.date()==rows[-1].timestamp.date()]
    else:rows=[c for c in rows if (start is None or c.timestamp>=start) and (end is None or c.timestamp<=end)]
    complete=bool(rows)
    if profile=='rolling':complete=len(rows)>=bars
    elif profile=='session' and rows:complete=rows[0].timestamp.hour==rows[0].timestamp.minute==0
    elif profile in {'visible','anchored'}:complete=bool(rows) and candles[0].timestamp<=start and (end is None or candles[-1].timestamp>=end)
    common=dict(profile=profile,profile_start=rows[0].timestamp if rows else None,profile_end=rows[-1].timestamp if rows else None,
                value_area_fraction=value_area,confirmed=all(c.confirmed for c in rows),complete=complete)
    if not rows:return VolumeProfile(bins=(),poc=None,vah=None,val=None,hvns=(),lvns=(),total_volume=0,**common)
    low=min(c.low for c in rows);high=max(c.high for c in rows)
    if high==low:
        total=fsum(c.volume for c in rows)
        return VolumeProfile(bins=(PriceBin(lower=low,upper=high,center=low,volume=total),),
                             poc=low if total else None,vah=high if total else None,val=low if total else None,
                             hvns=(low,) if total else (),lvns=(),total_volume=total,**common)
    step=(high-low)/bins;volumes=[0.0]*bins
    for c in rows:
        if c.high==c.low:
            volumes[min(bins-1,max(0,int((c.close-low)/step)))]+=c.volume
            continue
        first=max(0,min(bins-1,int((c.low-low)/step)))
        last=max(0,min(bins-1,int((c.high-low)/step)))
        for i in range(first,last+1):
            overlap=max(0,min(c.high,low+(i+1)*step)-max(c.low,low+i*step))
            volumes[i]+=c.volume*overlap/(c.high-c.low)
    total=fsum(c.volume for c in rows)
    volumes[max(range(bins),key=lambda i:volumes[i])]+=total-fsum(volumes)
    output=tuple(PriceBin(lower=low+i*step,upper=low+(i+1)*step,center=low+(i+.5)*step,volume=max(0,v)) for i,v in enumerate(volumes))
    if total==0:return VolumeProfile(bins=output,poc=None,vah=None,val=None,hvns=(),lvns=(),total_volume=0,**common)
    poc=max(range(bins),key=lambda i:volumes[i])  # Equal maxima: lower-price bin.
    left=right=poc;accepted=volumes[poc]
    while accepted<total*value_area and (left>0 or right<bins-1):
        below=volumes[left-1] if left>0 else -1
        above=volumes[right+1] if right<bins-1 else -1
        if below>=above:left-=1;accepted+=volumes[left]
        else:right+=1;accepted+=volumes[right]
    mean=total/bins
    hvns=tuple(output[i].center for i,v in enumerate(volumes)
               if v>=mean*hvn_factor and v>(volumes[i-1] if i else -1) and v>=(volumes[i+1] if i<bins-1 else -1))
    lvns=tuple(output[i].center for i,v in enumerate(volumes)
               if 0<i<bins-1 and v<=mean*lvn_factor and v<volumes[i-1] and v<=volumes[i+1])
    return VolumeProfile(bins=output,poc=output[poc].center,vah=output[right].upper,val=output[left].lower,
                         hvns=hvns,lvns=lvns,total_volume=total,**common)


def summarize(profile:VolumeProfile,close:float,atr:float|None):
    def distance(value):return (close-value)/atr if value is not None and atr else None
    return ProfileSummary(poc=profile.poc,vah=profile.vah,val=profile.val,
                          nearest_hvn=min(profile.hvns,key=lambda p:abs(p-close)) if profile.hvns else None,
                          nearest_lvn=min(profile.lvns,key=lambda p:abs(p-close)) if profile.lvns else None,
                          price_vs_poc=None if profile.poc is None else 'ABOVE' if close>profile.poc else 'BELOW' if close<profile.poc else 'AT',
                          price_vs_value_area=None if profile.vah is None else 'ABOVE_VAH' if close>profile.vah else 'BELOW_VAL' if close<profile.val else 'INSIDE_VALUE_AREA',
                          distance_to_poc_atr=distance(profile.poc),distance_to_vah_atr=distance(profile.vah),distance_to_val_atr=distance(profile.val))
