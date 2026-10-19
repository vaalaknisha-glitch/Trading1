from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Config:
    price_gain_percent: float=10.
    horizon_hours: int=24

    def __post_init__(self):
        if not np.isfinite(self.price_gain_percent) or self.price_gain_percent<=0:raise ValueError('Positive price gain required')
        if not isinstance(self.horizon_hours,int) or self.horizon_hours<1:raise ValueError('Positive integer hours required')


class RangeTree:
    def __init__(self,values,maximum=True):
        self.maximum=maximum;self.size=1
        while self.size<len(values):self.size*=2
        self.empty=-np.inf if maximum else np.inf
        self.nodes=np.full(self.size*2,self.empty);self.nodes[self.size:self.size+len(values)]=values
        self.combine=max if maximum else min
        for i in range(self.size-1,0,-1):self.nodes[i]=self.combine(self.nodes[2*i],self.nodes[2*i+1])

    def query(self,left,right):
        value=self.empty;left+=self.size;right+=self.size
        while left<right:
            if left%2:value=self.combine(value,self.nodes[left]);left+=1
            if right%2:right-=1;value=self.combine(value,self.nodes[right])
            left//=2;right//=2
        return value

    def first_at_least(self,left,right,threshold):
        def visit(node,a,b):
            if b<=left or a>=right or self.nodes[node]<threshold:return -1
            if b-a==1:return a
            mid=(a+b)//2
            first=visit(node*2,a,mid)
            return first if first>=0 else visit(node*2+1,mid,b)
        return visit(1,0,self.size)


def outcomes(times,closes,minute_closes,highs,lows,config):
    """All snapshot rows retained. Future data are confined to o_ columns."""
    hi=RangeTree(highs);lo=RangeTree(lows,False);rows=[];h=config.horizon_hours*3600
    if np.any(np.diff(minute_closes)!=60):raise ValueError('Contiguous closed 1m history required')
    for i,(at,price) in enumerate(zip(times,closes)):
        a=np.searchsorted(minute_closes,at,side='right');b=np.searchsorted(minute_closes,at+h,side='right')
        complete=a<len(minute_closes) and b>a and minute_closes[a]==at+60 and minute_closes[b-1]==at+h
        row=dict(o_status='INCOMPLETE',o_hit_index=None,o_peak_index=None,o_mfe_percent=None,o_mae_percent=None,o_mae_before_hit_percent=None,o_hit_hours=None)
        if complete:
            maximum=hi.query(a,b);minimum=lo.query(a,b)
            # Equality at an exact decimal price must survive binary rounding.
            target=np.nextafter(price+price*config.price_gain_percent/100,-np.inf)
            hit=hi.first_at_least(a,b,target);peak=hi.first_at_least(a,b,maximum)
            row.update(o_status='REACHED' if hit>=0 else 'NOT_REACHED',o_hit_index=int(hit) if hit>=0 else None,
                o_peak_index=int(peak),o_mfe_percent=float(max(0,(maximum/price-1)*100)),o_mae_percent=float(max(0,(1-minimum/price)*100)),
                o_mae_before_hit_percent=float(max(0,(1-lo.query(a,hit+1)/price)*100)) if hit>=0 else None,
                o_hit_hours=float((minute_closes[hit]-at)/3600) if hit>=0 else None)
        rows.append(row)
    return rows


def episode_anchors(rows,closes):
    """One hindsight-minimum close per contiguous REACHED entry window.

    These are entry-window groups, not independent trades or causal entry signals.
    """
    result=[];i=0
    while i<len(rows):
        if rows[i]['o_status']!='REACHED':i+=1;continue
        j=i+1
        while j<len(rows) and rows[j]['o_status']=='REACHED':j+=1
        anchor=i+int(np.argmin(closes[i:j]));result.append(dict(first=i,last=j-1,anchor=anchor));i=j
    return result
