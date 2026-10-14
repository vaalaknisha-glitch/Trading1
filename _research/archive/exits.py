import sqlite3,json,os,numpy as np,collections
base=os.path.expanduser("~/mnt/Trading/TradeGuard/data/multi_market/")
c=sqlite3.connect("file:"+base+"state.sqlite?immutable=1",uri=True)
C={}
def candles(s):
    if s not in C:
        p=base+"candles/"+s+".npy"
        C[s]=np.load(p) if os.path.exists(p) else None
    return C[s]
COST=0.0012
res=collections.defaultdict(list); act=[]; mfe_list=[]; skipped=0
for id_,sym,body in c.execute("select id,symbol,body from trades"):
    b=json.loads(body); a=candles(sym)
    if a is None: skipped+=1; continue
    t=a[:,0]; i0=np.searchsorted(t, b['opened']//60*60+60)  # first full minute after entry
    if i0+480>=len(a) or i0==0 or t[i0]-b['opened']>180: skipped+=1; continue
    d=1 if b['side']=="LONG" else -1; e=b['entry']; atr=b['atr']
    seg=a[i0:i0+480]; hi,lo,cl=seg[:,2],seg[:,3],seg[:,4]
    fav=(hi-e)/e if d>0 else (e-lo)/e; adv=(e-lo)/e if d>0 else (hi-e)/e
    ret=d*(cl-e)/e; atrp=atr/e
    act.append((b['pnl']/(b['entry']*b['qty']), b.get('reason')))
    # time exits, no stop
    for H in [15,30,60,120,240,480]: res[f"time {H}m, no stop"].append(ret[H-1])
    # stop k ATR + time cap 360, optional target
    for k in [1,2,3,5]:
        for tgt in [None,2]:
            hit=None
            for j in range(360):
                if adv[j]>=k*atrp: hit=-k*atrp; break
                if tgt and fav[j]>=tgt*k*atrp: hit=tgt*k*atrp; break
            if hit is None: hit=ret[359]
            res[f"stop {k}ATR"+(f" tgt {tgt}R" if tgt else " no tgt")+" cap6h"].append(hit)
    # MFE/MAE in ATR over 4h
    mfe_list.append((fav[:240].max()/atrp, adv[:240].max()/atrp, ret[239]/atrp))
print("trades used:",len(act),"skipped:",skipped)
A=np.array([x[0] for x in act])
print(f"ACTUAL (net, incl fees): mean {A.mean()*1e4:+.1f} bp/trade, win {np.mean(A>0):.0%}")
for k,v in res.items():
    v=np.array(v); n=v-COST
    print(f"{k:32s} gross {v.mean()*1e4:+6.1f} bp | net {n.mean()*1e4:+6.1f} bp | win {np.mean(n>0):.0%} | median gross {np.median(v)*1e4:+.1f}")
M=np.array(mfe_list)
print("MFE 4h (ATR) median %.2f, MAE median %.2f"%(np.median(M[:,0]),np.median(M[:,1])))
print("share reaching +2ATR before... (any time in 4h): %.0f%%, reaching -2ATR: %.0f%%"%(np.mean(M[:,0]>=2)*100,np.mean(M[:,1]>=2)*100))
# stopped trades: what happened later
st=[i for i,x in enumerate(act) if x[1]=="STOP"]
print("STOP trades:",len(st)," their 4h-later return in ATR: mean %.2f, share >0: %.0f%%"%(M[st,2].mean(),np.mean(M[st,2]>0)*100))
