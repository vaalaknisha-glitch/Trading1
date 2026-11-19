"""Owner 19.11.2026 (thread «Добавить треугольник v35 в пульт»): the research program «Фигуры» v35, config p72, as one
swappable strategy core («Треугольник v35 / p72»). Everything that decides WHERE the limit, the stop, the first target
and the take stand is copied VERBATIM from the research code on the PC (E:\\VivaBook\\research\\figury_programma\\kod:
eng6.py, v10.py, prog12.py, prog35.py md5 7d9a6e31...), only the module prefixes (v10. / eng.) are kept through a small
namespace. Config p72 = fixes 37, 43, 47, 50, 56, 57, 59, 62, 64, 68, 69, 70, 71, 72, stop 0.35 AD (Run.step of
prog35.py, the fix-47 branch). Thresholds are the research thread's (not tuned here).

Swapping the strategy (v36 and later): write a new module with the same plan() / fast() / VERSION and point
treug.CORE at it. The live part (treug.py, engine, paper, real) does not change.

Units: hourly bars (open time, seconds), AD = mean daily range of the previous 14 complete days (daily_ad), 5-minute
bars for the fill check. All prices absolute."""
import math
import numpy as np

VERSION = 'v35 / p72'
FIXES = (37, 43, 47, 50, 56, 57, 59, 62, 64, 68, 69, 70, 71, 72)
COST = 0.15          # % of the price per trade (round trip), the research sim
HOLD = 72            # hours a trade is held at most (prog12.HOLD)
STOP = 0.35          # default stop, AD
KEEP_H = 24          # fix 64: the last order lives up to 24 h after the figure was last seen
MIN_HOURS = 15 * 24  # daily_ad needs 14 complete days before the hour (the research run started after 1500 hours)
YEAR_H = 366 * 24 + 48   # levels() looks at the daily pivots of the last 366 days
TRF = 'треугольник: вход от ровной стороны'
CRMAX = 3
FBK = False; SHP = False; RET = False; SWG = 0; REAL = False; FLAT = 0.0; EDGE = False; FAR = False


# ---- from eng6.py (verbatim)
def hourly(B):
    g=(B[:,0]//3600).astype(np.int64);u,i=np.unique(g,return_index=True);e=np.r_[i[1:]-1,len(B)-1]
    return u*3600,B[i,1],np.maximum.reduceat(B[:,2],i),np.minimum.reduceat(B[:,3],i),B[e,4],np.add.reduceat(B[:,5],i),e
# ---- from eng6.py (verbatim)
def daily_ad(T,H,L,C):
    g=(T//86400).astype(np.int64);u,i=np.unique(g,return_index=True)
    dh=np.maximum.reduceat(H,i);dl=np.minimum.reduceat(L,i);dc=C[np.r_[i[1:]-1,len(C)-1]]
    tr=np.maximum(dh-dl,np.maximum(abs(dh-np.r_[dc[0],dc[:-1]]),abs(dl-np.r_[dc[0],dc[:-1]])))
    atr=np.full(len(u),np.nan)
    for k in range(14,len(u)):atr[k]=tr[k-14:k].mean()   # previous 14 complete days
    return atr[np.searchsorted(u,g)]
# ---- from v10.py (verbatim)
def typed(x,a,px):
    g=10.0**math.floor(math.log10(px))/10
    for gg,tl in ((5*g,0.35),(g,0.25),(g/2,0.25)):
        r=round(x/gg)*gg
        if abs(r-x)<=tl*a:return float(round(r,10))
    return float(round(round(x/(g/10))*(g/10),10))
# ---- from v10.py (verbatim)
def tail_levels(H,L,C,n,a,px):
    W=4;look=45*24;P=[]
    for i in range(n-look,n-W+1):
        if H[i]==H[i-W:i+W+1].max():P.append((H[i],i))
        if L[i]==L[i-W:i+W+1].min():P.append((L[i],i))
    P.sort();cl=[];cur=[P[0]]
    for p in P[1:]:
        if p[0]-cur[-1][0]>0.15*a or p[0]-cur[0][0]>0.4*a:cl.append(cur);cur=[]
        cur.append(p)
    cl.append(cur);out=[]
    for c in cl:
        t=sorted(x[1] for x in c);k=1
        for x,y in zip(t,t[1:]):k+=(y-x>=12)
        if k<3 and not (k==2 and t[-1]-t[0]>=72):continue
        out.append(dict(R=typed(float(np.median([x[0] for x in c])),a,px),k='h',n=int(k)))
    out.sort(key=lambda l:-l['n']);keep=[]
    for l in out:
        if all(abs(l['R']-q['R'])>=0.5*a for q in keep):keep.append(l)
    return keep
# ---- from v10.py (verbatim)
def daily(T,O,H,L,C):
    g=(T//86400).astype(np.int64);u,i=np.unique(g,return_index=True);e=np.r_[i[1:]-1,len(C)-1]
    return u*86400,O[i],np.maximum.reduceat(H,i),np.minimum.reduceat(L,i),C[e]
# ---- from v10.py (verbatim)
def rnd(x,a):
    u=10.0**math.floor(math.log10(0.5*a))
    for g in (10*u,5*u,u):
        r=round(x/g)*g
        if abs(r-x)<=0.25*a:return float(r)
    return float(x)
# ---- from prog12.py (verbatim)
def sim(t5,h5,l5,c5,jj,s,e,stop,t1,take):
    st=stop;part=False;got=0.0;end=min(jj+HOLD*12,len(t5)-1);jo=end;why=None
    for q in range(jj,end):
        if (s==1 and l5[q]<=st) or (s==-1 and h5[q]>=st):why='stop' if not part else 'half_be';pr=st;jo=q;break
        if q>jj:
            if t1 is not None and not part and ((s==1 and h5[q]>=t1) or (s==-1 and l5[q]<=t1)):part=True;got=0.5*(s*(t1/e-1)*100-COST);st=e
            if (s==1 and h5[q]>=take) or (s==-1 and l5[q]<=take):why='take';pr=take;jo=q;break
    if why is None:pr=c5[jo];why='time' if not part else 'half_time'
    p=(got+0.5*(s*(pr/e-1)*100-COST)) if part else s*(pr/e-1)*100-COST
    return float(p),why,int(jo)
# ---- from prog12.py (verbatim)
def levels(T,O,H,L,C,n,a):
    px=float(C[n]);LV=[float(l['R']) for l in v10.tail_levels(H,L,C,n,a,px) if abs(l['R']-px)<=6*a]
    lo=max(0,n-366*24);dT,dO,dH,dL,dC=v10.daily(T[lo:n+1],O[lo:n+1],H[lo:n+1],L[lo:n+1],C[lo:n+1]);m=len(dT);W=4;cand=[]
    for i in range(W,m-W):
        if dH[i]==dH[i-W:i+W+1].max():cand.append(dH[i])
        if dL[i]==dL[i-W:i+W+1].min():cand.append(dL[i])
    cand=sorted(cand);cl=[]
    for x in cand:
        if cl and x-cl[-1][-1]<=0.5*a:cl[-1].append(x)
        else:cl.append([x])
    for c in cl:
        R=v10.typed(float(np.median(c)),a,px)
        if abs(R-px)<=10*a and len(c)>=2 and all(abs(R-q)>0.35*a for q in LV):LV.append(R)
    for d in (90,365):LV+= [float(dH[max(0,m-d):].max()),float(dL[max(0,m-d):].min())]
    return sorted(set(LV))
# ---- from prog35.py (verbatim)
def zones(H,L,C,n,a):
    """zones (mine): >=3 turns (pivots W=3, >=6 h apart) within 0.4 AD in the last 14 days -> (lo,hi,k)"""
    W=3;P=[]
    for i in range(n-336,n-W+1):
        if H[i]==H[i-W:i+W+1].max():P.append((float(H[i]),i))
        if L[i]==L[i-W:i+W+1].min():P.append((float(L[i]),i))
    if not P:return []
    P.sort();cl=[];cur=[P[0]]
    for p in P[1:]:
        if p[0]-cur[-1][0]>0.15*a or p[0]-cur[0][0]>0.4*a:cl.append(cur);cur=[]
        cur.append(p)
    cl.append(cur);out=[]
    for c in cl:
        t=sorted(x[1] for x in c);k=1
        for x,y in zip(t,t[1:]):k+=(y-x>=6)
        if k>=3:out.append((c[0][0],c[-1][0],int(k)))
    return out
# ---- from prog35.py (verbatim)
def _tf(Hi,Lo,Cl,n,a,W=240,force=None):
    """fix 47, written for the LONG case (flat bottom, falling top line); short = negated prices"""
    w0=n-W;px=float(Cl[n]);best=None;qual=[]
    pv=[(k,float(Lo[k])) for k in range(w0+3,n+1) if Lo[k]==Lo[k-3:min(k+4,n+1)].min()]+[(k,float(Hi[k])) for k in range(w0+3,n-2) if Hi[k]==Hi[k-3:k+4].max()]
    pv.sort();cs=[]
    for x in sorted(v for k,v in pv if (FAR or k>=n-120) and -0.1*a<=px-v<=(1.0 if FAR else 0.6)*a):
        if not cs or x-cs[-1]>0.08*a:cs.append(x)
    for s_ in cs:
        last=-99;cnt=0;dp=0.0
        for k,v in pv:
            if abs(v-s_)<=0.12*a and k-last>=5:cnt+=1;last=k
        if cnt<3:continue
        if FBK and not FAR and not (np.abs(Lo[n-23:n+1]-s_)<=0.15*a).any():continue      # the squeeze must sit on this level now
        z=Cl[w0:n+1]-s_;sg=np.where(z>0.2*a,1,np.where(z<-0.2*a,-1,0));sg=sg[sg!=0];cr=int((np.diff(sg)!=0).sum()) if len(sg) else 0
        if cr>CRMAX:continue
        qual.append((cnt,s_,cr))
        if best is None or cnt>best[0]:best=(cnt,s_,cr)
    if best is None:return None
    if force is not None:best=force
    elif EDGE:
        for q_ in qual:
            r_=_tf(Hi,Lo,Cl,n,a,W,q_)
            if r_ is not None:return r_
        return None
    nt,s_,cr=best
    Lv=float(np.median([v for k,v in pv if abs(v-s_)<=0.12*a]));r=v10.rnd(Lv,a)
    if abs(r-Lv)<=0.1*a:Lv=r
    fb=0;u=np.nonzero(Cl[w0:n+1]<Lv-0.25*a)[0]+w0;kx=int(u[-1])+1 if len(u) else w0
    if FBK and len(u) and n-u[-1]>=(1 if RET else 6):         # fix 50: ONE false break with a return keeps the figure (wider line, bigger height)
        j=len(u)-1
        while j>0 and u[j]-u[j-1]<=12:j-=1
        st=int(u[j]);en=int(u[-1])
        if en-st<=36 and Lo[st:en+1].min()>=Lv-1.0*a:
            k2=int(u[j-1])+1 if j>0 else w0
            if st-k2>=12 and float(Hi[k2:st].max())-Lv>=0.8*a:kx=k2;fb=len(u)-j
    if n-8<=kx+1:return None
    A0=int(kx+np.argmax(Hi[kx:n-8]));hgt=float(Hi[A0]-Lv)
    if hgt<0.8*a:return None
    ks=np.arange(A0+3,n);sls=(Hi[ks]-Hi[A0])/(ks-A0);E=int(ks[int(np.argmax(sls))]);sl=float(sls.max())
    if sl>-0.02*a/24:return None
    ln=lambda k:float(Hi[A0])+sl*(k-A0)
    tch=any(abs(k-E)>=6 and Hi[k]>=ln(k)-0.15*a for k in range(A0+6,n))
    tp=[k for k in range(A0+4,n) if Hi[k]==Hi[k-3:min(k+4,n+1)].max() and abs(Hi[k]-ln(k))<=0.15*a];t2=[]
    for k in tp:
        if not t2 or k-t2[-1]>=6:t2.append(k)
    an=[A0]+t2+[n];hole=max(y-x for x,y in zip(an,an[1:]))/float(n-A0);d3=max((n-A0)//3,2);rg=Hi-Lo
    big=float(rg[A0:A0+d3].mean()/max(rg[n+1-d3:n+1].mean(),1e-12))
    if SHP and (len(t2)<1 or big<1.2 or n-A0>200):return None
    bt=[k for k in range(A0+1,n+1) if Lo[k]<=Lv+0.12*a];b1=bt[0] if bt else n
    sw=bool(n-b1>=6 and any(k>b1+2 for k in t2))
    if SWG and ((not sw and not FAR) or len(t2)<SWG or (big<1.2 and len(t2)<3) or n-A0>200):return None
    need=max(0.4*a,0.25*hgt);tc=0;away=True
    for k in range(A0+1,n+1):
        if Lo[k]<=Lv+0.3*a:
            if away:tc+=1;away=False
        elif Hi[k]>=Lv+need:away=True
    ep=[];cur=None
    for k in range(A0+1,n+1):
        if Lo[k]<=Lv+0.3*a:
            if cur is None:cur=[k,float(Lo[k])]
            elif Lo[k]<cur[1]:cur=[k,float(Lo[k])]
        elif Hi[k]>=Lv+need and cur is not None:ep.append(cur);cur=None
    if cur is not None:ep.append(cur)
    drift=0.0
    if len(ep)>=2:
        xs=np.array([e[0] for e in ep],float);ys=np.array([e[1] for e in ep]);drift=float(np.polyfit(xs,ys,1)[0]*(xs[-1]-xs[0])) if xs[-1]>xs[0] else 0.0
    zl=[];m_=None;h_=float(Hi[A0])
    for k in range(A0+1,n+1):
        if m_ is None:
            h_=max(h_,float(Hi[k]))
            if Lo[k]<=h_-need:m_=float(Lo[k])
        else:
            if Lo[k]<m_:m_=float(Lo[k])
            elif Hi[k]>=m_+need:zl.append(m_);m_=None;h_=float(Hi[k])
    if m_ is not None:zl.append(m_)
    s3=float((Lo[n+1-d3:n+1].min()-Lo[A0:A0+d3].min())/a)
    f3=[float((Lo[x:y].min()-Lv)/a) for x,y in ((A0+1,A0+d3),(A0+d3,n+1-d3),(n+1-d3,n+1))]
    l3=[float(min(ln(k)-Hi[k] for k in range(x,y))/a) for x,y in ((A0+3,max(A0+d3,A0+4)),(A0+d3,n+1-d3),(n+1-d3,n+1))]
    nd2=max(0.3*a,0.15*hgt);zz=[];up=False;xk=A0;xv=float(Hi[A0])
    for k in range(A0+1,n+1):
        if not up:
            if xk==A0 or Lo[k]<xv:
                if xk==A0 and not zz and Lo[k]>float(Hi[A0])-nd2:continue
                xk=k;xv=float(Lo[k])
            elif Hi[k]>=xv+nd2:zz.append((xk,-1,xv));up=True;xk=k;xv=float(Hi[k])
        else:
            if Hi[k]>xv:xk=k;xv=float(Hi[k])
            elif Lo[k]<=xv-nd2:zz.append((xk,1,xv));up=False;xk=k;xv=float(Lo[k])
    mid=0
    for k_,t_,v_ in zz:
        h_k=max(ln(k_)-Lv,0.0)
        if (t_==-1 and v_-Lv>0.35*h_k+0.1*a) or (t_==1 and ln(k_)-v_>0.35*h_k+0.1*a):mid+=1
    imp=float((Hi[A0]-Lo[max(A0-48,0):A0+1].min())/a)
    tin=sum(1 for e_ in ep if e_[0]<=n-3 and e_[1]<=Lv+0.12*a)
    deep=float((Lv-Lo[A0+1:n+1].min())/a);pole=float(max([Cl[k-2]-Cl[k] for k in range(A0+2,n+1)]+[0.0])/max(hgt,1e-12))
    stair=bool(len(zl)>=3 and zl[-1]<zl[-2]-0.15*a and zl[-2]<zl[-3]-0.15*a)
    if REAL and (len(zl) if FAR else tc)<2:return None
    pre=float((Lo[max(A0-96,0):A0+1].min()-Lv)/a)
    pl=float(Lo[n-11:n+1].min());ret=bool(pl<=Lv-0.1*a and Cl[n]>=Lv)
    np2=0;back=True
    for k in range(n-35,n+1):
        if Lo[k]<=Lv-0.1*a:
            if back:np2+=1;back=False
        if Cl[k]>=Lv:back=True
    pl2=float(Lo[n-35:n+1].min())
    gap=ln(n+1)-Lv
    if not (0.0<=gap<=(0.5*hgt if FAR else min(0.35*hgt,0.6*a))):return None
    if not (Lv-0.1*a<=px<=ln(n)+0.1*a):return None
    mn=min([v for k,v in pv if abs(v-s_)<=0.12*a]+[Lv])
    ins=0;last=-99
    for k in range(A0+1,n+1):
        if Lo[k]<=Lv+0.12*a and k-last>=5:ins+=1
        if Lo[k]<=Lv+0.12*a:last=k
    return dict(pl2=pl2,pl=pl,Lv=Lv,base=mn,tgt=ln(n+1)+0.6*hgt,a0=A0,i=A0,v=float(Hi[A0]),sl=sl,rt=int(float(Lo[A0:n+1].min())<Lv-0.1*a),ex=dict(nt=int(nt),dur=int(n-A0),hgt=float(hgt/a),tch=bool(tch),gap=float(gap/a),sw=float((Lv-mn)/a),ins=int(ins),cr=int(cr),fb=int(fb),nl=int(len(t2)),hole=float(hole),big=big,ret=ret,pr=float((Lv-pl)/a),swg=sw,tc=int(tc),np2=int(np2),drift=float(drift/a),pre=pre,s3=s3,f3=f3,l3=l3,mid=int(mid),nz=int(len(zz)),imp=imp,sq=float(1-gap/max(hgt,1e-12)),tin=int(tin),deep=deep,pole=pole,stair=stair,zl=[float((x-Lv)/a) for x in zl[-4:]]))
# ---- from prog35.py (verbatim)
def tfsetups(H,L,C,n,a,fbk=False,shp=False,ret=False,swg=0,real=False,flat=0.0,edge=False,far=False):
    global FBK,SHP,RET,SWG,REAL,FLAT,EDGE,FAR
    FBK=fbk;SHP=shp;RET=ret;SWG=swg;REAL=real;FLAT=flat;EDGE=edge;FAR=far;out=[]
    r=_tf(H,L,C,n,a)
    if r:out.append(dict(s=1,pl2=r['pl2'],pl=r['pl'],Lv=r['Lv'],base=r['base'],tgt=r['tgt'],a0=r['a0'],rt=r['rt'],ex=dict(r['ex'],Lv=r['Lv']),b=dict(i=r['i'],v=r['v'],sl=r['sl'])))
    r=_tf(-L,-H,-C,n,a)
    if r:out.append(dict(s=-1,pl2=-r['pl2'],pl=-r['pl'],Lv=-r['Lv'],base=-r['base'],tgt=-r['tgt'],a0=r['a0'],rt=r['rt'],ex=dict(r['ex'],Lv=-r['Lv']),b=dict(i=r['i'],v=-r['v'],sl=-r['sl'])))
    return out


class _NS:
    """The research modules' names (v10.tail_levels, eng.hourly ...) so the copied code stays character for character."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


v10 = _NS(typed=typed, tail_levels=tail_levels, daily=daily, rnd=rnd)
eng = _NS(hourly=hourly, daily_ad=daily_ad)


# ---------------------------------------------------------------------- p72 decisions (Run.step of prog35.py for p72)
def context(T, O, H, L, C, n, a):
    """Levels and zones of the hour n (the research run recomputed them every 6 hours, `(n - n0) % 6 == 0`)."""
    return levels(T, O, H, L, C, n, a), zones(H, L, C, n, a)


def plan(T, H, L, C, n, a, LV, Z, state):
    """The order of p72 for the next hour after the close of hour n (index into the hourly arrays; T = open times, s),
    or None. state: dict with 'tdone' (set of (side, figure start time) already traded) and 'tfk' (the last order and the
    open time of its hour, fix 64). Mirrors the fix-47 branch of prog35.Run.step with fix 43 (only this entry)."""
    px = float(C[n])
    tdone = state.setdefault('tdone', set())
    to = None
    for q in tfsetups(H, L, C, n, a, True, False, True, 1, True, 0.0, True, True):      # G['TF64'] (fixes 50 56 59 63 64)
        key = (int(q['s']), int(T[q['a0']]))
        if key in tdone:
            continue
        if q['ex']['pre'] > 0.3:         # 62 origin
            continue
        if q['ex']['deep'] > 0.3:        # 68 broken level
            continue
        if q['ex']['pole'] >= 0.45:      # 69 pole = flag
            continue
        if q['ex']['dur'] < 48:          # 70 young
            continue
        if q['ex']['s3'] < -0.4:         # 72 channel
            continue
        b = q['b']; sd_ = q['s']
        lm = q['base']                   # 71 entry beyond the level: the farthest tail of its touches
        zb = [sd_ * (lm - (z[0] if sd_ == 1 else z[1])) for z in Z]; zb = [x for x in zb if 0.2 * a <= x <= 0.6 * a]
        rk = (min(zb) + 0.05 * a) if zb else 0.35 * a
        if sd_ * (q['tgt'] - lm) < 1.5 * rk or sd_ * (px - lm) < 0:
            continue
        to = dict(s=sd_, lim=float(lm), tgt=float(q['tgt']), stv=float(rk / a), key=key, ex=q['ex'], Lv=float(q['Lv']),
                  line=[int(T[b['i']]), float(b['v']), float(b['sl'] / 3600)], a0=int(T[q['a0']]))
        break
    kp = state.get('tfk')                # 64: the last order lives up to 24 h after the figure was last seen
    if to is not None:
        state['tfk'] = (to, int(T[n]))
    elif kp is not None and (int(T[n]) - kp[1]) / 3600 <= KEEP_H and tuple(kp[0]['key']) not in tdone \
            and kp[0]['s'] * (px - kp[0]['lim']) > -kp[0]['stv'] * a:
        to = kp[0]
    return to


def levels_of(order, LV, Z, a):
    """Entry, stop, first target (half + break-even, fix 37) and take of a filled order, like prog35 after the fill."""
    sd, e = order['s'], float(order['lim'])
    risk = order['stv'] * a
    stop = e - sd * risk
    cand = list(LV) + [float(z[k_]) for z in Z for k_ in (0, 1)]
    c1 = [x for x in cand if sd * (x - e) >= 0.2 * a]
    t1 = (min(c1, key=lambda x: sd * (x - e)) - sd * 0.05 * a) if c1 else None
    if t1 is not None and sd * (t1 - e) > 3 * a:
        t1 = None
    take = float(order['tgt'])
    if t1 is not None and sd * (take - t1) < 0.2 * a:
        t1 = None
    return dict(entry=e, stop=float(stop), t1=None if t1 is None else float(t1), take=take, risk=float(risk))


def fast(h5, l5, q5, jj, lim, sd, a):
    """Fix 57: no fill inside a sharp move. True when, before the 5-minute bar jj that touches the limit, the last hour ran
    >= 0.7 AD towards the limit or the last 15 minutes had >= 3x the usual 15-minute volume (last 24 h)."""
    w = slice(jj - 12, jj)
    runv = (lim - l5[w].min()) if sd == -1 else (h5[w].max() - lim)
    v3 = q5[jj - 3:jj].sum(); vb = q5[jj - 291:jj - 3].sum() / 96
    return bool(runv >= 0.7 * a or v3 >= 3 * vb)


def replay(B, n0=1500):
    """The research walk of p72 over a coin's 5-minute history B (rows t, o, h, l, c, volume), with this module's code:
    the same trades as prog35.run(sym, out, ['p72:37,43,47,50,56,57,59,62,64,68,69,70,71,72']) (checked on ADA and SOL
    07.2025-10.2026: every trade, price and result equal). For checks of a new version and of other coins."""
    T, O, H, L, C, Q, e5 = hourly(B); ad = daily_ad(T, H, L, C); t5, o5, h5, l5, c5, q5 = B.T
    n1 = len(T) - 80; st = {}; busy = -1; LV = Z = None; out = []
    for n in range(n0, n1):
        a = float(ad[n])
        if not a > 0:
            continue
        if LV is None or (n - n0) % 6 == 0:
            LV, Z = context(T, O, H, L, C, n, a)
        j = int(e5[n]) + 1
        if j <= busy or j + 12 >= len(t5):
            continue
        o = plan(T, H, L, C, n, a, LV, Z, st)
        if o is None:
            continue
        sd, lim, hit = o['s'], o['lim'], None
        for jj in range(j, j + 12):
            if (sd == 1 and l5[jj] <= lim) or (sd == -1 and h5[jj] >= lim):
                hit = jj
                break
        if hit is None:
            continue
        st['tdone'].add(tuple(o['key']))
        if fast(h5, l5, q5, hit, lim, sd, a):
            st['tdone'].discard(tuple(o['key']))
            continue
        lv = levels_of(o, LV, Z, a)
        p, why, jo = sim(t5, h5, l5, c5, hit, sd, lv['entry'], lv['stop'], lv['t1'], lv['take'])
        out.append(dict(t=int(t5[hit]), side=sd, entry=lv['entry'], stop=lv['stop'], t1=lv['t1'], take=lv['take'], p=p, why=why,
                        t_out=int(t5[jo])))
        busy = jo
    return out
