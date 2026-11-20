"""Owner 20.11.2026 04:07 PC (thread «Заменить треугольник v35 на v61 в боте»): strategy v61 «Треугольник: возврат к дальнему
уровню» as one swappable core. It replaces «Треугольник v35 / p72» (removed 20.11).

Two layers, both copied from the research code on the PC (E:\\VivaBook\\research\\figury_programma\\kod):
1. g66 = the triangle program prog33.py (md5 62e9c86a...) config g66 = fixes 37, 43, 47, 50, 56, 57, 59, 62, 64, 65, 66,
   stop 0.35 AD. Its limit on the flat side is NOT traded: its fill only gives the v61 signal (side, entry, take, sloping line,
   zones). Its own trade is followed in the shadow (prog12.sim) only to know when the coin is «busy» for the next g66 order,
   exactly like the research run.
2. v61 (v56step.py + v61.py / v61s9.py): far level U = the edge of the nearest reversal zone (>= 3 turns) beyond the g66
   entry within 1 AD; the first touch of U is not traded; after a bounce of >= 0.3 AD a limit ON U; cancelled when U is broken
   by 0.35 AD, when the fill would come after the apex of the sloping line, or when a 1-hour candle closed more than 0.3 AD
   beyond the sloping line; exit: stop -9 % of the price (owner's paper setting), take = g66 take, break-even after the first
   zone level closed beyond, then the stop 0.1 AD behind the previous broken level, time exit after 3 days.
The helpers marked «verbatim» are character for character the research functions (shared with prog35, same code).

Units: hourly bars (open time, s), AD = mean daily range of the previous 14 complete days (daily_ad), 5-minute bars for the
g66 fill, 15-minute bars (open time, s) for v61. All prices absolute."""
import math
import numpy as np

VERSION = 'v61'
G66 = (37, 43, 47, 50, 56, 57, 59, 62, 64, 65, 66)
COST = 0.15          # % of the price per trade (round trip), the research g66 sim (busy only)
HOLD = 72            # hours a g66 trade is held at most (prog12.HOLD)
STOP = 0.35          # g66 stop, AD
KEEP_H = 24          # fix 64: the last order lives up to 24 h after the figure was last seen
MIN_HOURS = 15 * 24
YEAR_H = 366 * 24 + 48
TRF = 'треугольник: вход от ровной стороны'
CRMAX = 3
FBK = False; SHP = False; RET = False; SWG = 0; REAL = False; FLAT = 0.0; EDGE = False; FAR = False
Q15 = 900            # 15 minutes
WIN = 288            # v61: bars of 15 min (3 days): the bounce / fill window and the time exit
STOP_PCT = 9.0       # owner: paper stop -9 % of the price (research v61s9 «S9»)
FEE = 0.0011         # v61 research: round trip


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



# ---------------------------------------------------------------------- g66 decisions (Run.step of prog33.py, fix-47 branch)
def context(T, O, H, L, C, n, a):
    """Levels and zones of the hour n (the research run recomputed them every 6 hours, `(n - n0) % 6 == 0`)."""
    return levels(T, O, H, L, C, n, a), zones(H, L, C, n, a)


def plan(T, H, L, C, n, a, LV, Z, state):
    """The g66 order for the next hour after the close of hour n, or None. state: 'tdone' (set of (side, figure start time)
    already filled) and 'tfk' (the last order and the open time of its hour, fix 64). Mirrors prog33.Run.step for g66."""
    px = float(C[n])
    tdone = state.setdefault('tdone', set())
    to = None
    for q in tfsetups(H, L, C, n, a, True, False, True, 1, True, 0.0, True, True):      # G['TF64']
        key = (int(q['s']), int(T[q['a0']]))
        if key in tdone:
            continue
        if q['ex']['pre'] > 0.3:         # 62 origin
            continue
        if q['ex']['stair']:             # 65 stair
            continue
        b = q['b']; sd_ = q['s']; lm = q['Lv']
        sp = q['base'] - sd_ * 0.05 * a; rk = min(max(sd_ * (lm - sp), 0.15 * a), 0.5 * a)
        if sd_ * (q['tgt'] - lm) < 1.5 * rk or sd_ * (px - lm) < 0:
            continue
        to = dict(s=sd_, lim=float(lm), tgt=float(q['tgt']), stv=float(rk / a), key=key, ex=q['ex'], Lv=float(q['Lv']),
                  line=[int(T[b['i']]), float(b['v']), float(b['sl'] / 3600)], a0=int(T[q['a0']]))
        break
    kp = state.get('tfk')
    if to is not None:
        state['tfk'] = (to, int(T[n]))
    elif kp is not None and (int(T[n]) - kp[1]) / 3600 <= KEEP_H and tuple(kp[0]['key']) not in tdone \
            and kp[0]['s'] * (px - kp[0]['lim']) > -kp[0]['stv'] * a:
        to = kp[0]
    return to


def levels_of(order, LV, Z, a):
    """g66 after the fill: entry, stop, first target (fixes 37 + 66: 0.15 AD before the nearest level / zone border) and
    take. Used for the shadow trade (busy) only."""
    sd, e = order['s'], float(order['lim'])
    risk = order['stv'] * a
    stop = e - sd * risk
    cand = list(LV) + [float(z[k_]) for z in Z for k_ in (0, 1)]
    c1 = [x for x in cand if sd * (x - e) >= 0.2 * a]
    t1 = (min(c1, key=lambda x: sd * (x - e)) - sd * 0.15 * a) if c1 else None
    if t1 is not None and sd * (t1 - e) > 3 * a:
        t1 = None
    take = float(order['tgt'])
    if t1 is not None and sd * (take - t1) < 0.2 * a:
        t1 = None
    return dict(entry=e, stop=float(stop), t1=None if t1 is None else float(t1), take=take, risk=float(risk))


def fast(h5, l5, q5, jj, lim, sd, a):
    """Fix 57: no fill inside a sharp move (the last hour ran >= 0.7 AD to the limit or the last 15 minutes had >= 3x the
    usual 15-minute volume of the last 24 h) before the 5-minute bar jj that touches the limit."""
    w = slice(jj - 12, jj)
    runv = (lim - l5[w].min()) if sd == -1 else (h5[w].max() - lim)
    v3 = q5[jj - 3:jj].sum(); vb = q5[jj - 291:jj - 3].sum() / 96
    return bool(runv >= 0.7 * a or v3 >= 3 * vb)


def signal(order, LV, Z, a, hour_t, fill_t):
    """The g66 fill -> the v61 signal record (v56step: side, entry, take, AD, sloping line, zones within 4 AD) and the
    shadow g66 trade."""
    lv = levels_of(order, LV, Z, a)
    e = lv['entry']
    zn = [[float(z[0]), float(z[1]), int(z[2])] for z in Z if abs((z[0] + z[1]) / 2 - e) <= 4 * a]
    rec = dict(sd=int(order['s']), en=e, tk=float(order['tgt']), a=float(a), tn=int(hour_t), t=int(fill_t),
               ln=[float(order['line'][0]), float(order['line'][1]), float(order['line'][2])], zn=zn,
               hgt=float(order['ex']['hgt']), a0=int(order['a0']), Lv=float(order['Lv']))
    sh = dict(s=int(order['s']), e=e, st=lv['stop'], t1=lv['t1'], take=lv['take'], part=False, t0=int(fill_t), q=0)
    return rec, sh


def shadow_step(sh, h, l):
    """One 5-minute bar of the shadow g66 trade (prog12.sim, bar by bar); True when the trade is over after this bar."""
    s, q = sh['s'], sh['q']
    if (s == 1 and l <= sh['st']) or (s == -1 and h >= sh['st']):
        return True
    if q > 0:
        if sh['t1'] is not None and not sh['part'] and ((s == 1 and h >= sh['t1']) or (s == -1 and l <= sh['t1'])):
            sh['part'] = True; sh['st'] = sh['e']
        if (s == 1 and h >= sh['take']) or (s == -1 and l <= sh['take']):
            return True
    sh['q'] = q + 1
    return sh['q'] >= HOLD * 12


# ---------------------------------------------------------------------- v61 (v56step.zone + v61.py, ban + B1 trailing)
def zone(zn, sd, en, a):
    """verbatim v56step.zone: the far level U (edge of the nearest zone with >= 3 turns beyond the entry, within 1 AD)."""
    c=[z for z in (zn or []) if ((z[0]>en+0.02*a and z[1]<=en+1.0*a) if sd==-1 else (z[1]<en-0.02*a and z[0]>=en-1.0*a)) and z[2]>=3]
    if not c:return None,0
    z=min(c,key=lambda z:abs((z[0]+z[1])/2-en));return (z[1] if sd==-1 else z[0]),z[2]


def levels61(zn, E, tk, sd, a):
    """v61.levels(vol=False): mids of the zones (>= 3 turns) between E + 0.2 AD and tk - 0.1 AD, merged closer than 0.15 AD."""
    lv = [(z[0] + z[1]) / 2 for z in zn if z[2] >= 3]
    lv = sorted([v for v in lv if sd * (v - E) >= 0.2 * a and sd * (tk - v) > 0.1 * a], key=lambda v: sd * v); out = []
    for v in lv:
        if not out or abs(v - out[-1]) > 0.15 * a:
            out.append(float(v))
    return out


def trail(lv, nb, close, E, s, sd, a):
    """v61 sim mode B1 at a 15-minute close: (levels closed beyond, new stop). 1st level -> stop to the entry, k-th (k >= 2)
    -> 0.1 AD behind level k-1; the stop only moves in the profit direction."""
    while nb < len(lv) and sd * (close - lv[nb]) > 0:
        nb += 1
    if nb >= 1:
        ns = E if nb == 1 else lv[nb - 2] - sd * 0.1 * a
        if sd * (ns - s) > 0:
            s = ns
    return nb, s


class Watch:
    """One v61 signal (a g66 fill) followed over closed 15-minute bars (open time t, high, low, close).
    phase: 'touch' (wait for the first touch of U before the apex / the take), 'bounce' (>= 0.3 AD away from U), 'limit'
    (a limit rests ON U), then 'fill' / 'drop'. why = the reason of the end."""

    def __init__(self, rec):
        sd, a, en = rec['sd'], rec['a'], rec['en']
        U, nt = zone(rec['zn'], sd, en, a)
        self.rec = rec
        self.phase, self.why = ('touch', '') if U is not None else ('drop', 'нет дальнего уровня')
        self.U = None if U is None else float(U)
        self.f = self.top = self.e = None
        self.beyond = -9.0
        if U is None:
            return
        t0, y0, sl = rec['ln']
        tn = rec['tn']
        ta = t0 + (U - y0) / sl if sl * sd < 0 and abs(sl) > 0 else tn + 3 * 86400
        self.ta_raw = float(ta)                                    # v61 ban «after the apex»
        self.ta = float(min(max(ta, tn + 86400), tn + 7 * 86400))  # v56 window of the first touch
        self.lv = levels61(rec['zn'], U, rec['tk'], sd, a)
        self.stop0 = float(U * (1 - sd * STOP_PCT / 100))

    def until(self):
        """The last moment a resting limit may fill (s): before the 15-minute bar that opens after the apex, and inside the
        3-day window from the first touch."""
        nxt = (int(self.ta_raw) // Q15 + 1) * Q15                  # first bar open > ta_raw
        return min(nxt, self.f + WIN * Q15) if self.f is not None else nxt

    def step(self, t, h, l, c):
        """One closed 15-minute bar. Returns None or an event: 'touch', 'place' (put the limit on U), 'fill' (the research
        fill at U in this bar), 'drop' (why in self.why)."""
        if self.phase in ('drop', 'fill'):
            return None
        r = self.rec; sd, a, U, tk = r['sd'], r['a'], self.U, r['tk']
        if not (np.isfinite(h) and np.isfinite(l)):
            return None
        ev = None
        if self.phase == 'touch':
            if t < r['tn'] // Q15 * Q15:
                return None
            if t >= self.ta:
                self.phase, self.why = 'drop', 'вершина треугольника: дальний уровень не тронут'
                return 'drop'
            if (l <= U) if sd == 1 else (h >= U):
                self.phase, self.f = 'bounce', int(t); ev = 'touch'
            elif (h >= tk) if sd == 1 else (l <= tk):
                self.phase, self.why = 'drop', 'цена дошла до тейка раньше уровня'
                return 'drop'
        elif t > self.f:
            if t >= self.f + WIN * Q15:
                self.phase, self.why = 'drop', '3 дня без возврата к уровню'
                return 'drop'
            if (l <= U - 0.35 * a) if sd == 1 else (h >= U + 0.35 * a):
                self.phase, self.why = 'drop', 'уровень пробит на 0,35 дневного хода'
                return 'drop'
            ex = (h - U) / a if sd == 1 else (U - l) / a
            if self.top is None:
                if ex >= 0.3:
                    self.top = float(ex); self.phase = 'limit'; ev = 'place'
            elif (l <= U) if sd == 1 else (h >= U):
                if t > self.ta_raw:
                    self.phase, self.why = 'drop', 'запрет: вход после вершины треугольника'
                    return 'drop'
                if self.beyond > 0.3:
                    self.phase, self.why = 'drop', 'запрет: часовая свеча закрылась за наклонной линией'
                    return 'drop'
                self.phase, self.e = 'fill', int(t)
                return 'fill'
        if (int(t) + Q15) % 3600 == 0:                     # the hour closed: 1-hour close beyond the sloping line
            t0, y0, sl = r['ln']
            self.beyond = max(self.beyond, float(sd * (c - (y0 + sl * (t - t0))) / a))
            if self.phase == 'limit' and self.beyond > 0.3:
                self.phase, self.why = 'drop', 'запрет: часовая свеча закрылась за наклонной линией'
                return 'drop'
        return ev


def sim61(T, H, L, C, f, E, st0, tk, lv, sd, a):
    """v61 sim (B1 / S9) from the fill bar f (15-minute arrays): result in USDT per 100 x 10x, code 0 time / 1 stop /
    2 take / 3 moved stop, exit time."""
    N = len(T); pos = 1.0; pnl = 0; code = 0; s = st0; nb = 0; j = f
    for j in range(f, min(N, f + WIN)):
        if (L[j] <= s) if sd == 1 else (H[j] >= s):
            pnl += pos * sd * (s - E) / E; pos = 0; code = 1 if s == st0 else 3; break
        if j > f:
            if (H[j] >= tk) if sd == 1 else (L[j] <= tk):
                pnl += pos * sd * (tk - E) / E; pos = 0; code = 2; break
        if lv:
            nb, s = trail(lv, nb, C[j], E, s, sd, a)
    if pos > 0:
        pnl += pos * sd * (C[j] - E) / E
    return dict(u=(pnl - FEE) * 1000, c=code, tx=int(T[j]), f=int(T[f]), nb=nb)


def bars15(t5, o5, h5, l5, c5):
    """15-minute bars from 5-minute (or 1-minute) rows, like v56step.load: open time, open, high, low, close."""
    g = (t5 // Q15).astype(np.int64); u, i = np.unique(g, return_index=True); z = np.r_[i[1:] - 1, len(t5) - 1]
    return u * Q15, o5[i], np.maximum.reduceat(h5, i), np.minimum.reduceat(l5, i), c5[z]


def replay(B, t0=1767225600, n0=1500):
    """The research walk over a coin's 5-minute history B (rows t, o, h, l, c, quote volume) with this module's code:
    g66 (prog33.run from T0, busy by the shadow trade) -> v61 Watch -> sim61. For the check against the research files
    (p13_<coin>.pkl g66 TR, v61s9_u_0.pkl S9). Returns (g66 records, v61 trades incl. the banned ones with why)."""
    T, O, H, L, C, Q, e5 = hourly(B); ad = daily_ad(T, H, L, C); t5, o5, h5, l5, c5, q5 = B.T
    n0 = max(int(np.searchsorted(T, t0)), n0); n1 = len(T) - 80; st = {}; busy = -1; LV = Z = None; recs = []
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
        rec, sh = signal(o, LV, Z, a, int(T[n]), int(t5[hit]))
        jo = hit
        while jo < len(t5) - 1 and not shadow_step(sh, h5[jo], l5[jo]):
            jo += 1
        busy = jo if sh['q'] < HOLD * 12 else min(hit + HOLD * 12, len(t5) - 1)
        recs.append(rec)
    T15, O15, H15, L15, C15 = bars15(t5, o5, h5, l5, c5)
    out = []
    for rec in recs:
        w = Watch(rec)
        if w.phase == 'drop':
            continue
        k = int(np.searchsorted(T15, rec['tn'], side='right')) - 1
        ev = None
        while k < len(T15) - 300 and w.phase not in ('drop', 'fill'):
            ev = w.step(int(T15[k]), H15[k], L15[k], C15[k]); k += 1
        if w.f is None:
            continue
        r = dict(sd=rec['sd'], tn=rec['tn'], U=w.U, en=rec['en'], tk=rec['tk'], a=rec['a'], f=w.f, why=w.why, lv=w.lv)
        if w.phase == 'fill':
            e = k - 1
            r.update(e=int(T15[e]), S9=sim61(T15, H15, L15, C15, e, w.U, w.stop0, rec['tk'], w.lv, rec['sd'], rec['a']))
        out.append(r)
    return recs, out
