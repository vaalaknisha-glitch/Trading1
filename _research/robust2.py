exec(open("bt.py").read().split("res = {}")[0])
lc=np.log(dc); ivol=1/vol
def xs(score,k=0.2,rebal=7,offset=0):
    sc=score.where(elig); rk=sc.rank(axis=1,pct=True)
    w=(rk>=1-k).astype(float)-(rk<=k).astype(float); w=w.where(sc.notna(),0)
    keep=(np.arange(len(w))+offset)%rebal==0
    return w.where(pd.Series(keep,index=w.index),np.nan).ffill()
def tranche(score,k,reb,longonly=False):
    ws=[]
    for o in range(reb):
        w=xs(score,k,reb,o)*ivol; w=w.where(elig,0).fillna(0)
        if longonly: w=w.clip(lower=0)
        ws.append(w.div(w.abs().sum(axis=1).replace(0,np.nan),axis=0).fillna(0))
    return sum(ws)/reb
def show(lab,p):
    s=stats(p); print(f"{lab:45s} ann {s['ann']:+.2f} | Y1 {s['Y1']:+.2f} Y2 {s['Y2']:+.2f} Y3 {s['Y3']:+.2f} | Sharpe {s['sharpe']:.2f} | maxDD {s['maxdd']:.2f} | months+ {s['mpos']:.0%} | cost/yr {s['cost_ann']:.2f}")
OLD=[c for c in dc.columns if dc[c].loc["2023-10-12"]==dc[c].loc["2023-10-12"] and c not in("BATUSDT","RLCUSDT","QNTUSDT","MAGICUSDT","CFXUSDT")]
print("old liquid coins:",len(OLD))
el_all=elig.copy()
for uni,lab in [(None,"ALL 38"),(OLD,"OLD")]:
    elig[:]=el_all
    if uni: elig.loc[:,~elig.columns.isin(uni)]=False
    for L in [7,14,30]:
        for reb in [7]:
            show(f"[{lab}] XS mom {L}d tranche/{reb}",run(tranche(lc.diff(L),0.2,reb),""))
    show(f"[{lab}] XS mom blend 7+14+30",run((tranche(lc.diff(7),.2,7)+tranche(lc.diff(14),.2,7)+tranche(lc.diff(30),.2,7))/3,""))
    show(f"[{lab}] TS trend 60d LS",run(np.sign(lc.diff(60))*ivol,""))
    show(f"[{lab}] TS trend blend 14/30/60/90 LS",run(sum(np.sign(lc.diff(L))*ivol for L in [14,30,60,90]),""))
    show(f"[{lab}] EW long benchmark",run(elig.astype(float),""))
elig[:]=el_all
# walk-forward parameter selection among XS mom grid (tranche), choose best trailing-365d Sharpe each month
grid={(L,k):run(tranche(lc.diff(L),k,7),"").net for L in [3,5,7,10,14,21,30] for k in [0.1,0.2,0.3]}
G=pd.DataFrame(grid)
months=pd.date_range(pd.Timestamp("2024-12-01",tz="UTC"),G.index[-1],freq="MS")
wf=[]
for i,m in enumerate(months):
    hist=G[m-pd.Timedelta(days=365):m-pd.Timedelta(days=1)]
    best=(hist.mean()/hist.std()).idxmax()
    nxt=months[i+1] if i+1<len(months) else G.index[-1]+pd.Timedelta(days=1)
    wf.append(G.loc[m:nxt-pd.Timedelta(days=1),best])
wf=pd.concat(wf)
print(f"\nWalk-forward chosen XS-mom params (test {wf.index[0].date()}..{wf.index[-1].date()}): ann {wf.mean()*365:+.2f} Sharpe {wf.mean()/wf.std()*np.sqrt(365):.2f} months+ {(wf.resample('ME').sum()>0).mean():.0%}")
print("Grid-average (no selection) same period: ann %+.2f"%(G[wf.index[0]:].mean(axis=1).mean()*365), "Sharpe %.2f"%(G[wf.index[0]:].mean(axis=1).mean()/G[wf.index[0]:].mean(axis=1).std()*np.sqrt(365)))
