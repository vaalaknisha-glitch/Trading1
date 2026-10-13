exec(open("bt.py").read().split("res = {}")[0])
def xs(score, k=0.2, rebal=7, offset=0):
    sc = score.where(elig); rk = sc.rank(axis=1, pct=True)
    w = (rk >= 1 - k).astype(float) - (rk <= k).astype(float); w = w.where(sc.notna(), 0)
    keep = (np.arange(len(w)) + offset) % rebal == 0
    return w.where(pd.Series(keep, index=w.index), np.nan).ffill()
ivol=1/vol; rows=[]
lc=np.log(dc)
for L in [3,5,7,10,14,21,30]:
  for k in [0.1,0.2,0.3]:
    for reb in [1,3,7]:
      p=run(xs(lc.diff(L),k,reb)*ivol,""); s=stats(p); s.update(L=L,k=k,reb=reb); rows.append(s)
g=pd.DataFrame(rows)
pd.set_option("display.width",250)
print(g.pivot_table(index="L",columns=["k","reb"],values="sharpe").round(2).to_string())
print("\nshare of 63 variants with Sharpe>0:",(g.sharpe>0).mean().round(2)," all 3 years positive:",((g.Y1>0)&(g.Y2>0)&(g.Y3>0)).mean().round(2))
# rebalance-day offsets for 7d/7
print("offsets L7 k.2 reb7:",[round(stats(run(xs(lc.diff(7),0.2,7,o)*ivol,""))["sharpe"],2) for o in range(7)])
# skip last day (avoid 1d reversal/micro), cost x2, delay
base=xs(lc.diff(7),0.2,7)*ivol
print("skip-1d:",round(stats(run(xs(lc.diff(7).shift(1),0.2,7)*ivol,""))["sharpe"],2))
cr=cost_rate.copy(); cost_rate[:]=cost_rate*2; print("cost x2:",{k:round(v,3) for k,v in stats(run(base,"")).items() if k in("ann","sharpe")}); cost_rate[:]=cr
# majors only (top 15 by 3y turnover, listed full period)
top=dturn.mean().sort_values(ascending=False).index[:15]; print("universe top15:",list(top))
el0=elig.copy(); elig.loc[:, ~elig.columns.isin(top)] = False
print("XS mom 7d top15:",{k:round(v,3) for k,v in stats(run(xs(lc.diff(7),0.2,7)*ivol,"")).items() if k in("ann","Y1","Y2","Y3","sharpe","maxdd")})
elig[:] = el0
# long leg vs short leg contribution
w=xs(lc.diff(7),0.2,7)*ivol
pl=run(w.clip(lower=0),""); ps=run(w.clip(upper=0),"")
print("long leg only:",{k:round(v,3) for k,v in stats(pl).items() if k in("ann","sharpe")},"short leg only:",{k:round(v,3) for k,v in stats(ps).items() if k in("ann","sharpe")})
