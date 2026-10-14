import json,pandas as pd,numpy as np
o=json.load(open("horizon_res.json"))
print("Median |move| over horizon (%), and cost share:")
for s,m in o["move"].items():
    print(s, {h:f"{v*100:.2f}% (taker cost={0.12/(v*100):.0%})" for h,v in m.items()})
rows=[]
for h,res in o["wf"].items():
    df=pd.DataFrame(res)
    ic=df[df.q=="ic"].ic
    tr=df[df.q!="ic"].copy()
    for q,g in tr.groupby("q"):
        for cost,lab in [(0.0012,"taker"),(0.0005,"maker")]:
            net=g.gross-cost
            mon=net.groupby(g.month).sum()
            rows.append(dict(h=h,q=q,cost=lab,n=len(g),gross_bp=g.gross.mean()*1e4,net_bp=net.mean()*1e4,
              win=(net>0).mean(),total_pct=net.sum()*100,months_pos=f"{(mon>0).sum()}/{len(mon)}",
              long_share=(g.side>0).mean(),ic=ic.mean()))
r=pd.DataFrame(rows)
pd.set_option("display.width",250)
print(r[r.cost=="taker"].round(3).to_string(index=False))
print(r[(r.cost=="maker")].round(3)[["h","q","n","net_bp","total_pct","months_pos"]].to_string(index=False))
