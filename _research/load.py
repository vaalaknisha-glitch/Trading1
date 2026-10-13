import pandas as pd,glob,numpy as np,os
def load():
    syms=sorted({os.path.basename(f).split("_")[0] for f in glob.glob("csv/*.csv.gz")})
    C={};V={};F={};O={}
    for s in syms:
        k=pd.read_csv(f"csv/{s}_klines_1h.csv.gz"); k.index=pd.to_datetime(k.timestamp,unit="ms",utc=True)
        C[s]=k.close; V[s]=k.turnover
        f=pd.read_csv(f"csv/{s}_funding.csv.gz"); f.index=pd.to_datetime(f.timestamp,unit="ms",utc=True); F[s]=f.funding_rate
        o=pd.read_csv(f"csv/{s}_oi_1h.csv.gz"); o.index=pd.to_datetime(o.timestamp,unit="ms",utc=True); O[s]=o.open_interest
    close=pd.DataFrame(C).sort_index(); turn=pd.DataFrame(V).reindex(close.index)
    oi=pd.DataFrame(O).reindex(close.index)
    # funding: settled rate per hour bucket (sum within hour), then reindex 1h
    fund=pd.DataFrame({s:F[s].groupby(F[s].index.floor("h")).sum() for s in F}).reindex(close.index).fillna(0.0)
    return close,turn,oi,fund
if __name__=="__main__":
    c,t,o,f=load()
    print(c.shape,c.index[0],c.index[-1])
    print(pd.DataFrame({"start":c.apply(lambda x:x.first_valid_index()).dt.date,"n":c.count(),"nan_inside":c.apply(lambda x:x.loc[x.first_valid_index():].isna().sum()),
      "avg_turn_M":(t.mean()/1e6).round(1),"oi_n":o.count()}).to_string())
    c.to_pickle("close.pkl");t.to_pickle("turn.pkl");o.to_pickle("oi.pkl");f.to_pickle("fund.pkl")
