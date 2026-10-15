import pandas as pd,glob,os,numpy as np
EX={"NVDAUSDT","SOXLUSDT"}
syms=sorted({os.path.basename(f).split("_")[0] for f in glob.glob("csv/*_klines_15m.csv.gz")}-EX)
C={};V={}
for s in syms:
    k=pd.read_csv(f"csv/{s}_klines_15m.csv.gz",usecols=["timestamp","high","low","close","turnover"]); k.index=pd.to_datetime(k.timestamp,unit="ms",utc=True)
    C[s]=k.close; V[s]=k.turnover
    C[s+"_h"]=k.high; C[s+"_l"]=k.low
c=pd.DataFrame({s:C[s] for s in syms}).sort_index(); h=pd.DataFrame({s:C[s+"_h"] for s in syms}).reindex(c.index); l=pd.DataFrame({s:C[s+"_l"] for s in syms}).reindex(c.index)
t=pd.DataFrame(V).reindex(c.index)
c.to_pickle("c15.pkl");h.to_pickle("h15.pkl");l.to_pickle("l15.pkl");t.to_pickle("t15.pkl")
print(c.shape,c.index[0],c.index[-1])
