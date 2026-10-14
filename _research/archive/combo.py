exec(open("robust2.py").read().split("OLD=[")[0])
xsm=run((tranche(lc.diff(7),.2,7)+tranche(lc.diff(14),.2,7)+tranche(lc.diff(30),.2,7))/3,"")
ts=run(sum(np.sign(lc.diff(L))*ivol for L in [14,30,60,90]),"")
bw=pd.DataFrame(0.0,index=dc.index,columns=dc.columns); bw["BTCUSDT"]=1; btc=run(bw,"")
print("corr XS vs TS:",round(xsm.net.corr(ts.net),2)," XS vs BTC:",round(xsm.net.corr(btc.net),2))
combo=xsm.copy(); combo["net"]=0.5*xsm.net+0.5*ts.net
for lab,p in [("XS mom blend",xsm),("TS trend blend",ts),("50/50",combo),("BTC",btc)]:
    s=stats(p); print(f"{lab:15s} ann {s['ann']:+.2f} Y1 {s['Y1']:+.2f} Y2 {s['Y2']:+.2f} Y3 {s['Y3']:+.2f} Sharpe {s['sharpe']:.2f} maxDD {s['maxdd']:.2f}")
eq=pd.DataFrame({"XS":(1+xsm.net).cumprod(),"TS":(1+ts.net).cumprod(),"BTC":(1+btc.net).cumprod(),"C":(1+combo.net).cumprod()}).resample("ME").last()
print(json.dumps({"x":[d.strftime("%y-%m") for d in eq.index],**{c:[round(v,3) for v in eq[c]] for c in eq}}))
