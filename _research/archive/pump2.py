exec(open("pump.py").read().split("rows = []")[0])
print("Средний ход цены ПОСЛЕ движения (в направлении движения, до комиссий), %:")
for thr in [0.03,0.05,0.08]:
    ev=events(thr)
    out={}
    for hn,hold in [("15m",1),("1h",4),("4h",16),("12h",48)]:
        p=[mv*(C[i+hold,j]/C[i,j]-1) for j,i,mv in ev if np.isfinite(C[i+hold,j])]
        pu=[mv*(C[i+hold,j]/C[i,j]-1) for j,i,mv in ev if mv>0 and np.isfinite(C[i+hold,j])]
        du=[mv*(C[i+hold,j]/C[i,j]-1) for j,i,mv in ev if mv<0 and np.isfinite(C[i+hold,j])]
        out[hn]=f"все {np.mean(p)*100:+.2f} (пампы {np.mean(pu)*100:+.2f}, дампы {np.mean(du)*100:+.2f})"
    print(f"движение >= {thr:.0%}: n={len(ev)} |", " | ".join(f"{k}: {v}" for k,v in out.items()))
# dip-buy: after pump >=5%, wait up to 4h for retrace of 1/3 of the 1h move, then go long (and mirror for dumps), TP2% SL2% 12h
for frac in [0.33,0.5]:
    res=[]
    for j,i,mv in events(0.05):
        move=abs(ret1h[i,j]); p_top=C[i,j]; target=p_top*(1-mv*move*frac)
        for k in range(i+1,i+17):
            if (mv>0 and L[k,j]<=target) or (mv<0 and H[k,j]>=target):
                C_saved=C[k,j]; C[k,j]=target          # enter at the limit price
                g=simulate(j,k,mv,0.02,0.02,48); C[k,j]=C_saved
                res.append(g-2*((0.0007 if c.columns[j] in LIQ else 0.0012)+EXTRA)+0.0012) # limit entry: no taker fee on entry side
                break
    print(f"Вход на откате {frac:.0%} от импульса по направлению импульса (лимиткой), TP2/SL2/12h: n={len(res)}, net {np.mean(res)*100:+.2f}%, win {np.mean(np.array(res)>0):.0%}")
