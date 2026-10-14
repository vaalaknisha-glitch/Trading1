exec(open("pump.py").read().split("rows = []")[0])
C = C.copy()
# baseline drift: average 12h return of all coins at random times
lr = (c.shift(-48)/c - 1)[START:]
print(f"Базовый фон: средний ход любой монеты за 12ч = {np.nanmean(lr.values)*100:+.3f}%, за 4ч = {np.nanmean((c.shift(-16)/c-1)[START:].values)*100:+.3f}%")
def run(thr, side_filter, d_fn, tp, sl, hold):
    res=[]
    for j,i,mv in events(thr):
        if mv != side_filter: continue
        g=simulate(j,i,d_fn(mv),tp,sl,hold)
        res.append((T[i],c.columns[j],g-2*((0.0007 if c.columns[j] in LIQ else 0.0012)+EXTRA)))
    return pd.DataFrame(res,columns=["t","sym","net"])
print("\nЛОНГ ПОСЛЕ ДАМПА (покупка падения):")
for thr in [0.05,0.08]:
    for tp,sl,hold in [(0.03,0.03,48),(0.05,0.03,48),(0.05,0.05,48),(0.03,0.02,16),(0.08,0.05,96)]:
        df=run(thr,-1,lambda mv:1,tp,sl,hold)
        yr=[df.net[(df.t>=Y[a])&(df.t<Y[a+1])].mean()*100 for a in range(3)]
        pc=df.groupby("sym").net.sum().sort_values()
        print(f"  дамп>={thr:.0%} TP{tp:.0%}/SL{sl:.0%}/{hold//4}ч: n={len(df)} net {df.net.mean()*100:+.2f}% win {(df.net>0).mean():.0%} "
              f"годы {yr[0]:+.2f}/{yr[1]:+.2f}/{yr[2]:+.2f} | монет в плюсе {(pc>0).sum()}/{len(pc)} | без 3 лучших {df.net[~df.sym.isin(pc.tail(3).index)].mean()*100:+.2f}%")
print("\nЛОНГ ПОСЛЕ ПАМПА (продолжение):")
for thr in [0.05,0.08]:
    for tp,sl,hold in [(0.03,0.03,48),(0.05,0.03,48),(0.08,0.05,96)]:
        df=run(thr,1,lambda mv:1,tp,sl,hold)
        yr=[df.net[(df.t>=Y[a])&(df.t<Y[a+1])].mean()*100 for a in range(3)]
        print(f"  памп>={thr:.0%} TP{tp:.0%}/SL{sl:.0%}/{hold//4}ч: n={len(df)} net {df.net.mean()*100:+.2f}% win {(df.net>0).mean():.0%} годы {yr[0]:+.2f}/{yr[1]:+.2f}/{yr[2]:+.2f}")
