import sqlite3,json,statistics as st,collections
c=sqlite3.connect("file:"+__import__('os').path.expanduser("~/mnt/Trading/TradeGuard/data/multi_market/state.sqlite")+"?immutable=1",uri=True)
rows=[]
for id_,sym,body in c.execute("select id,symbol,body from trades"):
    b=json.loads(body)
    try:
        risk=abs(b['entry']-b['initial_stop'])*b['qty']
        rows.append(dict(id=id_,sym=sym,side=b['side'],pnl=b['pnl'],fees=b['fees'],risk=risk,
          atrp=b['atr']/b['entry']*100,stopatr=abs(b['entry']-b['initial_stop'])/b['atr'],
          hold=(b['closed']-b['opened'])/60,reason=b.get('reason'),mode=(b.get('decision') or {}).get('mode','?'),
          q=b.get('quality'),notional=b['entry']*b['qty'],exitpol=b.get('exit_policy_mode','LEGACY'),
          ev=(b.get('decision') or {}).get('entry_values_r',{}).get(b['side']),
          pdir=(b.get('decision') or {}).get(b['side'].lower())))
    except Exception as e: pass
print("n",len(rows))
def summ(rs,label):
    if not rs: return
    R=[r['pnl']/r['risk'] for r in rs]; G=[(r['pnl']+r['fees'])/r['risk'] for r in rs]; F=[r['fees']/r['risk'] for r in rs]
    print(f"{label:28s} n={len(rs):4d} netR={st.mean(R):+.3f} grossR={st.mean(G):+.3f} feeR={st.mean(F):.3f} win={sum(x>0 for x in R)/len(R):.0%} net$={sum(r['pnl'] for r in rs):+.1f} fees$={sum(r['fees'] for r in rs):.1f} hold_med={st.median([r['hold'] for r in rs]):.0f}m")
summ(rows,"ALL")
for key in ['mode','side','reason','q','exitpol']:
    g=collections.defaultdict(list)
    for r in rows: g[r[key]].append(r)
    for k,v in sorted(g.items(),key=lambda x:-len(x[1])): summ(v,f"{key}={k}")
print("median ATR% 5m:",st.median([r['atrp'] for r in rows]),"stop in ATR:",st.median([r['stopatr'] for r in rows]),"notional:",st.median([r['notional'] for r in rows]),"fee% of notional:",st.median([r['fees']/r['notional']*100 for r in rows]))
# hold buckets
for lo,hi in [(0,10),(10,30),(30,60),(60,120),(120,400)]:
    summ([r for r in rows if lo<=r['hold']<hi],f"hold {lo}-{hi}m")
# atr% buckets
for lo,hi in [(0,0.25),(0.25,0.4),(0.4,0.7),(0.7,5)]:
    summ([r for r in rows if lo<=r['atrp']<hi],f"ATR% {lo}-{hi}")
# model prob buckets
for lo,hi in [(0,0.45),(0.45,0.5),(0.5,0.55),(0.55,1)]:
    summ([r for r in rows if r['pdir'] is not None and lo<=r['pdir']<hi],f"p_dir {lo}-{hi}")
for lo,hi in [(-9,-0.5),(-0.5,-0.2),(-0.2,0),(0,9)]:
    summ([r for r in rows if r['ev'] is not None and lo<=r['ev']<hi],f"entryEV {lo}..{hi}")
