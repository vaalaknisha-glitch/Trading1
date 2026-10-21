import sys,json,csv,numpy as np
sys.path.insert(0,'/home/claude/trading/TradeGuard')
from backend.multi_market.config import Settings
from backend.multi_market.sequential_exit import MarketPath,episode,IncompletePath,UnsupportedDecision
from backend.multi_market.sequential_exit_training import RulePolicy,CLIP_R
R='/mnt/user-data/uploads/Trading/TradeGuard/data/multi_market/sequential_exit_cycles/1792576800_498dbdc4fb1a/'
meta=json.load(open(R+'manifest.json'));c=Settings(**json.load(open(R+'settings.json')))
rows=list(csv.DictReader(open('/mnt/user-data/uploads/Trading/_research/exit_vs_rule_2026-10-21/audit_1792576800_498dbdc4fb1a.csv')))
out=[];markets={}
for r in rows:
    s=r['symbol']
    if s not in markets:
        with np.load(R+f'features/{s}.npz') as f:markets[s]=MarketPath(f['minutes'],f['times'],f['x'],meta['names'])
    m=markets[s];i=int(np.searchsorted(m.times,float(r['opened'])));assert m.times[i]==float(r['opened'])
    try:rule=episode(m,i,r['side'],c,RulePolicy(),symbol=s)['reward']
    except (IncompletePath,UnsupportedDecision) as e:rule=None
    out.append((float(r['opened']),float(r['teacher']),float(r['candidate']),rule,s))
ok=[o for o in out if o[3] is not None];print(len(out),len(ok))
g=np.array([o[0] for o in ok]);cl=lambda v:np.clip(np.array(v),-CLIP_R,CLIP_R)
t,cnd,rl=cl([o[1] for o in ok]),cl([o[2] for o in ok]),cl([o[3] for o in ok])
def se(d):
    m=np.array([d[g==x].mean() for x in np.unique(g)]);return m.std(ddof=1)/np.sqrt(len(m))
print('groups',len(np.unique(g)),'days',len({int(x//86400) for x in g}))
print('mean R: active(498dbdc) %.4f  candidate %.4f  rule %.4f'%(t.mean(),cnd.mean(),rl.mean()))
for n,d in [('active-rule',t-rl),('cand-rule',cnd-rl),('cand-active',cnd-t)]:print(n,'%.4f se %.4f'%(d.mean(),se(d)))
print('raw min',min(o[1] for o in ok),min(o[3] for o in ok))
json.dump(dict(rows=[list(o) for o in out]),open('rules_1792576800.json','w'))
