"""Paired virtual exit observations, not a second funded trading account.

Clone the exact new PAPER fill/quantity; never manufacture missed historical fills.
Rejected candidates are explicitly allowed here only, never silently promoted.
"""
import copy
import json
from .paper import Paper
from .store import Store
from .exit_learning import DIRECTORY

class ExitComparison:
    def __init__(self,config,folder=None):
        folder=folder or DIRECTORY;folder.mkdir(parents=True,exist_ok=True)
        self.config=config
        self.baseline=Paper(Store(folder/'baseline.sqlite'),config)
        self.dynamic=Paper(Store(folder/'experimental.sqlite'),config)
        self.closed=[{},{}];self.last_id=[0,0]

    def observe_entry(self,position):
        key=f"{position['symbol']}:{position['opened']:.6f}"
        for paper in (self.baseline,self.dynamic):
            if key in paper.positions or paper.store.get('paired_'+key):continue
            p=copy.deepcopy(position);p['pair_id']=key;p['comparison']='PAIRED_COUNTERFACTUAL_NOT_ACCOUNT'
            paper.positions[key]=p;paper.store.set('paired_'+key,True);paper.save()

    def symbols(self):
        return list({p['symbol'] for paper in (self.baseline,self.dynamic) for p in paper.positions.values()})

    def tick(self,s,bid,ask,now,policy):
        for paper in (self.baseline,self.dynamic):
            for key,p in list(paper.positions.items()):
                if p['symbol']!=s['symbol']:continue
                decision=None
                if paper is self.dynamic and now-p['opened']>=300 and s.get('t',0)>p.get('last_exit_candle',0) and 0<=now-s.get('t',0)<=90:
                    d=1 if p['side']=='LONG' else -1
                    state={**p,'d':d,'risk':abs(p['entry']-p['initial_stop']),'config':self.config.model_dump()}
                    # Mark a gap before inference, not only after making the decision.
                    if now-p['last_quote']>15:state['quality']='GAPPED'
                    decision=policy.decide(s['features'],state,bid if d==1 else ask,now,s['atr'],research=True)
                    p['last_exit_candle']=s['t']
                paper.tick(key,bid,ask,now,s.get('atr'),exit_decision=decision)

    def status(self,now):
        completed=[];maps=self.closed
        for i,paper in enumerate((self.baseline,self.dynamic)):  # read only trades closed since the last poll
            for id,body in paper.store.db.execute('SELECT id,body FROM trades WHERE id>? ORDER BY id',(self.last_id[i],)):
                if (p:=json.loads(body)).get('pair_id'):maps[i][p['pair_id']]=p
                self.last_id[i]=id
        for key in sorted(maps[0].keys()&maps[1].keys()):
            a,b=maps[0][key],maps[1][key]
            completed.append(dict(pair_id=key,symbol=a['symbol'],baseline_pnl=a['pnl'],dynamic_pnl=b['pnl'],
                difference=b['pnl']-a['pnl'],quality='OBSERVED_QUOTES' if a['quality']==b['quality']=='OBSERVED_QUOTES' else 'GAPPED'))
        usable=[p for p in completed if p['quality']=='OBSERVED_QUOTES']
        return dict(mode='EXPERIMENTAL_PAIRED_COUNTERFACTUALS',note='Same fills/quantity; not an independently funded portfolio; rejected candidate remains experimental',
            completed_pairs=len(completed),usable_pairs=len(usable),gapped_pairs=len(completed)-len(usable),
            baseline_net=sum(p['baseline_pnl'] for p in usable),dynamic_net=sum(p['dynamic_pnl'] for p in usable),
            difference=sum(p['difference'] for p in usable),pairs=completed[-100:],
            baseline=self.baseline.status(now),dynamic=self.dynamic.status(now))

    def close(self):
        for paper in (self.baseline,self.dynamic):paper.save();paper.store.db.close()
