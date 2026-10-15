"""Forward-observed exit counterfactuals from actual PAPER/REAL position states.

These labels are simulated continuations, never claimed to be real exchange fills.
"""
import copy
import json
import math
from .store import dump,SlowCount
from .experience import close_r
from .dynamic_exit import ACTIONS,apply_action,trail,target_hit
from .exit_learning import state_vector


class ExitExperience:
    def __init__(self,store):
        self.store=store;self.pending={};self.last_save=0
        store.db.execute('''CREATE TABLE IF NOT EXISTS exit_observations(
            id TEXT PRIMARY KEY, opened REAL, closed REAL, quality TEXT, body TEXT)''')
        # Missing quotes during restart cannot be reconstructed as observed flow.
        store.db.execute("UPDATE exit_observations SET quality='GAPPED' WHERE closed IS NULL")
        store.db.commit()

    def symbols(self):return list({p['symbol'] for p in self.pending.values()})

    def observe(self,s,position,bid,ask,now,names,config,origin='PAPER'):
        t=s.get('t',0)
        if not (0<=now-t<=90 and now-position['opened']>=300):return
        if position.get('quality')!='OBSERVED_QUOTES' or now-position['last_quote']>15:return
        # Fixed 15-minute sampling per position; no selection by profit or action.
        key=f"{origin}:{position['symbol']}:{position['opened']}:{int(t//900)}"
        if self.store.db.execute('SELECT 1 FROM exit_observations WHERE id=?',(key,)).fetchone():return
        d=1 if position['side']=='LONG' else -1;price=bid if d==1 else ask;atr=s.get('atr',0)
        if not (0<bid<=ask and math.isfinite(atr) and atr>0):return
        p=copy.deepcopy(position)
        p.update(d=d,risk=abs(p['entry']-p['initial_stop']),config=config.model_dump())
        if p['risk']<=0 or d*(price-p['stop'])<=0 or target_hit(p,price):return
        if now-p['opened']>=config.max_hold_hours*3600:return
        branches={}
        for action in ACTIONS[:-1]:
            branch=copy.deepcopy(p);apply_action(branch,action,price,atr);branches[action]=branch
        record=dict(symbol=s['symbol'],origin=origin,opened=p['opened'],t=now,feature_t=t,
            names=names,x=state_vector(s['features'],names,p,price,now,atr),
            immediate=close_r(p,price),branches=branches,outcomes={},last_quote=now,
            contract={k:config.model_dump()[k] for k in ('initial_atr','trail_atr','reward_r','max_hold_hours','fee','slippage')},
            fidelity='OBSERVED_QUOTE_COUNTERFACTUAL; modeled costs, not actual exchange PnL')
        with self.store.db:self.store.db.execute('INSERT INTO exit_observations VALUES (?,?,NULL,?,?)',
            (key,p['opened'],'OBSERVED_QUOTES',dump(record)))
        self.pending[key]=record

    def tick(self,s,bid,ask,now):
        for key,r in list(self.pending.items()):
            if r['symbol']!=s['symbol']:continue
            atr=s.get('atr')
            valid=0<bid<=ask and atr is not None and math.isfinite(atr) and atr>0 and 0<=now-s.get('t',0)<=600
            if now-r['last_quote']>15 or not valid:
                with self.store.db:self.store.db.execute("UPDATE exit_observations SET quality='GAPPED' WHERE id=?",(key,))
                del self.pending[key];continue
            r['last_quote']=now
            for action,p in list(r['branches'].items()):
                price=bid if p['d']==1 else ask
                if p['d']*(price-p['stop'])<=0 or target_hit(p,price) or now-p['opened']>=p['config']['max_hold_hours']*3600:
                    r['outcomes'][action]=close_r(p,price)-r['immediate'];del r['branches'][action]
                    continue
                trail(p,price,atr)
                if p.get('dynamic_trail_atr') is None and p['d']*(price-p['entry'])>=p['risk']:
                    candidate=p['best']-p['d']*p['config']['trail_atr']*atr
                    p['stop']=max(p['stop'],candidate) if p['d']==1 else min(p['stop'],candidate)
            if not r['branches']:
                with self.store.db:self.store.db.execute('UPDATE exit_observations SET closed=?,body=? WHERE id=?',(now,dump(r),key))
                del self.pending[key]
        if now-self.last_save>=15:self.checkpoint();self.last_save=now

    def checkpoint(self):
        with self.store.db:
            for key,r in self.pending.items():self.store.db.execute('UPDATE exit_observations SET body=? WHERE id=?',(dump(r),key))

    def status(self):
        if not hasattr(self,'_counts'):self._counts=SlowCount(self.store,"SELECT count(*),sum(closed IS NOT NULL AND quality='OBSERVED_QUOTES'),sum(quality='GAPPED') FROM exit_observations")
        total,usable,gapped=self._counts.get()
        return dict(total=total,usable=usable or 0,gapped=gapped or 0,pending=len(self.pending),
            automatic=True,minimum_new_states=400,minimum_new_time_groups=40,
            type='Modeled exit continuations from PAPER/REAL states, not independent executed trades')

def arrays(store,names,contract,after=0):
    rows=[]
    for opened,closed,body in store.db.execute("SELECT opened,closed,body FROM exit_observations WHERE closed IS NOT NULL AND quality='OBSERVED_QUOTES' AND opened>? ORDER BY opened,id",(after,)):
        r=json.loads(body)
        if r['names']!=names or r['contract']!=contract:continue
        if any(a not in r['outcomes'] for a in ACTIONS[:-1]):continue
        rows.append((r['x'],[r['outcomes'][a] for a in ACTIONS[:-1]],opened,closed))
    import numpy as np
    if not rows:return None
    return dict(x=np.asarray([r[0] for r in rows],dtype=np.float32),y=np.asarray([r[1] for r in rows]),
        opened=np.asarray([r[2] for r in rows]),end=np.asarray([r[3] for r in rows]))
