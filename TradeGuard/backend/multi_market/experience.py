"""Observable PAPER counterfactuals. Future rewards never enter state features."""
import hashlib
import json
import math
from .store import dump,SlowCount

STATE_NAMES=['position_side','position_age_fraction','position_close_r','position_best_r','position_stop_distance_r','position_atr_ratio']

def new_episode(symbol,side,bid,ask,atr,now,c,features):
    d=1 if side=='LONG' else -1;entry=(ask if d==1 else bid)*(1+d*c.slippage);risk=c.initial_atr*atr
    return dict(symbol=symbol,side=side,d=d,opened=now,entry=entry,risk=risk,atr=atr,stop=entry-d*risk,
        target=entry+d*c.reward_r*risk,best=entry,last_quote=now,quality='OBSERVED_QUOTES',entry_features=features,
        config=c.model_dump(),states=0)

def close_r(p,price):
    c=p['config'];exit_price=price*(1-p['d']*c['slippage'])
    return (p['d']*(exit_price-p['entry'])-(p['entry']+exit_price)*c['fee'])/p['risk']

def vector(features,names,p,price,now,atr):
    extra=[p['d'],(now-p['opened'])/(p['config']['max_hold_hours']*3600),close_r(p,price),
        p['d']*(p['best']-p['entry'])/p['risk'],p['d']*(price-p['stop'])/p['risk'],atr/p['atr']]
    return [features.get(n) for n in names]+extra

def advance(p,price,now,atr):
    """Existing stop/target first; only then tighten the next observation's stop."""
    d=p['d'];c=p['config']
    if now-p['last_quote']>15:p['quality']='GAPPED'
    p['last_quote']=now
    reason='STOP' if d*(price-p['stop'])<=0 else 'TARGET' if d*(price-p['target'])>=0 else 'TIME' if now-p['opened']>=c['max_hold_hours']*3600 else None
    if reason:return dict(reward=close_r(p,price),reason=reason,closed=now)
    p['best']=max(p['best'],price) if d==1 else min(p['best'],price)
    if d*(price-p['entry'])>=p['risk']:
        candidate=p['best']-d*c['trail_atr']*atr
        p['stop']=max(p['stop'],candidate) if d==1 else min(p['stop'],candidate)
    return None

def explore(symbol,candle,fraction):
    # Reproducible allocation, NOT an estimated propensity or a learned parameter.
    value=int(hashlib.sha256(f'{symbol}:{int(candle)}:paper-v2'.encode()).hexdigest()[:12],16)/16**12
    return value<fraction

class Experience:
    def __init__(self,store,names,config):
        self.store=store;self.names=names;self.config=config;self.pending={};self.last_save=0
        store.db.executescript('''
        CREATE TABLE IF NOT EXISTS policy_episodes(id TEXT PRIMARY KEY,symbol TEXT,opened REAL,closed REAL,quality TEXT,body TEXT,reward REAL);
        CREATE TABLE IF NOT EXISTS policy_states(episode TEXT,t REAL,features TEXT,close_r REAL,target_r REAL,PRIMARY KEY(episode,t));
        CREATE INDEX IF NOT EXISTS policy_episode_closed ON policy_episodes(closed);
        ''');store.db.commit()
        for id,body in store.db.execute('SELECT id,body FROM policy_episodes WHERE closed IS NULL'):
            p=json.loads(body);p['quality']='GAPPED';self.pending[id]=p
    def observe(self,s,bid,ask,now,force=False):
        if not 0<=now-s['t']<=90 or s['atr']<=0:return
        if not force and int(s['t'])%1800:return
        for side in ('LONG','SHORT'):
            id=f"{s['symbol']}:{int(s['t'])}:{side}"
            if self.store.db.execute('SELECT 1 FROM policy_episodes WHERE id=?',(id,)).fetchone():
                if force and id in self.pending:
                    self.pending[id]['sampled_on_actual_entry']=True;self.checkpoint()
                continue
            p=new_episode(s['symbol'],side,bid,ask,s['atr'],now,self.config,s['features'])
            p['feature_timestamp']=s['t'];p['sampled_on_actual_entry']=force;p['last_state_candle']=s['t']
            price=bid if side=='LONG' else ask;p['entry_vector']=vector(s['features'],self.names,p,price,now,s['atr'])
            self.pending[id]=p
            with self.store.db:
                self.store.db.execute('INSERT INTO policy_episodes VALUES (?,?,?,NULL,?,?,NULL)',(id,s['symbol'],now,p['quality'],dump(p)))
                self.store.db.execute('INSERT INTO policy_states VALUES (?,?,?,?,NULL)',(id,now,dump(p['entry_vector']),close_r(p,price)))
    def tick(self,s,bid,ask,now):
        for id,p in list(self.pending.items()):
            if p['symbol']!=s['symbol']:continue
            price=bid if p['d']==1 else ask;atr=s.get('atr') or p['atr'];result=advance(p,price,now,atr)
            if result:
                p.update(result)
                with self.store.db:
                    self.store.db.execute('UPDATE policy_episodes SET closed=?,quality=?,body=?,reward=? WHERE id=?',
                        (now,p['quality'],dump(p),p['reward'],id))
                    if p['quality']=='OBSERVED_QUOTES':
                        self.store.db.execute('UPDATE policy_states SET target_r=?-close_r WHERE episode=?',(p['reward'],id))
                del self.pending[id]
            elif s.get('t',0)>p['last_state_candle'] and 0<=now-s['t']<=90:
                p['last_state_candle']=s['t'];v=vector(s['features'],self.names,p,price,now,atr)
                with self.store.db:self.store.db.execute('INSERT OR IGNORE INTO policy_states VALUES (?,?,?,?,NULL)',(id,now,dump(v),close_r(p,price)))
        if now-self.last_save>=60:self.checkpoint();self.last_save=now
    def checkpoint(self):
        with self.store.db:
            for id,p in self.pending.items():self.store.db.execute('UPDATE policy_episodes SET body=?,quality=? WHERE id=?',(dump(p),p['quality'],id))
    def status(self):
        # The full policy_episodes scan blocked the event loop for seconds on every /api/status poll.
        if not hasattr(self,'_counts'):self._counts=SlowCount(self.store,'SELECT count(*),sum(closed IS NOT NULL),sum(closed IS NOT NULL AND quality="OBSERVED_QUOTES"),sum(quality="GAPPED") FROM policy_episodes')
        rows=self._counts.get()
        return dict(total=rows[0],closed=rows[1] or 0,usable=rows[2] or 0,gapped=rows[3] or 0,pending=len(self.pending),
            type='COUNTERFACTUAL_PAPER, not actual executed orders or independent trades')
