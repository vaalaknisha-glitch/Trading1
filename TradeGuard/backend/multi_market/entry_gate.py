"""Fresh, entry-only economic promotion check; no trading-threshold search.

Rewards already include the frozen cost assumptions. They describe baseline
continuations, NOT sequential-exit portfolio PnL. Time-block bounds are diagnostics.
"""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .store import dump

VERSION = 'ENTRY_NET_R_GATE_V1'
CONTRACT = ('initial_atr','trail_atr','reward_r','max_hold_hours','fee','slippage')
RULES = dict(min_opportunities=100,min_selected=30,min_time_blocks=8,
             block_hours_at_least=6,bootstrap_repeats=1000,seed=42019,
             one_sided_lower_quantile=.05,entry_value_threshold=0.)


def initialize(store, old, now):
    state = store.get('entry_gate_state')
    fingerprint = hashlib.sha256(dump(RULES).encode()).hexdigest()
    if state:
        if state['version'] != VERSION or state['rules_sha256'] != fingerprint:
            raise ValueError('Entry gate contract changed; explicit new audit required')
        return state
    meta = old.get('meta',{})
    dates = [meta.get('last_attempt_at') or 0, meta.get('created') or 0]
    dates += [v for v in meta.get('head_promoted_at',{}).values() if v is not None]
    # Old artifacts lack a reliable evaluation watermark. Starting now is conservative.
    after = max([float(now)] + [float(v) for v in dates])
    state = dict(version=VERSION,rules_sha256=fingerprint,initialized_at=now,after=after)
    store.set('entry_gate_state',state)
    return state


@dataclass
class Audit:
    x: np.ndarray
    rewards: np.ndarray
    signal_times: np.ndarray
    keys: list
    asof: float
    block_seconds: float
    excluded: dict
    outcome_contract: str = 'FIXED_BASELINE_CONTINUATION_NET_R'

    def support(self):
        blocks = np.unique((self.signal_times//self.block_seconds).astype(np.int64))
        ready = len(self.keys)>=RULES['min_opportunities'] and len(blocks)>=RULES['min_time_blocks']
        return dict(ready=ready,opportunities=len(self.keys),time_blocks=len(blocks),
                    required_opportunities=RULES['min_opportunities'],required_time_blocks=RULES['min_time_blocks'],
                    asof=self.asof,block_seconds=self.block_seconds,excluded=self.excluded,
                    first_signal=float(self.signal_times.min()) if len(self.keys) else None,
                    last_signal=float(self.signal_times.max()) if len(self.keys) else None)


def prepare(store, settings, names, after, asof):
    width=len(names)
    expected={k:settings.model_dump()[k] for k in CONTRACT}
    horizon=settings.max_hold_hours*3600
    pairs={};excluded={}
    def skip(reason):excluded[reason]=excluded.get(reason,0)+1
    for symbol,opened,closed,quality,raw,reward in store.db.execute(
            'SELECT symbol,opened,closed,quality,body,reward FROM policy_episodes WHERE opened>? ORDER BY opened,id',(after,)):
        p=json.loads(raw);t=p.get('feature_timestamp');side=p.get('side')
        if t is None or t<=after or t%1800 or not 0<=opened-t<=90:
            skip('not_fresh_scheduled_observation');continue
        if quality!='OBSERVED_QUOTES' or closed is None or closed>asof or opened+horizon>asof:
            skip('gapped_or_unmatured');continue
        if any(p.get('config',{}).get(k)!=v for k,v in expected.items()):
            skip('different_outcome_contract');continue
        if side not in ('LONG','SHORT') or reward is None or not np.isfinite(reward):
            skip('missing_outcome');continue
        vector=p.get('entry_vector',[])
        if len(vector)!=width or np.isinf(np.asarray(vector,dtype=float)).any():
            skip('feature_schema');continue
        key=(symbol,float(t));group=pairs.setdefault(key,{})
        if side in group:group['duplicate']=True
        group[side]=(vector,float(reward))
    keys=[];xs=[];ys=[];times=[]
    for key,pair in sorted(pairs.items(),key=lambda item:(item[0][1],item[0][0])):
        if set(pair)!= {'LONG','SHORT'}:
            skip('incomplete_or_duplicate_pair');continue
        keys.append(key);times.append(key[1])
        xs.extend([pair[s][0] for s in ('LONG','SHORT')])
        ys.append([pair[s][1] for s in ('LONG','SHORT')])
    return Audit(np.asarray(xs,dtype=float).reshape(-1,width),np.asarray(ys,dtype=float).reshape(-1,2),
                 np.asarray(times,dtype=float),keys,float(asof),max(RULES['block_hours_at_least']*3600.,horizon),excluded)


def evaluate(candidate, incumbent, audit):
    support=audit.support()
    if not support['ready']:
        return dict(version=VERSION,passed=False,state='COLLECTING_FRESH_AUDIT',support=support,reasons=['INSUFFICIENT_FRESH_SUPPORT'])
    with threadpool_limits(limits=2):
        pred=np.asarray(candidate.predict(audit.x),dtype=float).reshape(-1,2)
        old=np.asarray(incumbent.predict(audit.x),dtype=float).reshape(-1,2) if incumbent is not None else np.zeros_like(pred)
    if not np.isfinite(pred).all() or not np.isfinite(old).all():
        return dict(version=VERSION,passed=False,state='REJECTED',support=support,reasons=['NONFINITE_PREDICTION'])

    def policy(values):
        side=values.argmax(axis=1) # LONG wins exact ties, as in the service.
        selected=values[np.arange(len(values)),side]>RULES['entry_value_threshold']
        returns=np.where(selected,audit.rewards[np.arange(len(values)),side],0.)
        return side,selected,returns

    side,take,returns=policy(pred)
    _,old_take,old_returns=policy(old)
    blocks,inverse=np.unique((audit.signal_times//audit.block_seconds).astype(np.int64),return_inverse=True)
    n=len(blocks)
    counts=np.bincount(inverse,minlength=n)
    chosen=np.bincount(inverse,weights=take,minlength=n)
    sums=np.bincount(inverse,weights=returns,minlength=n)
    delta_sums=np.bincount(inverse,weights=returns-old_returns,minlength=n)
    rng=np.random.default_rng(RULES['seed'])
    draws=rng.integers(0,n,size=(RULES['bootstrap_repeats'],n))
    den=chosen[draws].sum(axis=1);valid=den>0
    selected_bounds=sums[draws].sum(axis=1)[valid]/den[valid]
    delta_bounds=delta_sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    lower_selected=float(np.quantile(selected_bounds,RULES['one_sided_lower_quantile'])) if len(selected_bounds) else None
    lower_delta=float(np.quantile(delta_bounds,RULES['one_sided_lower_quantile']))
    selected_mean=float(returns[take].mean()) if take.any() else None
    halves=[]
    for block_ids in np.array_split(np.arange(n),2):
        mask=np.isin(inverse,block_ids)&take
        halves.append(float(returns[mask].mean()) if mask.any() else None)
    reasons=[]
    if int(take.sum())<RULES['min_selected']:reasons.append('TOO_FEW_SELECTED_ENTRIES')
    if int((chosen>0).sum())<RULES['min_time_blocks']:reasons.append('TOO_FEW_SELECTED_TIME_BLOCKS')
    if selected_mean is None or selected_mean<=0:reasons.append('NONPOSITIVE_SELECTED_NET_R')
    if lower_selected is None or lower_selected<=0:reasons.append('POSITIVE_NET_R_NOT_SUPPORTED')
    if float((returns-old_returns).mean())<=0:reasons.append('NO_IMPROVEMENT_OVER_INCUMBENT')
    if lower_delta<=0:reasons.append('IMPROVEMENT_NOT_SUPPORTED')
    if any(v is None or v<=0 for v in halves):reasons.append('NOT_POSITIVE_IN_BOTH_TIME_HALVES')
    return dict(version=VERSION,passed=not reasons,state='PASSED' if not reasons else 'REJECTED',support=support,
                rules=RULES,reasons=reasons,selected_entries=int(take.sum()),selected_time_blocks=int((chosen>0).sum()),
                selected_mean_net_r=selected_mean,mean_r_per_opportunity=float(returns.mean()),
                incumbent_selected_entries=int(old_take.sum()),incumbent_mean_r_per_opportunity=float(old_returns.mean()),
                paired_improvement_r_per_opportunity=float((returns-old_returns).mean()),
                selected_net_r_lower_bound=lower_selected,paired_improvement_lower_bound=lower_delta,
                time_halves_selected_mean_r=halves,
                by_side={s:dict(selected=int((take&(side==i)).sum()),mean_net_r=float(returns[take&(side==i)].mean())
                               if (take&(side==i)).any() else None) for i,s in enumerate(('LONG','SHORT'))},
                outcome_contract=audit.outcome_contract,
                limitation='Time-block bootstrap is approximate; overlapping opportunities are not a portfolio or proof of dynamic-exit profitability')


def consume(store,state,audit,attempt):
    # Consume the whole observed audit, including rejected candidates. Never retry it.
    updated={**state,'after':max(state['after'],audit.asof),'last_evaluated_at':audit.asof}
    # Audit decision and watermark survive together even if later hold training fails.
    with store.db:
        store.db.executemany('INSERT OR REPLACE INTO kv(k,v) VALUES (?,?)',
            [('entry_gate_state',dump(updated)),('entry_gate_last_attempt',dump(attempt))])
        store.db.execute('INSERT INTO events(t,kind,body) VALUES (?,?,?)',
                         (audit.asof,'ENTRY_MODEL_AUDIT',dump(attempt)))
