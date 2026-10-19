import time
from .config import Settings
from .dynamic_exit import apply_action,trail,target_hit

class Paper:
    def __init__(self,store,config:Settings):
        self.store=store;self.config=config;self.positions=store.get('positions',{})
        self.enabled=store.get('paper_enabled',True);self.closed_cache={}
        # The restart gap is replayed on exchange 1m candles at the first quote; tick() marks it GAPPED only if that fails.
        for p in self.positions.values():p['restart_gap']=True
        self.save()
    def save(self):self.store.set('positions',self.positions);self.saved_at=time.time()
    def cached(self,key,compute):
        # Closed-trade aggregates change only when a trade closes; the status page polls them every few seconds.
        last=self.store.db.execute('SELECT max(id) FROM trades').fetchone()[0]
        hit=self.closed_cache.get(key)
        if not hit or hit[0]!=last:hit=self.closed_cache[key]=(last,compute())
        return hit[1]
    def pnl_today(self,now):
        start=now//86400*86400
        def compute():
            import json
            return sum(json.loads(r[0])['pnl'] for r in self.store.db.execute('SELECT body FROM trades WHERE closed>=?',(start,)))
        return self.cached(('today',start),compute)
    def realized_pnl(self):
        return self.cached('realized',lambda:self.store.db.execute("SELECT COALESCE(SUM(json_extract(body,'$.pnl')),0) FROM trades").fetchone()[0])
    def losing_stops_since(self,symbol,since):
        # Owner's rule: only real losing stops pause a coin. A stop moved to breakeven or trailed also ends slightly
        # negative after fees; it no longer counts. Counted: STOP exits whose stop still equals the initial stop.
        return self.store.db.execute("SELECT count(*) FROM trades WHERE symbol=? AND opened>=? AND json_extract(body,'$.reason')='STOP' AND json_extract(body,'$.pnl')<0"
            " AND abs(json_extract(body,'$.stop')-json_extract(body,'$.initial_stop'))<=abs(json_extract(body,'$.initial_stop'))*1e-6",(symbol,since)).fetchone()[0]
    def open(self,symbol,side,bid,ask,atr,now,decision):
        c=self.config
        if not self.enabled or symbol in self.positions or len(self.positions)>=c.max_positions:return False
        if not (0<bid<=ask and atr>0) or side not in ('LONG','SHORT'):return False
        if (ask-bid)/bid*10000>c.max_spread_bps:return False
        if c.paper_daily_loss_enabled and self.pnl_today(now)<=-c.daily_loss:return False
        last=self.store.get('last_entry_'+symbol,0)
        if now-last<1800:return False
        direction=1 if side=='LONG' else -1
        entry=(ask if direction==1 else bid)*(1+direction*c.slippage)
        occupied=sum(p['qty']*p['entry'] for p in self.positions.values())
        free=max(0,c.capital+self.realized_pnl()-occupied+sum(min(0,p.get('unrealized',0)) for p in self.positions.values()))
        risk_left=(max(0,c.daily_loss+self.pnl_today(now)-sum(max(0,-p.get('unrealized',0)) for p in self.positions.values()))
            if c.paper_daily_loss_enabled else c.risk_usdt)
        distance=c.initial_atr*atr;qty=min(c.max_notional/entry,free/entry,min(c.risk_usdt,risk_left)/(distance+2*entry*(c.fee+c.slippage)))
        if qty<=0:return False
        p=dict(symbol=symbol,side=side,entry=entry,qty=qty,opened=now,stop=entry-direction*distance,
            initial_stop=entry-direction*distance,target=entry+direction*c.reward_r*distance,
            best=entry,atr=atr,quality='OBSERVED_QUOTES',last_quote=now,decision=decision,unrealized=-entry*qty*c.fee)
        self.positions[symbol]=p;self.store.set('last_entry_'+symbol,now);self.save();self.store.event('PAPER_OPEN',p);return True
    def tick(self,symbol,bid,ask,now,atr=None,opposite=False,learned_close=False,exit_decision=None):
        p=self.positions.get(symbol)
        if not p or not (0<bid<=ask):return
        c=self.config;d=1 if p['side']=='LONG' else -1;price=bid if d==1 else ask
        before=(p['stop'],p.get('target'),p.get('dynamic_trail_atr'),p.get('exit_action'),p['quality'])
        if now-p.get('last_quote',now)>15:
            p['quality']='GAPPED';p['gap_reason']='Restart: unsampled path unknown' if p.get('restart_gap') else 'Quote gap: intragap stop/target unknown'
        p.pop('restart_gap',None);p['last_quote']=now
        stop=d*(price-p['stop'])<=0;target=target_hit(p,price)
        if exit_decision and exit_decision['action']=='CLOSE':learned_close=True
        reason='STOP' if stop else 'TARGET' if target else 'TIME' if now-p['opened']>=c.max_hold_hours*3600 else 'LEARNED_EXIT' if learned_close and now-p['opened']>=300 else 'MODEL_REVERSAL' if opposite and now-p['opened']>=300 else None
        if reason:
            if reason=='LEARNED_EXIT' and exit_decision:
                p['exit_decision']=exit_decision;p['exit_action']='CLOSE'
                self.store.event('PAPER_DYNAMIC_EXIT',dict(symbol=symbol,t=now,decision=exit_decision))
            return self.close(symbol,price,reason,now)
        p['best']=max(p['best'],price) if d==1 else min(p['best'],price)
        a=atr if atr and atr>0 else p['atr']
        if exit_decision and now-p['opened']>=300:
            prior=dict(stop=p['stop'],target=p.get('target'))
            apply_action(p,exit_decision['action'],price,a)
            p['exit_decision']=exit_decision
            self.store.event('PAPER_DYNAMIC_EXIT',dict(symbol=symbol,t=now,before=prior,stop=p['stop'],target=p.get('target'),decision=exit_decision))
        trail(p,price,a)
        if p.get('dynamic_trail_atr') is None and d*(price-p['entry'])>=abs(p['entry']-p['initial_stop']):
            candidate=p['best']-d*c.trail_atr*a
            p['stop']=max(p['stop'],candidate) if d==1 else min(p['stop'],candidate)
        p['unrealized']=d*(price-p['entry'])*p['qty']-(price+p['entry'])*p['qty']*c.fee
        # Saving every quote rewrote all positions into the 9 GB database each loop (most of the 3 s stalls).
        # Stop/target changes are saved at once; price-only updates at most every 10 s.
        if (p['stop'],p.get('target'),p.get('dynamic_trail_atr'),p.get('exit_action'),p['quality'])!=before or time.time()-self.saved_at>=10:self.save()
    def close(self,symbol,price,reason,now):
        p=self.positions[symbol];c=self.config;d=1 if p['side']=='LONG' else -1;p.pop('restart_gap',None)
        exit_price=price*(1-d*c.slippage);fees=(p['entry']+exit_price)*p['qty']*c.fee
        trade=dict(**p,closed=now,exit=exit_price,reason=reason,pnl=d*(exit_price-p['entry'])*p['qty']-fees,fees=fees)
        with self.store.db:self.store.db.execute('INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',
            (symbol,p['opened'],now,__import__('json').dumps(trade,ensure_ascii=False)))
        del self.positions[symbol];self.save();return trade
    def replay_gap(self,symbol,bars,now):
        """Walk exchange 1m candles [(open_time,o,h,l,c)] through a quote gap.
        Stop is checked before target inside a candle (conservative), a candle opening beyond
        the stop fills at its open, and trailing uses each candle's extreme only from the next candle.
        Returns None when the candles do not cover the gap, else the closed trade or {}."""
        p=self.positions.get(symbol)
        if not p:return None
        c=self.config;d=1 if p['side']=='LONG' else -1;start=p['last_quote'];a=p['atr']
        bars=sorted(b for b in bars if b[0]+60>start and b[0]<=now)
        if not bars or bars[0][0]>start or now-bars[-1][0]>120 or any(y[0]-x[0]!=60 for x,y in zip(bars,bars[1:])):return None
        for t,o,h,l,cl in bars:
            # The minute holding the last quote also spans the time before it (and before the stop was last raised):
            # its open/high/low are not gap prices and caused false stop/target fills. The live quotes covered that part.
            if t<start:continue
            adverse,favour=(l,h) if d==1 else (h,l);end=min(t+60,now)
            if d*(adverse-p['stop'])<=0:
                p['gap_fill']='KLINES_1M';return self.close(symbol,o if d*(o-p['stop'])<=0 else p['stop'],'STOP',end)
            if p.get('target') is not None and d*(favour-p['target'])>=0:
                p['gap_fill']='KLINES_1M';return self.close(symbol,o if d*(o-p['target'])>=0 else p['target'],'TARGET',end)
            if end-p['opened']>=c.max_hold_hours*3600:
                p['gap_fill']='KLINES_1M';return self.close(symbol,cl,'TIME',end)
            trail(p,favour,a)
            if p.get('dynamic_trail_atr') is None and d*(favour-p['entry'])>=abs(p['entry']-p['initial_stop']):
                candidate=p['best']-d*c.trail_atr*a
                p['stop']=max(p['stop'],candidate) if d==1 else min(p['stop'],candidate)
        p['last_quote']=now;p.pop('restart_gap',None);p['gaps_replayed']=p.get('gaps_replayed',0)+1;self.save();return {}
    def status(self,now):
        trades=self.cached('last100',self.store.trades);total=self.cached('count',lambda:self.store.db.execute('SELECT count(*) FROM trades').fetchone()[0])
        return dict(enabled=self.enabled,positions=list(self.positions.values()),trades=trades,closed_count=total,
                    daily_loss_limit=self.config.daily_loss if self.config.paper_daily_loss_enabled else None,
                    daily_pnl=self.pnl_today(now),realized_pnl=self.realized_pnl(),
                    equity=self.config.capital+self.realized_pnl()+sum(p.get('unrealized',0) for p in self.positions.values()),
                    mode='PAPER — simulated quotes, no exchange orders')
