"""Isolated research application: public data, causal predictions, simulated execution."""
import asyncio
import json
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path
import httpx
import joblib
from fastapi import FastAPI,Request,HTTPException,Query
from fastapi.responses import HTMLResponse,JSONResponse
from .config import HOME,PORT,Settings
from .store import Store,SlowCount,clean,dump
from .paper import Paper
from .feeds import Feeds,book_metrics
from .analytics import analyze
from .learning import MODEL,probabilities
from .runtime import TRAIN_THREADS,ANALYSIS_WORKERS,WORKER_THREADS,initialize_worker
from .experience import Experience,new_episode,explore
from .action_learning import Policy,MODEL as ACTION_MODEL
from .exit_learning import ExitPolicy
from .exit_experience import ExitExperience
from .exit_comparison import ExitComparison
from .paper_exit_router import PaperExitRouter
from .binance_live import Live,LiveError
from . import keystore

def background_count(store,sql):
    # SlowCount counted the GB-scale samples table once on the event loop at the first status poll. store.py is
    # fingerprinted by the frozen exit-training protocol, so it stays as is: the first count runs in a thread too.
    import sqlite3,threading
    counter=SlowCount(store,sql);counter.rows=(None,None)
    def run():
        db=sqlite3.connect(store.path,check_same_thread=False)
        try:counter.rows=db.execute(sql).fetchone()
        except sqlite3.Error:pass
        finally:db.close()
        counter.refresh()
    threading.Thread(target=run,daemon=True,name='slow-count').start()
    return counter

class Service:
    def __init__(self):
        self.store=Store();self.settings=Settings(**self.store.get('settings',{}));self.paper=Paper(self.store,self.settings)
        self.feed=Feeds(self.store);self.markets={};self.ranking=[];self.state='STARTING';self.error=None
        self.model=None;self.model_stamp=0.;self.started=time.time();self.news=dict(quality='INITIALIZING',items=[])
        self.last_news=0;self.next_scan=0;self.training_process=None;self.loops={};self.last_execution_tick=None
        self.pool=ProcessPoolExecutor(max_workers=ANALYSIS_WORKERS,initializer=initialize_worker)
        self.compute_limit=asyncio.Semaphore(ANALYSIS_WORKERS)
        self.analysis_seconds={}
        self.policy=Policy();self.exit_policy=ExitPolicy();self.experience=None;self.action_process=None;self.last_action_attempt=0
        self.exit_comparison=ExitComparison(self.settings)
        self.exit_experience=ExitExperience(self.store);self.exit_process=None;self.last_exit_attempt=0
        self.live=Live(self.settings);self.real_signals=asyncio.Queue(maxsize=16)
        self.paper_exit_policy=PaperExitRouter(self.exit_policy,self.settings)
        from collections import deque
        self.loop_lags=deque(maxlen=500);self.loop_seconds=None;self.gap_log=deque(maxlen=20)
    def load_model(self):
        if MODEL.exists() and MODEL.stat().st_mtime!=self.model_stamp:
            self.model=joblib.load(MODEL);self.model_stamp=MODEL.stat().st_mtime
        self.policy.load()
        self.exit_policy.load()
        if self.paper_exit_policy.load(self.paper.positions):self.paper.save()
        if self.model and self.experience is None:self.experience=Experience(self.store,self.model['names'],self.settings)
    async def headlines(self):
        import xml.etree.ElementTree as ET
        from email.utils import parsedate_to_datetime
        try:
            async with httpx.AsyncClient(timeout=15,trust_env=False) as client:
                response=await client.get('https://cointelegraph.com/rss');response.raise_for_status()
            root=ET.fromstring(response.content);items=[]
            for item in root.findall('.//item')[:20]:
                stamp=item.findtext('pubDate')
                items.append(dict(title=item.findtext('title'),url=item.findtext('link'),published=parsedate_to_datetime(stamp).timestamp() if stamp else None))
            self.news=dict(quality='PARTIAL',source='Cointelegraph RSS',observed_at=self.feed.now(),items=items,
                note='Headlines only; no verified sentiment, no historical training, not used as an entry signal')
        except Exception as exc:self.news=dict(quality='UNAVAILABLE',error=type(exc).__name__,items=[])
    async def scan(self):
        await self.feed.clock();self.ranking=await self.feed.universe()
        picked=[r['symbol'] for r in self.ranking if r['turnover']>=self.settings.min_turnover][:self.settings.watch_count]
        pending=[r[0] for r in self.store.db.execute('SELECT DISTINCT symbol FROM samples WHERE outcome IS NULL AND t>?',(self.feed.now()-3600,))]
        learning_symbols=[p['symbol'] for p in self.experience.pending.values()] if self.experience else []
        real_symbol=[self.live.state['position']['symbol']] if self.live.state.get('position') else []
        symbols=list(dict.fromkeys(picked+list(self.paper.positions)+pending+learning_symbols+self.exit_comparison.symbols()+real_symbol+self.exit_experience.symbols()))
        await self.feed.subscribe(symbols)
        for s in list(self.markets):
            if s not in symbols:del self.markets[s]
        for s in symbols:self.markets.setdefault(s,dict(symbol=s,state='INITIALIZING'))
        self.next_scan=self.feed.now()+900
    async def candles(self):
        while True:
            try:
                if self.feed.now()>=self.next_scan:await self.scan()
                self.load_model()
                await asyncio.gather(*(self.calculate(symbol) for symbol in list(self.markets)))
                self.state='RUNNING';self.error=None
            except Exception as exc:self.state='DEGRADED';self.error=type(exc).__name__+': '+str(exc)[:140]
            await asyncio.sleep(15)
    async def calculate(self,symbol):
        async with self.compute_limit:
            now=self.feed.now();old=self.markets[symbol]
            if old.get('t',0)>=int(now//300)*300:return
            old['state']='UPDATING'
            try:
                minutes=await self.feed.history(symbol);started=time.perf_counter();pool=self.pool
                try:snapshot=await asyncio.get_running_loop().run_in_executor(pool,analyze,symbol,minutes)
                except BrokenProcessPool as exc:
                    self.rebuild_pool(pool,exc)
                    if self.pool is pool:raise
                    snapshot=await asyncio.get_running_loop().run_in_executor(self.pool,analyze,symbol,minutes)
                self.analysis_seconds[symbol]=round(time.perf_counter()-started,3)
                snapshot.update({k:old[k] for k in ('book','derivatives') if k in old})
                snapshot['state']='LIVE' if self.feed.now()-snapshot['t']<600 else 'STALE'
                self.markets[symbol]=snapshot
                self.store.resolve(symbol,minutes);self.predict(snapshot)
            except Exception as exc:
                old['state']='ERROR';old['error']=type(exc).__name__+': '+str(exc)[:140]
    def predict(self,s):
        now=self.feed.now();fresh=0<=now-s['t']<=90
        # Historical backfill prepares indicators but must not create retroactive orders.
        if self.model:
            x=[[s['features'].get(n,float('nan')) for n in self.model['names']]]
            p=probabilities(self.model,x)[0]
            s['prediction']=dict(short=float(p[0]),long=float(p[1]),neutral=float(p[2]),
                target='First ±1 ATR within 30m, NOT probability of profitable trade',model_created=self.model['meta']['created'],
                transfer=s['symbol'] not in self.model['meta']['origin'])
        s['reason']='Ожидаем следующую закрытую свечу' if not fresh else 'Ожидаем пригодную котировку / оценку модели'
        if fresh:
            self.store.sample(s['symbol'],s['t'],s['price'],s['atr'],s['features'])
            self.store.decision(s['symbol'],s['t'],dict(prediction=s.get('prediction'),context=dict(
                observed_at=now,
                derivatives=s.get('derivatives'),flow=self.feed.flow_status(s['symbol']),book=s.get('book'),
                patterns=s['patterns'],news_quality=self.news['quality'],btc=self.markets.get('BTCUSDT',{}).get('prediction'))))
            s['entry_pending']=True
    async def context(self):
        while True:
            try:
                await self.context_round();self.loop_ok('context')
            except Exception as exc:self.loop_failed('context',exc)
            # Depth(limit=1000) costs 20 weight: keep the order-book refresh near <=1200 weight/min
            # whatever the number of watched markets (Binance IP limit is 2400/min, shared with other bots).
            await asyncio.sleep(max(15,len(self.markets)*0.7))
    async def context_round(self):
        for symbol in list(self.markets):
            try:
                book=book_metrics(await self.feed.get('/fapi/v1/depth',symbol=symbol,limit=1000));book['observed_at']=self.feed.now()
                if symbol in self.markets:self.markets[symbol]['book']=book
                old=self.markets.get(symbol,{}).get('derivatives',{})
                if self.feed.now()-old.get('observed_at',0)>300:
                    value=await self.feed.derivatives(symbol)
                    if symbol in self.markets:self.markets[symbol]['derivatives']=value
            except Exception as exc:
                if symbol in self.markets:self.markets[symbol]['book']=dict(quality='UNAVAILABLE',error=type(exc).__name__)
        # News fetching is disabled: not part of the user-facing trading workspace.
        # Persist aggregate continuity checkpoint; restart explicitly marks the gap.
        self.store.set('flow', {s:{k:v for k,v in f.items() if k!='trades'} for s,f in self.feed.flow.items()})
    async def execution(self):
        while True:
            # One market's exception used to end this task for good while /api/status still said RUNNING:
            # no stops, targets or time exits were managed. Now it is logged, shown as DEGRADED and the loop goes on.
            now=self.feed.now();loop_started=time.perf_counter();failed=False
            for symbol,s in list(self.markets.items()):
                try:
                    q=self.feed.quotes.get(symbol);p=s.get('prediction')
                    if not q or now-q['received']>10 or not -2<=now-q['t']<=10:continue
                    gapped=self.paper.positions.get(symbol)
                    if gapped and now-gapped.get('last_quote',now)>15:
                        await self.replay_quote_gap(symbol,gapped);now=self.feed.now();q=self.feed.quotes.get(symbol)
                        if not q or now-q['received']>10:continue
                    if hasattr(self,'exit_experience'):
                        self.exit_experience.tick(s,q['bid'],q['ask'],now)
                        if self.exit_policy.bundle:
                            candidates=[('PAPER',self.paper.positions.get(symbol)),('REAL',self.live.state.get('position'))]
                            for origin,position in candidates:
                                if position and position['symbol']==symbol and not (origin=='PAPER' and self.paper_exit_policy.enabled):
                                    self.exit_experience.observe(s,position,q['bid'],q['ask'],now,self.exit_policy.bundle['names'],self.settings,origin)
                    if self.experience:self.experience.tick(s,q['bid'],q['ask'],now)
                    if hasattr(self,'exit_comparison'):self.exit_comparison.tick(s,q['bid'],q['ask'],now,self.exit_policy)
                    learned_close=False;exit_decision=None
                    position=self.paper.positions.get(symbol)
                    if position and s.get('t',0)>position.get('last_policy_candle',0) and 0<=now-s.get('t',0)<=90:
                        d=1 if position['side']=='LONG' else -1;price=q['bid'] if d==1 else q['ask']
                        # GAPPED marks the trade record only (as for real trades since 19.10): the quote checked above is fresh,
                        # so the exit model decides on the present state. One gap used to switch AI exits off for the rest of the trade.
                        state={**position,'quality':'OBSERVED_QUOTES','d':d,'risk':abs(position['entry']-position['initial_stop']),'config':self.settings.model_dump()}
                        sequential=position.get('exit_policy_mode') in ('SEQUENTIAL_PAPER','RULE')  # RULE: no hold-classifier closes either
                        advantage=None if sequential else self.policy.predict('hold',s['features'],state,price,now,s['atr'])
                        if hasattr(self,'exit_policy') and now-position['opened']>=300:
                            exit_decision=self.paper_exit_decide(symbol,s,state,price,now)
                        position['last_policy_candle']=s['t'];position['hold_advantage_r']=advantage
                        learned_close=advantage is not None and advantage < -self.settings.exit_advantage_margin_r
                        if exit_decision:learned_close=exit_decision['action']=='CLOSE'
                        self.store.event('PAPER_HOLD_DECISION',dict(symbol=symbol,t=now,advantage_r=advantage,
                            action='CLOSE' if learned_close else 'HOLD',model_created=self.policy.bundle['meta']['created'] if self.policy.bundle else None))
                    self.paper.tick(symbol,q['bid'],q['ask'],now,s.get('atr'),learned_close=learned_close,exit_decision=exit_decision)
                    if not s.get('entry_pending'):continue
                    s['entry_pending']=False
                    if not p or now-s['t']>90 or s['feature_missing']>20:
                        s['reason']='Нет свежего полного расчёта';continue
                    if self.experience:self.experience.observe(s,q['bid'],q['ask'],now)
                    side='LONG' if p['long']>=p['short'] else 'SHORT';values={}
                    for direction in ('LONG','SHORT'):
                        episode=new_episode(symbol,direction,q['bid'],q['ask'],s['atr'],now,self.settings,s['features'])
                        values[direction]=self.policy.predict('entry',s['features'],episode,q['bid'] if direction=='LONG' else q['ask'],now,s['atr'])
                    exploratory=values['LONG'] is None or explore(symbol,s['t'],self.settings.exploration_fraction)
                    mode='EXPLORATION' if exploratory else 'LEARNED_ENTRY'
                    if not exploratory:side=max(values,key=values.get)
                    decision=dict(**p,mode=mode,entry_values_r=values,model_created_action=self.policy.bundle['meta']['created'] if self.policy.bundle else None)
                    s['action_values']=values;s['entry_mode']=mode
                    self.store.event('PAPER_ENTRY_DECISION',dict(symbol=symbol,t=now,side=side,decision=decision))
                    if exploratory and p[side.lower()]<self.settings.entry_probability:
                        s['reason']=f'Исследование: оценка ниже {self.settings.entry_probability:.0%}';continue
                    if not exploratory and values[side]<=0:s['reason']='Модель входа: ожидаемый результат после затрат ≤0R';continue
                    if s['atr']/s['price']<2*(self.settings.fee+self.settings.slippage):
                        s['reason']='ATR меньше моделируемых издержек';continue
                    stop_pct=self.settings.initial_atr*s['atr']/s['price']
                    if stop_pct>self.settings.max_stop_pct:
                        s['reason']=f'Стоп слишком далеко: {stop_pct:.1%} > {self.settings.max_stop_pct:.0%}';continue
                    if self.paper.losing_stops_since(symbol,now-86400)>=self.settings.max_stops_per_symbol_day:
                        s['reason']=f'Пауза по монете: {self.settings.max_stops_per_symbol_day} стопов по исходному стопу за 24 ч';continue
                    opened=self.paper.open(symbol,side,q['bid'],q['ask'],s['atr'],now,decision)
                    if opened and hasattr(self,'paper_exit_policy') and self.paper_exit_policy.pin(self.paper.positions[symbol]):self.paper.save()
                    if opened and hasattr(self,'live') and self.live.armed and not self.real_signals.full():
                        self.real_signals.put_nowait(dict(symbol=symbol,side=side,atr=s['atr'],created=time.time(),signal_id=f'{symbol}:{s["t"]}',decision=decision))
                    if opened and hasattr(self,'exit_comparison'):self.exit_comparison.observe_entry(self.paper.positions[symbol])
                    if opened and self.experience:self.experience.observe(s,q['bid'],q['ask'],now,force=True)
                    s['reason']='Виртуальный вход '+side if opened else 'Лимит позиций, риска, спреда или пауза'
                except Exception as exc:failed=True;self.loop_failed('execution',exc,symbol)
            self.loop_seconds=round(time.perf_counter()-loop_started,2);self.last_execution_tick=self.feed.now()
            if not failed:self.loop_ok('execution')
            await asyncio.sleep(2)
    def loop_failed(self,name,exc,symbol=None):
        info=self.__dict__.setdefault('loops',{}).setdefault(name,dict(state='RUNNING',errors=0))
        text=(symbol+': ' if symbol else '')+type(exc).__name__+': '+str(exc)[:200]
        if text!=info.get('last_error'):  # the same failure repeats every cycle: one event per new error, not every 2 s
            import traceback
            try:self.store.event('LOOP_ERROR',dict(loop=name,error=text,trace=''.join(traceback.format_exception(exc)[-6:])[-2000:]))
            except Exception:pass
        info.update(state='DEGRADED',last_error=text,last_error_at=time.time(),errors=info['errors']+1)
    def loop_ok(self,name):
        info=self.__dict__.setdefault('loops',{}).setdefault(name,dict(state='RUNNING',errors=0))
        info['state']='RUNNING';info['last_ok']=time.time()  # the last error text stays visible for diagnosis
    def paper_exit_decide(self,symbol,s,state,price,now):
        # The router keeps only its latest error and clears it on the next model reload (every 15 s), so failed
        # exit decisions of virtual trades were invisible. Count them here; the router's own error is left as it was.
        router=self.paper_exit_policy;before=router.error;router.error=None;error=None;choice=None
        try:choice=router.decide(s['features'],state,price,now,s['atr'],research=True)
        except Exception as exc:error=type(exc).__name__+': '+str(exc)[:200]
        error=error or router.error;router.error=router.error or before
        if error:
            info=self.__dict__.setdefault('exit_decide_errors',dict(count=0))
            info.update(count=info['count']+1,last_error=error,last_symbol=symbol,last_at=time.time())
        return choice
    def rebuild_pool(self,broken,exc):
        # A dead analysis worker breaks the whole process pool for good: every market stayed ERROR until a restart.
        if self.pool is not broken or time.time()-getattr(self,'pool_rebuilt_at',0)<60:return
        broken.shutdown(wait=False,cancel_futures=True)
        self.pool=ProcessPoolExecutor(max_workers=ANALYSIS_WORKERS,initializer=initialize_worker)
        self.pool_rebuilds=getattr(self,'pool_rebuilds',0)+1;self.pool_rebuilt_at=time.time()
        self.store.event('ANALYSIS_POOL_REBUILT',dict(error=type(exc).__name__+': '+str(exc)[:200],rebuilds=self.pool_rebuilds))
    async def replay_quote_gap(self,symbol,position):
        start=position['last_quote'];now=self.feed.now()
        info=dict(symbol=symbol,t=now,seconds=round(now-start,1),restart=bool(position.get('restart_gap')),
            loop_lag_peak=self.loop_lag_peak(),loop_seconds=self.loop_seconds,ws=dict(self.feed.ws),
            reconnects={k:v['reconnects'] for k,v in self.feed.continuity.items()})
        try:
            if now-start>1400*60:raise ValueError('gap longer than one klines request')
            rows=await asyncio.wait_for(self.feed.get('/fapi/v1/klines',symbol=symbol,interval='1m',
                startTime=int(start//60*60*1000),endTime=int(now*1000),limit=1500),20)
            bars=[(r[0]/1000,float(r[1]),float(r[2]),float(r[3]),float(r[4])) for r in rows]
            result=self.paper.replay_gap(symbol,bars,self.feed.now())
            info['result']='INCOMPLETE_CANDLES' if result is None else 'CLOSED_'+result['reason'] if result else 'NO_STOP_OR_TARGET'
        except Exception as exc:info['result']='FAILED: '+type(exc).__name__
        self.gap_log.append(info);self.store.event('PAPER_QUOTE_GAP',info)
    def loop_lag_peak(self):
        now=time.monotonic();return round(max((lag for t,lag in self.loop_lags if now-t<=300),default=0),2)
    def stall_watchdog(self,main_id):
        # Diagnostic only: when the event loop stops ticking for >3 s, write where the main thread is stuck.
        import sys,threading,traceback
        def run():
            reported=0.
            while True:
                time.sleep(1);beat=self.loop_beat
                if time.monotonic()-beat>3 and beat!=reported:
                    reported=beat;frame=sys._current_frames().get(main_id)
                    if frame is None:continue
                    stack=''.join(traceback.format_stack(frame)[-12:])
                    with (HOME/'stalls.log').open('a',encoding='utf8') as f:
                        f.write(time.strftime('%Y-%m-%d %H:%M:%S')+' loop blocked >3 s at:\n'+stack+'\n')
        threading.Thread(target=run,daemon=True,name='stall-watchdog').start()
    async def lag_monitor(self):
        import threading
        self.loop_beat=time.monotonic();self.stall_watchdog(threading.get_ident())
        while True:
            started=time.monotonic();await asyncio.sleep(1);self.loop_beat=time.monotonic()
            lag=time.monotonic()-started-1
            if lag>.5:self.loop_lags.append((time.monotonic(),lag))
    async def restore_key(self):
        # Owner opted in to keep the key on this PC (DPAPI, current Windows user). Connect only: entries stay off.
        try:creds=keystore.load()
        except Exception:
            self.live.note='Сохранённый ключ не удалось расшифровать (другой пользователь Windows?). Введите ключ заново';return
        if not creds:return
        for attempt in range(6):
            try:
                await self.live.connect(*creds);self.live.note='Подключено сохранённым ключом. Реальные входы выключены';return
            except LiveError as exc:
                if exc.code!='NETWORK':self.live.note=f'Сохранённый ключ не подключился ({exc}). Введите ключ заново';return
            except Exception:pass
            await asyncio.sleep(15)
        self.live.note='Сохранённый ключ: нет связи с Binance. Подключите ключ вручную'
    async def real_execution(self):
        while True:
            errors=[]
            if self.live.client:
                try:
                    if time.time()-self.live.last_sync>=10:
                        async with self.live.lock:await self.live.reconcile()
                except Exception as exc:errors.append(exc)
                # Own try: a reconcile that keeps failing must not stop position management (TIME exit, AI exits, breakeven on failure).
                try:
                    p=self.live.state.get('position')
                    if p:
                        s=self.markets.get(p['symbol']);q=self.feed.quotes.get(p['symbol'])
                        if s and q:
                            # Real exits follow the same pinned exit model as the virtual trades (owner's choice 17.10),
                            # not the legacy model that failed its audit; without the sequential router this falls back as before.
                            # While PAPER uses the rule exit, REAL keeps the last AI model (owner's choice 23.10).
                            if self.paper_exit_policy.pin(p,real=True):self.live.save()
                            await self.live.tick(s,q,self.feed.now(),self.paper_exit_policy)
                    # New entries only after a successful reconcile in this cycle.
                    while not errors and not self.real_signals.empty():await self.live.enter(self.real_signals.get_nowait())
                except Exception as exc:errors.append(exc)
            if not errors:
                self.real_stop_logged=None
                if self.live.net_failures:
                    self.live.net_failures=0
                    if self.live.armed:self.live.note='Реальная торговля включена'
            else:
                # A real failure outweighs a network one when both happen in the same cycle.
                exc=next((e for e in errors if getattr(e,'code',None)!='NETWORK'),errors[0])
                # Up to two failed cycles in a row with no answer from Binance keep live mode on (entries wait); the third stops it.
                if getattr(exc,'code',None)=='NETWORK' and self.live.armed and self.live.net_failures<2:
                    self.live.net_failures+=1;self.live.note=f'Нет связи с Binance, пробуем снова ({self.live.net_failures}/3): {exc.detail}'
                    self.store.event('REAL_NETWORK_RETRY',dict(attempt=self.live.net_failures,detail=exc.detail))
                else:
                    self.live.net_failures=0;self.live.error(exc)
                    # The same failure repeats every cycle until it is resolved; log it once, not every 2 seconds.
                    if str(exc)!=getattr(self,'real_stop_logged',None):
                        self.real_stop_logged=str(exc);self.store.event('REAL_STOPPED',dict(reason=str(exc)))
            await asyncio.sleep(2)
    async def learning(self):
        import subprocess,sys
        while True:
            try:
                # Action learning bootstraps on cached history immediately, then adds observed virtual episodes.
                action_count=self.experience.status()['usable'] if self.experience else 0
                if self.paper_exit_policy.enabled or not ACTION_MODEL.exists() or (action_count>=400 and action_count-self.store.get('action_last_attempt_rows',0)>=100):
                    if time.time()-self.last_action_attempt>900 and (self.action_process is None or self.action_process.poll() is not None):
                        with (HOME/'action_train.log').open('a') as out,(HOME/'action_train.err').open('a') as err:
                            self.action_process=subprocess.Popen([sys.executable,'-m','backend.multi_market.action_learning'],stdout=out,stderr=err,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                        self.last_action_attempt=time.time()
                count=self.store.db.execute('SELECT count(*) FROM samples WHERE outcome IN (0,1,2)').fetchone()[0]
                # The informational retrain reloads the whole samples table; when it crashed, last_training_rows was never written
                # and it was relaunched every 300 s. The attempt is recorded before the launch, and relaunches are at most every 6 h.
                attempt=self.store.get('last_training_attempt',{})
                if MODEL.exists() and count-max(self.store.get('last_training_rows',0),attempt.get('rows',0))>=1000 and time.time()-attempt.get('t',0)>=6*3600:
                    if self.training_process is None or self.training_process.poll() is not None:
                        self.store.set('last_training_attempt',dict(rows=count,t=time.time()))
                        with (HOME/'retrain.log').open('a') as out,(HOME/'retrain.err').open('a') as err:
                            self.training_process=subprocess.Popen([sys.executable,'-m','backend.multi_market.learning','--update'],
                                stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                exit_count=self.exit_experience.status()['usable']
                busy=any(p is not None and p.poll() is None for p in (self.action_process,self.training_process,self.exit_process))
                if not self.paper_exit_policy.enabled and exit_count>=400 and exit_count-self.store.get('exit_last_scheduled_count',0)>=100 and not busy and time.time()-self.last_exit_attempt>=900:
                    with (HOME/'exit_train.log').open('a') as out,(HOME/'exit_train.err').open('a') as err:
                        self.exit_process=subprocess.Popen([sys.executable,'-m','backend.multi_market.exit_learning','--update'],stdout=out,stderr=err,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    self.last_exit_attempt=time.time();self.store.set('exit_last_scheduled_count',exit_count)
                if self.paper_exit_policy.enabled and not busy:
                    from .sequential_exit_cycle import prepare_next
                    try:
                        root=prepare_next(self.paper_exit_policy)
                        if root:
                            with (root/'worker.log').open('a') as out,(root/'worker.err').open('a') as err:
                                self.exit_process=subprocess.Popen([sys.executable,'-m','backend.multi_market.sequential_exit_cycle',str(root)],
                                    stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
                    except Exception as exc:self.paper_exit_policy.error='Sequential training: '+type(exc).__name__+': '+str(exc)
                self.loop_ok('learning')
            except Exception as exc:self.loop_failed('learning',exc)
            await asyncio.sleep(300)
    def status(self):
        # Counting the 9 GB samples table on every page poll blocked the price loop; recount in the background.
        if not hasattr(self,'sample_counts'):self.sample_counts=background_count(self.store,'SELECT count(*),sum(outcome IS NOT NULL) FROM samples')
        now=self.feed.now();rows=[];loops=getattr(self,'loops',{})
        degraded=[f'{name}: {info.get("last_error")}' for name,info in loops.items() if info['state']=='DEGRADED']
        state,error=('DEGRADED','; '.join(degraded)[:400]) if degraded and self.state=='RUNNING' else (self.state,self.error)
        for symbol,s in self.markets.items():
            ticker=next((r for r in self.ranking if r['symbol']==symbol),{})
            q=self.feed.quotes.get(symbol)
            candle_state='STALE' if s.get('t') and now-s['t']>600 else s['state']
            rows.append(dict(**{k:v for k,v in ticker.items() if k not in ('price','symbol')},symbol=symbol,state=candle_state,t=s.get('t'),prediction=s.get('prediction'),reason=s.get('reason'),
                price=q['bid'] if q else s.get('price',ticker.get('price')),quote_quality='LIVE' if q and now-q['received']<10 else 'STALE',
                feature_missing=s.get('feature_missing'),error=s.get('error')))
            rows[-1]['relative_volume']=s.get('features',{}).get('f_5m_rvol_12')
            rows[-1]['action_values']=s.get('action_values');rows[-1]['entry_mode']=s.get('entry_mode')
        training=json.loads((HOME/'training.json').read_text(encoding='utf8')) if (HOME/'training.json').exists() else {'state':'NOT_STARTED'}
        return clean(dict(state=state,error=error,now=now,started=self.started,rest=self.feed.rest,ws=self.feed.ws,
            stream_continuity=self.feed.continuity,last_execution_tick=getattr(self,'last_execution_tick',None),
            loop_health=dict(lag_peak_5m=self.loop_lag_peak(),execution_loop_seconds=self.loop_seconds,recent_quote_gaps=list(self.gap_log),
                loops=loops,last_execution_tick=getattr(self,'last_execution_tick',None),
                paper_exit_decide_errors=getattr(self,'exit_decide_errors',dict(count=0))),
            compute=dict(training_threads=TRAIN_THREADS,analysis_workers=ANALYSIS_WORKERS,threads_per_worker=WORKER_THREADS,last_analysis_seconds=self.analysis_seconds,
                pool_rebuilds=getattr(self,'pool_rebuilds',0),pool_rebuilt_at=getattr(self,'pool_rebuilt_at',None)),
            markets=rows,universe=len(self.ranking),paper=self.paper.status(now),real=self.live.status(),settings=self.settings.model_dump(),training=training,
            action_learning=self.policy.status(),dynamic_exit={**self.exit_policy.status(),'paper_research_enabled':True,
                'paper_policy':self.paper_exit_policy.status(),
                'automatic_retraining':True,'observations':self.exit_experience.status(),
                'retraining':json.loads((HOME/'dynamic_exit/retraining.json').read_text(encoding='utf8')) if (HOME/'dynamic_exit/retraining.json').exists() else {'state':'COLLECTING'}},exit_comparison=self.exit_comparison.status(now),experience=self.experience.status() if self.experience else None,
            samples=self.sample_counts.get()[0],
            retraining=json.loads((HOME/'retraining.json').read_text(encoding='utf8')) if (HOME/'retraining.json').exists() else None,
            resolved=self.sample_counts.get()[1] or 0,news=self.news,
            coverage=dict(model='243 candle/indicator/confirmed-structure features, 5m/15m/1h; initially ADA + HBAR',
                collected='1m/5m/15m/1h/4h indicators; patterns; OI; funding; account ratio; trades; book snapshots; BTC/ETH; headlines',
                not_learned='OI, current trade stream/CVD, book, liquidations, headlines, BTC/ETH: recorded context, not trained predictors',
                unavailable='Complete liquidation tape, historical order book, verified news sentiment, macro calendar, cross-exchange/on-chain data',
                transfer='Other symbols are experimental transfer, not independently validated')))

service=None
@asynccontextmanager
async def lifespan(app):
    global service
    import msvcrt
    HOME.mkdir(parents=True,exist_ok=True)
    lock=(HOME/'server.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        lock.close();raise RuntimeError('Multi-market service already running')
    service=Service();tasks=[asyncio.create_task(f()) for f in (service.candles,service.context,service.execution,service.learning,service.real_execution,service.lag_monitor,service.restore_key)]
    yield
    for task in tasks+service.feed.tasks:task.cancel()
    await asyncio.gather(*tasks,*service.feed.tasks,return_exceptions=True)
    if service.experience:service.experience.checkpoint()
    service.exit_experience.checkpoint()
    service.exit_comparison.close()
    await service.live.shutdown()
    await service.feed.client.aclose();service.pool.shutdown(wait=False,cancel_futures=True);service.store.db.close();lock.close()

app=FastAPI(lifespan=lifespan)
@app.middleware('http')
async def local_only(request:Request,call_next):
    if request.headers.get('host','').split(':')[0] not in ('127.0.0.1','localhost','testserver'):return JSONResponse({'error':'Local only'},400)
    if request.method not in ('GET','HEAD') and request.headers.get('origin') not in (f'http://127.0.0.1:{PORT}',f'http://localhost:{PORT}'):
        return JSONResponse({'error':'Same origin required'},403)
    return await call_next(request)
@app.get('/',response_class=HTMLResponse)
def index():return Path(__file__).with_name('dashboard.html').read_text(encoding='utf8')
@app.get('/api/status')
async def status():return service.status()
@app.get('/api/paper/results')
async def paper_results(symbol:str|None=Query(None,max_length=40),limit:int=Query(50,ge=1,le=100),
                        offset:int=Query(0,ge=0),snapshot_id:int|None=Query(None,ge=0)):
    from .results import paper_results as read_results
    return clean(read_results(service.store.db,symbol=symbol,limit=limit,offset=offset,snapshot_id=snapshot_id))
@app.get('/api/market/{symbol}')
async def market(symbol:str):
    if symbol not in service.markets:raise HTTPException(404)
    s=service.markets[symbol]
    return clean(dict(**s,flow=service.feed.flow_status(symbol),liquidations=service.feed.liquidation_status(symbol)))
@app.post('/api/paper/{enabled}')
async def paper(enabled:bool):
    service.paper.enabled=enabled;service.store.set('paper_enabled',enabled);return {'enabled':enabled}

@app.post('/api/real/connect')
async def real_connect(request:Request):
    # No Pydantic validation echo containing credentials; no raw request/error logging.
    try:
        raw=await request.body()
        if len(raw)>4096:return JSONResponse({'error':'Слишком большой запрос'},400)
        body=json.loads(raw);key=body.get('api_key','');secret=body.get('api_secret','');remember=body.get('remember') is True
        if not isinstance(key,str) or not isinstance(secret,str) or not key.strip() or not secret.strip():
            return JSONResponse({'error':'Введите оба поля ключа локально'},400)
        await service.live.connect(key.strip(),secret.strip())
        saved=False
        if remember:
            try:keystore.save(key.strip(),secret.strip());saved=True
            except Exception:return {'connected':True,'armed':False,'saved':False,'warning':'Подключено, но запомнить ключ не удалось'}
        return {'connected':True,'armed':False,'saved':saved}
    except LiveError as exc:return JSONResponse({'error':str(exc)},400)
    except Exception:return JSONResponse({'error':'Подключение не подтверждено'},400)

@app.post('/api/real/forget')
async def real_forget():
    # Deletes only the saved copy on disk; a connected key stays in memory until the scanner restarts.
    keystore.forget();return {'saved':False}

@app.post('/api/real/armed/{enabled}')
async def real_arm(enabled:bool):
    try:
        await service.live.arm(enabled);return {'armed':service.live.armed}
    except LiveError as exc:return JSONResponse({'error':str(exc)},400)
    except Exception:return JSONResponse({'error':'Запуск не подтверждён'},400)

@app.post('/api/real/close')
async def real_close():
    try:return {'closing':await service.live.close_now(),'armed':service.live.armed}
    except LiveError as exc:return JSONResponse({'error':str(exc)},400)
    except Exception:return JSONResponse({'error':'Закрытие не подтверждено. Проверьте позицию на Binance'},400)

@app.post('/api/real/settings')
async def real_settings(request:Request):
    try:
        body=await request.json()
        result=await service.live.configure(body)
        return {'settings':result['settings'],'risk_usdt':result['risk'],'daily_loss_usdt':result['daily_limit']}
    except LiveError as exc:return JSONResponse({'error':str(exc)},409)
    except Exception:return JSONResponse({'error':'Проверьте сумму, номинал, целое плечо 1–125 и проценты больше 0 и не выше 100'},400)
