"""Conservative, opt-in real session. Ambiguity halts; exchange SL remains in place.

No exchange writes occur during construction or startup verification. Never adopts a
manual position. Pending writes after restart require review instead of resubmission.
"""
import json
import math
import time
import uuid

from .core import Config, down


class RealSession:
    def __init__(self, gateway, cfg=Config()):
        self.gateway, self.cfg, self.db = gateway, cfg, gateway.db
        self.db.execute('CREATE TABLE IF NOT EXISTS session (id INTEGER PRIMARY KEY, body TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts REAL, kind TEXT, body TEXT)')
        row=self.db.execute('SELECT body FROM session WHERE id=1').fetchone()
        self.state=json.loads(row[0]) if row else {'fingerprint':cfg.fingerprint,'position':None,
            'last_bar':None,'last_exit':0,'daily_losses':{},'halt':None,'trades':0,'wins':0,
            'net_pnl':0.,'cash':None,'funding':'NOT_INCLUDED','last_tick':None}
        if self.state['fingerprint']!=cfg.fingerprint:raise ValueError('CONFIG_CHANGED')
        self.checked=False
        self.fee=None

    def save(self):
        self.db.execute('INSERT OR REPLACE INTO session VALUES(1,?)',(json.dumps(self.state,allow_nan=False),))
        self.db.commit()

    def record(self,now,kind,body):
        self.db.execute('INSERT INTO events(ts,kind,body) VALUES(?,?,?)',(now,kind,json.dumps(body,allow_nan=False)))

    def halt(self,reason):
        self.state['halt']=reason;self.save()
        raise RuntimeError(reason)

    async def rows(self,path,params):
        result=[];seen=set()
        for _ in range(20):
            page=await self.gateway.request('GET',path,params)
            if not isinstance(page.get('list'),list):self.halt('INVALID_ACCOUNT_RESPONSE')
            result.extend(page['list']);cursor=page.get('nextPageCursor')
            if not cursor:return result
            if cursor in seen:self.halt('ACCOUNT_PAGINATION_INCOMPLETE')
            seen.add(cursor);params={**params,'cursor':cursor}
        self.halt('ACCOUNT_PAGINATION_INCOMPLETE')

    async def account_position(self):
        rows=await self.rows('/v5/position/list',{'category':'linear','symbol':'ADAUSDT'})
        if not rows or any(int(r['positionIdx'])!=0 for r in rows):self.halt('ONE_WAY_MODE_REQUIRED')
        if any(float(r.get('leverage') or 0)!=1 for r in rows):self.halt('LEVERAGE_1_REQUIRED')
        opened=[r for r in rows if float(r['size'])>0]
        if len(opened)>1 or any(r.get('side')!='Buy' for r in opened):self.halt('UNEXPECTED_POSITION')
        return opened[0] if opened else None

    async def preflight(self):
        if self.state['halt']:raise RuntimeError(self.state['halt'])
        key=await self.gateway.request('GET','/v5/user/query-api',{})
        if key.get('readOnly') not in (0,'0'):self.halt('TRADING_PERMISSION_REQUIRED')
        fee=await self.rows('/v5/account/fee-rate',{'category':'linear','symbol':'ADAUSDT'})
        self.fee=float(fee[0]['takerFeeRate'])
        if not 0<=self.fee<.01:self.halt('INVALID_FEE_RATE')
        if self.db.execute("SELECT 1 FROM intents WHERE status!='RECONCILED'").fetchone():
            self.halt('PENDING_INTENT_REVIEW_REQUIRED')
        p=await self.account_position()
        if p and not self.state['position']:self.halt('MANUAL_POSITION_NOT_ADOPTED')
        self.checked=True

    async def available(self):
        result=await self.gateway.request('GET','/v5/account/wallet-balance',{'accountType':'UNIFIED'})
        rows=result.get('list',[])
        if len(rows)!=1:self.halt('WALLET_UNAVAILABLE')
        account=rows[0]
        # UTA modes that do not return available balance are explicitly unsupported.
        raw=account.get('totalAvailableBalance')
        if raw in (None,''):self.halt('AVAILABLE_BALANCE_UNSUPPORTED')
        balance=float(raw)
        if not math.isfinite(balance) or balance<0:self.halt('INVALID_BALANCE')
        self.state['cash']=balance
        return balance

    async def terminal_fill(self,link):
        # Bounded read-only reconciliation; NEVER retry the write.
        for _ in range(10):
            try:return await self.gateway.reconcile(link)
            except RuntimeError as exc:
                if str(exc) not in {'ORDER_NOT_YET_RECONCILED','ORDER_NOT_TERMINAL','EXECUTIONS_INCOMPLETE'}:raise
                import asyncio
                await asyncio.sleep(.5)
        self.halt('ORDER_RECONCILIATION_TIMEOUT')

    def closed(self,now,price,fee,reason):
        s=self.state;p=s['position']
        pnl=(price-p['entry'])*p['qty']-p['entry_fee']-fee
        day=str(int(now//86400))
        s['daily_losses'][day]=s['daily_losses'].get(day,0)+max(0,-pnl)
        s['net_pnl']+=pnl;s['trades']+=1;s['wins']+=int(pnl>0)
        self.record(now,'CLOSE',{**p,'exit':price,'exit_fee':fee,'pnl':pnl,'reason':reason})
        s['position']=None;s['last_exit']=now;self.save()

    async def sync_position(self,now):
        remote=await self.account_position();local=self.state['position']
        if remote and not local:self.halt('UNKNOWN_POSITION')
        if local and not remote:
            rows=await self.rows('/v5/execution/list',{'category':'linear','symbol':'ADAUSDT',
                'startTime':int(local['opened']*1000)-2000,'endTime':int(now*1000),'limit':100})
            fills={r['execId']:r for r in rows if r.get('execType')=='Trade' and r.get('side')=='Sell'}
            qty=sum(float(r['execQty']) for r in fills.values())
            if not math.isclose(qty,local['qty'],abs_tol=1e-9):self.halt('EXCHANGE_EXIT_NOT_RECONCILED')
            price=sum(float(r['execPrice'])*float(r['execQty']) for r in fills.values())/qty
            self.closed(now,price,sum(float(r['execFee']) for r in fills.values()),'EXCHANGE_EXIT')
            return None
        if local and remote:
            if not math.isclose(float(remote['size']),local['qty'],abs_tol=1e-9):self.halt('POSITION_QUANTITY_CHANGED')
            if not math.isclose(float(remote['avgPrice']),local['entry'],rel_tol=1e-6):self.halt('POSITION_ENTRY_CHANGED')
            stop=float(remote.get('stopLoss') or 0)
            if stop<local['stop']-1e-9:self.halt('EXCHANGE_STOP_MISSING_OR_LOOSENED')
            local['stop']=stop
        return remote

    async def tick(self,now,bid,ask,decision,lot,*,paused=False):
        s,c=self.state,self.cfg
        started=time.monotonic()
        if s['halt']:raise RuntimeError(s['halt'])
        if not self.checked:await self.preflight()
        if not all(math.isfinite(v) and v>0 for v in (bid,ask,now)) or ask<bid:self.halt('INVALID_QUOTE')
        await self.sync_position(now)
        p=s['position'];new=decision.get('ready') and s['last_bar']!=decision['bar']
        day=str(int(now//86400))
        s['last_tick']=now
        try:
            if p:
                p['peak']=max(p['peak'],bid)
                net=(bid-p['entry'])*p['qty']-p['entry_fee']-bid*p['qty']*self.fee
                reason='STOP' if bid<=p['stop'] else None
                if now-p['opened']>=c.max_hold_seconds:reason=reason or 'TIME_6H'
                if s['daily_losses'].get(day,0)+max(0,-net)>=c.daily_loss:reason=reason or 'DAILY_LIMIT'
                if new and now-p['opened']>=c.soft_exit_seconds and decision.get('weak'):reason=reason or 'MOMENTUM_FADE'
                if reason:
                    if time.monotonic()-started>5:self.halt('QUOTE_EXPIRED_BEFORE_EXIT')
                    link='tgada-'+uuid.uuid4().hex[:28]
                    self.save()
                    await self.gateway.order(link=link,side='Sell',qty=p['qty'],reference_price=bid,lot=lot)
                    fill=await self.terminal_fill(link)
                    if not math.isclose(fill['qty'],p['qty'],abs_tol=1e-9):self.halt('PARTIAL_EXIT_REVIEW_REQUIRED')
                    self.closed(now,fill['average_price'],fill['fees_usdt'],reason)
                elif new and bid-p['entry']>=p['risk_distance']:
                    multiple=1.5 if decision['features']['relative_volume']<1 else 2.
                    stop=down(min(bid-lot['tick'],p['peak']-multiple*decision['atr']),lot['tick'])
                    if stop>p['stop']:
                        if time.monotonic()-started>5:self.halt('QUOTE_EXPIRED_BEFORE_STOP_UPDATE')
                        # Commit a recovery guard before the mutation; clear only on remote verification.
                        s['halt']='STOP_UPDATE_PENDING';self.save()
                        await self.gateway.tighten_stop(old_stop=p['stop'],new_stop=stop,current_price=bid,lot=lot)
                        remote=await self.account_position()
                        if not remote or float(remote.get('stopLoss') or 0)<stop:self.halt('STOP_UPDATE_UNCONFIRMED')
                        p['stop']=stop;s['halt']=None;self.record(now,'TRAIL',{'stop':stop})
            if new:
                s['last_bar']=decision['bar'];self.record(now,'DECISION',decision);self.save()
                if (not s['position'] and not paused and decision['enter'] and now-s['last_exit']>=c.cooldown_seconds
                    and 0<=now-decision['bar']<=30 and s['daily_losses'].get(day,0)<c.daily_loss
                    and (ask-bid)/ask*10000<=c.max_spread_bps):
                    orders=await self.rows('/v5/order/realtime',{'category':'linear','symbol':'ADAUSDT','openOnly':0})
                    if orders:self.halt('EXISTING_ADA_ORDERS')
                    funds=min(c.capital,await self.available())
                    entry=ask*(1+c.slippage_bps/10000)
                    stop=down(decision['initial_stop'],lot['tick']);risk=entry-stop
                    if stop<=0 or risk<=0:self.halt('INVALID_STOP')
                    budget=min(c.risk_usdt,c.daily_loss-s['daily_losses'].get(day,0))
                    qty=down(min(budget/(risk+(entry+stop)*self.fee+stop*c.slippage_bps/10000),
                        c.max_notional/entry,funds/(entry*(1+self.fee)),lot['max_qty']),lot['step'])
                    if qty<lot['min_qty'] or qty*entry<lot['min_notional']:
                        self.record(now,'SKIP',{'reason':'BELOW_EXCHANGE_MINIMUM'});self.save();return
                    link='tgada-'+uuid.uuid4().hex[:28]
                    if time.monotonic()-started>5:
                        self.record(now,'SKIP',{'reason':'QUOTE_EXPIRED_BEFORE_ENTRY'});self.save();return
                    # Durable guard covers crashes between terminal reconciliation and state persistence.
                    s['halt']='ENTRY_PENDING';self.save()
                    await self.gateway.order(link=link,side='Buy',qty=qty,stop=stop,reference_price=entry,lot=lot)
                    fill=await self.terminal_fill(link)
                    if fill['qty']:
                        s['position']={'opened':now,'entry':fill['average_price'],'qty':fill['qty'],
                            'stop':stop,'initial_stop':stop,'risk_distance':fill['average_price']-stop,
                            'entry_fee':fill['fees_usdt'],'peak':fill['average_price'],'quality':'ACTUAL_FILLS',
                            'features':decision['features'],'link':link}
                        self.record(now,'OPEN',s['position']);self.save()
                        remote=await self.account_position()
                        if not remote or float(remote.get('stopLoss') or 0)<stop:
                            # A confirmed fill without confirmed protection must not be left running.
                            close_link='tgada-'+uuid.uuid4().hex[:28]
                            await self.gateway.order(link=close_link,side='Sell',qty=fill['qty'],reference_price=bid,lot=lot)
                            closed=await self.terminal_fill(close_link)
                            if math.isclose(closed['qty'],fill['qty'],abs_tol=1e-9):
                                self.closed(now,closed['average_price'],closed['fees_usdt'],'PROTECTION_UNCONFIRMED')
                            self.halt('ENTRY_PROTECTION_FAILED_REVIEW_REQUIRED')
                        if s['position']['risk_distance']<=0:self.halt('ENTRY_OUTSIDE_STOP_GEOMETRY')
                    else:self.record(now,'SKIP',{'reason':'ORDER_TERMINAL_NO_FILL'})
                    s['halt']=None
            self.save()
        except Exception:
            if not s['halt']:s['halt']='EXECUTION_REVIEW_REQUIRED';self.save()
            raise

    def summary(self,bid=None):
        return {**self.state,'mode':'REAL','policy_status':'EXPERIMENTAL_UNVALIDATED','config':self.cfg.__dict__,
            'unrealized_after_exit_fee':None,'equity_estimate':None,'gapped_trades':None,
            'recent_events':[{'timestamp':r[0],'kind':r[1],**json.loads(r[2])} for r in
                self.db.execute("SELECT ts,kind,body FROM events WHERE kind!='DECISION' ORDER BY id DESC LIMIT 15")]}
