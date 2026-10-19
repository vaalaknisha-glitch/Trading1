"""Read-only order lifecycle cache, never a source of executions or positions."""
import asyncio
import time
from datetime import datetime, timezone
from .normalize import order
from .models import AccountOrders

TERMINAL={'Filled','Cancelled','Rejected','PartiallyFilledCanceled','Deactivated'}
ACTIVE={'New','PartiallyFilled','Untriggered','Triggered','Created','Active'}


class OrderCache:
    def __init__(self,capacity=2000):
        self.capacity=capacity
        self.rows={}
        self.reconciliation_status='INITIALIZING'
        self.last_reconciliation=None
        self.last_message=None
        self.coverage='CURRENT_AND_OBSERVED_ONLY'
        self.next_reconciliation=0.
        self.lock=asyncio.Lock()

    def ingest(self,rows,received_at):
        valid=True
        seen=set()
        for raw in rows:
            try:
                if raw.get('category','linear')!='linear' or not raw['symbol'].endswith('USDT'):continue
                item=order(raw,received_at)
                seen.add(item.order_id)
                prior=self.rows.get(item.order_id)
                if prior:
                    if prior.updated_time and (item.updated_time is None or item.updated_time<prior.updated_time):continue
                    if prior.order_status in TERMINAL and item.order_status not in TERMINAL:continue
                    if item.updated_time==prior.updated_time:
                        if prior.order_status=='PartiallyFilled' and item.order_status=='New':continue
                        # Equal-time replay must not undo observed partial execution.
                        if prior.cum_exec_qty is not None and item.cum_exec_qty is not None and item.cum_exec_qty<prior.cum_exec_qty:continue
                    if item.model_dump(exclude={'received_at','observation_status'})==prior.model_dump(exclude={'received_at','observation_status'}):
                        item=prior
                self.rows[item.order_id]=item
            except (ValueError,TypeError,KeyError,OverflowError):
                valid=False
        if len(self.rows)>self.capacity:
            # Prefer keeping current orders over recent terminal records.
            ordered=sorted(self.rows.values(),key=lambda o:(o.order_status in ACTIVE,
                o.updated_time or o.received_at,o.order_id),reverse=True)
            self.rows={o.order_id:o for o in ordered[:self.capacity]}
            self.coverage='CAPACITY_LIMITED'
        if not valid:self.coverage='PARTIAL'
        return valid,seen

    async def reconcile(self,account,force=False):
        async with self.lock:
            if not force and time.monotonic()<self.next_reconciliation:return
            self.next_reconciliation=time.monotonic()+60
            async with account.refresh_lock:
                if not account.status.read_only_verified:
                    self.reconciliation_status='DISABLED' if not account.config.configured else 'ERROR'
                    return
                self.reconciliation_status='RECONCILING'
                started=datetime.now(timezone.utc)
                try:
                    rows=await account.client.orders()
                    valid,seen=self.ingest(rows,datetime.now(timezone.utc))
                    if not valid:
                        self.reconciliation_status='ERROR'
                        return
                    for key,p in list(self.rows.items()):
                        if key in seen:
                            self.rows[key]=p.model_copy(update={'observation_status':'OBSERVED'})
                        elif p.order_status not in TERMINAL and p.received_at<=started:
                            self.rows[key]=p.model_copy(update={'observation_status':'NOT_IN_OPEN_SNAPSHOT'})
                    self.last_reconciliation=datetime.now(timezone.utc)
                    self.reconciliation_status='OK'
                except Exception:
                    self.reconciliation_status='ERROR'

    def snapshot(self,stream_status,configured,verified,symbol=None,status=None,limit=100):
        sync=('DISABLED' if not configured else 'ERROR' if not verified else
              'LIVE' if stream_status=='LIVE' and self.reconciliation_status=='OK' else
              'RECONNECTING' if stream_status=='RECONNECTING' else
              'REST FALLBACK' if self.reconciliation_status=='OK' else self.reconciliation_status)
        rows=[o for o in self.rows.values() if (symbol is None or o.symbol==symbol) and
              (status is None or o.order_status==status)]
        active_count=sum(o.order_status in ACTIVE and o.observation_status=='OBSERVED' for o in rows)
        return AccountOrders(status=sync,reconciliation_status=self.reconciliation_status,
            last_reconciliation=self.last_reconciliation,last_order_message=self.last_message,
            coverage=self.coverage,capacity=self.capacity,active_count=active_count if self.reconciliation_status=='OK' else None,
            orders=sorted(rows,key=lambda o:(o.updated_time or o.received_at,o.order_id),reverse=True)[:limit])
