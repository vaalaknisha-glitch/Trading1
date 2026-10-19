"""Bounded factual fills, shared by REST and WS. No position/journal mutations."""
import asyncio
import time
from datetime import datetime, timezone, timedelta
from .models import AccountExecutions
from .normalize import execution


class ExecutionCache:
    WINDOW = timedelta(minutes=15)

    def __init__(self, capacity=2000):
        self.capacity=capacity
        self.rows={}
        self.duplicates=0
        self.reconciliation_status='DISABLED'
        self.last_reconciliation=None
        self.window_start=None
        self.last_message=None
        self.coverage='RECENT_WINDOW_ONLY'
        self.lock=asyncio.Lock()
        self.next_reconciliation=0.

    def ingest(self, rows, received_at):
        valid=True
        for row in rows:
            try:
                if row.get('category','linear')!='linear' or not row['symbol'].endswith('USDT'):continue
                item=execution(row,received_at)
                if item.exec_id in self.rows:
                    self.duplicates+=1
                    continue
                self.rows[item.exec_id]=item
            except (ValueError,KeyError,TypeError,OverflowError):
                valid=False  # Still process every other fill in the same message.
        if len(self.rows)>self.capacity:
            ordered=sorted(self.rows.values(),key=lambda e:(e.exec_time or e.received_at,e.exec_id),reverse=True)
            self.rows={e.exec_id:e for e in ordered[:self.capacity]}
            self.coverage='CAPACITY_LIMITED'
        if not valid:self.coverage='GAPPED'
        return valid

    async def reconcile(self, account, force=False):
        async with self.lock:
            if not force and time.monotonic()<self.next_reconciliation:return
            self.next_reconciliation=time.monotonic()+60
            async with account.refresh_lock:
                if not account.status.read_only_verified:
                    self.reconciliation_status='DISABLED' if not account.config.configured else 'ERROR'
                    return
                end=datetime.now(timezone.utc)
                floor=end-self.WINDOW
                start=max(floor,self.last_reconciliation-timedelta(seconds=30)) if self.last_reconciliation else floor
                if self.last_reconciliation and self.last_reconciliation<floor:self.coverage='GAPPED'
                self.reconciliation_status='RECONCILING'
                try:
                    rows=await account.client.executions(int(start.timestamp()*1000),int(end.timestamp()*1000))
                    # Complete bounded pagination before advancing the recovery cursor.
                    valid=self.ingest(rows,datetime.now(timezone.utc))
                    if not valid:
                        self.reconciliation_status='ERROR'
                        return
                    self.last_reconciliation=end
                    self.window_start=start
                    self.reconciliation_status='OK'
                except Exception:
                    self.reconciliation_status='ERROR'
                    self.coverage='GAPPED'

    def snapshot(self, stream_status, configured, verified, symbol=None, limit=100):
        status=('DISABLED' if not configured else 'ERROR' if not verified else
                'LIVE' if stream_status=='LIVE' and self.reconciliation_status=='OK' else
                'REST FALLBACK' if self.reconciliation_status=='OK' else self.reconciliation_status)
        rows=(e for e in self.rows.values() if symbol is None or e.symbol==symbol)
        return AccountExecutions(status=status,reconciliation_status=self.reconciliation_status,
            last_reconciliation=self.last_reconciliation,window_start=self.window_start,
            last_execution_message=self.last_message,coverage=self.coverage,capacity=self.capacity,
            duplicates_suppressed=self.duplicates,
            executions=sorted(rows,key=lambda e:(e.exec_time or e.received_at,e.exec_id),reverse=True)[:limit])
