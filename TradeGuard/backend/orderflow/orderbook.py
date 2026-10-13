"""Snapshot/delta book. Sequence is monotonic, not assumed contiguous."""
from datetime import datetime, timezone
from decimal import Decimal
from statistics import median
from .models import BookSnapshot, DepthWindow, Wall


class OrderBook:
    def __init__(self, symbol, config):
        self.symbol, self.config = symbol, config
        self.bids = {}; self.asks = {}; self.walls = {}
        self.valid = False; self.reason = 'Waiting for snapshot'
        self.timestamp = None; self.update_id = None; self.sequence = None
        self.added = self.removed = 0.

    def reset(self, reason='Reconnect: waiting for fresh snapshot'):
        self.bids.clear(); self.asks.clear(); self.walls.clear()
        self.valid = False; self.reason = reason
        self.update_id = self.sequence = None

    def apply(self, message):
        data=message['data']
        if data['s'] != self.symbol: raise ValueError('Mixed book symbols')
        snapshot=message['type']=='snapshot' or data.get('u')==1
        if snapshot: self.reset('New snapshot')
        elif not self.valid: return False
        u=int(data['u']); seq=int(data['seq'])
        if not snapshot and (u <= self.update_id or seq < self.sequence):
            self.reset('Non-monotonic book sequence'); return False
        try:
            changes=[]
            for name, side in [('b',self.bids),('a',self.asks)]:
                for p,q in data.get(name,[]):
                    price,size=Decimal(p),Decimal(q)
                    if not price.is_finite() or not size.is_finite() or price<=0 or size<0: raise ValueError('Invalid book level')
                    changes.append((side,price,size))
            for side,price,size in changes:
                old=side.get(price,Decimal(0)); difference=float((size-old)*price)
                if not snapshot:
                    self.added += max(0,difference); self.removed += max(0,-difference)
                if size==0: side.pop(price,None)
                else: side[price]=size
            # The subscribed depth bounds the local book, including newly inserted levels.
            self.bids=dict(sorted(self.bids.items(),reverse=True)[:self.config.book_depth])
            self.asks=dict(sorted(self.asks.items())[:self.config.book_depth])
            if not self.bids or not self.asks or max(self.bids)>=min(self.asks):
                raise ValueError('Empty or crossed book')
        except (ValueError,ArithmeticError):
            self.reset('Invalid/crossed book: rebuild required'); return False
        self.timestamp=datetime.fromtimestamp(float(message.get('cts',message['ts']))/1000,timezone.utc)
        self.update_id,self.sequence=u,seq; self.valid=True; self.reason=None
        self._walls()
        return True

    def _walls(self):
        mid=float((max(self.bids)+min(self.asks))/2); present=set()
        for label,levels in [('BID',self.bids),('ASK',self.asks)]:
            typical=median(float(q) for q in levels.values())
            for p,q in levels.items():
                relative=float(q)/typical if typical else 0
                if relative < self.config.wall_multiple: continue
                key=(label,p); present.add(key); old=self.walls.get(key)
                # Price-level tracking only: no invented identity for cancelled/reposted orders.
                first=old.first_seen if old and old.status!='DISAPPEARED' else self.timestamp
                lifetime=max(0,(self.timestamp-first).total_seconds())
                status='PERSISTENT' if lifetime>=self.config.wall_persistence_seconds else 'APPEARED'
                change_state='STRENGTHENED' if old and float(q)>old.size*1.2 else 'WEAKENED' if old and float(q)<old.size*.8 else status
                self.walls[key]=Wall(side=label,price=float(p),size=float(q),notional=float(p*q),
                    distance_percent=100*(float(p)-mid)/mid,relative_size=relative,first_seen=first,last_seen=self.timestamp,
                    lifetime=lifetime,status=status,change_state=change_state)
        for key,w in list(self.walls.items()):
            if key not in present and w.status!='DISAPPEARED':
                self.walls[key]=w.model_copy(update={'status':'DISAPPEARED','change_state':'DISAPPEARED','last_seen':self.timestamp,'lifetime':max(0,(self.timestamp-w.first_seen).total_seconds())})
            if (self.timestamp-self.walls[key].last_seen).total_seconds()>60: self.walls.pop(key,None)
        if len(self.walls)>200:
            self.walls=dict(sorted(self.walls.items(),key=lambda kv:kv[1].last_seen)[-200:])

    def snapshot(self, now):
        valid=self.valid and self.timestamp is not None and (now-self.timestamp).total_seconds()<=self.config.book_stale_seconds
        if not valid:
            return BookSnapshot(symbol=self.symbol,timestamp=self.timestamp,reason=self.reason or 'Stale book',data_quality='STALE' if self.timestamp else 'INITIALIZING')
        bid,ask=float(max(self.bids)),float(min(self.asks)); mid=(bid+ask)/2
        windows=[]
        for pct in self.config.book_windows:
            bd=sum(float(p*q) for p,q in self.bids.items() if float(p)>=mid*(1-pct/100))
            ad=sum(float(p*q) for p,q in self.asks.items() if float(p)<=mid*(1+pct/100))
            complete=float(min(self.bids))<=mid*(1-pct/100) and float(max(self.asks))>=mid*(1+pct/100)
            windows.append(DepthWindow(percent=pct,bid_depth=bd,ask_depth=ad,imbalance=(bd-ad)/(bd+ad) if bd+ad else None,complete=complete))
        imbalance=windows[0].imbalance if windows else None
        persistent=[w for w in self.walls.values() if w.status=='PERSISTENT']
        state='BID_HEAVY' if imbalance is not None and imbalance>.2 else 'ASK_HEAVY' if imbalance is not None and imbalance<-.2 else 'BALANCED'
        if not persistent and any(w.status=='APPEARED' for w in self.walls.values()): state='UNSTABLE'
        return BookSnapshot(symbol=self.symbol,timestamp=self.timestamp,valid=True,data_quality='LIVE',update_id=self.update_id,sequence=self.sequence,
            best_bid=bid,best_ask=ask,spread=ask-bid,spread_percent=100*(ask-bid)/mid,
            bids=[(float(p),float(q)) for p,q in self.bids.items()],asks=[(float(p),float(q)) for p,q in self.asks.items()],
            windows=windows,walls=sorted(self.walls.values(),key=lambda w:w.notional,reverse=True)[:20],state=state,
            added_notional=self.added,removed_notional=self.removed)
