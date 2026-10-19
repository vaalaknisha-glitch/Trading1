from contextlib import closing
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal
import heapq
import json
import sqlite3
import time
import zlib
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from backend.market.models import Candle, utc_datetime
from backend.patterns.config import Phase5Config
from backend.patterns.engine import PatternEngine, observed_patterns
from backend.patterns.multitimeframe import context
from backend.patterns.quality import assess
from backend.scoring.engine import decide
from backend.orderflow.models import OrderFlowSnapshot
from backend.derivatives.models import DerivativesSnapshot
from backend.shadow.recorder import ShadowConfig, signal_from_decision
from backend.shadow.planner import build_plan
from backend.shadow.simulator import ShadowSimulator


class ReplayConfig(BaseModel):
    model_config=ConfigDict(frozen=True,extra='forbid')
    symbol: str
    start: datetime
    end: datetime
    setup: Literal['1','5','15','60','240']='15'
    entry: Literal['1','5','15','60','240']='5'
    _utc=field_validator('start','end',mode='before')(utc_datetime)

    @model_validator(mode='after')
    def bounds(self):
        if self.start>=self.end:raise ValueError('start must precede end')
        if not self.symbol.isalnum() or not self.symbol.endswith('USDT'):raise ValueError('Invalid USDT symbol')
        return self


class EvidenceAt(BaseModel):
    """An immutable archived observation, with actual availability time, never a live lookup."""
    model_config=ConfigDict(frozen=True,extra='forbid')
    known_at: datetime
    flow: OrderFlowSnapshot | None = None
    derivatives: DerivativesSnapshot | None = None
    _utc=field_validator('known_at',mode='before')(utc_datetime)


def causal(value,as_of):
    if isinstance(value,datetime):return value<=as_of
    if isinstance(value,dict):
        # A scheduled future funding time is known information, not a future measurement.
        return all(causal(v,as_of) for k,v in value.items() if k!='next_funding_time')
    if isinstance(value,(list,tuple)):return all(causal(v,as_of) for v in value)
    return True


def fidelity_at(frame,entry_frame,phase5,entry_contiguous=True):
    quality=assess(frame,phase5)
    missing=list(quality.disabled)
    if not entry_contiguous:missing.append('entry_candles')
    if entry_frame.indicators.bars_processed<phase5.min_history:missing.append('entry_warmup')
    insufficient=any(k in missing for k in ['candles','structure','orderbook','mtf','entry_candles','entry_warmup'])
    return ('INSUFFICIENT' if insufficient else 'PARTIAL' if missing else 'FULL',
            [k for k in quality.sources if k not in quality.disabled],missing)


def code_digest():
    root=Path(__file__).resolve().parents[2]
    digest=sha256()
    for folder in ['shadow','patterns','scoring','structure','indicators','orderflow','derivatives']:
        for path in sorted((root/folder).rglob('*.py')):
            digest.update(str(path.relative_to(root)).encode());digest.update(path.read_bytes())
    return digest.hexdigest()


class RunStore:
    def __init__(self,root,run_id):
        # Never accept a live SQLite filename. Always create a new, isolated run directory.
        self.directory=Path(root)/'runs'/run_id
        self.directory.mkdir(parents=True,exist_ok=False)
        self.path=self.directory/'replay.sqlite'
        self.config=ShadowConfig(enabled=True,simulator_enabled=True)
        with self.connect() as db:
            db.execute('CREATE TABLE replay_events(kind TEXT,id TEXT,as_of TEXT,payload BLOB,PRIMARY KEY(kind,id))')
            db.execute('CREATE TABLE replay_runs(run_id TEXT PRIMARY KEY,payload TEXT)')
            db.commit()

    def connect(self):return closing(sqlite3.connect(self.path))

    def event(self,kind,id,at,payload):
        with self.connect() as db:
            cursor=db.execute('INSERT OR IGNORE INTO replay_events VALUES(?,?,?,?)',
                (kind,id,at.isoformat(),zlib.compress(json.dumps(payload,sort_keys=True,separators=(',',':')).encode())))
            db.commit()
            return cursor.rowcount==1

    def events(self,kind='decision'):
        with self.connect() as db:
            for (payload,) in db.execute('SELECT payload FROM replay_events WHERE kind=? ORDER BY as_of,id',(kind,)):
                yield json.loads(zlib.decompress(payload))


class Replay:
    def __init__(self,config: ReplayConfig,candles,*,root='data/shadow_replay',phase5=None,evidence=(),coverage=None):
        self.config=config;self.phase5=phase5 or Phase5Config.load()
        self.as_of=None
        self.intervals=sorted({config.setup,config.entry,self.phase5.macro_interval,self.phase5.primary_interval,self.phase5.execution_interval},key=int)
        self.candles={i:[] for i in self.intervals}
        for i in self.intervals:
            previous=None
            for c in candles.get(i,()):
                if c.symbol!=config.symbol or c.interval!=i:raise ValueError('Mixed candle identity')
                if previous is not None and c.timestamp<=previous:raise ValueError('Candles must be chronological and unique')
                previous=c.timestamp
                if c.confirmed and self.close(c)<=config.end:self.candles[i].append(c.model_copy(deep=True))
        # Immutable copies, sorted once. Availability is enforced at each clock step.
        self.evidence=sorted((e.model_copy(deep=True) for e in evidence),key=lambda e:e.known_at)
        self.engines={i:PatternEngine(self.phase5) for i in self.intervals}
        fingerprint=sha256(config.model_dump_json().encode()+self.phase5.model_dump_json().encode())
        self.code_version=code_digest();fingerprint.update(self.code_version.encode())
        for i in self.intervals:
            for c in self.candles[i]:fingerprint.update(c.model_dump_json().encode())
        for e in self.evidence:fingerprint.update(e.model_dump_json().encode())
        self.run_id=fingerprint.hexdigest()[:24]
        self.store=RunStore(root,self.run_id)
        self.simulator=ShadowSimulator(self.store,now=config.start)
        self.coverage=coverage or {}
        self.counts=dict(candles_processed=0,decision_snapshots=0,actionable_decisions=0,signals_created=0,
            plans_valid=0,plans_invalid=0,plans_incomplete=0,FULL=0,PARTIAL=0,INSUFFICIENT=0)
        self.evidence_index=0;self.current_evidence=None
        self.result_digest=sha256()
        self.last_entry_close=None

    @staticmethod
    def close(c):return c.timestamp+timedelta(minutes=int(c.interval))

    def observation(self,at):
        while self.evidence_index<len(self.evidence) and self.evidence[self.evidence_index].known_at<=at:
            self.current_evidence=self.evidence[self.evidence_index];self.evidence_index+=1
        row=self.current_evidence
        if row is None or row.known_at>at:return None,None
        values=[]
        for snapshot in (row.flow,row.derivatives):
            values.append(snapshot if snapshot is not None and snapshot.symbol==self.config.symbol and
                snapshot.interval==self.config.entry and causal(snapshot.model_dump(),row.known_at)
                and causal(snapshot.model_dump(),at) else None)
        return tuple(values)

    def chain(self,result,entry_frame,fidelity):
        if fidelity!='FULL':return
        signal=signal_from_decision(result,self.as_of)
        if signal is None or not self.store.event('signal',signal.id,self.as_of,signal.model_dump(mode='json')):return
        self.counts['signals_created']+=1
        plan=build_plan(signal,result,entry_frame,self.phase5)
        if plan is None:return
        self.store.event('plan',signal.id,self.as_of,plan.model_dump(mode='json'))
        self.counts['plans_'+plan.geometry_quality.lower()]+=1
        if plan.geometry_quality=='VALID':
            # Zone entry must be observed strictly AFTER the signal, even if its current price lies inside.
            sim_signal=signal.model_copy(update={'reference_price':None}) if plan.entry_price is None else signal
            self.simulator.accept(sim_signal,now=self.as_of,plan=plan)
        if self.simulator.failed:raise RuntimeError('Replay position persistence failed')

    def forward(self,candle):
        gap=self.last_entry_close is not None and candle.timestamp!=self.last_entry_close
        self.last_entry_close=self.as_of
        if not self.simulator.active_symbols:return
        if gap:
            with self.store.connect() as db:
                for p in self.simulator._active(db):
                    self.simulator._save(db,p.model_copy(update={'observation_gap':True}))
                db.commit()
        # Complete previous positions first. Pending zones are not guessed from intrabar extremes.
        self.simulator.observe_candle(candle.symbol,candle.timestamp,self.as_of,candle.low,candle.high,candle.close)
        self.simulator.expire(at=self.as_of)
        self.simulator.observe_price(candle.symbol,candle.close,self.as_of)
        if self.simulator.failed:raise RuntimeError('Replay simulation failed')

    def evaluate(self,flow,derivatives):
        cfg=self.config;setup=self.engines[cfg.setup];entry=self.engines[cfg.entry]
        if not setup.history or not entry.history:return
        histories={i:list(e.history) for i,e in self.engines.items()}
        mtf=context(histories,self.as_of,cfg.entry,self.phase5)
        frame=setup.history[-1].model_copy(update={'timestamp':self.as_of,'flow':flow,'derivatives':derivatives,
            'mtf':mtf,'live_book_as_of':None,'history_contiguous':setup.contiguous and
                (self.as_of-setup.history[-1].timestamp).total_seconds()<int(cfg.setup)*120})
        entry_frame=entry.history[-1].model_copy(update={'flow':flow,'derivatives':derivatives,'live_book_as_of':None})
        result=decide(frame,observed_patterns(setup,frame),histories[cfg.setup][:-1],self.phase5,
            entry_interval=cfg.entry,price=entry_frame.candle.close,entry_frame=entry_frame)
        fidelity,available,missing=fidelity_at(frame,entry_frame,self.phase5,entry.contiguous)
        event=dict(source='HISTORICAL_REPLAY',as_of=self.as_of.isoformat(),fidelity=fidelity,
            available_groups=available,missing_groups=missing,
            decision=result.model_dump(mode='json'),entry_candle_closed_at=entry.history[-1].timestamp.isoformat(),
            setup_candle_closed_at=setup.history[-1].timestamp.isoformat(),
            candle_evidence=dict(indicators=entry_frame.indicators.model_dump(mode='json'),
                volume_profile=frame.market.volume_profile.model_dump(mode='json'),
                swings=[s.model_dump(mode='json') for s in list(setup.structure.swings)[-12:]],
                structure_events=[e.model_dump(mode='json') for e in list(setup.structure.events)[-20:]]))
        self.store.event('decision',self.as_of.isoformat(),self.as_of,event)
        self.result_digest.update(json.dumps(event,sort_keys=True,separators=(',',':')).encode())
        self.counts['decision_snapshots']+=1;self.counts[fidelity]+=1
        self.counts['actionable_decisions']+=result.opportunity_state in {'VALID_SETUP','STRONG_SETUP'}
        self.chain(result,entry_frame,fidelity)

    def run(self,progress=None):
        started=time.perf_counter()
        # Bind interval inside each iterator; no future candle enters an engine early.
        streams=[iter((self.close(c),-int(c.interval),c) for c in rows) for rows in self.candles.values()]
        total=sum(len(v) for v in self.candles.values());processed=0;milestones=iter([10,25,50,75,100]);next_mark=next(milestones)
        merged=iter(heapq.merge(*streams,key=lambda row:(row[0],row[1])))
        from itertools import groupby
        for at,group in groupby(merged,key=lambda row:row[0]):
            self.as_of=at;rows=list(group)
            flow,derivatives=self.observation(at)
            for _,_,c in rows:
                histories={i:list(e.history) for i,e in self.engines.items()}
                self.engines[c.interval].update(c,flow=flow,derivatives=derivatives,
                    mtf=context(histories,at,self.config.entry,self.phase5))
                processed+=1
                if self.config.start<at<=self.config.end:self.counts['candles_processed']+=1
            if self.config.start<at<=self.config.end:
                entry=next((c for _,_,c in rows if c.interval==self.config.entry),None)
                if entry:
                    self.forward(entry);self.evaluate(flow,derivatives)
            if next_mark is not None and total and processed*100/total>=next_mark:
                if progress:progress(next_mark,processed,total,round(time.perf_counter()-started,2))
                next_mark=next(milestones,None)
        with self.store.connect() as db:
            positions=[json.loads(r[0]) for r in db.execute('SELECT payload FROM shadow_positions')]
        summary=dict(run_id=self.run_id,source='HISTORICAL_REPLAY',**self.config.model_dump(mode='json'),
            code_version=self.code_version,phase5_config=self.phase5.model_dump(mode='json'),**self.counts,positions_opened=sum(p['opened_at'] is not None for p in positions),
            positions_closed=sum(p['status']=='CLOSED' for p in positions),positions_expired=sum(p['status']=='EXPIRED' for p in positions),
            positions_still_open=sum(p['status']=='OPEN' for p in positions),positions_pending=sum(p['status']=='PENDING_ENTRY' for p in positions),
            evidence_coverage=self.coverage,decision_digest=self.result_digest.hexdigest(),
            duration_seconds=round(time.perf_counter()-started,3),candles_including_warmup=processed)
        with self.store.connect() as db:
            db.execute('INSERT INTO replay_runs VALUES(?,?)',(self.run_id,json.dumps(summary)));db.commit()
        (self.store.directory/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        return summary
