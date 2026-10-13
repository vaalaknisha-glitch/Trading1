"""Separate offline runner reusing chronological replay, planner and simulator."""
import json
from hashlib import sha256
from datetime import timedelta
from backend.shadow.replay.engine import Replay, EvidenceAt, causal
from backend.patterns.multitimeframe import context
from backend.patterns.engine import observed_patterns
from backend.shadow.recorder import signal_from_decision
from backend.shadow.planner import build_plan
from backend.derivatives.state import price_oi, participation
from .profile import PROFILE, WARNING, REQUIRED, sanitize, decide_core
from .analytics import analytics


class ResearchReplay(Replay):
    def __init__(self, *args, **kwargs):
        # Sanitize before causal validation: live-only fields never enter a core
        # frame, detector, entry score or fingerprint. No global monkeypatching.
        kwargs['evidence'] = [EvidenceAt(known_at=e.known_at,flow=sanitize(e.flow,e.derivatives)[0],
            derivatives=sanitize(e.flow,e.derivatives)[1]) for e in kwargs.get('evidence',())]
        super().__init__(*args,**kwargs)
        with self.store.connect() as db:
            db.execute('CREATE TABLE research_identity(entity_id TEXT PRIMARY KEY, profile TEXT NOT NULL, coverage_flags TEXT NOT NULL)')
            db.execute('CREATE TABLE research_run_contract(profile TEXT NOT NULL, warning TEXT NOT NULL)')
            db.execute('INSERT INTO research_run_contract VALUES(?,?)',(PROFILE,WARNING));db.commit()
        self.pending_created = 0
        self.price_closes = {self.close(c):c.close for c in self.candles[self.config.entry]}

    def observation(self, at):
        flow, d = super().observation(at)
        if d and d.oi_timestamp and d.oi_timestamp<=at and d.oi.change_percent is not None:
            # Match closed prices to the SAME pair of 5m OI timestamps. All
            # closes <= at are observable, even before engine updates at this clock.
            b = d.oi_timestamp; a = b-timedelta(minutes=5)
            def boundary(t):
                return self.price_closes.get(t) if t<=at else None
            pa,pb = boundary(a),boundary(b)
            d = d.model_copy(update={'price_oi_state':price_oi(pb/pa-1 if pa and pb else None,d.oi.change_percent),
                'participation_state':participation(d.oi)})
        return flow,d

    def evaluate(self, flow, derivatives):
        cfg=self.config; setup=self.engines[cfg.setup]; entry=self.engines[cfg.entry]
        if not setup.history or not entry.history:return
        histories={i:list(e.history) for i,e in self.engines.items()}
        # All bars at this clock have now closed. Align OI price using only their
        # close values (no future candle open read at the decision boundary).
        if derivatives and derivatives.oi_timestamp==self.as_of:
            previous = self.price_closes.get(self.as_of-timedelta(minutes=5))
            derivatives=derivatives.model_copy(update={'price_oi_state':price_oi(
                entry.history[-1].candle.close/previous-1 if previous else None,derivatives.oi.change_percent)})
        mtf=context(histories,self.as_of,cfg.entry,self.phase5)
        frame=setup.history[-1].model_copy(update={'timestamp':self.as_of,'flow':flow,'derivatives':derivatives,'mtf':mtf,
            'live_book_as_of':None,'history_contiguous':setup.contiguous and entry.contiguous})
        entry_frame=entry.history[-1].model_copy(update={'flow':flow,'derivatives':derivatives,'live_book_as_of':None})
        result=decide_core(frame,observed_patterns(setup,frame),self.phase5,entry_frame=entry_frame,entry_interval=cfg.entry)
        missing=[k for k in REQUIRED if result.coverage_flags[k]!='READY']
        fidelity='INSUFFICIENT' if missing else 'FULL'
        event=dict(source='HISTORICAL_CORE_RESEARCH',profile=PROFILE,research_profile=PROFILE,
            coverage_flags=result.coverage_flags,as_of=self.as_of.isoformat(),fidelity='CORE_INCOMPLETE' if missing else 'CORE_COMPLETE',
            decision=result.model_dump(mode='json'),setup_candle_closed_at=setup.history[-1].timestamp.isoformat(),
            entry_candle_closed_at=entry.history[-1].timestamp.isoformat())
        self.store.event('decision',self.as_of.isoformat(),self.as_of,event)
        self.result_digest.update(json.dumps(event,sort_keys=True,separators=(',',':')).encode())
        self.counts['decision_snapshots']+=1;self.counts[fidelity]+=1
        self.counts['actionable_decisions']+=result.opportunity_state in {'VALID_SETUP','STRONG_SETUP'}
        self.chain(result,entry_frame,fidelity)

    def chain(self,result,entry_frame,fidelity):
        if fidelity!='FULL':return
        signal=signal_from_decision(result,self.as_of)
        if signal is None:return
        payload=signal.model_dump(mode='json')
        payload.update(source='HISTORICAL_CORE_RESEARCH',profile=PROFILE,research_profile=PROFILE,coverage_flags=result.coverage_flags)
        if not self.store.event('signal',signal.id,self.as_of,payload):return
        self.counts['signals_created']+=1
        with self.store.connect() as db:
            db.execute('INSERT INTO research_identity VALUES(?,?,?)',(signal.id,PROFILE,json.dumps(result.coverage_flags,sort_keys=True)));db.commit()
        plan=build_plan(signal,result,entry_frame,self.phase5)
        if plan is None:return
        self.store.event('plan',signal.id,self.as_of,dict(**plan.model_dump(mode='json'),profile=PROFILE,
            research_profile=PROFILE,coverage_flags=result.coverage_flags))
        self.counts['plans_'+plan.geometry_quality.lower()]+=1
        if plan.geometry_quality=='VALID':
            sim_signal=signal.model_copy(update={'reference_price':None}) if plan.entry_price is None else signal
            position=self.simulator.accept(sim_signal,now=self.as_of,plan=plan)
            self.pending_created+=bool(position and position.status=='PENDING_ENTRY')
        if self.simulator.failed:raise RuntimeError('Research simulation persistence failed')

    def run(self,progress=None):
        raw=super().run(progress)
        signals=list(self.store.events('signal'))
        with self.store.connect() as db:
            tags={r[0]:json.loads(r[1]) for r in db.execute('SELECT entity_id,coverage_flags FROM research_identity')}
            positions=[dict(**json.loads(r[0]),profile=PROFILE,research_profile=PROFILE,coverage_flags=tags[r[1]])
                for r in db.execute('SELECT payload,signal_id FROM shadow_positions ORDER BY id')]
        # Internal simulator schema is unchanged; export no price-unit gross PnL.
        for p in positions:
            p['source']='HISTORICAL_CORE_RESEARCH';p.pop('gross_pnl',None)
        exits={name:sum(p['exit_reason']==name for p in positions) for name in ('TP1','STOP','STOP_AMBIGUOUS')}
        funnel=dict(decision_snapshots=raw['decision_snapshots'],research_actionable=raw['actionable_decisions'],
            signals=raw['signals_created'],plans_valid=raw['plans_valid'],plans_invalid=raw['plans_invalid'],plans_incomplete=raw['plans_incomplete'],
            pending_entries_created=self.pending_created,pending_expired=raw['positions_expired'],positions_opened=raw['positions_opened'],
            positions_closed=raw['positions_closed'],positions_still_open=raw['positions_still_open'],positions_pending=raw['positions_pending'],exits=exits)
        summary=dict(profile=PROFILE,research_profile=PROFILE,source='HISTORICAL_CORE_RESEARCH',warning=WARNING,
            strict_live_equivalent='NOT_HISTORICALLY_TESTABLE_FOR_FULL_60D',run_id=raw['run_id'],code_version=raw['code_version'],
            requested=self.config.model_dump(mode='json'),config=self.phase5.model_dump(mode='json'),evidence_coverage=self.coverage,
            core_complete=raw['FULL'],core_incomplete=raw['INSUFFICIENT'],funnel=funnel,**analytics(positions,signals),decision_digest=raw['decision_digest'])
        summary['deterministic_hash']=sha256(json.dumps(dict(summary=summary,positions=positions,signals=signals),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        (self.store.directory/'positions.json').write_text(json.dumps(positions,indent=2),encoding='utf-8')
        (self.store.directory/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        # Replace base runner's generic metadata with the explicit research contract.
        with self.store.connect() as db:
            db.execute('UPDATE replay_runs SET payload=? WHERE run_id=?',(json.dumps(summary),self.run_id));db.commit()
        (self.store.directory/'runtime.json').write_text(json.dumps({'duration_seconds':raw['duration_seconds']}))
        report = '# Historical Core V1\n\n'+WARNING+'\n\nResearch only; strict live-equivalent replay is not historically testable for full 60d.\n\n'
        report += 'Requested: '+json.dumps(summary['requested'])+'\n\n```json\n'+json.dumps({k:summary[k] for k in ('funnel','performance','segments','excursions')},indent=2,ensure_ascii=False)+'\n```\n'
        (self.store.directory/'report.md').write_text(report,encoding='utf-8')
        return summary
