"""Versioned sequential exit models for experimental PAPER only.

A model drives exits only while its audit shows it clearly better than the rule exit without AI
(always KEEP); otherwise new PAPER positions get the rule exit (version RULE, no AI decisions) and new REAL
positions keep the last active model (the training teacher), which keeps training either way.
Each position retains its original version across later model replacements.
"""
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np

from .config import HOME
from .dynamic_exit import ACTIONS
from .exit_learning import ExitPolicy
from .store import dump

RULE = 'RULE'
# An AI exit must beat the rule exit by more than GATE_SE clustered standard errors on an audit of at least
# MIN_AUDIT_DAYS days and MIN_AUDIT_GROUPS entry times. Until 21.10 a successor only had to beat the previous
# model by any amount on one day, and no model was ever compared with the exit without AI.
GATE_SE = 2.0
MIN_AUDIT_DAYS = 3
MIN_AUDIT_GROUPS = 30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(dump(value), encoding='utf8')
    tmp.replace(path)


class PaperExitRouter:
    def __init__(self, legacy, settings, root=HOME/'paper_exit'):
        self.legacy, self.settings, self.root = legacy, settings, Path(root)
        self.policies = {}
        self.legacy_version = None
        self.legacy_identity = None
        self.error = None
        self.control = {}
        self.activation = {}
        self.reload_control()
        path = self.root/'activation.json'
        if path.exists():
            self.activation = json.loads(path.read_text(encoding='utf8'))

    @property
    def enabled(self):
        return bool(self.control.get('enabled'))

    def reload_control(self):
        path = self.root/'control.json'
        self.control = json.loads(path.read_text(encoding='utf8')) if path.exists() else {}

    def archive(self, bundle, source=None):
        folder = self.root/'versions'
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder/'writing.tmp'
        if source is None:
            joblib.dump(bundle, tmp)
        else:
            tmp.write_bytes(source.read_bytes())
        version = digest(tmp)
        path = folder/(version+'.joblib')
        if path.exists():
            if digest(path) != version:
                raise ValueError('Archived policy corrupt')
            tmp.unlink()
        else:
            tmp.replace(path)
        policy = ExitPolicy()
        policy.bundle = bundle
        self.policies[version] = policy
        return version

    def policy(self, version):
        if version not in self.policies:
            path = self.root/'versions'/(version+'.joblib')
            if len(version) != 64 or any(c not in '0123456789abcdef' for c in version):
                raise ValueError('Invalid exit version')
            if digest(path) != version:
                raise ValueError('Pinned policy missing or corrupt')
            p = ExitPolicy()
            p.bundle = joblib.load(path)
            self.policies[version] = p
        return self.policies[version]

    def version_for(self, *, real=False):
        version = self.activation.get('version', self.legacy_version)
        if real and version == RULE and self.activation.get('teacher_version'):
            # Owner's choice 23.10: REAL exits keep the last active AI model (the training teacher) while PAPER uses the rule.
            version = self.activation['teacher_version']
        return version

    def describe(self, *, real=False):
        """Short label for the panel: which exit new PAPER/REAL positions get and since when."""
        if not self.enabled or not self.activation:
            return None
        version = self.version_for(real=real)
        if version == RULE:
            return dict(mode=RULE, version=RULE, since=self.activation.get('activated_at'))
        try:
            created = self.policy(version).bundle['meta'].get('created')
        except (ValueError, OSError, KeyError):
            created = None
        return dict(mode='SEQUENTIAL_PAPER', version=version[:7], created=created)

    def pin(self, position, *, legacy=False, real=False):
        if not self.enabled or position.get('exit_policy_version'):
            return False
        version = self.legacy_version if legacy else self.version_for(real=real)
        if version is None:
            return False
        position['exit_policy_version'] = version
        position['exit_policy_mode'] = ('LEGACY' if legacy or version==self.legacy_version else
                                        RULE if version==RULE else 'SEQUENTIAL_PAPER')
        return True

    def load(self, positions):
        self.reload_control()
        if not self.enabled:
            return False
        changed = False
        try:
            if self.legacy.bundle and id(self.legacy.bundle) != self.legacy_identity:
                self.legacy_version = self.archive(self.legacy.bundle)
                self.legacy_identity = id(self.legacy.bundle)
            # Migration precedes activation: never assign a new model to an old position.
            for p in positions.values():
                changed = self.pin(p, legacy=True) or changed
            self._activate()
            self.error = None
        except Exception as exc:
            self.error = type(exc).__name__+': '+str(exc)
        return changed

    def _reject(self, root, report, reason):
        try:data_end = float(root.name.split('_')[0])
        except ValueError:data_end = time.time()
        rejected = dict(root=str(root), data_end=data_end, rejected_at=time.time(), audit=report.get('audit'), reason=reason)
        write_json(root/'rejected.json', rejected)
        self.control = {**self.control, 'last_rejected': rejected}
        if self.activation:
            self.control['pending_root'] = self.activation['experiment']
        write_json(self.root/'control.json', self.control)

    @staticmethod
    def beats_rule(audit, prefix):
        diff, se = audit.get(prefix+'_minus_rule_r'), audit.get(prefix+'_minus_rule_se')
        return diff is not None and se is not None and diff > GATE_SE*se

    def _activate(self):
        pending = self.control.get('pending_root')
        if not pending:
            return
        root = Path(pending)
        if (root/'validation_rejection.json').exists():
            raise ValueError('Experiment invalidated by correctness review')
        summary = root/'summary.json'
        if not summary.exists() or self.activation.get('experiment') == str(root) or (root/'rejected.json').exists():
            return
        report = json.loads(summary.read_text(encoding='utf8'))
        if report.get('state') != 'EVALUATED_NOT_DEPLOYED' or report.get('audit',{}).get('pairs',0) <= 0:
            raise ValueError('Sequential candidate has no completed audit')
        audit = report['audit']
        if 'candidate_minus_rule_r' not in audit:
            # Audited before the rule comparison existed: nothing proves the candidate, the current exit stays.
            return self._reject(root, report, 'NO_RULE_COMPARISON')
        if audit.get('utc_days',0) < MIN_AUDIT_DAYS or audit.get('time_groups',0) < MIN_AUDIT_GROUPS:
            return self._reject(root, report, 'AUDIT_TOO_SHORT')
        rule_active = self.activation.get('mode') == RULE
        candidate_ok = self.beats_rule(audit, 'candidate')
        teacher_ok = self.beats_rule(audit, 'teacher')
        if candidate_ok and (rule_active or not teacher_ok or audit['difference_r'] > 0):
            return self._activate_candidate(root, report)
        if teacher_ok and self.activation and not rule_active:
            # REAL exits follow this model too: the active model keeps driving exits while it beats the rule.
            return self._reject(root, report, 'NOT_BETTER_THAN_ACTIVE')
        if not self.activation:
            return self._reject(root, report, 'NOT_BETTER_THAN_RULE')
        if rule_active:
            return self._reject(root, report, 'NOT_BETTER_THAN_RULE')
        # The active model did not prove itself against the rule on fresh data: new positions get the rule exit.
        # It stays the training teacher, so later candidates keep learning and may still earn activation.
        self.activation = dict(version=RULE, mode=RULE, activated_at=time.time(), experiment=str(root),
                               teacher_version=self.activation.get('teacher_version', self.activation['version']),
                               audit=audit, reason='AI_NOT_BETTER_THAN_RULE', experimental=True, profitability_approved=False)
        write_json(self.root/'activation.json', self.activation)
        self.control = {**self.control, 'pending_root': str(root)}
        write_json(self.root/'control.json', self.control)

    def _activate_candidate(self, root, report):
        manifest = json.loads((root/'manifest.json').read_text(encoding='utf8'))
        info = json.loads((root/'candidate.json').read_text(encoding='utf8'))
        path = root/'candidate.joblib'
        sha = digest(path)
        if sha != info['sha256'] or sha != report['candidate_sha256']:
            raise ValueError('Sequential candidate hash mismatch')
        protocol = hashlib.sha256(dump(manifest).encode()).hexdigest()
        if protocol != info['protocol_sha256'] or protocol != report['protocol_sha256']:
            raise ValueError('Sequential protocol mismatch')
        if manifest.get('version') != 'FORCE_ACTION_THEN_REDECIDE_5M_V2':
            raise ValueError('Unknown sequential training target')
        bundle = joblib.load(path)
        if bundle['names'] != manifest['names'] or (self.legacy.bundle and bundle['names'] != self.legacy.bundle['names']):
            raise ValueError('Sequential feature schema differs')
        contract = bundle['meta']['contract']
        if set(contract) != {'initial_atr','trail_atr','reward_r','max_hold_hours','fee','slippage'}:
            raise ValueError('Sequential execution contract incomplete')
        if any(self.settings.model_dump()[k] != v for k,v in contract.items()):
            raise ValueError('Sequential execution settings differ')
        if set(bundle['models']) != set(ACTIONS[:-1]):
            raise ValueError('Sequential heads incomplete')
        width = len(bundle['names'])+9
        for model in bundle['models'].values():
            pred = model.predict(np.zeros((1,width)))
            if len(pred)!=1 or not np.isfinite(pred).all():
                raise ValueError('Invalid sequential prediction')
        version = self.archive(bundle,path)
        self.activation = dict(version=version, activated_at=time.time(), created=bundle['meta']['created'],
                               experiment=str(root), audit=report['audit'], mode='SEQUENTIAL_PAPER', gate='BETTER_THAN_RULE',
                               experimental=True, profitability_approved=False)
        write_json(self.root/'activation.json',self.activation)

    def decide(self, features, p, price, now, atr, *, research=True):
        if not self.enabled:
            return self.legacy.decide(features,p,price,now,atr,research=research)
        version = p.get('exit_policy_version')
        if not version:
            self.error = 'Position has no pinned exit version'
            return None
        if version == RULE:
            return None  # rule exit: stop, target, default trail and time limit only
        # A sequential version is always used as pinned. A legacy pin (no activation yet) keeps the caller's research flag:
        # PAPER passes True, REAL passes False so the legacy model that failed its audit does not drive real exits.
        legacy = p.get('exit_policy_mode') == 'LEGACY' or version == self.legacy_version
        try:
            result = self.policy(version).decide(features,p,price,now,atr,research=research if legacy else True)
            return {**result,'policy_version':version} if result else None
        except Exception as exc:
            self.error = type(exc).__name__+': '+str(exc)
            return None

    def status(self):
        progress = {}
        if self.control.get('pending_root'):
            path = Path(self.control['pending_root'])/'progress.json'
            if path.exists():
                progress = json.loads(path.read_text(encoding='utf8'))
        path=self.root/'next_training.json'
        next_training=json.loads(path.read_text(encoding='utf8')) if path.exists() else None
        return dict(enabled=self.enabled,state='ERROR' if self.error else self.activation.get('mode','SEQUENTIAL_PAPER') if self.activation and self.enabled else 'WAITING' if self.enabled else 'LEGACY',
                    error=self.error,activation=self.activation,progress=progress,automatic_retraining=self.enabled,
                    next_training=next_training,last_rejected=self.control.get('last_rejected'),
                    models=dict(paper=self.describe(), real=self.describe(real=True)),
                    note='Experimental PAPER; immutable version per position; REAL exits use the same version, or the last AI model while PAPER uses the rule')


if __name__=='__main__':
    import argparse,sqlite3
    from .config import Settings
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if not args.prepare:raise SystemExit('Use --prepare to validate and stage PAPER activation')
    with sqlite3.connect(f'file:{(HOME/"state.sqlite").as_posix()}?mode=ro',uri=True) as db:
        row=db.execute("SELECT v FROM kv WHERE k='settings'").fetchone()
    settings=Settings(**(json.loads(row[0]) if row else {}))
    legacy=ExitPolicy();legacy.load()
    root=HOME/'paper_exit'
    write_json(root/'control.json',dict(enabled=True,pending_root=str(HOME/'sequential_exit_v2')))
    router=PaperExitRouter(legacy,settings,root);router.load({})
    if router.error or not router.activation:
        raise SystemExit(router.error or 'Sequential model not complete')
    print(dump(dict(prepared=True,version=router.activation['version'],scope='PAPER_ONLY')))
