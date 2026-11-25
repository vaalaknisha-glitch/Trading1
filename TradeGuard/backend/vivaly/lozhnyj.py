"""Owner 25.11.2026 ~18:30 PC (card «Бумажные боты 1+2»): «Ложный перелом» (steps 23–26) on PAPER only: LP = the 20 coins the
models were trained on, LP2 = 17 liquid coins outside the training. Real never takes it (not in config.REAL_ACTIVE, not in
engine.real_rules). Spec: Claude Doc «Спецификация: два бумажных бота».

The signals come from the PC service E:\\VivaBook\\research\\idealnye_2026\\kod\\lozhnyj_live.py (the research code itself:
polka10 breaks and 38 features, polka12 models S / R / W / L of the month, E10L = mean rank of S, R, W in the top 10 % and
the liquidation model L outside its riskiest 30 %), written every 15 minutes to E:\\VivaBook\\lozhnyj\\signals.json.
A passing break -> a limit 1 noise unit deeper WITH the old trend (bet: the break is false), living until the break close
+ 30 min (fills on a touch, research polka13 kf1); take = +10 noise units from the limit (resting limit); no stop: the
emergency stop at 9 % from the entry (research: liquidation at 9 % = -100 USDT); 72 h from the fill -> at market.
Research (minute bars, 100 USDT x 10x): LP +8.97 / +16.83 / +17.96 USDT a trade (2026 / 2025 / 2024), w/o the 10 best days
of 2026 -1.79; LP2 +6.25 / +1.67 / +13.90 with liquidations 11-19 %."""
from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path

STRATEGY = 'lozhnyj'
TITLE = 'Ложный перелом'
ACCOUNTS = ('LP', 'LP2')
VERSION = 'lp-1'
HOLD_MIN = 4320              # 72 h from the fill
ESTOP_PCT = 9.0              # research liquidation 9 %
FRESH_S = 1200               # a signals file older than this is not traded
MARGIN = 100.0
LEVERAGE = 10
POSITIONS = 10


def signals_path():
    return Path(os.environ.get('LP_SIGNALS', r'E:\VivaBook\lozhnyj\signals.json'))


def account(row):
    return 'LP' if row.get('grp') == 'LP' else 'LP2'


def decision(row, now):
    """Paper decision of one passing signal row (None when it is not tradable now)."""
    w = int(row['tr'])
    lim, take = float(row['lim']), float(row['take'])
    if not (lim > 0 and take > 0) or w * (take - lim) <= 0:
        return None
    life = int(row['until'] - now)
    if life < 20:
        return None
    take_pct = round(w * (take / lim - 1) * 100, 4)
    return dict(target='scalp15', strategy=STRATEGY, t=now, model=row.get('model'), version=VERSION, recipe='lozhnyj_e10l',
                expected_pct=None, stop_pct=ESTOP_PCT, fixed_take_pct=take_pct, take_pct=take_pct, hold_min=HOLD_MIN,
                limit_price=lim, limit_s=life, fill_through=0.0, entry_v=lim, take_v=take, liq_v=float(row['liq']),
                signal_t=int(row['t']), signal_price=float(row['e']), typ=row.get('typ'), u_pct=row.get('u_pct'),
                rkS=row.get('rkS'), rkR=row.get('rkR'), rkW=row.get('rkW'), rkL=row.get('rkL'), rkE=row.get('rkE'),
                grp=row.get('grp'), wid=f"{row['sym']}:{row['t']}:{w}")


class Live:
    def __init__(self, store, settings, path=None):
        self.store, self.settings = store, settings
        self.path = path or signals_path()
        self.mtime = None
        self.sig = None
        self.done = set(store.get('lozhnyj_done', []) or []) if store is not None else set()   # wid of rows handled
        self.notes = deque(maxlen=80)
        self.counts = dict((store.get('lozhnyj_counts') if store is not None else None) or {})
        self.error = None
        self.launched = 0.0

    def keep(self):
        if self.store is not None:
            self.store.set('lozhnyj_done', sorted(self.done)[-500:])
            self.store.set('lozhnyj_counts', self.counts)

    def read(self, now):
        """True when the file changed and is fresh."""
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            self.error = 'нет файла сигналов (служба на ПК не запущена?)'
            return False
        if m == self.mtime:
            return False
        try:
            d = json.loads(open(self.path, encoding='utf-8').read())
        except (OSError, ValueError) as exc:
            self.error = f'файл сигналов не читается: {type(exc).__name__}'
            return False
        self.mtime, self.sig = m, d
        if now - float(d.get('t') or 0) > FRESH_S:
            self.error = 'файл сигналов старый'
            return False
        self.error = None if d.get('model_ok') else 'у службы нет модели этого месяца'
        return True

    def coins(self):
        return sorted((self.sig or {}).get('coins') or [])

    def todo(self, now):
        """Passing rows not handled yet, still alive: [(account, row)]."""
        out = []
        for r in (self.sig or {}).get('rows') or []:
            wid = f"{r['sym']}:{r['t']}:{int(r['tr'])}"
            if wid in self.done or now >= r['until']:
                continue
            if not r.get('ok'):
                self.done.add(wid)
                self.count('skip', now)
                continue
            out.append((account(r), r))
        return out

    def lock_age(self, now):
        try:
            return now - os.path.getmtime(self.path.parent / 'service.lock')
        except OSError:
            return None

    def launch(self, now):
        """Start the PC service (below normal, no window) when it does not run, at most once in 10 minutes."""
        s = self.settings
        if not s.lozhnyj_autostart or os.name != 'nt' or now - self.launched < 600:
            return False
        age = self.lock_age(now)
        if age is not None and age < 120:
            return False
        if not (os.path.exists(s.stakan3_python) and os.path.exists(s.lozhnyj_script)):
            self.error = 'нет программы службы на ПК: ' + s.lozhnyj_script
            return False
        import subprocess
        self.launched = now
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.path.parent / 'service_start.log', 'a', encoding='utf8')
        try:
            from . import procs
            env = dict(procs.without_blas_limit(), PYTHONIOENCODING='utf-8')
            subprocess.Popen([s.stakan3_python, s.lozhnyj_script, 'service'], cwd=os.path.dirname(s.lozhnyj_script),
                             stdout=log, stderr=log, creationflags=flags, env=env)
        finally:
            log.close()
        self.note('', 'служба сигналов запущена на ПК')
        return True

    def note(self, sym, text, **kw):
        self.notes.appendleft(dict(t=time.time(), symbol=sym, text=text, **kw))

    def count(self, what, now):
        day = time.strftime('%Y-%m-%d', time.gmtime(now + 7200))
        d = self.counts.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.counts)[:-7]:
            self.counts.pop(k, None)

    def status(self):
        sig = self.sig or {}
        rows = sig.get('rows') or []
        return dict(title=TITLE, version=VERSION, accounts=list(ACCOUNTS), error=self.error, made=sig.get('t'),
                    bar=sig.get('bar'), model=sig.get('model'), coins=len(sig.get('coins') or []),
                    rows=[dict(sym=r['sym'], grp=r.get('grp'), t=r['t'], side=r['side'], typ=r.get('typ'), ok=r.get('ok'),
                               rkE=r.get('rkE'), rkL=r.get('rkL'), lim=r.get('lim'), take=r.get('take')) for r in rows[-30:]],
                    notes=list(self.notes)[:40], counts=self.counts, hold_min=HOLD_MIN, estop_pct=ESTOP_PCT)
