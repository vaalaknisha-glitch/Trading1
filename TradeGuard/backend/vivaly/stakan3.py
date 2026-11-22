"""Owner 22.11.2026 17:43 PC (thread «Обучить XGBoost на паттернах 2026 (v3)»): «Стакан v3» on paper and real («ставим её на
бумагу и на реал, как я говорил выше»: real without a stop, takes by levels like the triangle — parts closed by limit,
pulled up, part closed where the trade does not even reach break-even; up to 3 days, preferably 24 h, intraday).

The research: XGBoost on the per-second book, flow and liquidations of 104 coins (+ BTC and the mean of all coins at the same
moment, coin id), retrained every day, 08–21.11 walk-forward: 2107 real trades, +7.26 USDT a trade at 100 USDT x 10x,
random moments -0.86 (0 of 100 runs as good), random candidates at the model's moments +7.03 (the model picks WHEN, not the
side). Ticks of 24 trades confirmed the fills. 10 places at once: +3.88 (without the 3 best days -1.25).

The model runs OUTSIDE the bot, on the owner's PC with the research code itself (E:\\VivaBook\\research\\idealnye_2026\\kod\\
stakan3_live.py, venv with numba + xgboost + GPU; the replay of 20.11 gave the research rows exactly). Every 15 minutes it
writes <recordings dir>\\stakan3\\signals.json: every candidate limit (coin, side, price, zone, up to 4 ladder levels) with
the expected R of the three REAL plans. This module only reads it and does what the research sim (v3sim.run) did:
- a coin without an order / trade: the candidate with the best expected R > 0 (and its best plan) -> a limit at its price,
  living up to 4 h (VALID); it fills once the price traded 0.03 % past it (THROUGH);
- a waiting limit stays at the next 15-minute boundary only while a candidate of the same side within 0.15 zone of it still
  has an expected R > 0 for its plan, else it is withdrawn;
- one order / trade per coin; the next one after the trade ended.
Exit (paper = real): the ladder of up to 4 levels ahead, an equal part closed by limit at each level (the last level closes
the rest); plan 1 «БУ после 1-го уровня + перетяжка»: after the first level the stop goes to the entry +0.10 %, from the
second level to the previous level; plan 2 also «подзакрыть ½ в БУ»: a trade that was >= 3 zones against before any level
closes half at the entry +0.10 % when the price comes back (the rest spread over the levels); no stop of the strategy, only
the emergency stop 9 % against (before the liquidation at 10x); closed at market after 24 h (HOLD_MIN).
Paper S3: up to Settings.stakan3_positions (30) x 100 USDT x 10x. Real: only when ticked in the panel and armed by the owner."""
from __future__ import annotations

import json
import os
import time
from collections import deque

ACCOUNT = 'S3'
STRATEGY = 'stakan3'
TITLE = 'Стакан v3: 104 монеты'
VERSION = 's3-1'
VALID_S = 240 * 60          # v3.VALID: a limit lives up to 4 h
KEEP_BUF = 0.15             # v3sim: the same candidate = same side, price within 0.15 zone
THROUGH = 0.0003            # v3.THROUGH
ESTOP_PCT = 9.0             # v3book100.ESTOP
HOLD_MIN = 1440             # 24 h
BE_OFF = 0.10               # v3.BE_OFF: break-even = entry + 0.10 %
FRESH_S = 600               # a signals file older than this is not traded
PLANS = ({'be': 0, 'pull': 0, 'rescue': 0}, {'be': 1, 'pull': 1, 'rescue': 0}, {'be': 1, 'pull': 1, 'rescue': 1})
PLAN_RU = ('лесенка по уровням', 'лесенка + БУ после 1-го уровня + перетяжка', 'лесенка + БУ + перетяжка + ½ в БУ')


def signals_path():
    from .book_recorder import data_root
    from .config import HOME
    return (data_root() or HOME) / 'stakan3' / 'signals.json'


def best_row(rows):
    """v3sim.run: among the coin's candidates the one with the highest expected R over its best plan; (row, plan) or None"""
    best = None
    for r in rows:
        ev = r.get('ev') or []
        if not ev:
            continue
        p = max(range(len(ev)), key=lambda i: ev[i])
        if ev[p] > 0 and (best is None or ev[p] > best[0]):
            best = (ev[p], r, p)
    return (best[1], best[2]) if best else None


def keeps(rows, side, entry, buf, plan):
    """v3sim.run: a waiting limit stays while a candidate of the same side within 0.15 zone has an expected R > 0 for its plan"""
    for r in rows:
        ev = r.get('ev') or []
        if int(r['side']) == side and abs(float(r['entry']) - entry) <= KEEP_BUF * buf and plan < len(ev) and ev[plan] > 0:
            return True
    return False


def ladder_state(decision, entry, opened):
    """The ladder of a filled trade (kept in the position, so a restart keeps it)."""
    d = decision
    side = 1 if d['side_n'] > 0 else -1
    lv = [float(x) for x in d['lv']]
    pl = PLANS[int(d['plan'])]
    return dict(side=side, e=float(entry), lv=lv, nlv=len(lv), k=0, done=0.0, w=1.0 / max(1, len(lv)), madv=0.0, resc=False,
                be=pl['be'], pull=pl['pull'], rescue=pl['rescue'], R3=3.0 * float(d['buf']),
                bep=float(entry) * (1 + side * BE_OFF / 100), jf=int(opened) // 60 * 60)


def minute(L, t, h, l, stop, thr=THROUGH):
    """One closed minute (open time t, high h, low l) of a trade with ladder state L (v3book100.sim_ladder, after its stop
    check: the stop itself is the paper's / the exchange's). Returns the actions in order:
    ('part', price, fraction of the ORIGINAL size, reason), ('stop', new stop), ('rescue', price, fraction of the original);
    the last level closes the rest ('part' with the remaining fraction). The fill minute counts only for the adverse move.
    A level counts once the price traded thr past it (the tick check of 24 trades: +7.26 -> +7.23 USDT a trade)."""
    out = []
    if t < L['jf']:
        return out
    sd, e = L['side'], L['e']
    if t > L['jf']:
        cur = stop
        while L['k'] < L['nlv'] and ((sd > 0 and h >= L['lv'][L['k']] * (1 + thr)) or (sd < 0 and l <= L['lv'][L['k']] * (1 - thr))):
            k = L['k']
            last = k == L['nlv'] - 1
            frac = (1.0 - L['done']) if last else L['w']
            out.append(('part', L['lv'][k], frac, 'LEVEL_%d' % (k + 1)))
            L['done'] += frac
            L['k'] += 1
            if L['be'] == 1 and L['k'] == 1:
                cur = max(cur, L['bep']) if sd > 0 else min(cur, L['bep'])
            if L['pull'] == 1 and L['k'] >= 2:
                pv = L['lv'][L['k'] - 2]
                cur = max(cur, pv) if sd > 0 else min(cur, pv)
        if L['k'] >= L['nlv']:
            return out
        if cur != stop:
            out.append(('stop', cur))
        if L['rescue'] == 1 and not L['resc'] and L['k'] == 0 and L['madv'] >= L['R3']:
            if (sd > 0 and h >= L['bep']) or (sd < 0 and l <= L['bep']):
                out.append(('rescue', L['bep'], 0.5))
                L['done'] += 0.5
                L['resc'] = True
                L['w'] = (1.0 - L['done']) / L['nlv']
    ad = (e - l) if sd > 0 else (h - e)
    if ad > L['madv']:
        L['madv'] = ad
    return out


class Live:
    """The signals of the service and the strategy's notes for the panel."""

    def __init__(self, store, settings, path=None):
        self.store, self.settings = store, settings
        self.path = path or signals_path()
        self.mtime = None
        self.sig = None              # the last signals file
        self.T = None                # its 15-minute boundary, once traded
        self.by_sym = {}
        self.err_syms = set()
        self.notes = deque(maxlen=80)
        # owner 22.11: kept in the base, so a restart of the bot does not zero «за сегодня» (thread «Проверить пульт на баги»)
        saved = (store.get('stakan3_counts') if store is not None else None) or {}
        self.counts = dict(saved.get('counts') or {})
        self.e3_day = dict(saved.get('e3_day') or {})   # owner 22.11 22:24 PC: the E3 filter in the panel — per PC day
        self.e3_T = saved.get('e3_T')                   # the last boundary counted (a restart re-reads the same file)
        self.error = None
        self.launched = 0.0

    def read(self, now):
        """True when a NEW 15-minute boundary arrived (fresh file)."""
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            self.error = 'нет файла сигналов (сервис на ПК не запущен?)'
            return False
        if m == self.mtime:
            return False
        try:
            d = json.loads(open(self.path, encoding='utf-8').read())
        except (OSError, ValueError) as exc:
            self.error = f'файл сигналов не читается: {type(exc).__name__}'
            return False
        self.mtime = m
        self.sig = d
        if d.get('T') == self.T or now - float(d.get('made') or 0) > FRESH_S:
            return False
        self.T = d['T']
        self.error = None
        e3 = d.get('e3')
        if e3 and d['T'] != self.e3_T:
            self.e3_T = d['T']
            day = time.strftime('%Y-%m-%d', time.gmtime(float(d['T']) + 7200))
            c = self.e3_day.setdefault(day, {'skip': 0, 'pass': 0, 'cycles': 0})
            c['skip'] += int(e3.get('skipped') or 0); c['pass'] += len(d.get('rows') or []); c['cycles'] += 1
            for k in sorted(self.e3_day)[:-3]:
                self.e3_day.pop(k, None)
            self.keep()
        # owner 22.11 18:45 PC: a coin the service could not compute (Binance limit, no book) keeps its limit as it is
        self.err_syms = set(d.get('errors') or {})
        by = {}
        for r in d.get('rows') or []:
            by.setdefault(r['sym'], []).append(r)
        self.by_sym = by
        return True

    def coins(self):
        """The model's coins (the service lists them in every file): the feed watches them too."""
        return list((self.sig or {}).get('syms') or [])

    def lock_age(self, now):
        """Seconds since the service last touched its lock (every 30 s while it runs), None without a lock."""
        try:
            return now - os.path.getmtime(self.path.parent / 'service.lock')
        except OSError:
            return None

    def launch(self, now):
        """Start the service on the PC (below normal priority, no window) when it does not run: no lock or a lock older
        than 5 minutes, at most once in 10 minutes. Returns True when it was started."""
        s = self.settings
        if not s.stakan3_autostart or os.name != 'nt' or now - self.launched < 600:
            return False
        age = self.lock_age(now)
        if age is not None and age < 300:
            return False
        if not (os.path.exists(s.stakan3_python) and os.path.exists(s.stakan3_script)):
            self.error = 'нет программы сервиса на ПК: ' + (s.stakan3_script if os.path.exists(s.stakan3_python) else s.stakan3_python)
            return False
        import subprocess
        self.launched = now
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.path.parent / 'service_start.log', 'a', encoding='utf8')
        try:
            from . import procs
            env = dict(procs.without_blas_limit(), PYTHONIOENCODING='utf-8')
            subprocess.Popen([s.stakan3_python, s.stakan3_script, 'service'], cwd=os.path.dirname(s.stakan3_script),
                             stdout=log, stderr=log, creationflags=flags, env=env)
        finally:
            log.close()
        self.note('', 'сервис сигналов запущен на ПК')
        return True

    def rows(self, sym):
        return self.by_sym.get(sym, [])

    def stale(self, now):
        """seconds since the service last wrote, None when never"""
        if not self.sig:
            return None
        return now - float(self.sig.get('made') or 0)

    def note(self, sym, text, **kw):
        self.notes.appendleft(dict(t=time.time(), symbol=sym, text=text, **kw))

    def count(self, what, now):
        day = time.strftime('%Y-%m-%d', time.gmtime(now + 7200))
        c = self.counts.setdefault(day, {})
        c[what] = c.get(what, 0) + 1
        for k in sorted(self.counts)[:-3]:
            self.counts.pop(k, None)
        self.keep()

    def keep(self):
        try:
            if self.store is not None:
                self.store.set('stakan3_counts', dict(counts=self.counts, e3_day=self.e3_day, e3_T=self.e3_T))
        except Exception:
            pass

    def status(self):
        s = self.sig or {}
        now = time.time()
        return dict(title=TITLE, version=VERSION, T=s.get('T'), made=s.get('made'), model=s.get('model'), coins=s.get('coins'),
                    cand=s.get('cand'), signals=len(s.get('rows') or []), sec=s.get('sec'), plans=list(PLAN_RU),
                    stale_s=round(self.stale(now)) if self.sig else None, error=self.error, notes=list(self.notes)[:40],
                    counts=self.counts, valid_min=VALID_S // 60, hold_min=HOLD_MIN, estop_pct=ESTOP_PCT,
                    positions=self.settings.stakan3_positions, service=s.get('version'), e3=s.get('e3'),
                    e3_today=self.e3_day.get(time.strftime('%Y-%m-%d', time.gmtime(now + 7200))))
