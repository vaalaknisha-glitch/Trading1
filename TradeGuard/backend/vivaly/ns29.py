"""Owner 27.11.2026 02:14 PC (thread «Запустить НС-29 в пульте на бумаге и реале»): «закинь пока отдельный NS-29 в
торговую панель на бумагу и на реал … на реале поставлю там $5».

НС-29 = the step-96 neural net of thread «Найти идеальные быстрые сделки» (a 5-start TabM ensemble + candle encoder on 25
checklist numbers and 4 x 32 candles of 15m / 1h / 4h / 1d, trained on 2025 + 2026; the bot uses its November copy, trained
up to 30.10.2026). Research Apr–Nov 2026 (months the net had not seen): top 3 % of its estimates = 949 trades, ~4 a day,
+1.27 % a trade after fees, without the 3 best days +0.85 %, 6 of 8 months in plus, longs 38 %; opposite side -1.1 %,
random moment of the same coin and month -0.11 %. Its plus needs many trades at once (median 6 open on one side).

The net runs OUTSIDE the bot, on the owner's PC (scripts/ns29_live.py with the research venv: torch), and every 15
minutes writes <ns29_dir>\\signals.json: for each of its 30 coins the best of 18 actions (side x stop 1/2/3 ATR(1h) x exit
E1/E2/E3) with the net's estimate and whether it passes the top-3 % threshold. This module only reads it; the engine does
what the research sim (sim97.py, E1) did, paper and real alike:
- a passing signal with exit E1 on a coin without an НС-29 trade -> entry at market right after the 15-minute boundary
  (the file is traded only while it is at most FRESH_S old after its boundary);
- stop = k x ATR(1h), at most 9 % of the price (and never beyond the liquidation), take = 2 stops as a resting limit,
  closed at market after 48 h (HOLD_MIN);
- one trade per coin until it ends; E2 / E3 (0.2 % of the research trades) and the coins in Settings.ns29_skip (TON: it
  stands still in November) are not traded.
Paper NS29: up to Settings.ns29_positions x 100 USDT x 10x. Real: only when ticked in the panel and armed by the owner."""
from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path

ACCOUNT = 'NS29'
STRATEGY = 'ns29'
TITLE = 'Нейросеть НС-29'
VERSION = 'ns29-1'
HOLD_MIN = 2880             # 48 h (sim97.HOLD)
FRESH_S = 300               # a signals file is traded at most 5 min after its 15-minute boundary
EXIT_RU = {1: 'весь объём на тейке 2 стопа', 2: '½ на 1 стопе, БУ, остаток 3 стопа', 3: '½ на 1 стопе, БУ, остаток 24 ч'}


class Live:
    """The signals of the PC service and the strategy's notes for the panel."""

    def __init__(self, store, settings, path=None):
        self.store, self.settings = store, settings
        self.path = Path(path or settings.ns29_signals)
        self.mtime = None
        self.sig = None              # the last signals file
        self.T = None                # its 15-minute boundary, once traded
        self.rows = []
        self.notes = deque(maxlen=80)
        saved = (store.get('ns29_counts') if store is not None else None) or {}
        self.counts = dict(saved.get('counts') or {})
        self.error = None
        self.launched = 0.0

    def read(self, now):
        """True when a NEW 15-minute boundary arrived and its file is fresh enough to trade."""
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            self.error = 'нет файла сигналов (сервис НС-29 на ПК не запущен?)'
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
        self.error = None
        if d.get('T') == self.T:
            return False
        self.T = d.get('T')
        self.rows = list(d.get('rows') or [])
        if now - float(d.get('T') or 0) > FRESH_S:
            self.note('', f'сигналы опоздали ({round(now - float(d.get("T") or 0))} с после границы 15 мин): не торгуются')
            return False
        return True

    def todo(self):
        """The passing E1 signals, the best estimate first."""
        skip = {str(x).upper() for x in (self.settings.ns29_skip or [])}
        out = [r for r in self.rows if r.get('passed') and int(r.get('exit') or 0) == 1
               and str(r.get('coin') or '').upper() not in skip]
        return sorted(out, key=lambda r: -float(r.get('bv') or 0))

    def coins(self):
        """The net's coins (the service lists them in every file): the feed watches them too."""
        return list((self.sig or {}).get('syms') or [])

    def lock_age(self, now):
        try:
            return now - os.path.getmtime(self.path.parent / 'service.lock')
        except OSError:
            return None

    def launch(self, now):
        """Start the service on the PC (below normal priority, no window) when it does not run: no lock or a lock older
        than 5 minutes, at most once in 10 minutes. Returns True when it was started."""
        s = self.settings
        if not s.ns29_autostart or os.name != 'nt' or now - self.launched < 600:
            return False
        age = self.lock_age(now)
        if age is not None and age < 300:
            return False
        if not (os.path.exists(s.ns29_python) and os.path.exists(s.ns29_script)):
            self.error = 'нет программы сервиса на ПК: ' + (s.ns29_script if os.path.exists(s.ns29_python) else s.ns29_python)
            return False
        import subprocess
        self.launched = now
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.path.parent / 'service_start.log', 'a', encoding='utf8')
        try:
            from . import procs
            env = dict(procs.without_blas_limit(), PYTHONIOENCODING='utf-8', NS29_DIR=str(self.path.parent))
            subprocess.Popen([s.ns29_python, s.ns29_script, 'service'], cwd=os.path.dirname(s.ns29_script),
                             stdout=log, stderr=log, creationflags=flags, env=env)
        finally:
            log.close()
        self.note('', 'сервис НС-29 запущен на ПК')
        return True

    def stale(self, now):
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
        try:
            if self.store is not None:
                self.store.set('ns29_counts', dict(counts=self.counts))
        except Exception:
            pass

    def status(self):
        s = self.sig or {}
        now = time.time()
        rows = sorted(s.get('rows') or [], key=lambda r: -float(r.get('bv') or 0))
        top = [dict(coin=r.get('coin'), side=r.get('side'), k=r.get('k'), exit=r.get('exit'), bv=r.get('bv'),
                    passed=r.get('passed'), stop_pct=r.get('stop_pct'), take_pct=r.get('take_pct')) for r in rows[:8]]
        return dict(title=TITLE, version=VERSION, T=s.get('T'), made=s.get('made'), model=s.get('model'), coins=s.get('coins'),
                    thr=s.get('thr'), signals=s.get('signals'), sec=s.get('sec'), service=s.get('version'),
                    errors=s.get('errors') or {}, top=top, stale_s=round(self.stale(now)) if self.sig else None,
                    error=self.error, notes=list(self.notes)[:40], counts=self.counts, hold_min=HOLD_MIN,
                    positions=self.settings.ns29_positions, skip=list(self.settings.ns29_skip or []), exits=EXIT_RU)


def decision(r, now, T, model=None):
    """The decision of a signal row (paper and real alike): market entry, stop k x ATR(1h) <= 9 % (as % of the price at the
    boundary), take 2 stops, 48 h."""
    stop = float(r['stop_pct'])
    take = float(r['take_pct'])
    return dict(target='scalp15', strategy=STRATEGY, market=True, t=now, model=model, version=VERSION, recipe='ns29_e1',
                expected_pct=round(float(r['bv']), 4), stop_pct=stop, stop_cap_liq=True, fixed_take_pct=take, take_pct=take,
                hold_min=HOLD_MIN, act=int(r['act']), k=int(r['k']), exit=int(r['exit']), side_n=int(r['side']),
                signal_price=float(r['price']), atr1h=float(r['atr1h']), T=T, bv=float(r['bv']))
