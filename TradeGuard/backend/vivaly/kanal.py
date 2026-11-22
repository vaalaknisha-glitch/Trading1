"""Owner 21.11.2026 15:14 PC (thread «Разработать стратегию канала»): «Канал: модель 20 %» on paper and real, «все равно
поставь» even though the strict 1-minute check found no edge (2025 -1.9, 2026 -1.2 USDT a trade at 100 x 10x, random alike).

What it does (the research version v22/v28 «модель 20 % + ATR >= 2 % + без крупных + цена < 10 + запрет 1h»):
- 15-minute channels of every coin of the bot's list (kanal_core.Scan = the research code): inside a channel a limit for the
  next 15 minutes ON the fitted line, stop behind the line, take = the first target of the research ladder;
- the model (LightGBM, kanal_train.py, retrained weekly on strict labels) scores the limit for every 5-minute part of the
  15 minutes (its feature mv depends on the fill bar); the limit stands in a 5-minute part only when the score is in the top
  20 % (threshold of the honest walk-forward), else it is withdrawn;
- filters: hourly range (mean (H - L) / C of the last 14 hours) >= 2 %, not a big coin (kanal_core.MAJORS), price < 10,
  median daily turnover >= kanal_min_turnover_usdt, and no 1-hour channel fill of the same side in the last hour without one
  of the other side (research: such trades were worse; the test used +-60 min, live only the past);
- paper KN: 10 x 100 USDT x 10x, the limit fills once the price traded 0.05 % past it (research pen >= 0.05 %), stop behind
  the line, take = first target, 3 days;
- real (owner 14:44 PC): the same limit; NO stop of the strategy (only the emergency stop just before this coin's liquidation),
  the take as a trailing stop on Binance (TRAILING_STOP_MARKET, activation at the take, callback kanal_trail_cb %), no timer.

The bars come from Binance klines (15m, 1h, 5m), so a missing minute of the stream cannot change them. The channel state is
rebuilt after a restart by replaying the last WARM bars (it resets at every pivot bar, so the replay gives the same state)."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import kanal_core as KC
from . import kanal_train as KT

ACCOUNT = 'KN'
STRATEGY = 'kanal'
TITLE = 'Канал: модель 20 %'
VERSION = 'v28'
Q15 = 900
HOUR = 3600
FIVE = 300
DAYS15 = 25            # 15-minute history: daily range of 14 days + the 360-bar lookback of the anchor tails
DAYS1H = 35            # 1-hour history: daily range + 360 hours of the 1-hour channels + 30 days of turnover
WARM = 200             # bars replayed to rebuild the channel state
ATR_MIN = 2.0          # % hourly range
PRICE_MAX = 10.0
FILL_THROUGH = 0.0005  # research pen >= 0.05 %
HOLD_MIN = 4320        # 3 days (research label)
MARGIN = 100.0
LEVERAGE = 10
POSITIONS = 10


def kl(rows, end):
    """Binance klines -> array (open time s, o, h, l, c, quote volume) of the bars closed by `end` (s)."""
    r = [[float(x[0]) / 1000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7]), float(x[6]) / 1000]
         for x in rows or []]
    r = np.array([x for x in r if x[6] < end], float).reshape(-1, 7)
    return r[:, :6]


def merge(old, new, keep):
    """Rows (t, o, h, l, c, q): old + new, the newest copy of a bar wins, sorted, the last `keep`."""
    r = new if old is None or not len(old) else (np.vstack([old, new]) if len(new) else old)
    if not len(r):
        return np.zeros((0, 6))
    _, i = np.unique(r[:, 0][::-1], return_index=True)
    r = r[::-1][i]
    return r[np.argsort(r[:, 0])][-keep:]


class Chan:
    """The channels of one coin on one timeframe: the bars, the scan (state), the orders for the next bar."""

    def __init__(self, tf):
        self.tf = tf
        self.rows = np.zeros((0, 6))
        self.scan = KC.Scan(tf)
        self.last = None          # open time of the last bar stepped
        self.orders = []          # the limits for the bar opening at last + tf

    def put(self, rows, keep):
        """New bars; the oldest beyond `keep` go. The scan keeps its channels by bar index: they move with the trim."""
        old = self.rows[:, 0]
        self.rows = merge(self.rows, rows, keep)
        if len(old) and len(self.rows):
            gone = int(np.searchsorted(old, self.rows[0, 0]))          # old bars that went at the front
            if gone:
                for up, ch in self.scan.cur.items():
                    if ch is not None:
                        ch['i'] -= gone
                        if ch['i'] < 0:
                            self.scan.cur[up] = None

    def arrays(self):
        r = self.rows
        return r[:, 0].astype(np.int64), r[:, 1], r[:, 2], r[:, 3], r[:, 4]

    def step(self, warm=False):
        """Step every closed bar after `last` (a fresh start: replay the last WARM bars); orders = the last bar's."""
        T, O, H, L, C = self.arrays()
        if len(T) < 300:
            return []
        if self.last is not None and int(T[-1]) <= self.last:
            return self.orders
        ad = KC.daily_ad(T, H, L, C)
        isP = self.scan.prepare(H, L)
        if self.last is None:
            first = max(60, len(T) - WARM)
        else:
            first = int(np.searchsorted(T, self.last, side='right'))
            if len(T) - first > WARM:              # a long gap: rebuild
                self.scan = KC.Scan(self.tf)
                isP = self.scan.prepare(H, L)
                first = max(60, len(T) - WARM)
        out = []
        for n in range(first, len(T)):
            out = self.scan.step(T, O, H, L, C, n, ad, isP)
        self.last = int(T[-1])
        self.orders = out
        return out


class Live:
    def __init__(self, store, settings):
        self.store, self.settings = store, settings
        self.q15: dict = {}            # coin -> Chan(900)
        self.h1: dict = {}             # coin -> Chan(3600)
        self.loading: set = set()
        self.running: set = set()      # coins whose step runs now (one at a time per coin)
        self.failed: dict = {}
        self.fills1h: dict = store.get('kanal_fills1h', {}) or {}       # coin -> [[t, sd], ...] of the last 2 hours
        self.done5: dict = {}                                            # coin -> the last 5-minute boundary handled
        self.recent = store.get('kanal_recent', []) or []
        self.stats = store.get('kanal_stats', {}) or {}
        self.model = None
        self.model_mtime = None
        self.meta = {}
        self.coins_written = 0.0
        self.last_gate: dict = {}      # coin -> what the last gate saw (for the page)

    # ------------------------------------------------------------------ journal
    def note(self, sym, what, **kw):
        self.recent.append(dict(t=round(time.time()), symbol=sym, what=what, **kw))
        self.recent = self.recent[-80:]

    def count(self, what, now=None):
        day = time.strftime('%Y-%m-%d', time.localtime(now or time.time()))
        d = self.stats.setdefault(day, {})
        d[what] = d.get(what, 0) + 1
        for k in sorted(self.stats)[:-7]:
            del self.stats[k]

    def save(self):
        self.store.set('kanal_fills1h', self.fills1h)
        self.store.set('kanal_recent', self.recent[-80:])
        self.store.set('kanal_stats', self.stats)

    def training(self):
        try:
            return json.loads(KT.STATE.read_text(encoding='utf8'))
        except (OSError, ValueError):
            return {}

    def status(self):
        m = self.meta or {}
        orders = [dict(symbol=s, side='LONG' if o['sd'] == 1 else 'SHORT', lim=o['lim'], st=o['st'], kind=o['kind'], tn=o['tn'])
                  for s, c in self.q15.items() for o in c.orders]
        return dict(title=TITLE, version=VERSION, coins=len(self.q15), loading=len(self.loading), orders=orders[:60],
                    n_orders=len(orders), recent=self.recent[-40:], stats=self.stats, model_ok=self.model is not None,
                    trained=m.get('trained'), threshold=m.get('threshold'), trades=m.get('trades'), months=m.get('months'),
                    train=self.training(), atr_min=ATR_MIN, price_max=PRICE_MAX, trail_cb=self.settings.kanal_trail_cb,
                    gates=list(self.last_gate.values())[-30:])

    # ------------------------------------------------------------------ model
    def load_model(self):
        """The weekly model (kanal_train.py): loaded again when its file changed. True when a model is there."""
        try:
            mt = KT.MODEL.stat().st_mtime
        except OSError:
            self.model = None
            return False
        if mt != self.model_mtime:
            try:
                import lightgbm as lgb
                self.model = lgb.Booster(model_file=str(KT.MODEL))
                self.meta = json.loads(KT.META.read_text(encoding='utf8'))
                self.model_mtime = mt
            except Exception:
                self.model = None
                self.model_mtime = None
                raise
        return self.model is not None

    def write_coins(self, universe, now):
        """The bot's list for the trainer (once a day)."""
        if not universe or now - self.coins_written < 86400:
            return
        try:
            KT.DIR.mkdir(parents=True, exist_ok=True)
            tmp = KT.COINS_FILE.with_suffix('.tmp')
            tmp.write_text(json.dumps(sorted(universe)), encoding='utf8')
            os.replace(tmp, KT.COINS_FILE)
            self.coins_written = now
        except OSError:
            pass

    def train_due(self, now):
        """A training is due: no model, or the model is a week old (and no training holds the lock)."""
        if KT.LOCK.exists() and now - KT.LOCK.stat().st_mtime < 6 * 3600:
            return False
        st = self.training()
        if st.get('status') == 'error' and now - (st.get('finished') or 0) < 3 * 3600:
            return False                       # a failed run: again in 3 hours
        try:
            age = now - KT.MODEL.stat().st_mtime
        except OSError:
            return now - (st.get('t') or 0) > 3 * 3600 or st.get('status') in (None, 'done')
        return age >= self.settings.kanal_train_every_s

    # ------------------------------------------------------------------ history
    def need_history(self, sym, now):
        return sym not in self.q15 and sym not in self.loading and now - self.failed.get(sym, 0) > 1800

    def turnover(self, sym):
        """Median daily quote turnover of the last 30 complete days (USDT), from the hourly bars."""
        c = self.h1.get(sym)
        if c is None or len(c.rows) < 24 * 30:
            return None
        T, Q = c.rows[-24 * 31:, 0].astype(np.int64), c.rows[-24 * 31:, 5]
        days = T // 86400
        u = np.unique(days)[:-1][-30:]
        return float(np.median([Q[days == d].sum() for d in u])) if len(u) else None

    def atr1h(self, sym, t):
        """Mean (H - L) / C in % of the 14 complete hours before the hour of t (research fin28)."""
        c = self.h1.get(sym)
        if c is None:
            return None
        r = c.rows[c.rows[:, 0] < t // HOUR * HOUR]
        if len(r) < 14:
            return None
        r = r[-14:]
        return float(np.mean((r[:, 2] - r[:, 3]) / r[:, 4] * 100))

    def static_ok(self, sym, universe, min_turnover):
        """List, big coin, turnover: (ok, why)."""
        if universe and sym not in universe:
            return False, 'не в списке бота'
        if sym.removesuffix('USDT') in KC.MAJORS:
            return False, 'крупная монета'
        to = self.turnover(sym)
        if to is None:
            return False, 'мало истории'
        if to < min_turnover:
            return False, f'оборот {to / 1e6:.0f} млн в день, нужно от {min_turnover / 1e6:.0f} млн'
        return True, ''

    # ------------------------------------------------------------------ 1-hour fills (the ban)
    def five1h(self, sym, t5, h5, l5):
        """5-minute bars (open times t5): fills of the 1-hour limits of their hour (research: the first touch)."""
        c = self.h1.get(sym)
        if c is None or c.last is None:
            return
        start = c.last + HOUR                      # the hour the orders stand in
        got = self.fills1h.setdefault(sym, [])
        for o in c.orders:
            if o.get('filled'):
                continue
            for t, h, l in zip(t5, h5, l5):
                if not start <= t < start + HOUR:
                    continue
                if (l <= o['lim']) if o['sd'] == 1 else (h >= o['lim']):
                    o['filled'] = int(t)
                    got.append([int(t), int(o['sd'])])
                    break
        self.fills1h[sym] = [x for x in got if x[0] >= (t5[-1] if len(t5) else 0) - 2 * HOUR]

    def banned(self, sym, t, sd):
        """Research ban: a 1-hour fill of the same side in [t - 1 h, t] and none of the other side."""
        f = [x for x in self.fills1h.get(sym, []) if t - HOUR <= x[0] <= t]
        return any(x[1] == sd for x in f) and not any(x[1] == -sd for x in f)

    # ------------------------------------------------------------------ the gate
    def gate(self, sym, b, open6, min_turnover, universe):
        """The 5-minute part opening at b of the 15-minute window: the limits that stand in it, best score first.
        open6: the open of the 5-minute bar opening at b - 30 min (research o5[q - 6]). Returns [(pu, o, tg, x)], why."""
        c = self.q15.get(sym)
        if c is None or not c.orders or c.last is None or not c.last + Q15 <= b < c.last + 2 * Q15:
            return [], 'нет лимиток канала'
        ok, why = self.static_ok(sym, universe, min_turnover)
        if not ok:
            return [], why
        a = self.atr1h(sym, b)
        if a is None or a < ATR_MIN:
            return [], f'часовой ход {a or 0:.2f} % меньше {ATR_MIN:.0f} %'
        if self.model is None:
            return [], 'модель ещё не обучена'
        thr = float(self.meta.get('threshold'))
        cand, why = [], ''
        rows = []
        for o in c.orders:
            e = o['lim']
            if e <= 0:
                # owner 22.11 IDOLUSDT: after a pump the falling channel is wider than the price, its lower line for the next
                # bar is below zero (-0.0062); such a limit can never fill (the research replay never filled it either), and
                # the take ladder (log10 of the price) raised ValueError for the whole coin. Skipped, the other side stays.
                why = 'линия канала ниже нуля'
                continue
            if e >= PRICE_MAX:
                why = f'цена {e:g} ≥ {PRICE_MAX:g}'
                continue
            tg = KC.take1(o, e)
            if tg is None or o['sd'] * (e - o['st']) <= 0:
                continue
            if self.banned(sym, b, o['sd']):
                why = 'запрет 1h: часовой канал той же стороны исполнился за последний час'
                continue
            rows.append((o, tg, KC.features(o, e, tg, open6)))
        if rows:
            pu = self.model.predict(np.array([r[2] for r in rows], float))
            for p, (o, tg, x) in zip(pu, rows):
                o['pu'] = float(p)
                if p >= thr:
                    cand.append((float(p), o, tg, x))
                else:
                    why = f'модель {p:+.2f} ниже порога {thr:+.2f}'
        cand.sort(key=lambda z: -z[0])
        self.last_gate[sym] = dict(symbol=sym, t=b, atr=round(a, 2), n=len(c.orders), passed=len(cand),
                                   why='' if cand else why, best=round(cand[0][0], 2) if cand else None)
        return cand, ('' if cand else why)


def wid(sym, o):
    """Id of one 15-minute limit (the window and the line)."""
    return f"{sym}:{o['tn']}:{o['sd']}:{o['up']}"
