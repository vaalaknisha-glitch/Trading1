"""The running bot: data -> features -> entry AI (side + stop) -> paper accounts -> exit AI, hourly training."""
import asyncio
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from .bars import BarStore, C, COLS, fill
from . import config as cfg
from .config import HOME, ROOT, STOP_GRID_PCT, Settings, liquidation_distance
from .feed import Feed
from .paper import Paper, Store
from .real import Real
from . import cascade, cascade_wide, contra, ema_short, features, funding_short, kanal, lozhnyj, ns29, podzhatie, urovni, labels, ladder, limits, procs, rowpool, scalp, scalp_year, spot, stakan, stakan3, stakan_fade, train, treug, universe, wick

# owner 29.10: while this file exists the bot starts no training and opens no new trades (saves the PC while the entry /
# exit AI are reworked); exits of open positions and data recording go on. Resume-Vivaly.bat deletes it.
PAUSE = HOME / 'pause.flag'
# owner 30.10 22:34 PC: the panel button «Пауза обучения» pauses ONLY the training; paper and real keep trading on the
# working models. The flag survives a restart; «Продолжить обучение» deletes it.
TRAIN_PAUSE = HOME / 'train_pause.flag'
TRAIN_NOW = HOME / 'train_now.flag'         # owner 2.11 01:18 PC: «Обучить сейчас» on the panel: the next hourly training at once
AI_OFF = HOME / 'ai_off.flag'               # owner 3.11: «1 к 3» conserved; the watchdog then expects no training

MINUTE = 60



def net_of(gate_row, side, level):
    """Plain net result the gate model expects for the chosen side / level (None without a gate)."""
    if gate_row is None:
        return None
    return round(float(gate_row[0, level + (0 if side == 1 else len(STOP_GRID_PCT))]), 3)

class Ring:
    """Last `size` minutes of one coin, contiguous minute grid (NaN rows fill holes)."""

    def __init__(self, size, times, rows):
        self.size = size
        self.cap = size + 1440
        # owner 29.10: the arrays live in shared memory, so the feature processes read them without a copy through a
        # pipe (rowpool.py); plain arrays if shared memory is not available
        try:
            self.shared = rowpool.SharedRing(self.cap)
            self.t, self.x = self.shared.t, self.shared.x
            self.t[:] = 0
            self.x[:] = np.nan
        except OSError:
            self.shared = None
            self.t = np.zeros(self.cap, dtype=np.int64)
            self.x = np.full((self.cap, len(COLS)), np.nan)
        n = min(len(times), size)
        self.t[:n], self.x[:n] = times[-n:], rows[-n:]
        self.n = n

    @property
    def last(self):
        return int(self.t[self.n - 1]) if self.n else None

    def append(self, t, row):
        if self.n and t <= self.last:
            i = self.n - 1 - (self.last - t) // MINUTE
            if i >= 0:
                self.x[i] = np.where(np.isnan(row), self.x[i], row)
            return
        if self.n:
            for gap in range(self.last + MINUTE, t, MINUTE):   # unknown minutes stay NaN
                self._push(gap, np.full(len(COLS), np.nan))
        self._push(t, row)

    def _push(self, t, row):
        if self.n == self.cap:
            keep = self.size
            if self.shared is not None:
                self.shared.gen[0] += 1         # a worker copying right now drops this coin for the round
            self.t[:keep], self.x[:keep] = self.t[self.n - keep:self.n].copy(), self.x[self.n - keep:self.n].copy()
            self.n = keep
        self.t[self.n], self.x[self.n] = t, row
        self.n += 1

    def view(self):
        a = max(0, self.n - self.size)
        return self.t[a:self.n].copy(), self.x[a:self.n].copy()

    def peek(self):
        """The same minutes without a copy (read only, for the per-minute rule check of «Контр-пробой»)."""
        a = max(0, self.n - self.size)
        return self.t[a:self.n], self.x[a:self.n]

    def spec(self):
        """Where a feature process finds the minutes (rowpool.copy); None without shared memory."""
        if self.shared is None:
            return None
        return self.shared.shm.name, self.cap, self.n, self.size, int(self.shared.gen[0])

    def __del__(self):
        shared, self.t, self.x = getattr(self, 'shared', None), None, None
        if shared is not None:
            shared.close()



# ---------------------------------------------------------------------- which strategy real follows (owner 3.11)
def real_rules(eng):
    """The strategies that run now and real can follow: the entry AI unless conserved, then every rule that is on.
    owner 3.11 12:36 PC: a new strategy is added here once and then appears in 'auto' and in the panel choice."""
    out = [] if eng.settings.ai_off() else ['scalp']
    # owner 5.11 20:10 PC: «Шорт пампа» (H) and «Шорт буря» (T) were removed completely; owner 6.11 03:57 PC: «Шорт
    # дисконт→премиум» (D) too; owner 10.11 23:30 PC: «Лесенка Шпилек» (Y), «Шорт при открытии спота» (Z), «Шпильки на
    # крупных монетах» (M), «Шорт над EMA100 4ч» (E) and «X+» (Q) too; owner 11.11 15:25 PC: E is back
    out += [k for k, on in (('wick', getattr(eng, 'wick', None) is not None),
                            ('cascade', getattr(eng, 'cascade', None) is not None),     # owner 4.11 00:43 PC
                            ('fundshort', getattr(eng, 'fundshort', None) is not None),     # owner 5.11 «Шорт после фандинга»
                            ('urovni', getattr(eng, 'urovni', None) is not None),     # owner 6.11 «Уровни v5т»
                            ('urovni_st', getattr(eng, 'urovni_st', None) is not None),   # owner 6.11 «+ стакан»
                            ('urovni_dv', getattr(eng, 'urovni_dv', None) is not None),        # owner 8.11 «V+»
                            ('urovni_wz', getattr(eng, 'urovni_wz', None) is not None),   # owner 8.11 «V широкие зоны»
                            ('urovni_sr', getattr(eng, 'urovni_sr', None) is not None),   # owner 8.11 «после роста»
                            ('emashort', getattr(eng, 'emashort', None) is not None),   # owner 7.11 «Шорт над EMA100 4ч» (back 11.11)
                            ('stakan', getattr(eng, 'stakan', None) is not None),   # owner 8.11 «Лесенка по стакану»
                            ('stakan_fade', getattr(eng, 'fade', None) is not None),   # owner 10.11 «Возврат после съедания стены»
                            ('treug', getattr(eng, 'treug', None) is not None),
                            ('kanal', getattr(eng, 'kanal', None) is not None),
                            ('stakan3', getattr(eng, 'stakan3', None) is not None),
                            ('ns29', getattr(eng, 'ns29', None) is not None)) if on]   # owner 27.11 «Нейросеть НС-29»   # owner 22.11 «Стакан v3»   # owner 21.11 «Канал: модель 20 %»   # owner 20.11 «Треугольник v61» (was v35 / p72)   # owner 10.11 «Возврат после съедания стены»
    return out


def real_strategy(eng):
    """Which strategy real follows (the owner's choice in the panel): 'auto' (every strategy that runs), 'scalp' (the
    entry AI), 'wick', 'cascade' (00:43 PC «Каскадный лонг»), 'fundshort' (5.11 «Шорт после фандинга»), the «Уровни» family,
    'stakan', 'stakan_fade'. A choice that does not run now (or a saved choice of a removed strategy, real.REMOVED) falls
    back to 'auto'."""
    st = getattr(getattr(eng.real, 'limits', None), 'strategy', 'scalp')
    rules = real_rules(eng)
    if st == 'some':        # owner 06.11: only the ticked strategies; none of them runs -> real takes nothing (never «Авто»)
        return 'some' if set(real_picked(eng)) & set(rules) else 'none'
    if st == 'auto' or st in rules:
        return st
    return 'auto' if rules else 'none'


def real_picked(eng):
    """Owner 06.11 04:02 PC: the strategies ticked for real in the panel (RealSettings.strategies)."""
    return list(getattr(getattr(eng.real, 'limits', None), 'strategies', None) or [])


def real_follows(eng, name):
    """True when real takes the signals of strategy `name` ('auto' takes every running one)."""
    st = real_strategy(eng)
    if st == 'some':        # owner 06.11: a ticked strategy is taken whatever its «Авто» flag (the owner chose it himself)
        return name in real_picked(eng) and name in real_rules(eng)
    if st == 'auto':
        # owner 4.11 PC: «Каскадный лонг» failed the 2024 / 01-10.2025 check (ticks: -0.02 % and -0.46 % a trade), so 'auto'
        # leaves it out unless cascade_in_auto; real still takes it when the owner picks 'cascade' itself
        if name == 'cascade' and not getattr(eng.settings, 'cascade_in_auto', True):
            return False
        if name == 'fundshort' and not getattr(eng.settings, 'funding_in_auto', True):   # owner 5.11: in «Авто» by default
            return False
        if name == 'urovni' and not getattr(eng.settings, 'urovni_in_auto', False):      # owner 6.11: only when ticked
            return False
        if name == 'urovni_st' and not getattr(eng.settings, 'urovni_st_in_auto', False):  # owner 6.11: only when ticked
            return False
        if name == 'urovni_dv' and not getattr(eng.settings, 'urovni_dv_in_auto', False):  # owner 8.11 «V+»: only when ticked
            return False
        if name == 'urovni_wz' and not getattr(eng.settings, 'urovni_wz_in_auto', False):  # owner 8.11 «V широкие»: ticked only
            return False
        if name == 'urovni_sr' and not getattr(eng.settings, 'urovni_sr_in_auto', False):  # owner 8.11 «после роста»: ticked
            return False
        if name == 'emashort' and not getattr(eng.settings, 'ema_in_auto', False):        # owner 7.11: only when ticked
            return False
        if name == 'stakan' and not getattr(eng.settings, 'stakan_in_auto', False):   # owner 8.11 «Лесенка по стакану»: ticked
            return False
        if name == 'stakan_fade' and not getattr(eng.settings, 'fade_in_auto', False):   # owner 10.11 «Возврат…»: ticked only
            return False
        if name == 'treug' and not getattr(eng.settings, 'treug_in_auto', False):   # owner 19.11 «Треугольник»: ticked only
            return False
        if name == 'kanal' and not getattr(eng.settings, 'kanal_in_auto', False):   # owner 21.11 «Канал»: ticked only
            return False
        if name == 'stakan3' and not getattr(eng.settings, 'stakan3_in_auto', False):   # owner 22.11 «Стакан v3»: ticked only
            return False
        if name == 'ns29' and not getattr(eng.settings, 'ns29_in_auto', False):   # owner 27.11 «Нейросеть НС-29»: ticked only
            return False
        return name in real_rules(eng)
    return st == name

class Engine:
    cascade = None        # «Каскадный лонг» (set in __init__ when on)
    wide = None           # «Каскадный лонг» on the coins outside the list (cascade_wide.py)
    wick = None           # «Шпильки» (set in __init__ when on)
    fundshort = None      # owner 5.11 «Шорт после фандинга» (funding_short.py, set in __init__ when on)
    urovni = None         # owner 6.11 «Уровни v5т» (urovni.py, set in __init__ when on)
    urovni_st = None      # owner 6.11 16:35 PC «Уровни v5т + стакан» (urovni.BookFilter, set in __init__ when on)
    urovni_dv = None      # owner 8.11 00:23 PC «V+» = «Уровни v5т» + RSI divergence (urovni.DivFilter, paper U)
    urovni_wz = None      # owner 8.11 15:11 PC «V широкие зоны» = «Уровни v5т», zone > 2.67 % (urovni.WideFilter, paper P)
    urovni_sr = None      # owner 8.11 15:11 PC «Шорт от уровня после роста» = V shorts after a 7-day rise (urovni.RostFilter, J)
    emashort = None       # owner 7.11 17:41 PC «Шорт над EMA100 4ч» (ema_short.py, paper E; removed 10.11, back 11.11 15:25 PC)
    stakan = None         # owner 8.11 22:50 PC «Лесенка по стакану» = the per-second deep book alone (stakan.py, paper C)
    fade = None           # owner 10.11 14:32 PC «Возврат после съедания стены» (stakan_fade.py, paper R)
    spot = None           # owner 5.11 «Шпильки + фильтр»: live spot trades (spot.py)
    treug = None          # owner 20.11 «Треугольник v61: возврат к дальнему уровню» (treug.py, paper T6; v35 removed)
    kanal = None          # owner 21.11 «Канал: модель 20 %» (kanal.py, paper KN)
    podz = None           # owner 25.11 «Поджатие (ProScalping)» (podzhatie.py, paper PZ only)
    lozhnyj = None        # owner 25.11 «Ложный перелом» (lozhnyj.py, paper LP / LP2 only)
    ns29 = None           # owner 27.11 «Нейросеть НС-29» (ns29.py, paper NS29; the net runs on the PC)
    stakan3 = None        # owner 22.11 «Стакан v3: 104 монеты» (stakan3.py, paper S3; the model runs on the PC)
    kanal_trainer = None  # its weekly training (python -m backend.vivaly.kanal_train)

    def __init__(self):
        HOME.mkdir(parents=True, exist_ok=True)
        self.store = Store()
        self.settings = Settings(**self.store.get('settings', {}))
        self.paper = Paper(self.store, self.settings)
        self.real = Real(self.settings)
        # owner 1.11 (card «С запуска плана 1.11»): the real tab counts from the plan's start, like the paper account O7
        if self.real.since is None and self.paper.reinvest_since:
            self.real.since = self.paper.reinvest_since
        # owner 1.11 stage 1c: missed limit entries of paper and real, followed as if entered at market (limits.py)
        self.misses = limits.Misses(self.store, self.settings)
        self.paper.misses = self.real.misses = self.misses
        self.bars = BarStore()
        self.feed = Feed(self.bars)
        self.feed.on_quote = self.on_quote
        self.feed.on_minute = self.on_minute
        self.feed.on_funding = self.on_funding
        self.universe: list[str] = []
        self.members: dict[str, set] = {}       # coin -> days it was in the list (universe.py), for training
        self.past_failed: dict[str, float] = {}
        self.rings: dict[str, Ring] = {}
        self.ready: set[str] = set()
        self.buffer: dict[str, list] = {}
        self.backfill = dict(state='WAITING', done=0, total=0, current=None)
        # long training history (90 / 180 days), downloaded in the background after the normal history is ready
        self.deep = dict(state='WAITING', done=0, total=0, current=None, days=self.settings.long_days)
        self.deep_failed: dict[str, float] = {}
        self.model = None
        self.model_stamp = None
        self.last_round = dict(t=None, candidates=[], opened=[], note='ИИ ещё не обучен')
        self.last_exit = dict(t=None, decisions=[])
        self.training = dict(running=False, last_start=None, last_report=None)
        self.resume_schedule()
        self.pool = ThreadPoolExecutor(max_workers=max(2, min(4, (os.cpu_count() or 2))))
        self.procs = None                  # feature processes of the entry round (market_rows), started on first use
        self.errors: dict[str, str] = {}
        self.repaired = dict(coins=0, last=None)       # minutes reloaded from REST after stream drops (gap_repair)
        self.started = time.time()
        self.trainer = None
        # owner 28.10 («Скальп 15»): the best prediction of every entry round, so a quiet market shows on the panel
        self.scalp_now = None
        # owner 1.11: the chart of the last 4 h survives a restart (kv 'scalp_history', written every entry round)
        self.scalp_history = [h for h in (self.store.get('scalp_history', []) or []) if h and h[0] > time.time() - 4 * 3600]
        self.scalp_pick = None                         # which version real trades and why (real_version)
        # owner 29.10: a position on the bot's key without a record is taken over: its stop by the «Скальп 15» rule, its
        # coin into the feed so the exit AI sees it
        self.real.stop_hint = self.adopt_stop_pct
        self.real.on_adopt = lambda sym: asyncio.get_running_loop().create_task(self.follow_held())
        # owner 1.11: «Контр-пробой» (contra.py) instead of the AI models; its state (bars, filter ladder, evaluator)
        self.contra = contra.Live(self.store, self.settings) if self.settings.contra() else None
        if self.contra is not None:
            self.real.adopt_target = contra.TARGET
        # owner 3.11: «Шпильки» (wick.py): LONG limit deep below the price during a crash, paper account W; real on
        # RealSettings.strategy; the Binance price floors of the coins come with the coin list (feed.candidates)
        self.wick = wick.Live(self.store, self.settings) if self.settings.wick_on() else None
        if self.wick is not None:
            self.wick.floors = self.feed.floors
            # owner 5.11 03:30 PC «Шпильки + фильтр»: spot of the same coin (only coins with spot; the order is withdrawn
            # once spot falls almost as deep as the futures), paper W and real alike
            if self.settings.wick_spot:
                self.spot = spot.Spot(on_trade=self.spot_trade)
                self.wick.spot = self.spot
        self.spot_withdrawing: set = set()
        # owner 5.11 20:08 PC «Шорт после фандинга» (funding_short.py): predicted funding <= -1 % on a coin of the list ->
        # SHORT by a timer so the order reaches Binance ~0.1 s after the settlement, exit after 5 min; paper G, real on
        # RealSettings.strategy ('fundshort' or 'auto')
        self.fundshort = funding_short.Live(self.store, self.settings) if self.settings.funding_on() else None
        # owner 6.11 05:52 PC «Уровни v5т» (urovni.py): zones of the 4h / 1d (1h) pivots, a resting limit inside the zone or a
        # market entry on the 5-minute confirmation, take at the next zone; paper V, real on its tick
        self.urovni = urovni.Live(self.store, self.settings) if self.settings.urovni_on() else None
        # owner 6.11 16:35 PC «Уровни v5т + стакан»: the same setups, only when the ±1 % book (book_depth.py) / the top
        # traders agree; paper X, real on its own tick
        self.urovni_st = urovni.BookFilter(self.store, self.settings) if self.settings.urovni_st_on() else None
        # owner 8.11 00:23 PC «V+»: the same setups only with an RSI divergence on the 15-minute candles before the
        # signal; paper U, real on its own tick («X+» / Q removed 10.11)
        self.urovni_dv = urovni.DivFilter(self.store, self.settings, urovni.STRATEGY_DV) if self.settings.urovni_dv_on() else None
        # owner 8.11 15:11 PC «V широкие зоны»: the setups of V only when the zone is wider than urovni_wz_min_pct % of the
        # planned entry; paper P, real on its own tick
        self.urovni_wz = urovni.WideFilter(self.store, self.settings) if self.settings.urovni_wz_on() else None
        # owner 8.11 15:11 PC «Шорт от уровня после роста»: the short setups of V when the coin rose > 26.4 % over 7 days and
        # the zone is wider than 2.94 %; paper J (100 USDT, 10x, one trade), real on its own tick
        self.urovni_sr = urovni.RostFilter(self.store, self.settings) if self.settings.urovni_sr_on() else None
        # owner 7.11 17:41 PC «Шорт над EMA100 4ч» (ema_short.py): a 5-minute close 3 % above the live 4h EMA 100, first since
        # the last touch, the last hour's turnover not above 1.35 x its 14-day average -> SHORT at market, stop 9 % (before
        # the liquidation), take 5 %; paper E (the rule account standard, 5 x 100 USDT, 10x), real on its tick. Removed
        # 10.11 23:30 PC (#329), back by the owner 11.11 15:25 PC; (the one book exit on its trades was removed 19.11)
        self.emashort = ema_short.Live(self.store, self.settings) if self.settings.ema_on() else None
        # owner 8.11 22:50 PC «Лесенка по стакану» (stakan.py): the rows of the deep book recorder (UDP, stakan_loop) ->
        # entry under a dense band that holds / into the emptied book, stop behind the band, takes by the ladder of the
        # other colour's bands; paper C (1 x 100 USDT, 10x), real on its tick
        self.stakan = stakan.Live(self.store, self.settings) if self.settings.stakan_on() else None
        # owner 10.11 14:32 PC «Возврат после съедания стены» (stakan_fade.py): the same rows; a wall >= 1M eaten by market
        # orders -> a trade against the break, stop 1.5 %, timer 15 min; paper R (5 x 100 USDT, 10x, no reinvest), real on its tick
        self.fade = stakan_fade.Live(self.store, self.settings) if self.settings.fade_on() else None
        # owner 20.11 04:07 PC «Треугольник v61» (replaces v35 / p72): g66 signal -> limit on the far level, paper T6; real entry + take
        self.treug = treug.Live(self.store, self.settings) if self.settings.treug_on() else None
        # owner 21.11 15:14 PC «Канал: модель 20 %» (kanal.py, core kanal_core.py = the research code): paper KN; real: limit +
        # trailing take on Binance, no stop of the strategy (only the emergency stop before the liquidation)
        self.kanal = kanal.Live(self.store, self.settings) if self.settings.kanal_on() else None
        # owner 25.11 ~18:30 PC «Поджатие (ProScalping)» (podzhatie.py, step 42 v1): paper PZ only, real never takes it
        self.podz = podzhatie.Live(self.store, self.settings) if self.settings.podz_on() else None
        # owner 25.11 «Ложный перелом» (lozhnyj.py): signals of the PC service lozhnyj_live.py -> paper LP / LP2 limits only
        self.lozhnyj = lozhnyj.Live(self.store, self.settings) if self.settings.lozhnyj_on() else None
        # owner 22.11 17:43 PC «Стакан v3» (stakan3.py): the signals of the PC service (XGBoost on the per-second book, flow and
        # liquidations of 104 coins) -> a limit, the ladder of takes, BE / pull-up / ½ at BE, 24 h; paper S3, real when ticked
        self.stakan3 = stakan3.Live(self.store, self.settings) if self.settings.stakan3_on() else None
        # owner 27.11 02:14 PC «Нейросеть НС-29» (ns29.py): the signals of the PC service (the 5 nets of step 96/97) -> market
        # entry, stop k x ATR(1h) <= 9 %, take 2 stops, 48 h; paper NS29, real when ticked
        self.ns29 = ns29.Live(self.store, self.settings) if self.settings.ns29_on() else None
        # owner 4.11 00:43 PC: «Каскадный лонг» (cascade.py): LONG at market on a dump at the storm start during a crash
        # cascade, paper account L; real on RealSettings.strategy
        self.cascade = cascade.Live(self.store, self.settings) if self.settings.cascade_on() else None
        # owner 4.11 PC: the same rule on every other coin with a 24 h turnover from cascade_wide_min_turnover_usdt
        self.wide = cascade_wide.Wide(self) if self.cascade is not None and self.settings.cascade_wide else None

    # ------------------------------------------------------------------ callbacks from the feed
    def on_quote(self, s, bid, ask, now):
        if getattr(self, 'spot', None) is not None:
            self.spot_trade(s, now)                      # owner 5.11: spot filters before the paper fill of this quote
        for trade in self.paper.tick(s, bid, ask, now):
            self.store.event('CLOSE', trade)
        self.real.on_quote(s, bid, ask, now)
        if self.wick is not None:
            self.quote_wick(s, bid, now)
        if self.misses.shadows:
            self.misses.quote(s, bid, ask, now)

    def on_minute(self, s, t, row):
        self.buffer.setdefault(s, []).append((t, row))
        ring = self.rings.get(s)
        if ring is not None:
            ring.append(t, row)
        now = self.feed.now()
        for trade in self.paper.bar(s, t, row[C['open']], row[C['high']], row[C['low']], now):
            self.store.event('CLOSE', trade)
        if self.stakan3 is not None:
            self.minute_stakan3(s, t, float(row[C['high']]), float(row[C['low']]), now)
        if self.wick is not None:
            self.wick.minute(s, t, row[C['close']])
        if self.urovni is not None and ring is not None and (not self.universe or s in self.universe):
            self.minute_urovni(s, t, ring, now)
        if self.emashort is not None and ring is not None:
            self.minute_emashort(s, t, row, ring, now)
        if self.treug is not None and (not self.universe or s in self.universe or self.treug.active(s)):
            # owner 20.11 «Треугольник v61»: every 5-minute boundary of a coin with a g66 order / shadow / v61 watch / T6 trade,
            # every hour close of the others; the bars come from Binance klines (a late minute only delays the step)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:                 # no event loop (a check outside the service): nothing to schedule
                loop = None
            b = self.treug_due(s, t, now) if loop is not None else None
            if b is not None:
                loop.create_task(self.minute_treug(s, b, now))
        if self.kanal is not None and (not self.universe or s in self.universe or self.kanal_mine(s)):
            # owner 21.11 «Канал: модель 20 %»: every 15-minute close of a coin of the list, every 5-minute boundary while
            # the coin has limits (15m / 1h) or a KN order; the bars come from Binance klines
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            b = self.kanal_due(s, t, now) if loop is not None else None
            if b is not None:
                loop.create_task(self.minute_kanal(s, b, now))
        if self.podz is not None:
            # owner 25.11 «Поджатие»: every closed minute of a PZ trade (+3R half, +1R break-even); every 15-minute close
            # of a coin of the list: the check of the bar just closed (bars from Binance klines)
            if self.paper.positions.get(podzhatie.ACCOUNT, {}).get(s):
                self.minute_podz_manage(s, t, float(row[C['high']]), float(row[C['low']]), now)
            if (int(t) + 60) % podzhatie.Q15 == 0 and (not self.universe or s in self.universe) and s not in self.podz.running:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None and now - (int(t) + 60) < 120:
                    loop.create_task(self.minute_podz(s, int(t) + 60, now))
        if self.cascade is not None and ring is not None and (not self.universe or s in self.universe):
            tt, xx = ring.peek()
            g = self.cascade.minute(s, t, tt, xx)
            if g and now - (t + 60) < 120:              # only a fresh minute opens a trade (not a backfill)
                asyncio.get_running_loop().create_task(self.enter_cascade(g, now))

    def on_funding(self, s, rate, mark, when):
        self.paper.funding(s, rate, mark, when)

    # ------------------------------------------------------------------ universe and history
    @staticmethod
    def tradfi(rows):
        """Stocks / commodities trade on weekdays: weekend turnover collapses (same test as the old rotation bot).
        rows: the coin's 1d klines (last 30 days used)."""
        d = np.array([[r[0] / 86400000, float(r[7])] for r in rows[-30:]]) if rows else np.empty((0, 2))
        if len(d) < 14:
            return False
        weekend = ((d[:, 0].astype(int) + 3) % 7) >= 5
        we, wd = d[weekend, 1], d[~weekend, 1]
        return len(we) >= 2 and len(wd) >= 5 and np.median(we) < 0.55 * np.median(wd)

    def history_span(self):
        """First day number the coin lists are kept / used for (long training plus warm-up)."""
        s = self.settings
        return int(self.feed.now()) // 86400 - (s.long_days + s.history_days + 3)

    async def refresh_universe(self, reuse=False):
        """Today's list by volatility (universe.py) and the list of every past day not computed yet, from the 1d
        klines of all coins (owner 26.10: also coins that were volatile earlier must be in the training).
        reuse (after a restart): today's list is already saved -> taken as it is. It depends only on whole days before
        today, so recomputing gives the same list; until 27.10 every restart first fetched the 1d klines of ~500 coins
        (~2.5 min at the REST budget) before any history was loaded."""
        s = self.settings
        today = int(self.feed.now()) // 86400
        first = self.history_span()
        history = universe.load()
        if reuse and all(d in history for d in range(first, today + 1)):
            await self.use_universe(history[today], history, first, today)
            return
        cache = HOME / 'universe.json'
        old = json.loads(cache.read_text(encoding='utf8')) if cache.exists() else {}
        known = old.get('tradfi', {})
        listed = await self.feed.candidates()
        missing = [d for d in range(first, today + 1) if d not in history] or [today]
        need = today - min(missing) + s.vol_days + 2
        stats = {}
        for sym in listed:
            rows = await self.feed.daily_klines(sym, need)
            if sym not in known:
                known[sym] = bool(self.tradfi(rows))
            if not known[sym]:
                stats[sym] = universe.daily(rows)
        history.update(universe.lists(stats, listed, missing, s.universe_size, s.min_turnover_usdt, s.vol_days,
                                      s.min_listing_days))
        history = {d: v for d, v in history.items() if d >= first}
        universe.save(history)
        cache.write_text(json.dumps(dict(symbols=history[today], tradfi=known, t=time.time())), encoding='utf8')
        await self.use_universe(history[today], history, first, today)

    async def use_universe(self, picked, history, first, today):
        for sym in set(picked) - set(self.universe):
            if sym not in self.rings:
                self.ready.discard(sym)          # loaded for training only: reload with its live minutes
        self.universe = picked
        self.members = universe.members(history, first, today)
        await self.feed.subscribe(list(dict.fromkeys(picked + Engine.extra_coins(self) + sorted(self.paper.open_symbols() | set(self.real.state['positions'])))))
        await self.spot_follow()

    def extra_coins(self):
        """Coins the feed watches outside the list of 100: owner 22.11 «Стакан v3» trades the 104 coins of its model."""
        st3 = getattr(self, 'stakan3', None)
        lp = getattr(self, 'lozhnyj', None)           # owner 25.11 «Ложный перелом»: its 37 coins (LP / LP2)
        nn = getattr(self, 'ns29', None)              # owner 27.11 «Нейросеть НС-29»: its 30 coins
        return list(dict.fromkeys((st3.coins() if st3 is not None else []) + (lp.coins() if lp is not None else [])
                                  + (nn.coins() if nn is not None else [])))

    async def spot_follow(self):
        """Owner 5.11 «Шпильки + фильтр»: the spot pairs of the coins the feed watches."""
        if self.spot is not None:
            try:
                await self.spot.watch(list(self.universe or self.feed.symbols))
            except Exception as exc:
                self.errors['spot'] = f'{type(exc).__name__}: {str(exc)[:120]}'

    async def follow_held(self):
        """A real position taken over (owner 29.10) on a coin outside the list: quotes for it at once, not at the next
        day's list; fill_history loads its history like any held coin."""
        held = sorted(self.paper.open_symbols() | set(self.real.state['positions']))
        await self.feed.subscribe(list(dict.fromkeys(self.universe + Engine.extra_coins(self) + held)))
        if getattr(self, 'spot', None) is not None:
            await self.spot_follow()

    def adopt_stop_pct(self, sym):
        """«Скальп 15» stop % of a coin now (scalp_stop_atr15 x ATR15 within scalp_stop_min_pct..scalp_stop_max_pct;
        without scalp_skip_stop_pct: a position already open needs a stop anyway), None while its history is missing."""
        if self.settings.contra():
            return float(self.settings.contra_stop_pct)      # owner 1.11: the rule's fixed stop
        if sym not in self.rings:
            return None
        row = self.market_row(sym)
        if row is None or 'm15_atr_14' not in row[0]:
            return None
        s = self.settings
        v = s.scalp_stop_atr15 * float(row[1][row[0].index('m15_atr_14')]) * 100
        return float(np.clip(v, s.scalp_stop_min_pct, s.scalp_stop_max_pct)) if np.isfinite(v) else None

    def training_coins(self, days):
        """Coins (not in today's list) that were in the list during the last `days` days: training needs them."""
        today = int(self.feed.now()) // 86400
        return sorted(sym for sym, ds in self.members.items() if max(ds) >= today - days and sym not in self.universe)

    async def fill_history(self):
        s = self.settings
        days = s.disk_days()
        gate = asyncio.Semaphore(max(1, s.history_parallel))
        loading = []

        async def one(sym, live):
            async with gate:
                loading.append(sym)
                self.backfill['current'] = ', '.join(loading)
                try:
                    await self.load_symbol(sym, days, ring=sym in live)
                    self.ready.add(sym)
                    self.errors.pop('history ' + sym, None)
                except Exception as exc:
                    self.errors['history ' + sym] = type(exc).__name__ + ': ' + str(exc)[:120]
                    if sym not in live:
                        self.past_failed[sym] = time.time()      # retried hourly, the live coins go on
                finally:
                    loading.remove(sym)
                    self.backfill['current'] = ', '.join(loading) or None
                self.backfill['done'] = len(self.ready & set(self.universe))
                if all(x in self.ready for x in live):
                    self.backfill['state'] = 'READY'      # training may start while coins of past lists load

        while True:
            if not self.universe:
                await asyncio.sleep(5)
                continue
            # open paper and real positions too (a coin can drop out of the top 100 while a trade is open: the exit AI
            # still needs its history)
            held = self.paper.open_symbols() | set(self.real.state.get('positions', {}))
            live = [x for x in self.universe if x not in self.ready] + sorted(held - self.ready - set(self.universe))
            # BTC / ETH first: every coin's features use them, entries wait until both are loaded (26.10: ~25 min);
            # then coins with an open position (the exit AI manages them as soon as their ring is there)
            live.sort(key=lambda x: (x not in ('BTCUSDT', 'ETHUSDT'), x not in held))
            # then coins of the past lists in the training window (no live minutes, no memory ring)
            past = [x for x in self.training_coins(s.train_days + 2) if x not in self.ready and x not in held
                    and time.time() - self.past_failed.get(x, 0) > 3600] if not s.contra() else []
            self.backfill.update(total=len(self.universe), done=len(self.ready & set(self.universe)),
                                 past=len(past))
            if not live and not past:
                self.backfill['state'] = 'READY'
                if not await self.deepen():
                    await asyncio.sleep(60)
                continue
            if live:
                self.backfill['state'] = 'LOADING'
            # several coins at once (until 27.10 one at a time, ~5 min after each restart): the coins wait mostly on
            # the network, file reads run in worker threads; today's coins first, then the past lists
            await asyncio.gather(*(one(x, live) for x in live))
            await asyncio.gather(*(one(x, live) for x in past))

    def deep_done(self):
        p = HOME / 'deep_history.json'
        try:
            return json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
        except ValueError:
            return {}

    async def deepen(self):
        if self.settings.contra():            # owner 1.11: the rule needs no long history
            self.deep['state'] = 'OFF'
            return False
        return await self.deepen_ai()

    async def deepen_ai(self):
        """30 more days back for the coin with the shortest history, so all coins grow together month by month
        (owner 26.10: a year in 30-day steps, each step joins the training). Coins of past lists only go back to
        their first day in a list (plus warm-up); today's coins a whole year. False when all done."""
        s = self.settings
        today = int(self.feed.now()) // 86400
        target = today - (s.long_days + s.history_days + 3)
        normal = today - (s.train_days + s.history_days + 2)
        done = self.deep_done()
        coins = list(dict.fromkeys(self.universe + sorted(self.members)))
        goal = {x: target if x in self.universe else max(target, min(self.members[x]) - s.history_days - 3)
                for x in coins}
        reach = {x: min(done.get(x, normal), normal) for x in coins}
        if not reach:
            return False
        live = [reach[x] for x in self.universe if x in reach] or list(reach.values())
        depth = sorted(today - v for v in live)[len(live) // 10]   # history of 90 % of today's coins
        todo = [x for x in coins if reach[x] > goal[x] and time.time() - self.deep_failed.get(x, 0) > s.deep_retry_s]
        need = sum(max(0, normal - goal[x]) for x in coins)
        left = sum(max(0, reach[x] - goal[x]) for x in coins)
        self.deep.update(total=len(coins), done=sum(1 for x in coins if reach[x] <= goal[x]),
                         days=s.long_days, days_ready=max(0, depth - s.history_days - 3),
                         pct=round(100 * (1 - left / need), 1) if need else 100.0, **self.deep_eta(left))
        if not todo:
            # a coin whose archive keeps failing (retried after deep_retry_s) does not hold back the long training
            self.deep.update(state='READY' if self.deep['done'] >= 0.9 * self.deep['total'] else 'LOADING', current=None)
            return False
        # several coins at once (until 26.10 one coin at a time: ~30 s per 30-day step, mostly waiting on the network,
        # ~3100 steps for a year of 416 coins); still the shortest histories first, so all coins grow together
        picks = sorted(todo, key=lambda x: (reach[x] - goal[x], x in ('BTCUSDT', 'ETHUSDT')), reverse=True)
        picks = picks[:max(1, s.deep_parallel)]
        self.deep.update(state='LOADING', current=', '.join(picks))
        await asyncio.gather(*(self.deep_step(x, max(goal[x], reach[x] - 30), reach[x], target) for x in picks))
        self.deep['current'] = None
        return True

    async def deep_step(self, sym, start, reach, target):
        try:
            got = await self.load_deep(sym, start, reach)
            # no await from here to the file write: steps of other coins finishing at the same time don't overwrite it
            done = self.deep_done()
            done[sym] = start if got else target       # nothing at all: the coin was not listed yet, stop going back
            tmp = HOME / 'deep_history.tmp'
            tmp.write_text(json.dumps(done), encoding='utf8')
            tmp.replace(HOME / 'deep_history.json')
            self.errors.pop('deep ' + sym, None)
            self.deep_failed.pop(sym, None)
        except Exception as exc:
            self.deep_failed[sym] = time.time()
            self.errors['deep ' + sym] = type(exc).__name__ + ': ' + str(exc)[:120]

    def deep_eta(self, left):
        """Hours left at the speed of the last hour (coin-days loaded per hour), for the status."""
        now = time.time()
        log = [p for p in getattr(self, 'deep_log', []) if now - p[0] <= 3600] + [(now, left)]
        self.deep_log = log
        t0, left0 = log[0]
        rate = (left0 - left) / (now - t0) * 3600 if now - t0 >= 300 else 0.0
        return dict(days_per_h=round(rate), eta_h=round(left / rate, 1) if rate > 0 else None)

    async def load_deep(self, sym, first, last):
        """Days [first, last) from the Binance archive (whole months as one file; a month is published a few days
        after it ends, and these days are older than the normal history). Returns whether any candle is there."""
        if last <= first:
            return True

        def have():
            t, x = self.bars.load(sym, first * 86400, last * 86400)
            return x, np.isfinite(x[:, C['close']]).reshape(-1, 1440).sum(1)

        x, close = await asyncio.to_thread(have)
        month = lambda d: time.gmtime(d * 86400)[:2]
        for ym in sorted({month(first + int(i)) for i in np.flatnonzero(close < 1435)}, reverse=True):
            await self.feed.backfill_klines_month(sym, *ym)
        x, close = await asyncio.to_thread(have)
        oi = np.isfinite(x[:, C['oi_value']]).reshape(-1, 1440).sum(1)
        days = [first + int(i) for i in np.flatnonzero((close > 0) & (oi < 100))]
        gate = asyncio.Semaphore(8)

        async def metrics(day):
            async with gate:
                await self.feed.backfill_metrics(sym, day, strict=True)
        await asyncio.gather(*(metrics(d) for d in days))
        if close.any():
            await self.feed.backfill_funding(sym, first * 86400, last * 86400)
        return bool(close.any())

    async def load_symbol(self, sym, days, ring=True):
        # the day files are read once (until 27.10 four times, in the event loop) and in a worker thread
        now = int(self.feed.now()) // MINUTE * MINUTE
        start = now - days * 86400
        t, x = await asyncio.to_thread(self.bars.load, sym, start, now)
        await self.fill_candle_gaps(sym, start, now, (t, x))
        if not self.settings.contra():        # owner 1.11: the rule uses candles only (no funding / open interest history)
            await self.backfill_funding(sym, start)
            today = now // 86400
            for day in range(start // 86400, today):      # candles written above do not touch these columns
                a, b = (day * 86400 - start) // MINUTE, ((day + 1) * 86400 - start) // MINUTE
                if a >= 0 and np.isfinite(x[a:b, C['oi_value']]).sum() < 100:
                    await self.feed.backfill_metrics(sym, day)
        rows = self.buffer.pop(sym, [])
        if rows:
            await asyncio.to_thread(self.bars.write, sym, np.array([r[0] for r in rows]), np.vstack([r[1] for r in rows]))
        if not ring:
            return
        ring_days = self.settings.ring_days()
        t, x = await asyncio.to_thread(self.bars.load, sym, now - ring_days * 86400, now + MINUTE)
        self.rings[sym] = Ring(ring_days * 1440, t, x)
        for bt, row in self.buffer.get(sym, [])[-30:]:
            self.rings[sym].append(bt, row)

    async def backfill_funding(self, sym, start):
        """Settled funding from REST since the last check of the coin (one day overlap), not the whole 53 days on
        every restart (until 27.10: ~53 day files rewritten per coin each time)."""
        p = HOME / 'funding_checked.json'
        try:
            done = json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
        except ValueError:
            done = {}
        t0 = int(self.feed.now())
        await self.feed.backfill_funding(sym, max(start, int(done.get(sym, 0)) - 86400))
        # no await from here to the file write: coins loading at the same time don't overwrite each other
        done = json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
        done[sym] = t0
        tmp = HOME / 'funding_checked.tmp'
        tmp.write_text(json.dumps(done), encoding='utf8')
        tmp.replace(p)

    async def fill_candle_gaps(self, sym, start, now, loaded=None):
        """Every minute without a candle in [start, now - 2 min): whole past days from the Binance archive first, the
        rest (today, unpublished days, short holes) from REST. Live minutes are written from the first second of the
        service, so a fresh minute says nothing about the history before it (until 26.10 that hid 93 coins' history).
        loaded: (t, x) of [start, now) already read by the caller."""
        t, x = loaded if loaded is not None else await asyncio.to_thread(self.bars.load, sym, start, now)
        missing = ~np.isfinite(x[:, C['close']])
        got = False
        for day in range(start // 86400, now // 86400):
            a, b = max(0, (day * 86400 - start) // MINUTE), ((day + 1) * 86400 - start) // MINUTE
            if missing[a:b].sum() > 5:
                got = await self.feed.backfill_klines_archive(sym, day) or got
        if got:
            t, x = await asyncio.to_thread(self.bars.load, sym, start, now)
        missing = ~np.isfinite(x[:, C['close']])
        missing[len(missing) - 2:] = False
        idx = np.flatnonzero(missing)
        if not len(idx):
            return
        # holes closer than an hour go into one request range; a range before the coin's listing returns nothing
        cut = np.flatnonzero(np.diff(idx) > 60) + 1
        for part in np.split(idx, cut):
            await self.feed.backfill(sym, int(t[part[0]]), int(t[part[-1]]) + MINUTE)

    def flush(self, sym=None):
        for s in ([sym] if sym else list(self.buffer)):
            rows = self.buffer.pop(s, [])
            if rows:
                self.bars.write(s, np.array([r[0] for r in rows]), np.vstack([r[1] for r in rows]))

    async def flusher(self):
        while True:
            await asyncio.sleep(600)
            try:
                await asyncio.get_running_loop().run_in_executor(self.pool, self.flush)
            except Exception as exc:
                self.errors['flush'] = str(exc)[:160]

    # ------------------------------------------------------------------ AI
    def load_model(self):
        if self.settings.contra():
            return self.contra.load_model()
        if self.settings.scalp():
            return None if self.settings.ai_off() else self.load_scalp()     # owner 3.11: «1 к 3» conserved
        p = train.MODELS / 'champion.json'
        if not p.exists():
            return
        stamp = p.stat().st_mtime
        if stamp == self.model_stamp:
            return
        try:
            info = json.loads(p.read_text(encoding='utf8'))
            cid = info['id']
            entry, exit_, meta = train.load(cid)
            # 0.0 is a valid threshold picked by training: take the first value that is set (it fell through to 0.3 before)
            threshold = next(v for v in (info.get('exit_threshold'), meta.get('exit_threshold'), self.settings.exit_margin_pct)
                             if v is not None)
            target = meta.get('target') or train.target_of(meta.get('recipe') or meta.get('entry_variant'))
            self.model = dict(id=cid, entry=entry, exit=exit_, meta=meta, exit_threshold=float(threshold),
                              gate=train.gate_of(train.MODELS / cid, meta), version=info.get('version'), target=target,
                              target_title=train.TARGET_TITLE.get(target), recipe=meta.get('recipe') or meta.get('entry_variant'),
                              exit_goal=meta.get('exit_goal') if exit_ is not None else 'RULE',
                              exit_trail=meta.get('exit_trail') if exit_ is not None else None)
            self.model_stamp = stamp
            self.store.event('MODEL', dict(id=cid, exit_mode=meta.get('exit_mode')))
        except Exception as exc:
            self.errors['model'] = type(exc).__name__ + ': ' + str(exc)[:160]

    def load_scalp(self):
        """«Скальп 15» models (scalp.FOLDER), reloaded when training writes a new version."""
        p = scalp.FOLDER / 'champion.json'
        if not p.exists():
            return
        stamp = p.stat().st_mtime
        if stamp == self.model_stamp:
            return
        try:
            got = scalp.load()
            if not got:
                return
            self.model = dict(got, exit_threshold=0.0, target=scalp.TARGET, target_title=scalp.TITLE, recipe=scalp.TARGET,
                              gate=None, exit_goal='scalp' if got['exit'] is not None else 'TIME', exit_trail=None)
            self.model_stamp = stamp
            self.store.event('MODEL', dict(id=got['id'], version=got.get('version'), target=scalp.TARGET))
        except Exception as exc:
            self.errors['model'] = type(exc).__name__ + ': ' + str(exc)[:160]

    def ref(self, sym, times):
        """Close of BTC / ETH on the coin's minute grid (carried forward over holes)."""
        ring = self.rings.get(sym)
        if ring is None:
            return None
        return rowpool.ref_close(*ring.view(), times)

    def market_row(self, sym):
        ring = self.rings[sym]
        t, x = ring.view()
        if len(t) < 1440 or not np.isfinite(x[-1, C['close']]):
            return None
        names, m = features.compute(t, x, [len(t) - 1], self.ref('BTCUSDT', t), self.ref('ETHUSDT', t))
        return names, m[0], float(x[-1, C['close']]), int(t[-1])

    def start_feature_processes(self):
        """The feature processes (spawn, as on Windows: a fork of the running scanner with its threads and sockets is
        not safe on Linux); each one imports the feature code at once, not in the first entry round."""
        n = self.settings.feature_processes
        procs.one_blas_thread()       # owner 29.10: ~100 MB per process instead of ~800 (procs.py)
        self.procs = ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context('spawn'),
                                         initializer=procs.die_with_parent)
        for _ in range(n):
            self.procs.submit(rowpool.warm)

    async def market_rows(self, coins):
        """Features of the coins' last minute for the entry round. Owner 29.10 (audit П4): in
        Settings.feature_processes processes (rowpool.py: ~14 s in 4 threads before); the threads stay as the fallback
        (no shared memory, feature_processes 0, or the processes failed: then the next round starts them again)."""
        loop = asyncio.get_running_loop()
        n = self.settings.feature_processes
        specs = [self.rings[s].spec() for s in coins]
        if n and coins and all(specs):
            try:
                if getattr(self, 'procs', None) is None:
                    self.start_feature_processes()
                ref = lambda sym: self.rings[sym].spec() if sym in self.rings else None
                btc, eth = ref('BTCUSDT'), ref('ETHUSDT')
                rows = await asyncio.gather(*(loop.run_in_executor(self.procs, rowpool.shared_row, sp, btc, eth)
                                              for sp in specs))
                self.errors.pop('features', None)
                return rows
            except Exception as exc:
                self.errors['features'] = 'процессы признаков: ' + type(exc).__name__ + ': ' + str(exc)[:120]
                old, self.procs = self.procs, None
                if old is not None:
                    old.shutdown(wait=False, cancel_futures=True)
        return await asyncio.gather(*(loop.run_in_executor(self.pool, self.market_row, s) for s in coins))

    async def decide(self, boundary):
        """Entry round on a closed 5-minute boundary."""
        if PAUSE.exists():
            self.last_round = dict(t=boundary, candidates=[], opened=[], note='пауза владельца (pause.flag): новых сделок нет')
            return
        if self.settings.contra():
            return await self.enter_contra(boundary)
        self.load_model()
        if not self.model:
            self.last_round = dict(t=boundary, candidates=[], opened=[], note='ИИ ещё не обучен: копим историю')
            return
        started = time.time()
        # owner 29.10 (audit П4): where the seconds between the minute close and the entry go, written to rounds.log:
        # start_s = the round began (after the 4 s wait and the exit round), then each step's end, s after the boundary
        lap = lambda: round(time.time() - boundary, 1)
        timing = dict(start_s=lap())
        coins = [s for s in self.universe if s in self.ready and s in self.rings]
        # 27.10: right after a restart the coins load one by one (a few minutes); the first rounds ranked the cross-section
        # features over 33 or 81 coins instead of 100 (13:15 and 14:30 PC). Training always sees the whole list: wait.
        if len(coins) < 0.9 * len(self.universe):
            self.last_round = dict(t=boundary, candidates=[], opened=[], coins=len(coins),
                                   note=f'история монет ещё загружается ({len(coins)} из {len(self.universe)}): раунд пропущен')
            self.round_log(dict(boundary=boundary, coins=len(coins), opened=0, seconds=0.0, skipped='loading'))
            return
        # 27.10: when the candle stream dropped around the minute close, the coins had no closed minute and the round
        # was skipped without a word (12:40 and 12:45 PC time that day). Now: wait a few seconds for late candles, then
        # load the missing minute from REST; quotes older than 10 s are refreshed from REST as well.
        late = [s for s in coins if self.rings[s].last != boundary - MINUTE]
        for _ in range(6):
            if not late:
                break
            await asyncio.sleep(1)
            late = [s for s in late if self.rings[s].last != boundary - MINUTE]
        late_n = len(late)
        if late:
            await self.repair(late, boundary - 10 * MINUTE, boundary)
        timing['candles_s'] = lap()
        coins = [s for s in coins if self.rings[s].last == boundary - MINUTE]
        stale = [s for s in coins if not (q := self.feed.quotes.get(s)) or self.feed.now() - q['t'] > 10]
        rest_quotes = 0
        if stale:
            try:
                rest_quotes = await self.feed.rest_quotes(stale)
                self.errors.pop('quotes', None)
            except Exception as exc:
                self.errors['quotes'] = type(exc).__name__ + ': ' + str(exc)[:160]
        timing['quotes_s'] = lap()
        retired = await self.retire_old_trades()
        rows = await self.market_rows(coins)
        got = [(s, r) for s, r in zip(coins, rows) if r is not None]
        timing['features_s'] = lap()
        info = dict(late_candles=late_n, rest_candles=late_n - len([s for s in late if self.rings[s].last != boundary - MINUTE]),
                    stale_quotes=len(stale), rest_quotes=rest_quotes)
        if not got:
            self.last_round = dict(t=boundary, candidates=[], opened=[], coins=0, **info,
                                   note='нет свежих свечей ни по одной монете (биржа не отдала минуту): раунд пропущен')
            self.round_log(dict(boundary=boundary, coins=0, opened=0, seconds=round(time.time() - started, 1), **info,
                                skipped=True))
            return
        names = got[0][1][0]
        matrix = np.vstack([r[1] for _, r in got])
        names, matrix = features.cross_section(names, matrix, np.full(len(matrix), boundary))
        if self.settings.scalp():
            timing['cross_s'] = lap()
            return await self.enter_scalp(boundary, started, [s for s, _ in got], names, matrix, info, retired, timing)
        meta = self.model['meta']
        # the model uses part of the computed features (those known in its training rows), found by name
        pred = train.entry_predict(self.model['entry'], meta['names'], names, matrix)
        gate = self.model.get('gate')
        gp = train.entry_predict(gate[0], gate[1], names, matrix) if gate else None
        if pred is None or (gate and gp is None):
            self.last_round = dict(t=boundary, candidates=[], opened=[], note='модель обучена на других признаках: ждём переобучения')
            return
        if meta.get('level_bias'):
            pred = pred - np.asarray(meta['level_bias'], dtype=np.float64)
        now = self.feed.now()
        table, opened, real_wanted = [], [], []
        real_lev = self.real.limits.leverage
        real_liq = 1 / real_lev - self.settings.maintenance_margin - 0.002 if real_lev > 1 else 1.0
        real_allowed = np.array([p / 100 + self.settings.round_trip_cost() < real_liq for p in STOP_GRID_PCT])
        # owner 26.10: no stop inside the coin's ordinary noise (settings.stop_floor_atr15 x 15-minute ATR)
        floor = train.stop_floor(names, matrix, self.settings.stop_floor_atr15)
        # owner 26.10: every trade says which model version, recipe and target opened it
        named = dict(version=self.model.get('version'), recipe=self.model.get('recipe'), target=self.model.get('target'))
        order = np.argsort(-pred.max(1))
        for i in order:
            sym = got[i][0]
            q = self.feed.quotes.get(sym)
            best = int(pred[i].argmax())
            side = 'LONG' if best < len(STOP_GRID_PCT) else 'SHORT'
            row = dict(symbol=sym, side=side, stop_pct=STOP_GRID_PCT[best % len(STOP_GRID_PCT)],
                       expected_pct=round(float(pred[i, best]), 3),
                       long_best=round(float(pred[i, :len(STOP_GRID_PCT)].max()), 3),
                       short_best=round(float(pred[i, len(STOP_GRID_PCT):].max()), 3))
            g = gp[i:i + 1] if gp is not None else None
            if g is not None:
                row['net_pct'] = round(float(g[0, best]), 3)
            table.append(row)
            if not q or now - q['t'] > 10:
                continue
            if self.real.armed:
                side_i, level, value, take = train.choose(pred[i:i + 1], self.settings, real_allowed & floor[i], g)
                if take[0]:
                    real_wanted.append((float(value[0]), sym, 'LONG' if side_i[0] == 1 else 'SHORT', STOP_GRID_PCT[level[0]],
                                        dict(model=self.model['id'], expected_pct=float(value[0]), stop_pct=STOP_GRID_PCT[level[0]],
                                             long=row['long_best'], short=row['short_best'], t=boundary,
                                             net_pct=net_of(g, side_i[0], level[0]), **named)))
            for name, acc in self.paper.accounts.items():
                liq = liquidation_distance(acc.leverage, self.settings.maintenance_margin) if acc.leverage > 1 else 1.0
                allowed = np.array([p / 100 + self.settings.round_trip_cost() < liq for p in STOP_GRID_PCT])
                side_i, level, value, take = train.choose(pred[i:i + 1], self.settings, allowed & floor[i], g)
                if not take[0]:
                    continue
                s_name = 'LONG' if side_i[0] == 1 else 'SHORT'
                decision = dict(model=self.model['id'], expected_pct=float(value[0]), stop_pct=STOP_GRID_PCT[level[0]],
                                long=row['long_best'], short=row['short_best'], t=boundary,
                                net_pct=net_of(g, side_i[0], level[0]), **named)
                p = self.paper.open(name, sym, s_name, q['bid'], q['ask'], STOP_GRID_PCT[level[0]], now, decision)
                if p:
                    opened.append(dict(account=name, symbol=sym, side=s_name, stop_pct=p['stop_pct'],
                                       expected_pct=round(float(value[0]), 3)))
        for value, sym, side, stop_pct, decision in sorted(real_wanted, key=lambda r: -r[0]):
            if not self.real.armed or self.real.free_slots() <= 0:
                break
            try:
                if await self.real.enter(sym, side, stop_pct, decision):
                    opened.append(dict(account='REAL', symbol=sym, side=side, stop_pct=stop_pct, expected_pct=round(value, 3)))
            except Exception as exc:
                self.real.error(exc)
                break
        self.last_round = dict(t=boundary, candidates=table[:30], opened=opened, coins=len(got), retired=retired,
                               above_edge=int((pred.max(1) >= self.settings.min_edge_pct).sum()), note=None, **info)
        self.round_log(dict(boundary=boundary, coins=len(got), opened=len(opened),
                            real=sum(1 for o in opened if o['account'] == 'REAL'), retired=len(retired),
                            seconds=round(time.time() - started, 1), **info))

    async def enter_scalp(self, boundary, started, coins, names, matrix, info, retired, timing=None):
        """«Скальп 15» entry round (owner 28.10, every minute): every version's entry AI (7 / 14 / 30 days) predicts the
        net result of a 15-minute trade for LONG and SHORT of every coin (its own hard stop: scalp.stop_pct); a coin's
        better side enters when the prediction is at least Settings.scalp_min_pred_pct, best first. Every version trades
        on its own paper account S7 / S14 / S30 (10 positions × 50 USDT, 5x) and on F7 / F14 / F30 on any expected profit; real takes the version real_by_mean picks of 7 / 14 above Settings.scalp_real_min_pred_pct (scalp_real_versions
        'mean', owner 29.10 17:52 PC; 'fixed': version scalp_real_days, owner 29.10; 'all': every version above it, 28.10; 'best': only the real_version pick from the threshold), with the owner's real settings. One side per coin, longs and shorts on different coins."""
        s, m = self.settings, self.model
        atr = matrix[:, names.index('m15_atr_14')] if 'm15_atr_14' in names else np.full(len(matrix), np.nan)
        stop = scalp.stop_pct(atr, s)
        ok = np.isfinite(stop)
        ok &= self.scalp_filters(coins, names, matrix, atr, info)     # owner 1.11 plan stage 1b
        stop = np.where(ok, stop, np.nan)
        preds = {}
        for d, booster in sorted(m['entries'].items()):
            if int(d) not in s.scalp_days:                  # owner 1.11: mothballed versions (a model trained before) do not trade
                continue
            pred = np.full((len(matrix), 2), -np.inf)
            if ok.any():
                p = scalp.predict(booster, m['meta']['entries'][d], names, matrix[ok], stop[ok])
                if p is None:
                    continue
                pred[ok] = p
            preds[d] = pred
        timing = dict(timing or {}, predict_s=round(time.time() - boundary, 1))
        if not preds:
            self.last_round = dict(t=boundary, candidates=[], opened=[], note='модель обучена на других признаках: ждём переобучения')
            return
        now = self.feed.now()
        pick = self.real_version(now)
        real_days = pick['days'] if pick['days'] in preds else min(preds)
        only = self.real.entry_days                             # owner 30.10: the version he chose for real, 0 = every version
        named = dict(model=m['id'], version=m.get('version'), recipe=scalp.TARGET, target=scalp.TARGET, t=boundary)
        opened, real_wanted, versions, table = [], [], {}, []
        by_eval = s.scalp_eval and s.scalp_real_versions == 'eval'
        for d, pred in preds.items():
            best = pred.max(1)
            rows = []
            for i in np.argsort(-best):
                if not np.isfinite(best[i]):
                    continue
                sym = coins[i]
                side = 'LONG' if pred[i, 0] >= pred[i, 1] else 'SHORT'
                row = dict(symbol=sym, side=side, stop_pct=round(float(stop[i]), 3), expected_pct=round(float(best[i]), 3),
                           long_best=round(float(pred[i, 0]), 3), short_best=round(float(pred[i, 1]), 3),
                           versions={str(k): round(float(v[i].max()), 3) for k, v in preds.items()})
                rows.append(row)
                q = self.feed.quotes.get(sym)
                main = best[i] >= s.scalp_min_pred_pct
                free = s.scalp_free_min_pred_pct is not None and best[i] > s.scalp_free_min_pred_pct
                if by_eval:                                     # owner 30.10: real's signals come from eval_real
                    real = False
                elif s.scalp_real_versions == 'all':
                    real = best[i] > s.scalp_real_min_pred_pct
                elif s.scalp_real_versions == 'fixed':          # owner 29.10: one version, its own threshold
                    real = d == real_days and best[i] >= s.scalp_real_min_pred_pct
                elif s.scalp_real_versions == 'mean':           # owner 29.10 17:52 PC: the picked version, strictly above
                    real = d == real_days and best[i] > s.scalp_real_min_pred_pct
                else:
                    real = main and d == real_days
                if not (main or free or real) or not q or now - q['t'] > 10:
                    continue
                decision = dict(named, days=d, expected_pct=float(best[i]), stop_pct=row['stop_pct'], long=row['long_best'],
                                short=row['short_best'])
                if real and self.real.armed and (not only or d == only):
                    real_wanted.append((float(best[i]), sym, side, row['stop_pct'], dict(decision)))
                # owner 28.10: S<d> from the threshold; F<d> (paper only) on any expected profit
                for account in ([f'S{d}'] if main else []) + ([f'F{d}'] if free else []):
                    if account not in self.paper.accounts:
                        continue
                    got = self.paper.open(account, sym, side, q['bid'], q['ask'], row['stop_pct'], now, dict(decision))
                    if got:
                        timing.setdefault('first_paper_s', round(time.time() - boundary, 1))
                        opened.append(dict(account=account, symbol=sym, side=side, stop_pct=got['stop_pct'],
                                           expected_pct=row['expected_pct']))
            top = rows[0] if rows else None
            versions[str(d)] = dict(best=top['expected_pct'] if top else None, symbol=top['symbol'] if top else None,
                                    side=top['side'] if top else None, above=int((best >= s.scalp_min_pred_pct).sum()),
                                    longs=int((pred[:, 0] >= s.scalp_min_pred_pct).sum()),
                                    shorts=int((pred[:, 1] >= s.scalp_min_pred_pct).sum()))
            if d == real_days:
                table = rows
        if by_eval and self.real.armed:
            chosen = {d: p for d, p in preds.items() if not only or d == only}
            real_wanted += self.eval_real(coins, names, matrix, stop, chosen, named, now)
        tried = set()            # owner 28.10: several versions may want one coin: the higher prediction goes first, once
        if not real_follows(self, 'scalp'):       # owner 3.11: real follows a rule (or 'auto' without the AI)
            real_wanted = []
        for value, sym, side, stop_pct, decision in sorted(real_wanted, key=lambda r: -r[0]):
            if not self.real.armed or self.real.free_slots() <= 0:
                break
            if sym in tried:
                continue
            tried.add(sym)
            try:
                timing.setdefault('real_start_s', round(time.time() - boundary, 1))
                if await self.real.enter(sym, side, stop_pct, decision):
                    opened.append(dict(account='REAL', symbol=sym, side=side, stop_pct=stop_pct, expected_pct=round(value, 3)))
            except Exception as exc:
                self.real.error(exc)
                break
        book = self.enter_book(boundary, coins, names, matrix, stop, ok, named, now, opened, timing)
        evaluator = self.enter_eval(coins, names, matrix, stop, ok, preds, named, now, opened, timing)
        timing['end_s'] = round(time.time() - boundary, 1)
        top = table[0] if table else None
        above = versions[str(real_days)]['above']
        overall = max((v['best'] for v in versions.values() if v['best'] is not None), default=None)
        self.scalp_now = dict(t=boundary, best=top['expected_pct'] if top else None, symbol=top['symbol'] if top else None,
                              side=top['side'] if top else None, threshold=s.scalp_min_pred_pct, above=above,
                              longs=versions[str(real_days)]['longs'], shorts=versions[str(real_days)]['shorts'],
                              coins=len(coins), real_days=real_days, best_any=overall, versions=versions, book=book,
                              evaluator=evaluator)
        # owner 31.10: the round's entries for the chart — the deciding paper accounts (O with the evaluator, S without),
        # one per coin, and real; [symbol, 'L'/'S']
        dec = 'O' if s.scalp_eval else 'S'
        paper = list({o['symbol']: [o['symbol'], o['side'][0]] for o in opened
                      if o['account'][:1] == dec and o['account'][1:].isdigit()}.values())
        real_in = [[o['symbol'], o['side'][0]] for o in opened if o['account'] == 'REAL']
        self.scalp_history = (self.scalp_history + [[boundary, self.scalp_now['best'], overall, paper, real_in]])[-240:]
        self.store.set('scalp_history', self.scalp_history)
        self.last_round = dict(t=boundary, candidates=table[:30], opened=opened, coins=len(coins), retired=retired,
                               above_edge=above, note=None, real_days=real_days, **info)
        self.round_log(dict(boundary=boundary, coins=len(coins), opened=len(opened), best=self.scalp_now['best'],
                            best_any=overall, real_days=real_days,
                            real=sum(1 for o in opened if o['account'] == 'REAL'), retired=len(retired),
                            seconds=round(time.time() - started, 1), **info, timing=timing))

    def scalp_filters(self, coins, names, matrix, atr, info):
        """Owner 1.11 plan stage 1b: which coins may enter this round (paper and real alike). Left out: a coin that does not
        give Settings.scalp_need_leverage (known once Binance's brackets were read with a key), a 24 h turnover below
        scalp_min_volume_x x the position (the larger of paper's and real's), the last scalp_funding_skip_s before the
        coin's funding, a 1-minute candle of the last scalp_anomaly_min minutes spanning scalp_anomaly_atr x ATR15 or more.
        The counts go to info['filtered'] for the page."""
        s, n = self.settings, len(coins)
        keep = np.ones(n, bool)
        out = dict(leverage=0, volume=0, funding=0, anomaly=0)
        if s.scalp_need_leverage:
            known = getattr(self.real, 'max_leverage', None) or {}
            bad = np.array([known.get(c, s.scalp_need_leverage) < s.scalp_need_leverage for c in coins], bool)
            out['leverage'] = int((bad & keep).sum())
            keep &= ~bad
        if s.scalp_min_volume_x and 'qv_log_1440' in names:
            notional = max([self.paper.margin(a) * self.paper.accounts[a].leverage for a in self.paper.accounts
                            if a[:1] == 'O' and a[1:].isdigit()] or [0.0])
            lim = getattr(self.real, 'limits', None)
            if getattr(self.real, 'armed', False) and lim is not None:
                notional = max(notional, lim.margin_usdt * lim.leverage)
            turnover = np.expm1(matrix[:, names.index('qv_log_1440')].astype(float))
            bad = ~(turnover >= s.scalp_min_volume_x * notional) if notional > 0 else np.zeros(n, bool)
            out['volume'] = int((bad & keep).sum())
            keep &= ~bad
        now = self.feed.now()
        if s.scalp_funding_skip_s:
            marks = getattr(self.feed, 'mark', {}) or {}
            bad = np.array([0 <= (marks.get(c) or {}).get('T', -1e18) - now <= s.scalp_funding_skip_s for c in coins], bool)
            out['funding'] = int((bad & keep).sum())
            keep &= ~bad
        if s.scalp_anomaly_atr:
            k = s.scalp_anomaly_min
            bad = np.zeros(n, bool)
            for i, c in enumerate(coins):
                ring = self.rings.get(c)
                if ring is None or ring.n < k or not np.isfinite(atr[i]) or atr[i] <= 0:
                    continue
                x = ring.x[ring.n - k:ring.n]
                span = (x[:, C['high']] - x[:, C['low']]) / x[:, C['close']]
                bad[i] = bool(np.nanmax(span, initial=0.0) >= s.scalp_anomaly_atr * atr[i]) if np.isfinite(span).any() else False
            out['anomaly'] = int((bad & keep).sum())
            keep &= ~bad
        info['filtered'] = out
        return keep

    def enter_book(self, boundary, coins, names, matrix, stop, ok, named, now, opened, timing):
        """Owner 29.10: the B versions (7 / 14 days + order book, liquidations, premium) on paper only, after real has
        entered (they never delay it): a coin's better side enters account B<d> when the prediction is at least
        Settings.scalp_book_min_pred_pct, best first. Returns {days: top of the round} for the page."""
        s, m = self.settings, self.model
        out = {}
        if s.scalp_book_min_pred_pct is None:
            return out
        for d, booster in sorted((m.get('book') or {}).items()):
            pred = np.full((len(matrix), 2), -np.inf)
            if ok.any():
                p = scalp.predict(booster, m['meta']['book_entries'][d], names, matrix[ok], stop[ok])
                if p is None:
                    continue
                pred[ok] = p
            best = pred.max(1)
            account, top = f'B{d}', None
            for i in np.argsort(-best):
                if not np.isfinite(best[i]):
                    continue
                sym = coins[i]
                side = 'LONG' if pred[i, 0] >= pred[i, 1] else 'SHORT'
                top = top or dict(best=round(float(best[i]), 3), symbol=sym, side=side)
                if best[i] < s.scalp_book_min_pred_pct or account not in self.paper.accounts:
                    break
                q = self.feed.quotes.get(sym)
                if not q or now - q['t'] > 10:
                    continue
                st = round(float(stop[i]), 3)
                decision = dict(named, days=d, book=True, expected_pct=float(best[i]), stop_pct=st,
                                long=round(float(pred[i, 0]), 3), short=round(float(pred[i, 1]), 3))
                got = self.paper.open(account, sym, side, q['bid'], q['ask'], st, now, decision)
                if got:
                    timing.setdefault('first_book_s', round(time.time() - boundary, 1))
                    opened.append(dict(account=account, symbol=sym, side=side, stop_pct=got['stop_pct'],
                                       expected_pct=round(float(best[i]), 3)))
            out[str(d)] = dict(top or dict(best=None, symbol=None, side=None),
                               above=int((best >= s.scalp_book_min_pred_pct).sum()))
        return out

    def enter_eval(self, coins, names, matrix, stop, ok, preds, named, now, opened, timing):
        """Owner 30.10: the evaluator decides the paper entries of O7 / O14 / O30, after real has entered (never delays it):
        a version's candidates (prediction from scalp_eval_floor_pct, the coin's better side) enter when the evaluator
        expects more than scalp_eval_min_pct, best first. Returns {days: the round's numbers} for the page."""
        s, m = self.settings, self.model
        out = {}
        if not s.scalp_eval:
            return out
        counts = self.eval_version_trades()
        for d, pred in sorted(preds.items()):
            best = pred.max(1)
            rows = np.flatnonzero(np.isfinite(best) & (best >= s.scalp_eval_floor_pct))
            info = out[str(d)] = dict(candidates=int(len(rows)), above=0, best=None, symbol=None, side=None,
                                      check_trades=counts.get(int(d)), min_trades=s.scalp_eval_version_min_trades,
                                      threshold=self.eval_min())
            if not self.eval_version_ok(d, counts):        # owner 30.10 (2.6): too few check trades, no entries
                info['note'] = f'мало сделок на проверке оценщика ({counts.get(int(d), 0)} < {s.scalp_eval_version_min_trades}): версия не входит'
                info['blocked'] = True
                continue
            prev = m.get('prev') or {}
            # owner 30.10 (rollback): PX trades O's entries under the replaced exit AI, PE the replaced entry model's own
            tags = ['O'] + (['PX'] if prev.get('exit') else []) + (['PG'] if prev.get('exit_gate') else [])  # owner 30.10 (2.7): PG
            if not self.eval_round(f'O{d}', tags, d, pred, rows, coins, names, matrix, stop, named, now, opened, timing, info):
                continue
            if prev.get('eval'):                     # owner 30.10 (2.7): PV, the same candidates through the replaced evaluator
                self.eval_round(f'PV{d}', ['PV'], d, pred, rows, coins, names, matrix, stop, named, now, opened, timing, {},
                                evaluator=prev['eval']['model_'])
            r = (prev.get('entry') or {}).get(d)
            old = scalp.predict(r['entry'], r['names'], names, matrix[ok], stop[ok]) if r else None
            if old is not None:
                full = np.full((len(matrix), 2), -np.inf)
                full[ok] = old
                wide = np.flatnonzero(full.max(1) >= s.scalp_eval_floor_pct)
                self.eval_round(f'PE{d}', ['PE'], d, full, wide, coins, names, matrix, stop, named, now, opened, timing, {})
        return out

    def eval_min(self):
        """Owner 2.11: the evaluator's threshold: the one the last training picked for scalp_eval_min_per_day trades a day
        (meta['eval_threshold']), else Settings.scalp_eval_min_pct. Paper, real and the page alike."""
        got = (self.model.get('meta') or {}).get('eval_threshold')
        return float(got) if got is not None else self.settings.scalp_eval_min_pct

    def eval_version_trades(self):
        """Owner 30.10 (point 2.6): {days: the version's trades on the working evaluator's 48 h check} from the last
        training (meta['evaluator']: 'old' when the working one stayed, 'new' when it came in), {} without numbers."""
        ev = (self.model.get('meta') or {}).get('evaluator') or {}
        res = ev.get('old') if ev.get('kept') else ev.get('new')
        out = {}
        for d, v in ((res or {}).get('variants') or {}).items():
            if isinstance(v, dict) and v.get('trades') is not None:
                out[int(d)] = int(v['trades'])
        return out

    def eval_version_ok(self, d, counts=None):
        """Owner 30.10 (point 2.6): may version d enter through the evaluator? At least
        Settings.scalp_eval_version_min_trades check trades of its own; no numbers: yes. Paper and real alike."""
        need = self.settings.scalp_eval_version_min_trades
        counts = self.eval_version_trades() if counts is None else counts
        return not need or not counts or counts.get(int(d), 0) >= need

    def entry_version(self, d):
        """The entry model that really trades in version d: the champion rule may keep an older one in a newer training."""
        m = self.model
        return ((m['meta'].get('champion') or {}).get(str(d)) or {}).get('version') or m.get('version')

    def eval_real(self, coins, names, matrix, stop, preds, named, now):
        """Owner 30.10: real's signals, the entries the evaluator passes for every version, like O7 / O14 / O30. A list of
        (evaluator score, symbol, side, stop, decision); enter_scalp takes each coin once, the highest score first."""
        s, m = self.settings, self.model
        out = []
        if m.get('eval') is None:
            return out
        counts = self.eval_version_trades()
        for d, pred in sorted(preds.items()):
            if not self.eval_version_ok(d, counts):            # owner 30.10 (2.6): like O<d>
                continue
            best = pred.max(1)
            rows = np.flatnonzero(np.isfinite(best) & (best >= s.scalp_eval_floor_pct))
            sign = np.where(pred[rows, 0] >= pred[rows, 1], 1.0, -1.0)
            score = scalp.eval_score(m['eval'], names, matrix, rows, sign, stop[rows], best[rows], days=d)
            if score is None:
                continue
            for j in np.flatnonzero(score > self.eval_min()):
                i, q = rows[j], self.feed.quotes.get(coins[rows[j]])
                if not q or now - q['t'] > 10:
                    continue
                st = round(float(stop[i]), 3)
                out.append((float(score[j]), coins[i], 'LONG' if sign[j] > 0 else 'SHORT', st,
                            dict(named, version=self.entry_version(d), days=d, expected_pct=float(best[i]), eval_pct=float(score[j]), stop_pct=st,
                                 long=round(float(pred[i, 0]), 3), short=round(float(pred[i, 1]), 3))))
        return out

    def eval_round(self, name, tags, d, pred, rows, coins, names, matrix, stop, named, now, opened, timing, info,
                   evaluator=None):
        """One account's candidates through the evaluator (evaluator: another one, the rollback's PV); tags: the account
        families that take them (name's first letters + the version). False without an evaluator or an account."""
        s, m = self.settings, self.model
        best = pred.max(1)
        ev = m.get('eval') if evaluator is None else evaluator
        if not len(rows) or ev is None or name not in self.paper.accounts:
            return False
        sign = np.where(pred[rows, 0] >= pred[rows, 1], 1.0, -1.0)
        score = scalp.eval_score(ev, names, matrix, rows, sign, stop[rows], best[rows], days=d)
        if score is None:
            info['note'] = 'оценщик обучен на других признаках: ждём переобучения'
            return False
        info['above'] = int((score > self.eval_min()).sum())
        for j in np.argsort(-score):
            i = rows[j]
            sym, side = coins[i], 'LONG' if sign[j] > 0 else 'SHORT'
            if info.get('best') is None:
                info.update(best=round(float(score[j]), 3), symbol=sym, side=side)
            if score[j] <= self.eval_min():
                break
            q = self.feed.quotes.get(sym)
            if not q or now - q['t'] > 10:
                continue
            st = round(float(stop[i]), 3)
            for tag in tags:
                account = f'{tag}{d}'
                if account not in self.paper.accounts:
                    continue
                decision = dict(named, version=self.entry_version(d), days=d, expected_pct=float(best[i]), eval_pct=float(score[j]), stop_pct=st,
                                long=round(float(pred[i, 0]), 3), short=round(float(pred[i, 1]), 3))
                got = self.paper.open(account, sym, side, q['bid'], q['ask'], st, now, decision)
                if got:
                    timing.setdefault('first_eval_s', round(time.time() - named['t'], 1))
                    opened.append(dict(account=account, symbol=sym, side=side, stop_pct=got['stop_pct'],
                                       expected_pct=round(float(best[i]), 3), eval_pct=round(float(score[j]), 3)))
        return True

    def real_version(self, now):
        """Which «Скальп 15» version real trades (owner 28.10): before any paper trade the best on the training's
        check of the last scalp_test_hours; then the most % of deposit on paper since the launch (after
        scalp_pick_window_h: over the last scalp_pick_window_h hours). Once versions have scalp_pick_min_trades trades
        in that window only they compete, and the real version changes only when another leads it by at least
        scalp_pick_margin_pct % of deposit. The owner's button (real.entry_days, 30.10) goes before all that. The choice
        is kept in the store (kv scalp_real_version)."""
        s, m = self.settings, self.model
        have = sorted(m['entries'])
        launch = self.store.get('scalp_launch')
        if not launch:
            launch = now
            self.store.set('scalp_launch', launch)
        since = max(launch, now - s.scalp_pick_window_h * 3600)
        stats = {}
        for d in have:
            st = self.store.summary(f'S{d}', since)
            stats[d] = dict(trades=st['trades'], pnl=st['pnl'], pct=round(100 * st['pnl'] / s.scalp_paper_deposit, 3))
        old = self.store.get('scalp_real_version') or {}
        current = old.get('days') if old.get('days') in have else None
        if not any(st['trades'] for st in stats.values()):
            checks = m['meta'].get('variants') or {}
            scored = {d: checks.get(str(d)) or checks.get(d) for d in have}
            scored = {d: v for d, v in scored.items() if v and 'skipped' not in v}
            pick = max(scored, key=lambda d: scalp.variant_score(scored[d])) if scored else have[0]
            why = f'проверка на истории {s.scalp_test_hours} ч (сделок на бумаге ещё нет)'
        else:
            enough = [d for d in have if stats[d]['trades'] >= s.scalp_pick_min_trades]
            lead = max(enough or have, key=lambda d: stats[d]['pct'])
            hours = (now - since) / 3600
            span = f'за {hours:.0f} ч' if hours < s.scalp_pick_window_h - 0.5 else f'за последние {s.scalp_pick_window_h:.0f} ч'
            if enough and current in enough and lead != current \
                    and stats[lead]['pct'] - stats[current]['pct'] < s.scalp_pick_margin_pct:
                pick = current
                why = f'{span}: лидер {lead} дн. впереди меньше чем на {s.scalp_pick_margin_pct:g} % депозита, остаёмся'
            else:
                pick = lead
                why = (f'больше всего % депозита на бумаге {span}' + ('' if enough else
                       f' (пока ни у одной версии нет {s.scalp_pick_min_trades} сделок)'))
        if s.scalp_real_versions == 'fixed':                   # owner 29.10: real follows the version he chose
            pick = s.scalp_real_days if s.scalp_real_days in have else have[0]
            why = f'выбор владельца: только эта версия, прогноз от {s.scalp_real_min_pred_pct:+g} %'.replace('-', '−')
        elif s.scalp_real_versions == 'mean':
            pick, why = self.real_by_mean(have, current)
        elif s.scalp_real_versions == 'eval' and s.scalp_eval:  # owner 30.10: no choice, real takes every version
            pick, why = current or have[0], 'реал входит по сигналам оценщика всех версий'
        only = self.real.entry_days
        if only in have:                                       # owner 30.10: his button in the panel goes before all of the above
            pick, why = only, f'выбор владельца в пульте: только версия {only} дн.'
        pick = int(pick)
        if pick != old.get('days'):
            self.store.set('scalp_real_version', dict(days=pick, t=now, why=why))
            self.store.event('REAL_VERSION', dict(days=pick, why=why, stats=stats))
        self.scalp_pick = dict(days=pick, why=why, since=since, stats={str(d): v for d, v in stats.items()}, only=only,
                               min_trades=s.scalp_pick_min_trades, margin_pct=s.scalp_pick_margin_pct)
        return self.scalp_pick

    def real_by_mean(self, have, current):
        """Owner 29.10 (17:52 PC): of the versions scalp_real_pick_days the one whose 48 h check held by the exit AI above
        the F threshold (variants[d]['exit_ai'], the row with above=True) gives more net % per trade after fees. Versions
        with fewer than Settings.scalp_real_pick_min_trades such trades do not compete (owner 30.10: 4 trades are noise);
        none left or a tie keeps the current pick. Returns (days, why)."""
        s = self.settings
        pool = [d for d in s.scalp_real_pick_days if d in have] or have
        checks = self.model['meta'].get('variants') or {}
        means, counts, need = {}, {}, s.scalp_real_pick_min_trades
        for d in pool:
            v = checks.get(str(d)) or checks.get(d) or {}
            row = next((x for x in v.get('exit_ai') or [] if x.get('above')), None)
            counts[d] = int((row or {}).get('trades') or 0)
            if row and counts[d] >= need and row.get('mean') is not None:
                means[d] = float(row['mean'])
        keep = current if current in pool else pool[0]
        names = ' / '.join(f'{d}' for d in pool)
        if not means:
            return keep, f'у версий {names} дн. меньше {need} сделок на проверке с ИИ выхода: остаётся прежняя'
        top = max(means.values())
        leaders = [d for d in pool if means.get(d) == top]
        pick = keep if keep in leaders else leaders[0]
        text = ', '.join(f'{d} дн. {means[d]:+.2f} % ({counts[d]} сд.)' if d in means
                         else f'{d} дн. {counts[d]} сд. — мало, нужно от {need}' for d in pool)
        why = f'больше % на сделку после комиссий на проверке {s.scalp_test_hours} ч с ИИ выхода ({text})'
        return pick, why.replace('-', '−')

    def from_old_model(self, p):
        """Was the trade opened by an entry model older than the working one (settings.new_model_close)?"""
        mode, d = self.settings.new_model_close, p.get('decision') or {}
        if self.settings.scalp():
            # owner 28.10: trades of the old goals are closed once; a new «Скальп 15» version keeps the open trades
            # (they last at most an hour and the working exit AI manages them, whichever version opened them)
            return d.get('target') != scalp.TARGET
        if mode == 'off' or not self.model:
            return False
        if mode == 'recipe':
            return d.get('recipe') != self.model.get('recipe')
        return d.get('model') != self.model['id']

    async def retire_old_trades(self):
        """Owner 28.10: when a new entry model takes over, the open trades of older models are closed at market
        (reason MODEL_CHANGE, no coin pause) before the entry round, so the new model trades on its own signals.
        Real trades too while real entries are on (settings.new_model_close_real); their close is booked by the next sync. Returns the closes."""
        paper = [(a, s) for a, book in self.paper.positions.items() for s, p in book.items()
                 if self.from_old_model(p) and not p.get('pending')]
        real = [s for s, p in self.real.state['positions'].items() if not p.get('closing') and self.from_old_model(p)] \
            if self.settings.new_model_close_real and self.real.armed and self.real.client else []
        if not paper and not real:
            return []
        now = self.feed.now()
        stale = sorted({s for _, s in paper if not (q := self.feed.quotes.get(s)) or now - q['t'] > 10})
        if stale:
            try:
                await self.feed.rest_quotes(stale)
            except Exception as exc:
                self.errors['quotes'] = type(exc).__name__ + ': ' + str(exc)[:160]
        now = self.feed.now()
        prices = {s: (q['bid'], q['ask']) for s in {s for _, s in paper}
                  if (q := self.feed.quotes.get(s)) and now - q['t'] <= 10}
        out = []
        for trade in self.paper.close_all(prices, now, 'MODEL_CHANGE', only=self.from_old_model, pause=False):
            self.store.event('CLOSE', trade)
            out.append(dict(account=trade['account'], symbol=trade['symbol'], version=trade['decision'].get('version'),
                            pnl=round(trade['pnl'], 4)))
        for sym in real:
            try:
                await self.real.ai_close(sym, 'MODEL_CHANGE')
                out.append(dict(account='REAL', symbol=sym, version=(self.real.state['positions'].get(sym, {})
                                                                     .get('decision') or {}).get('version')))
            except Exception as exc:
                self.real.error(exc)
                break
        if out:
            self.store.event('MODEL_CHANGE_CLOSE', dict(model=self.model['id'], version=self.model.get('version'),
                                                        trades=out))
        return out

    def round_log(self, row):
        """One line per entry round in data/vivaly/rounds.log (27.10): coins checked, late candles / quotes and what REST
        filled, trades opened, how long the round took. Shows at once whether a round was skipped and why."""
        row = dict(pc=time.strftime('%Y-%m-%d %H:%M', time.localtime(row.pop('boundary'))), **row)
        path = HOME / 'rounds.log'
        try:
            if path.exists() and path.stat().st_size > 2_000_000:
                path.replace(path.with_suffix('.log.1'))
            with path.open('a', encoding='utf8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        except OSError:
            pass

    async def repair(self, symbols, start, end):
        """Minutes [start, end) a stream drop lost, from REST (weight 1 per coin, 8 coins at a time), written like a
        stream minute: ring, bar files, paper stop check. Returns the number of coins that got candles."""
        gate = asyncio.Semaphore(8)

        async def one(sym):
            async with gate:
                try:
                    rows = await self.feed.last_minutes(sym, start, end)
                    self.errors.pop('repair', None)
                except Exception as exc:
                    self.errors['repair'] = type(exc).__name__ + ': ' + str(exc)[:160]
                    return 0
                ring, added = self.rings.get(sym), 0
                for t, row in rows:
                    if ring is not None and ring.n and t <= ring.last:
                        i = ring.n - 1 - (ring.last - t) // MINUTE
                        if i < 0 or np.isfinite(ring.x[i, C['close']]):
                            continue           # the stream had this minute
                    self.on_minute(sym, t, row)
                    added += 1
                return 1 if added else 0

        return sum(await asyncio.gather(*(one(s) for s in symbols)))

    async def gap_repair(self):
        """Every minute (at :30): holes in the last 90 minutes of a coin's live minutes (stream drops) are loaded from
        REST. Until 27.10 they stayed NaN until the next restart, so the features of those coins saw holes."""
        while True:
            now = self.feed.now()
            await asyncio.sleep(max(1.0, (int(now) // MINUTE + 1) * MINUTE + 30 - now))
            try:
                end = int(self.feed.now()) // MINUTE * MINUTE - MINUTE      # the last closed minute stays to the stream
                start = end - 90 * MINUTE
                holes = []
                live = set(self.feed.symbols)
                for sym, ring in list(self.rings.items()):
                    if not ring.n or sym not in live:
                        continue
                    a = max(0, ring.n - 95)
                    t, x = ring.t[a:ring.n], ring.x[a:ring.n, C['close']]
                    if ring.last < end - MINUTE or np.isnan(x[(t >= start) & (t < end)]).any():
                        holes.append(sym)
                if holes:
                    filled = await self.repair(holes, start, end)
                    self.repaired['coins'] += filled
                    self.repaired['last'] = dict(t=time.time(), coins=len(holes), filled=filled)
            except Exception as exc:
                self.errors['repair'] = type(exc).__name__ + ': ' + str(exc)[:160]

    def position_state(self, p, mid):
        """Trade state for the exit AI as in training: from the mid price at entry and the mid now (training uses candle
        closes; paper's entry carries the slippage reserve and marks use the worse side of the book, which made the
        trade look ~0.05-0.1 % worse than it was)."""
        d = 1 if p['side'] == 'LONG' else -1
        base = p.get('fair_entry') or p['entry']
        best = d * (p['best'] / base - 1)
        # distance to the stop / break-even rule's stop: training's checkpoints (also of the trailing goals) know only
        # that one, a trailing stop moved by the AI is not a state it learned
        stop = (p['be_stop'] if p['be_on'] else p.get('initial_stop') or p['stop']) if p.get('trailed') else p['stop']
        return [d * (mid / base - 1) * 100, best * 100, (self.feed.now() - p['opened']) / 3600, p['stop_pct'],
                d * (mid / stop - 1) * 100, float(p['be_on']), d]

    def trail_decision(self, model, names, vec, state):
        """Trailing exit goal (owner 27.10, step 2): the hold value of every distance of the goal's menu; returns
        (best value, its distance as a price fraction or None when the coin's ATR is unknown). The distance is never
        below Settings.trail_floor (owner 28.10: 5 round-trip costs), like training."""
        trail = model['exit_trail']
        cols = train.columns(names + train.STATE + ['trail_distance'], model['meta'].get('exit_names') or [])
        if cols is None:
            return None, None
        mults = [float(m) for m in trail['mults']]
        base = np.concatenate([vec, np.array(state, dtype=np.float32)])
        x = np.vstack([np.append(base, np.float32(m)) for m in mults])[:, cols]
        pred = model['exit'].predict(x)
        i = int(np.argmax(pred))
        if trail.get('unit') == 'pct':
            scale = 0.01
        else:
            atr = float(vec[names.index('m15_atr_14')]) if 'm15_atr_14' in names else float('nan')
            scale = atr if np.isfinite(atr) and atr > 0 else None
        return float(pred[i]), (max(mults[i] * scale, self.settings.trail_floor()) if scale else None)

    @staticmethod
    def trail_level(p, base, after_profit):
        """Stop of the trailing goal like training (labels.trail_sim): `trail` behind the best price, only tightened;
        after_profit: only once it locks in at least break-even (entry + fees). None = no move."""
        dist = p.get('trail')
        if not dist:
            return None
        d = 1 if p['side'] == 'LONG' else -1
        level = base * (1 + d * (d * (p['best'] / base - 1) - dist))
        if after_profit and d * (level - p['be_stop']) < 0:
            return None
        return level if d * (level - p['stop']) > 0 else None

    def mark_exit(self, by):
        """Owner 27.10: every trade says which exit goal (and model version) manages it; a closed trade keeps the last one."""
        if not by:
            return
        for book in list(self.paper.positions.values()) + [self.real.state['positions']]:
            for p in book.values():
                p['exit_by'] = by

    def min5_rule(self, account, p, q, age):
        """Owner 1.11 plan stage 1b, once per trade at minute Settings.scalp_min5_min, paper and real alike: deeper than
        scalp_min5_deep_pct % after costs -> True (closed, reason MIN5); below 0 -> the take moves to break-even
        + scalp_be_net_pct (ladder.py, reason TAKE_BE) and the exit AI keeps deciding."""
        s = self.settings
        if not s.scalp_min5_min or age < s.scalp_min5_min or p.get('min5') is not None or p.get('take_pct') is None:
            return False
        net = ladder.net_pct(p, q['bid'] if p['side'] == 'LONG' else q['ask'], s)
        p['min5'] = round(net, 3)
        deep = net < s.scalp_min5_deep_pct
        if not deep and net < 0:
            p['take_be'] = True
        self.store.event('MIN5', dict(account=account, symbol=p['symbol'], net_pct=p['min5'], close=deep, take_be=bool(p.get('take_be'))))
        (self.real.save if account == 'REAL' else self.paper.save)()
        return deep

    def spike_close(self, p, age, mid, base, d):
        """Owner 31.10: did the mid move our way by Settings.scalp_spike_stop of the trade's stop within scalp_spike_min
        minutes, with the trade above 0 after costs? Remembers the mid of each minute in the position (p['mids'])."""
        s, n = self.settings, self.settings.scalp_spike_min
        mids = p.setdefault('mids', [])
        if mids and mids[-1][0] == age:
            mids[-1][1] = mid
        else:
            mids.append([age, mid])
        del mids[:-(n + 2)]
        before = next((v for a, v in mids if a == age - n), None)
        if s.scalp_spike_stop is None or before is None:
            return False
        return bool(d * (mid - before) / base * 100 >= s.scalp_spike_stop * p['stop_pct']
                    and d * (mid / base - 1) - s.round_trip_cost() > 0)

    # ------------------------------------------------------------------ which strategy real follows
    def real_rules(self):
        return real_rules(self)

    def real_strategy(self):
        return real_strategy(self)

    def real_follows(self, name):
        return real_follows(self, name)

    # ------------------------------------------------------------------ «Шпильки» (owner 3.11, wick.py)
    def quote_wick(self, sym, bid, now):
        """Every live quote: a fill of W starts the coin's cooldown; a drop of wick_trigger_pct % below the last minute
        sends the deep limit order (enter_wick). A coin with a trade of W (open or waiting) gets no new order."""
        if self.universe and sym not in self.universe:
            return
        w = self.paper.positions.get(wick.ACCOUNT, {}).get(sym)
        if w and not w.get('pending') and self.wick.filled.get(sym, 0) < w['opened']:
            self.wick.fill(sym, w['opened'])
        g = self.wick.quote(sym, bid, now, busy=w is not None)
        if g:
            asyncio.get_running_loop().create_task(self.enter_wick(g, now))

    def wick_spot_check(self, sym, now):
        """Owner 5.11 «Шпильки + фильтр»: a waiting «Шпильки» order (paper W and real) is withdrawn once spot of the coin
        fell wick_depth_pct - wick_spot_gap_pct % below its close of the reference minute (every futures quote and every
        spot trade of the coin)."""
        if self.wick is None:
            return
        w = self.paper.positions.get(wick.ACCOUNT, {}).get(sym)
        w = w if w and w.get('pending') else None
        real = [cid for cid, it in self.real.state.get('intents', {}).items()
                if it.get('limit') and it.get('symbol') == sym
                and ((it.get('ctx') or {}).get('decision') or {}).get('strategy') == 'wick'] if self.real.state else []
        if w is None and not real:
            return
        dec = (w or {}).get('decision') or ((self.real.state['intents'][real[0]].get('ctx') or {}).get('decision') or {})
        t = dec.get('ref_t')
        if t is None:
            return
        d = self.wick.spot_veto(sym, t)
        if d is None:
            return
        if w is not None:
            self.paper.withdraw(wick.ACCOUNT, sym, now, 'SPOT_FILTER', spot_pct=round(-d, 2))
            self.wick.count('withdrawn', now)
            self.wick.note(sym, f'спот упал так же (−{d:.1f} %) — заявка снята', spot_pct=round(-d, 2))
        if real and sym not in self.spot_withdrawing:
            self.spot_withdrawing.add(sym)
            asyncio.get_running_loop().create_task(self.withdraw_wick_real(sym, real, d))

    async def withdraw_wick_real(self, sym, cids, d):
        try:
            if await self.real.withdraw_wick(cids):
                self.wick.note(sym, f'реал: спот упал так же (−{d:.1f} %) — заявка снята', spot_pct=round(-d, 2))
        except Exception as exc:
            self.real.error(exc)
        finally:
            self.spot_withdrawing.discard(sym)

    async def enter_wick(self, g, now):
        """The price dropped (wick.Live.quote): a limit BUY wick_depth_pct % below the last minute on paper W and, when the
        owner picked «Шпильки» for real and real is on, on Binance (post-only, the owner's real settings), both living until
        the end of the minute. Emergency stop wick_stop_pct, take wick_take_pct as a resting limit, timer wick_hold_min."""
        s, sym = self.settings, g['symbol']
        try:
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if not q or not 0 < q['bid'] <= q['ask']:
                self.wick.done(sym, 'нет котировки')
                return
            bid, ask = q['bid'], q['ask']
            # owner 5.11 20:12 PC: W at 10x -> the 20 % stop is capped just before liquidation (paper here, real in Real.open
            # with the coin's own bracket, stop_cap_liq); the take stays +wick_take_pct % of the fill (fixed_take_pct)
            stop = s.wick_stop(s.wick_leverage)
            decision = dict(target=scalp.TARGET, strategy='wick', rr=round(s.wick_take_pct / s.wick_stop_pct, 6), t=now,
                            model=None, version='правило', recipe='wick', stop_pct=s.wick_stop_pct, expected_pct=None,
                            limit_price=g['level'], limit_s=g['limit_s'], ref=g['ref'], trigger_bid=g['trigger_bid'],
                            ref_t=g['t'], spot_pct=g.get('spot_pct'), spot_filter=getattr(self, 'spot', None) is not None,
                            depth_pct=s.wick_depth_pct, take_pct=s.wick_take_pct, fixed_take_pct=s.wick_take_pct,
                            stop_cap_liq=True,
                            cascade=g.get('cascade', 0), share_pct=g.get('share_pct', s.wick_share_pct),
                            # real: the owner's margin times cascade / ordinary share (owner 3.11 15:20 PC)
                            size_x=round(g.get('share_pct', s.wick_share_pct) / s.wick_share_pct, 4))
            p = self.paper.open(wick.ACCOUNT, sym, 'LONG', bid, ask, stop, now, dict(decision, stop_pct=stop))
            if p and getattr(self, 'spot', None) is not None:
                self.wick.count('placed', now)
            why = 'заявка' if p else {'already open': 'сделка уже открыта', 'max positions': 'нет свободного места',
                                      'coin pause after a close': 'пауза монеты', 'stop beyond liquidation': 'стоп дальше ликвидации'}.get(
                self.paper.can_open(wick.ACCOUNT, sym, stop, now) or '', 'бумага не открыла')
            if self.real.armed and real_follows(self, 'wick') and self.real.free_slots() > 0:
                try:
                    if await self.real.enter(sym, 'LONG', s.wick_stop_pct, dict(decision)):
                        why += ' + реал'
                except Exception as exc:
                    self.real.error(exc)
            if g.get('share_pct', 0) > s.wick_share_pct:
                why += f" · каскад ({g.get('cascade')} монет), ставка {g['share_pct']:g} %"
            self.wick.done(sym, why)
        except Exception as exc:
            self.errors['wick'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            self.wick.done(sym, 'ошибка')

    def spot_trade(self, sym, now):
        """Every futures quote and every spot trade of a coin: the spot filter of «Шпильки + фильтр»."""
        if self.wick is not None and self.wick.spot is not None:
            self.wick_spot_check(sym, now)

    # ------------------------------------------------------------------ «Уровни v5т» (owner 6.11, urovni.py)
    def minute_urovni(self, s, t, ring, now):
        """Every closed minute of a coin of the list: its 60+ days of hourly bars come from disk once (in the background),
        then both zone sets are stepped; a setup that passes the filters opens paper V (and real) on a fresh minute."""
        u = self.urovni
        if u.need_disk(s):
            u.loading.add(s)
            asyncio.get_running_loop().create_task(self.load_urovni(s))
            return
        try:
            tt, xx = ring.peek()
            acts = u.minute(s, t, tt, xx)
        except Exception as exc:
            self.errors['urovni'] = f'{s}: {type(exc).__name__}: {str(exc)[:120]}'
            return
        dv = getattr(self, 'urovni_dv', None)                                             # owner 8.11 «V+»
        wz = getattr(self, 'urovni_wz', None)                                             # owner 8.11 «V широкие зоны»
        for g in acts:
            u.took(s, g['t'])                    # one setup per coin per 6 h, whether a trade opens or not (the check)
            if now - (t + 60) < 120:             # only a fresh minute opens a trade (not a backfill)
                asyncio.get_running_loop().create_task(self.enter_urovni(g, now))
                if wz is not None:   # owner 8.11 15:11 PC: the same setup when the zone is wide (account P)
                    zwe = urovni.zone_width_entry(g)
                    if zwe > self.settings.urovni_wz_min_pct:
                        wz.count('wide', now)
                        asyncio.get_running_loop().create_task(self.enter_urovni(dict(g, zw_e=round(zwe, 3)), now, var='wz'))
                    else:
                        wz.count('skip', now)
                        wz.note(s, f'зона {zwe:.2f} % — уже {self.settings.urovni_wz_min_pct:g} %',
                                side='LONG' if g['d'] == 1 else 'SHORT', zw_e=round(zwe, 3))
                        wz.save()
                if dv is not None:
                    g = self.urovni_div(g, tt, xx)     # owner 8.11 «V+»: the RSI divergence at the signal minute
                if dv is not None:   # owner 8.11 00:23 PC: the same setup with the divergence (account U)
                    dv.count('div' if g.get('div15') else 'skip', now)
                    if g.get('div15'):
                        asyncio.get_running_loop().create_task(self.enter_urovni(g, now, var='dv'))
                    else:
                        dv.note(s, 'нет дивергенции RSI 15м', side='LONG' if g['d'] == 1 else 'SHORT', rsi15=g.get('rsi15'))
                        dv.save()
                sr = getattr(self, 'urovni_sr', None)
                if sr is not None and g['d'] == -1:    # owner 8.11 15:11 PC «Шорт от уровня после роста» (account J)
                    self.urovni_rost(sr, g, tt, xx, t, now)
                if self.urovni_st is not None:
                    # owner 6.11 16:35 PC: the same setup through the book filter (account X)
                    asyncio.get_running_loop().create_task(self.enter_urovni_st(g, now))
            else:
                u.note(s, 'сигнал на старой минуте: пропуск')

    async def load_urovni(self, sym):
        """The coin's minutes of the last LOOKBACK_D + 12 days from disk (holes from the Binance archive / REST once), as
        hourly bars; a coin listed later than that waits (the check traded a coin only after 60 days of history)."""
        u = self.urovni
        try:
            now = int(self.feed.now()) // MINUTE * MINUTE
            start = (now // 86400 - (urovni.LOOKBACK_D + 12)) * 86400
            ring = self.rings.get(sym)
            end = int(ring.t[max(0, ring.n - ring.size)]) if ring is not None and ring.n else now
            t, x = await asyncio.to_thread(self.bars.load, sym, start, end)
            ok = np.isfinite(x[:, C['close']])
            if ok.sum() < 0.95 * len(ok):        # holes: fill them once (archive days first), then read again
                try:
                    await self.fill_candle_gaps(sym, start, end, (t, x))
                    t, x = await asyncio.to_thread(self.bars.load, sym, start, end)
                except Exception as exc:
                    self.errors['urovni'] = f'{sym}: история: {type(exc).__name__}: {str(exc)[:100]}'
            H = await asyncio.to_thread(urovni.hourly, t, x)
            u.hours[sym] = H
            u.span[sym] = int(H[0][0]) if len(H[0]) else None
        except Exception as exc:
            self.errors['urovni'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            u.hours.setdefault(sym, (np.empty(0, np.int64),) + (np.empty(0),) * 3)
        finally:
            u.loading.discard(sym)

    def urovni_div(self, g, tt, xx):
        """Owner 8.11 00:23 PC «V+» / «X+»: the setup g with its RSI divergence flag (div15) and RSI (rsi15) of the
        15-minute candles closed by the end of the signal minute g['t'] (the ring of the coin)."""
        try:
            hit, r = urovni.div_at(tt, xx, int(g['t']), int(g['d']))
        except Exception as exc:
            self.errors['urovni_dv'] = f"{g.get('symbol')}: {type(exc).__name__}: {str(exc)[:120]}"
            hit, r = None, None
        return dict(g, div15=bool(hit), rsi15=None if r is None else round(r, 2))

    def urovni_rost(self, sr, g, tt, xx, t, now):
        """Owner 8.11 15:11 PC «Шорт от уровня после роста»: the short setup g of V opens paper J (and real when ticked)
        only when the coin rose more than urovni_sr_rise_pct % over 7 days up to this minute t (open time, s: the signal
        minute of a limit, the confirmation minute of a confirmed setup) and the zone is wider than urovni_sr_zone_pct %."""
        sym = g['symbol']
        try:
            rise = urovni.rise_7d(tt, xx, int(t))
            ok, why = urovni.rost_pass(g, rise, self.settings)
            g = dict(g, rise7d=None if rise is None else round(rise, 2))
            sr.count('pass' if ok else 'skip', now)
            if ok:
                asyncio.get_running_loop().create_task(self.enter_urovni(g, now, var='sr'))
            else:
                sr.note(sym, why, side='SHORT', rise7d=g['rise7d'], zw=round(float(g.get('zw') or 0), 2))
                sr.save()
        except Exception as exc:
            self.errors['urovni_sr'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'

    async def enter_urovni_st(self, g, now):
        """Owner 6.11 16:35 PC «Уровни v5т + стакан»: the setup g of «Уровни v5т» is taken on account X only when the ±1 %
        book on the side the price has to go to thinned over the 5 minutes before the signal minute (the recorder «depth»,
        book_depth.py) and / or the top traders' long/short position ratio fell over the hour before the touch (Binance
        REST, asked only now), as Settings.urovni_st_mode says. Same entry and exits as «Уровни v5т»."""
        f, sym = self.urovni_st, g['symbol']
        side = 'LONG' if g['d'] == 1 else 'SHORT'
        try:
            from . import book_depth
            opp = 1.0 if g['d'] == 1 else -1.0
            sig = int(g['t'])
            seconds = max(900, now - sig * 60 + 600)
            data = await asyncio.to_thread(book_depth.recent, sym, seconds, now)
            t_, v_, _ = data.get(opp, ([], [], []))
            boch = urovni.book_change((t_, v_), sig)
            lsr, touch = None, sig - int(g.get('wait') or 0)
            try:
                rows = await self.feed.get('/futures/data/topLongShortPositionRatio', weight=0, symbol=sym, period='5m',
                                           limit=min(500, 20 + max(0, (int(now // 60) - touch) // 5)))
                lsr = urovni.lsr_change(rows, touch)
            except Exception as exc:
                f.note(sym, f'лонг/шорт топ-трейдеров: {type(exc).__name__}', side=side)
            mode = self.settings.urovni_st_mode
            ok = urovni.book_pass(boch, lsr, mode)
            g = dict(g, book5=None if boch is None else round(boch, 4), lsr60=None if lsr is None else round(lsr, 5),
                     st_mode=mode)
            f.count('pass' if ok else 'skip', now)
            if not ok:
                f.note(sym, 'фильтр не пройден', side=side, book5=g['book5'], lsr60=g['lsr60'], mode=mode)
                f.save()
                return
            await self.enter_urovni(g, now, var='st')
        except Exception as exc:
            self.errors['urovni_st'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            f.note(sym, 'ошибка')
            f.save()

    async def enter_urovni(self, g, now, var=''):
        """A setup of «Уровни v5т» (urovni.Live.minute): 'c0' -> a resting limit 10 % inside the zone for 6 h (fills only
        0.05 % through it); 'h1' (confirmed) -> at market. Take = the next zone (resting limit), the hard stop -8 % (never
        beyond the liquidation), exits in urovni_exit. Paper V; real when the owner ticked «Уровни v5т» and real is on.
        var: '' V, 'st' X («+ стакан»), owner 8.11: 'dv' U («V+»), 'wz' P («V широкие зоны»), 'sr' J — the same entry,
        own account."""
        s, sym = self.settings, g['symbol']
        attr, acc, strat = {'': ('urovni', urovni.ACCOUNT, urovni.STRATEGY),
                            'st': ('urovni_st', urovni.ACCOUNT_ST, urovni.STRATEGY_ST),
                            'dv': ('urovni_dv', urovni.ACCOUNT_DV, urovni.STRATEGY_DV),
                            'wz': ('urovni_wz', urovni.ACCOUNT_WZ, urovni.STRATEGY_WZ),
                            'sr': ('urovni_sr', urovni.ACCOUNT_SR, urovni.STRATEGY_SR)}[var]   # owner 8.11 «после роста»
        u = getattr(self, attr)
        st = var == 'st'
        side = 'LONG' if g['d'] == 1 else 'SHORT'
        try:
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if not q or not 0 < q['bid'] <= q['ask'] or now - q['t'] > 30:
                u.note(sym, 'нет котировки', side=side)
                return
            bid, ask = q['bid'], q['ask']
            d = g['d']
            limit = g['kind'] == 'limit'
            price = float(g['limit']) if limit else (ask if d == 1 else bid)
            if limit and d * (price - (bid if d == 1 else ask)) > 0:
                price = bid if d == 1 else ask      # the price is already deeper than the order: at our side of the book
            take = d * (g['tg'] / price - 1) * 100
            if take < 2:
                u.note(sym, 'тейк ближе 2 % от цены входа', side=side)
                return
            dec = dict(target=scalp.TARGET, strategy=strat, t=now, model=None, version='правило', recipe='urovni',
                       expected_pct=None, stop_pct=s.urovni_stop(s.urovni_sr_leverage if var == 'sr' else s.urovni_leverage),
                       stop_cap_liq=True,
                       fixed_take_pct=round(take, 4), take_pct=round(take, 4), hold_min=s.urovni_hold_min,
                       cfg=g['cfg'], kind=g['kind'], signal_t=g['t'] * 60, zlo=g['zlo'], zhi=g['zhi'], tg=g['tg'],
                       atr=g['atr'], w=g['w'], touch14=g.get('touch14'), vr=round(float(g.get('vr') or 0), 3),
                       zw=round(float(g.get('zw') or 0), 3), signal_price=g['ep'])
            if st:                                   # owner 6.11 «Уровни v5т + стакан»: the filter's numbers
                dec.update(book5=g.get('book5'), lsr60=g.get('lsr60'), st_mode=g.get('st_mode'))
            if var in ('dv', 'st_dv'):               # owner 8.11 «V+» / «X+»: the divergence
                dec.update(div15=g.get('div15'), rsi15=g.get('rsi15'))
            if var == 'wz':                          # owner 8.11 «V широкие зоны»: the zone width of the rule
                dec.update(zw_e=g.get('zw_e'))
            if var == 'sr':                          # owner 8.11 «Шорт от уровня после роста»: the 7-day rise
                dec.update(rise7d=g.get('rise7d'))
            if limit:
                dec.update(limit_price=price, limit_s=s.urovni_limit_min * 60, fill_through=s.urovni_fill_through_pct / 100)
            else:
                dec['market'] = True
            p = self.paper.open(acc, sym, side, bid, ask, dec['stop_pct'], now, dict(dec))
            if p:
                u.count('placed', now)
            why = ('лимитка в зоне' if limit else 'вход по рынку') if p else \
                {'already open': 'сделка уже открыта', 'max positions': 'нет свободного места',
                 'coin pause after a close': 'пауза монеты'}.get(
                    self.paper.can_open(acc, sym, dec['stop_pct'], now) or '', 'бумага не открыла')
            if self.real.armed and real_follows(self, strat) and self.real.free_slots() > 0:
                rd = dict(dec)
                if limit:                            # post-only: strictly behind the best price of our side
                    rp = min(price, bid * (1 - 0.0002)) if d == 1 else max(price, ask * (1 + 0.0002))
                    rd.update(limit_price=rp, fixed_take_pct=round(d * (g['tg'] / rp - 1) * 100, 4),
                              take_pct=round(d * (g['tg'] / rp - 1) * 100, 4),
                              reprice=True)   # owner 6.11 13:44 PC: the price moved -> at the best price, no skip
                try:
                    ok = await self.real.enter(sym, side, dec['stop_pct'], rd)
                    if ok or any(it.get('symbol') == sym and ((it.get('ctx') or {}).get('decision') or {}).get('strategy') == strat
                                 for it in (self.real.state or {}).get('intents', {}).values()):
                        why += ' + реал'
                except Exception as exc:
                    self.real.error(exc)
            u.note(sym, why, side=side, cfg=g['cfg'], price=round(price, 8), take_pct=round(take, 2),
                   **({'book5': g.get('book5'), 'lsr60': g.get('lsr60')} if st else {}),
                   **({'rsi15': g.get('rsi15')} if var in ('dv', 'st_dv') else {}),
                   **({'zw_e': g.get('zw_e')} if var == 'wz' else {}),
                   **({'rise7d': g.get('rise7d')} if var == 'sr' else {}))
            u.save()
        except Exception as exc:
            self.errors[strat] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            u.note(sym, 'ошибка')

    # ------------------------------------------------------------------ «Треугольник v61» (owner 20.11, treug.py)
    def treug_coin(self, sym):
        """A coin «Треугольник» trades: on the list of 100, with a median daily turnover of at least
        treug_min_turnover_usdt over 30 days (owner 11.11: only live liquid coins)."""
        if self.universe and sym not in self.universe:
            return False, 'не в списке 100'
        to = self.treug.turnover(sym)
        if to is None:
            return False, 'мало истории'
        if to < self.settings.treug_min_turnover_usdt:
            return False, f'оборот {to / 1e6:.0f} млн в день, нужно от {self.settings.treug_min_turnover_usdt / 1e6:.0f} млн'
        return True, ''

    async def load_treug(self, sym, now):
        """The coin's 1h klines of the last year from Binance (7 pages of 1500 hours), once; later hours come 3 at a time."""
        u = self.treug
        u.loading.add(sym)
        try:
            rows, end = [], None
            for _ in range(7):
                kw = dict(symbol=sym, interval='1h', limit=treug.KLINES_LIMIT)
                if end is not None:
                    kw['endTime'] = end
                part = await self.feed.get('/fapi/v1/klines', weight=10, **kw)
                if not part:
                    break
                rows = part + rows
                if len(part) < treug.KLINES_LIMIT:
                    break
                end = int(part[0][0]) - 1
            u.put(sym, rows, now)
        except Exception as exc:
            u.failed[sym] = now
            self.errors['treug'] = f'{sym}: история 1h: {type(exc).__name__}: {str(exc)[:100]}'
        finally:
            u.loading.discard(sym)

    def treug_due(self, sym, t, now):
        """on_minute: the first minute that reaches a new 5-minute boundary of the coin (a late or missing minute only
        delays it, the bars themselves come from Binance klines). Returns the boundary or None."""
        u = self.treug
        end = (t + 60) // 300 * 300
        if now - end > 600 or end <= u.done5.get(sym, 0):
            return None
        if end % 3600 and not u.active(sym) and not (self.paper.positions.get(treug.ACCOUNT, {}).get(sym)):
            return None
        u.done5[sym] = end
        return end

    async def klines(self, sym, interval, step, start, end):
        """Closed bars of `interval` (step s) opening in [start, end - step]: arrays t, o, h, l, c, q (Binance klines)."""
        n = int((end - start) // step) + 1
        rows = await self.feed.get('/fapi/v1/klines', weight=1 if n < 100 else 2 if n < 500 else 5, symbol=sym,
                                   interval=interval, startTime=int(start) * 1000, limit=min(max(n, 1), 1000))
        t, o, h, l, c, q = treug.kl(rows, end)
        m = t >= start
        return t[m], o[m], h[m], l[m], c[m], q[m]

    async def minute_treug(self, sym, end, now):
        """end: the 5-minute boundary just reached (s). Bar by bar from the last one handled (at most an hour back): the
        5-minute bar (shadow g66 trade, the g66 order), at an hour close the next hour's g66 order, at a 15-minute close the
        v61 watches and the trailing of an open T6 trade."""
        u = self.treug
        try:
            for b in range(max(end - 3600, end - 300 * 12), end + 1, 300):
                if b <= u.done5.get(sym + ':', 0):
                    continue
                await self.treug_boundary(sym, b, now)
                u.done5[sym + ':'] = b
            u.save()
        except Exception as exc:
            self.errors['treug'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'

    async def treug_boundary(self, sym, b, now):
        u = self.treug
        if sym in u.orders or sym in u.shadow:
            t5, _, h5, l5, _, q5 = await self.klines(sym, '5m', 300, b - 300 * (300 if sym in u.orders else 1), b)
            if len(t5) and int(t5[-1]) == b - 300:
                w = u.five(sym, int(t5[-1]), float(h5[-1]), float(l5[-1]), dict(h=h5, l=l5, q=q5))
                if w is not None:
                    await self.treug_catchup(sym, w, b, now)
        if b % 3600 == 0:
            if sym not in u.hours:
                if not u.need_history(sym, now) or (self.universe and sym not in self.universe):
                    return
                await self.load_treug(sym, now)
                if sym not in u.hours:
                    return
            rows = await self.feed.get('/fapi/v1/klines', weight=1, symbol=sym, interval='1h', limit=3)
            u.put(sym, rows, b)
            u.orders.pop(sym, None)
            ok, why = self.treug_coin(sym)
            if ok:
                o, why = u.hour(sym, b - 3600, sym in u.shadow)
                if o is not None:
                    if tuple((u.orders_seen.get(sym) or [None, None])) != tuple(o['key']):     # a new figure: one line in the journal
                        u.note(sym, 'g66: треугольник, лимитка у ровной стороны (только сигнал, не сделка)', side=o['side'], price=o['lim'])
                        u.orders_seen[sym] = list(o['key'])
                    u.orders[sym] = o
                    u.count('order', now)
        if b % 900 == 0 and (u.watches.get(sym) or self.paper.positions.get(treug.ACCOUNT, {}).get(sym)):
            t15, _, h15, l15, c15, _ = await self.klines(sym, '15m', 900, b - 900, b)
            if len(t15) and int(t15[-1]) == b - 900:
                await self.treug_15(sym, int(t15[-1]), float(h15[-1]), float(l15[-1]), float(c15[-1]), now)

    async def treug_catchup(self, sym, w, b, now):
        """A new v61 watch: the 15-minute bars from the signal hour up to now (the research looks from the hour's open)."""
        start = w.rec['tn'] // 900 * 900
        if b - start < 900:
            return
        t15, _, h15, l15, c15, _ = await self.klines(sym, '15m', 900, start, b // 900 * 900)
        for i in range(len(t15)):
            await self.treug_watch(sym, w, int(t15[i]), float(h15[i]), float(l15[i]), float(c15[i]), now, live=False)
        u = self.treug
        if w.phase == 'limit':                    # the bounce came already: the limit on U goes now (research: it rests since)
            await self.treug_place(sym, w, now)
        u.watches[sym] = [x for x in u.watches.get(sym, []) if x.phase in ('touch', 'bounce', 'limit')]

    async def treug_15(self, sym, t, h, l, c, now):
        """The 15-minute bar that opened at t closed: every v61 watch of the coin, then the trailing of the open T6 trade."""
        u = self.treug
        for w in list(u.watches.get(sym, [])):
            await self.treug_watch(sym, w, t, h, l, c, now)
        u.watches[sym] = [x for x in u.watches.get(sym, []) if x.phase in ('touch', 'bounce', 'limit')]
        if not u.watches[sym]:
            u.watches.pop(sym, None)
        p = self.paper.positions.get(treug.ACCOUNT, {}).get(sym)
        dec = (p or {}).get('decision') or {}
        if p and not p.get('pending') and dec.get('strategy') == treug.STRATEGY and dec.get('lv') is not None \
                and t >= int(p['opened']) // 900 * 900:
            sd = 1 if p['side'] == 'LONG' else -1
            nb, s = treug.CORE.trail(dec['lv'], int(p.get('nb') or 0), c, float(dec['entry_v']), float(p['stop']), sd, float(dec['ad']))
            p['nb'] = nb
            if s != p['stop']:
                p.update(stop=s, be_on=True, trailed=nb >= 2)
                self.store.event('TREUG_TRAIL', dict(account=treug.ACCOUNT, symbol=sym, t=now, stop=s, levels=nb))
                u.note(sym, 'безубыток' if nb == 1 else f'стоп подтянут за уровень {nb - 1}', side=p['side'], price=s)
            self.paper.save()

    def treug_mine(self, sym, w):
        """The T6 paper position / the real intent of this watch (by its id)."""
        wid = f"{sym}:{w.rec['t']}"
        p = self.paper.positions.get(treug.ACCOUNT, {}).get(sym)
        p = p if p and (p.get('decision') or {}).get('wid') == wid else None
        return wid, p

    async def treug_watch(self, sym, w, t, h, l, c, now, live=True):
        """One closed 15-minute bar for one v61 watch: the research steps (CORE.Watch.step) and what they mean live."""
        u = self.treug
        if w.phase not in ('touch', 'bounce', 'limit') or t <= getattr(w, 'last15', -1):
            return
        w.last15 = t
        wid, p = self.treug_mine(sym, w)
        if w.phase == 'limit' and p and not p.get('pending'):
            w.phase, w.why = 'fill', 'лимитка исполнилась'
            u.count('filled', now)
            u.note(sym, 'v61: лимитка на дальнем уровне исполнилась', side=p['side'], price=w.U)
            return
        was = w.phase
        ev = w.step(t, h, l, c)
        if ev == 'touch':
            u.note(sym, 'первое касание дальнего уровня (без входа), ждём отскока', side='LONG' if w.rec['sd'] == 1 else 'SHORT', price=w.U)
        elif ev == 'place' and live:             # the catch-up of old bars places it once at its end (treug_catchup)
            await self.treug_place(sym, w, now)
        elif ev in ('drop', 'fill'):
            if was == 'limit' and live:
                await self.treug_withdraw(sym, wid, now, w.why or 'нет исполнения')
            u.count(ev, now)
            u.note(sym, ('v61: ' + w.why) if ev == 'drop' else 'v61: по программе вход был бы здесь, бумага не исполнилась',
                    side='LONG' if w.rec['sd'] == 1 else 'SHORT', price=w.U)
        if live and w.phase == 'limit' and now >= w.until():
            w.phase, w.why = 'drop', 'запрет: вход после вершины треугольника / 3 дня'
            await self.treug_withdraw(sym, wid, now, w.why)

    async def treug_withdraw(self, sym, wid, now, why):
        """The waiting T6 limit of this watch goes (paper and real); a filled trade stays."""
        p = self.paper.positions.get(treug.ACCOUNT, {}).get(sym)
        if p and p.get('pending') and (p.get('decision') or {}).get('wid') == wid:
            self.paper.withdraw(treug.ACCOUNT, sym, now, why)
        cids = {cid for cid, it in (self.real.state or {}).get('intents', {}).items()
                if it.get('symbol') == sym and ((it.get('ctx') or {}).get('decision') or {}).get('wid') == wid}
        if cids:
            try:
                await self.real.withdraw_own(cids)
            except Exception as exc:
                self.real.error(exc)

    async def treug_place(self, sym, w, now):
        """The v61 limit ON the far level U (paper T6, and real when it follows «Треугольник»), living until the apex /
        the end of the 3-day window. Paper: stop -9 %, take = the g66 take, timer 3 days, trailing by levels (treug_15)."""
        s, u, r = self.settings, self.treug, w.rec
        d = r['sd']; side = 'LONG' if d == 1 else 'SHORT'; e = float(w.U)
        stop_pct = treug.CORE.STOP_PCT
        take_pct = round(d * (r['tk'] / e - 1) * 100, 4)
        life = int(w.until() - now)
        if life < 60:
            w.phase, w.why = 'drop', 'до вершины треугольника меньше минуты'
            return
        wid = f"{sym}:{r['t']}"
        dec = dict(target=scalp.TARGET, strategy=treug.STRATEGY, t=now, model=None, version=treug.CORE.VERSION, recipe='treug61',
                   expected_pct=None, stop_pct=stop_pct, fixed_take_pct=take_pct, take_pct=take_pct, hold_min=s.treug_hold_min,
                   limit_price=e, limit_s=life, entry_v=e, stop_v=float(w.stop0), take_v=float(r['tk']), t1=None,
                   ad=float(r['a']), lv=list(w.lv), Lv=float(r['Lv']), g66_entry=float(r['en']), line=list(r['ln']),
                   a0=int(r['a0']), apex=float(w.ta_raw), wid=wid, hour_t=int(r['tn']), signal_t=int(r['t']),
                   key=[int(d), int(r['a0'])], zones=[z for z in r['zn'] if z[2] >= 3], ex=dict(hgt=float(r['hgt'])))
        book = self.paper.positions.get(treug.ACCOUNT, {})
        if sym in book:
            u.note(sym, 'монета уже в сделке T6: лимитка не ставится', side=side, price=e)
        else:
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if q and 0 < q['bid'] <= q['ask'] and now - q['t'] <= 30:
                if self.paper.open(treug.ACCOUNT, sym, side, q['bid'], q['ask'], stop_pct, now, dict(dec)):
                    u.count('limit', now)
                    u.note(sym, 'v61: отскок от дальнего уровня, лимитка на уровне', side=side, price=e, take=r['tk'])
                else:
                    why = self.paper.can_open(treug.ACCOUNT, sym, stop_pct, now) or 'бумага не открыла'
                    u.note(sym, {'max positions': 'нет свободного места на бумаге (10 сделок)', 'coin pause after a close': 'пауза монеты',
                                 'stop beyond liquidation': 'стоп дальше ликвидации'}.get(why, why), side=side)
            else:
                u.note(sym, 'нет свежей цены: лимитка не поставлена', side=side)
        if self.real.armed and real_follows(self, treug.STRATEGY) and self.real.free_slots() > 0 \
                and sym not in self.real.state['positions'] \
                and not any(it.get('symbol') == sym for it in self.real.state.get('intents', {}).values()):
            # owner 20.11: real = the limit on U and the take only; no stop of the strategy, no timer, no trailing; only the
            # emergency stop just before this coin's liquidation (stop_before_liq, as v35 and the hand-opened trades)
            rd = dict(dec, stop_before_liq=True, owner_stop=True, hold_min=None, lv=None)
            try:
                if await self.real.enter(sym, side, stop_pct, rd):
                    u.note(sym, 'реал: лимитка на уровне', side=side, price=e)
            except Exception as exc:
                self.real.error(exc)

    # ------------------------------------------------------------------ «Канал: модель 20 %» (owner 21.11, kanal.py)
    def kanal_mine(self, sym):
        """The coin has a KN paper position / order or a real order / position of «Канал»."""
        if self.paper.positions.get(kanal.ACCOUNT, {}).get(sym):
            return True
        if ((self.real.state['positions'].get(sym) or {}).get('decision') or {}).get('strategy') == kanal.STRATEGY:
            return True
        return any(it.get('symbol') == sym and ((it.get('ctx') or {}).get('decision') or {}).get('strategy') == kanal.STRATEGY
                   for it in (self.real.state or {}).get('intents', {}).values())

    def kanal_five_needed(self, sym, b):
        """The 5-minute part opening at b needs work: 15-minute limits of its window, 1-hour limits of its hour, a KN order."""
        k = self.kanal
        c, h = k.q15.get(sym), k.h1.get(sym)
        if c is not None and c.orders and c.last is not None and c.last + kanal.Q15 <= b < c.last + 2 * kanal.Q15:
            return True
        if h is not None and h.orders and h.last is not None and h.last + kanal.HOUR < b <= h.last + 2 * kanal.HOUR:
            return True
        p = self.paper.positions.get(kanal.ACCOUNT, {}).get(sym)
        return bool(p and p.get('pending')) or any(
            it.get('symbol') == sym and ((it.get('ctx') or {}).get('decision') or {}).get('strategy') == kanal.STRATEGY
            for it in (self.real.state or {}).get('intents', {}).values())

    def kanal_due(self, sym, t, now):
        """on_minute: the first minute that reaches a new 5-minute boundary (every 15-minute close; the other 5-minute
        boundaries only while the coin needs them). Returns the boundary or None."""
        k = self.kanal
        end = (t + 60) // 300 * 300
        if now - end > 600 or end <= k.done5.get(sym, 0) or sym in k.running:
            return None
        if end % kanal.Q15 and not self.kanal_five_needed(sym, end):
            return None
        k.done5[sym] = end
        return end

    async def load_kanal(self, sym, now):
        """15-minute klines of DAYS15 days (2 pages) and 1-hour klines of DAYS1H days, once; the channels replayed."""
        k = self.kanal
        k.loading.add(sym)
        try:
            rows, end = [], None
            need = kanal.DAYS15 * 96
            while len(rows) < need:
                kw = dict(symbol=sym, interval='15m', limit=1500)
                if end is not None:
                    kw['endTime'] = end
                part = await self.feed.get('/fapi/v1/klines', weight=10, **kw)
                if not part:
                    break
                rows = part + rows
                if len(part) < 1500:
                    break
                end = int(part[0][0]) - 1
            h = await self.feed.get('/fapi/v1/klines', weight=5, symbol=sym, interval='1h', limit=kanal.DAYS1H * 24)
            c15, c1 = kanal.Chan(kanal.Q15), kanal.Chan(kanal.HOUR)
            c15.put(kanal.kl(rows, now), need)
            c1.put(kanal.kl(h, now), kanal.DAYS1H * 24)
            k.q15[sym], k.h1[sym] = c15, c1
        except Exception as exc:
            k.failed[sym] = now
            self.errors['kanal'] = f'{sym}: история: {type(exc).__name__}: {str(exc)[:100]}'
        finally:
            k.loading.discard(sym)

    async def kanal_bars(self, sym, chan, interval, step, b, keep):
        """The closed bars of the chan's timeframe up to b (all since its last bar)."""
        n = 4 if chan.last is None else int(min(1000, (b - chan.last) // step + 2))
        rows = await self.feed.get('/fapi/v1/klines', weight=1 if n < 100 else 2 if n < 500 else 5, symbol=sym,
                                   interval=interval, limit=max(n, 2))
        chan.put(kanal.kl(rows, b), keep)

    async def minute_kanal(self, sym, b, now):
        """b: the 5-minute boundary just reached. At a 15-minute close the channels step (at an hour close the 1-hour ones
        too); then the 5-minute part opening at b: 1-hour fills of the last bars, the model gate, the KN / real limits."""
        k = self.kanal
        k.running.add(sym)
        try:
            if sym not in k.q15:
                if not k.need_history(sym, now) or (self.universe and sym not in self.universe):
                    return
                await self.load_kanal(sym, now)
                if sym not in k.q15:
                    return
                fresh = True
            else:
                fresh = False
            c, h = k.q15[sym], k.h1[sym]
            if b % kanal.HOUR == 0 and not fresh:
                await self.kanal_bars(sym, h, '1h', kanal.HOUR, b, kanal.DAYS1H * 24)
            if b % kanal.Q15 == 0 and not fresh:
                await self.kanal_bars(sym, c, '15m', kanal.Q15, b, kanal.DAYS15 * 96)
            ok, why = k.static_ok(sym, self.universe, self.settings.kanal_min_turnover_usdt)
            if ok and (fresh or b % kanal.Q15 == 0):
                await asyncio.to_thread(c.step)              # a fresh coin replays its last bars (~0.2 s)
                if fresh or b % kanal.HOUR == 0 or h.last is None:
                    await asyncio.to_thread(h.step)
                if c.orders:
                    k.count('orders', now)
            elif not ok:
                c.orders, h.orders = [], []
            if fresh and b % kanal.Q15:
                return                                       # the first window starts at the next 15-minute close
            await self.kanal_five(sym, b, now)
            k.save()
            if str(self.errors.get('kanal', '')).startswith(sym + ': '):
                self.errors.pop('kanal', None)               # this coin works again: its old error leaves «Есть проблемы»
        except Exception as exc:
            self.errors['kanal'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
        finally:
            k.running.discard(sym)

    async def kanal_five(self, sym, b, now):
        k = self.kanal
        if not self.kanal_five_needed(sym, b):
            return
        t5, o5, h5, l5, _, _ = await self.klines(sym, '5m', 300, b - 1800, b)
        k.five1h(sym, t5, h5, l5)
        c = k.q15[sym]
        cand, why = [], 'нет лимиток канала'
        if c.orders and c.last is not None and c.last + kanal.Q15 <= b < c.last + 2 * kanal.Q15:
            j = np.flatnonzero(t5 == b - 1800)
            if len(j):
                cand, why = k.gate(sym, b, float(o5[j[0]]), self.settings.kanal_min_turnover_usdt, self.universe)
            else:
                why = 'нет 5-минутной свечи 30 минут назад'
        await self.kanal_apply(sym, b, cand, why, now)

    async def kanal_apply(self, sym, b, cand, why, now):
        """The best passing limit stands for this 5-minute part (paper KN and real when it follows «Канал»); a limit that
        did not pass again is withdrawn."""
        k, s = self.kanal, self.settings
        best = cand[0] if cand else None
        want = kanal.wid(sym, best[1]) if best else None
        p = self.paper.positions.get(kanal.ACCOUNT, {}).get(sym)
        if p and p.get('pending') and (p.get('decision') or {}).get('wid') != want:
            self.paper.withdraw(kanal.ACCOUNT, sym, now, why or 'другая лимитка канала')
            k.note(sym, 'лимитка снята: ' + (why or 'другая лимитка'), side=p['side'], price=p.get('limit'))
            p = None
        mine = {cid: it for cid, it in (self.real.state or {}).get('intents', {}).items()
                if it.get('symbol') == sym and ((it.get('ctx') or {}).get('decision') or {}).get('strategy') == kanal.STRATEGY}
        stale = {cid for cid, it in mine.items() if ((it.get('ctx') or {}).get('decision') or {}).get('wid') != want}
        if stale:
            try:
                await self.real.withdraw_own(stale)
            except Exception as exc:
                self.real.error(exc)
        if best is None:
            return
        pu, o, tg, x = best
        d = o['sd']
        side = 'LONG' if d == 1 else 'SHORT'
        e = float(o['lim'])
        stop_pct = round(abs(e - o['st']) / e * 100, 4)
        take_pct = round(d * (tg / e - 1) * 100, 4)
        life = int(o['tn'] + kanal.Q15 - now)
        if life < 30:
            return
        thr = float(k.meta.get('threshold'))
        dec = dict(target=scalp.TARGET, strategy=kanal.STRATEGY, t=now, model=k.meta.get('trained'), version=kanal.VERSION,
                   recipe='kanal_m20', expected_pct=None, stop_pct=stop_pct, fixed_take_pct=take_pct, take_pct=take_pct,
                   hold_min=s.kanal_hold_min, limit_price=e, limit_s=life, fill_through=kanal.FILL_THROUGH, entry_v=e,
                   stop_v=float(o['st']), take_v=float(tg), wid=want, kind=o['kind'], pu=round(pu, 3), thr=round(thr, 3),
                   W=float(o['W2']), lo=float(o['lo1']), hi=float(o['hi1']), window=int(o['tn']), part=int(b),
                   atr1h=k.last_gate.get(sym, {}).get('atr'), x=[round(float(v), 5) for v in x])
        q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
        if not (q and 0 < q['bid'] <= q['ask'] and now - q['t'] <= 30):
            k.note(sym, 'нет свежей цены: лимитка не поставлена', side=side)
            return
        if (q['ask'] <= e) if d == 1 else (q['bid'] >= e):
            k.note(sym, 'цена уже за лимиткой: не ставится (на реале её не примет биржа)', side=side, price=e)
            return
        if p is None:
            if self.paper.open(kanal.ACCOUNT, sym, side, q['bid'], q['ask'], stop_pct, now, dict(dec)):
                k.count('limit', now)
                k.note(sym, f'лимитка на линии канала (модель {pu:+.2f}, порог {thr:+.2f})', side=side, price=e, take=tg, stop=o['st'])
            else:
                why = self.paper.can_open(kanal.ACCOUNT, sym, stop_pct, now) or 'бумага не открыла'
                k.note(sym, {'max positions': 'нет свободного места на бумаге (10 сделок)', 'coin pause after a close': 'пауза монеты',
                             'stop beyond liquidation': 'стоп дальше ликвидации',
                             'already open': 'монета уже в сделке KN'}.get(why, why), side=side)
        if self.real.armed and real_follows(self, kanal.STRATEGY) and self.real.free_slots() > 0 \
                and sym not in self.real.state['positions'] and not (mine.keys() - stale) \
                and not any(it.get('symbol') == sym for it in self.real.state.get('intents', {}).values()):
            # owner 21.11 14:44 PC: real = the same limit, no stop of the strategy (only the emergency stop just before this
            # coin's liquidation), the take as a trailing stop on Binance (activation at the take, kanal_trail_cb %), no timer
            rd = dict(dec, stop_before_liq=True, owner_stop=True, hold_min=None, trail_cb=s.kanal_trail_cb)
            try:
                if await self.real.enter(sym, side, stop_pct, rd):
                    k.note(sym, 'реал: лимитка на линии канала', side=side, price=e)
            except Exception as exc:
                self.real.error(exc)

    async def kanal_loop(self):
        """The weekly training of the channel model (a process of its own, below normal priority) and the model reload."""
        k = self.kanal
        while True:
            try:
                now = time.time()
                k.write_coins(self.universe, now)
                running = self.kanal_trainer is not None and self.kanal_trainer.poll() is None
                if not running and k.train_due(now) and not PAUSE.exists() and not TRAIN_PAUSE.exists():
                    log = open(HOME / 'kanal_train.log', 'a', encoding='utf8')
                    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
                    try:
                        self.kanal_trainer = subprocess.Popen([sys.executable, '-m', 'backend.vivaly.kanal_train'], cwd=str(ROOT),
                                                              stdout=log, stderr=log, creationflags=flags,
                                                              env=procs.without_blas_limit())
                    finally:
                        log.close()
                    self.store.event('KANAL_TRAIN', dict(started=now))
                try:
                    k.load_model()
                except Exception as exc:
                    self.errors['kanal'] = 'модель канала: ' + type(exc).__name__ + ': ' + str(exc)[:120]
            except Exception as exc:
                self.errors['kanal'] = type(exc).__name__ + ': ' + str(exc)[:160]
            await asyncio.sleep(60)

    # ------------------------------------------------------------------ «Стакан v3» (owner 22.11, stakan3.py)
    def minute_stakan3(self, sym, t, h, l, now):
        """Every closed minute of a paper S3 trade: the ladder of the research (v3book100.sim_ladder) — an equal part closed
        by limit at each level (the last closes the rest), BE / pull-up of the stop, ½ at BE of plan 2. Its stop itself
        (the emergency 9 %, then BE / the levels) is the paper's own (Paper.bar before, Paper.tick on every quote)."""
        p = self.paper.positions.get(stakan3.ACCOUNT, {}).get(sym)
        if not p or p.get('pending'):
            return
        try:
            if p.get('s3') is None:
                p['s3'] = stakan3.ladder_state(p['decision'], p['entry'], p['opened'])
                p['s3_qty0'] = p['qty']
            q0 = float(p['s3_qty0'])
            for a in stakan3.minute(p['s3'], int(t), h, l, p['stop']):
                if a[0] == 'stop':
                    p['stop'], p['be_on'] = a[1], True
                    self.store.event('LADDER', dict(account=stakan3.ACCOUNT, symbol=sym, t=now, stop=a[1], rung=p['s3']['k'], s3=True))
                    continue
                price, frac = a[1], a[2]
                reason = a[3] if a[0] == 'part' else 'RESCUE_BE'
                cur = q0 * frac / p['qty'] if p['qty'] > 0 else 1.0
                if cur >= 0.999:
                    trade = self.paper.close(stakan3.ACCOUNT, sym, price, reason, now, slip=False, maker=True)
                    self.store.event('CLOSE', trade)
                    self.stakan3.count('close', now)
                    return
                self.paper.partial(stakan3.ACCOUNT, sym, price, cur, reason, now, maker=True)
            self.paper.save()
        except Exception as exc:
            self.errors['stakan3'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'

    async def stakan3_loop(self):
        """Every 5 s: the signals file of the PC service (started here when it does not run); at a new 15-minute boundary
        every coin's limit is kept / withdrawn / placed (paper S3, and real when it follows «Стакан v3»)."""
        k = self.stakan3
        coins = None
        while True:
            try:
                now = time.time()
                k.launch(now)
                if k.read(now):
                    if k.coins() != coins:
                        coins = k.coins()
                        await self.follow_held()
                    await self.stakan3_cycle(now)
            except Exception as exc:
                self.errors['stakan3'] = type(exc).__name__ + ': ' + str(exc)[:160]
            await asyncio.sleep(5)

    def stakan3_real_intents(self, sym):
        return {cid: it for cid, it in (self.real.state or {}).get('intents', {}).items()
                if it.get('symbol') == sym and ((it.get('ctx') or {}).get('decision') or {}).get('strategy') == stakan3.STRATEGY}

    async def stakan3_cycle(self, now):
        """v3sim.run at one 15-minute boundary: a waiting limit stays while a candidate of the same side within 0.15 zone has
        an expected R > 0 for its plan (else withdrawn); a free coin gets the best candidate (expected R > 0) as a limit
        living 4 h; one order / trade per coin."""
        k = self.stakan3
        book = self.paper.positions.get(stakan3.ACCOUNT, {})
        syms = set(k.by_sym) | set(book) | {it.get('symbol') for it in (self.real.state or {}).get('intents', {}).values()
                                              if ((it.get('ctx') or {}).get('decision') or {}).get('strategy') == stakan3.STRATEGY}
        # owner 22.11 (thread «Проверить пульт на баги после выкладок»): first every coin's waiting limit is kept / withdrawn,
        # then the free coins get their limits in the order of the model's expected R (best first) — not alphabetically, so
        # with the places of paper S3 / real taken the best signals win (alphabetical order gave real 1000BONK and paper A..E)
        coins = sorted(x for x in syms if x)
        kept = {}
        for sym in coins:
            try:
                kept[sym] = await self.stakan3_keep(sym, k.rows(sym), now)
            except Exception as exc:
                self.errors['stakan3'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
        def rank(sym):
            pick = stakan3.best_row(k.rows(sym))
            return -float(pick[0]['ev'][pick[1]]) if pick else 0.0
        for sym in sorted((x for x in kept if kept[x] is not None), key=lambda x: (rank(x), x)):
            try:
                await self.stakan3_coin(sym, k.rows(sym), now, kept[sym])
            except Exception as exc:
                self.errors['stakan3'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'

    async def stakan3_keep(self, sym, rows, now):
        """A waiting limit (paper / real) stays while the model is still for it, else withdrawn. None for a coin the service
        could not compute now (its limit stays, nothing new is placed), else (paper position or None, real intents, stale)."""
        k = self.stakan3
        if sym in getattr(k, 'err_syms', ()):
            return None
        p = self.paper.positions.get(stakan3.ACCOUNT, {}).get(sym)
        if p and p.get('pending'):
            d = p['decision']
            if not stakan3.keeps(rows, d['side_n'], d['entry_v'], d['buf'], d['plan']):
                self.paper.withdraw(stakan3.ACCOUNT, sym, now, 'модель больше не за эту лимитку')
                k.note(sym, 'лимитка снята: модель больше не за неё', side=p['side'], price=p.get('limit'))
                k.count('withdrawn', now)
                p = None
        mine = self.stakan3_real_intents(sym)
        stale = set()
        for cid, it in mine.items():
            d = (it.get('ctx') or {}).get('decision') or {}
            if not stakan3.keeps(rows, d.get('side_n'), d.get('entry_v'), d.get('buf'), d.get('plan')):
                stale.add(cid)
        if stale:
            try:
                await self.real.withdraw_own(stale)
                k.note(sym, 'реал: лимитка снята (модель больше не за неё)')
            except Exception as exc:
                self.real.error(exc)
        return p, mine, stale

    async def stakan3_coin(self, sym, rows, now, kept=None):
        """A free coin gets the best candidate (expected R > 0) as a limit: paper S3 and real when it follows «Стакан v3»."""
        k = self.stakan3
        if kept is None:
            kept = await self.stakan3_keep(sym, rows, now)
            if kept is None:
                return
        p, mine, stale = kept
        pick = stakan3.best_row(rows)
        if pick is None:
            return
        r, plan = pick
        sd = int(r['side'])
        side = 'LONG' if sd > 0 else 'SHORT'
        e = float(r['entry'])
        dec = dict(target=scalp.TARGET, strategy=stakan3.STRATEGY, t=now, model=(k.sig or {}).get('model'),
                   version=stakan3.VERSION, recipe='stakan3_pool_mkt', expected_pct=None, stop_pct=stakan3.ESTOP_PCT,
                   no_take=True, hold_min=stakan3.HOLD_MIN, limit_price=e, limit_s=stakan3.VALID_S,
                   fill_through=stakan3.THROUGH, entry_v=e, side_n=sd, buf=float(r['buf']), plan=int(plan),
                   plan_ru=stakan3.PLAN_RU[int(plan)], lv=[float(x) for x in r['lv']], ev=[float(x) for x in r['ev']],
                   kind=r.get('kind'), T=k.T)
        q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
        fresh = q and 0 < q['bid'] <= q['ask'] and now - q['t'] <= 30
        busy = p is not None or bool(self.paper.positions.get(stakan3.ACCOUNT, {}).get(sym))
        if not busy:
            if not fresh:
                k.note(sym, 'нет свежей цены: лимитка не поставлена', side=side)
            elif (q['ask'] <= e) if sd > 0 else (q['bid'] >= e):
                k.note(sym, 'цена уже за лимиткой: не ставится', side=side, price=e)
            elif self.paper.open(stakan3.ACCOUNT, sym, side, q['bid'], q['ask'], stakan3.ESTOP_PCT, now, dict(dec)):
                k.count('limit', now)
                k.note(sym, f'лимитка (ожидание {dec["ev"][plan]:+.2f} R, {stakan3.PLAN_RU[plan]})', side=side, price=e,
                       levels=dec['lv'])
            else:
                why = self.paper.can_open(stakan3.ACCOUNT, sym, stakan3.ESTOP_PCT, now) or 'бумага не открыла'
                k.note(sym, {'max positions': f'нет свободного места на бумаге ({self.settings.stakan3_positions} сделок)',
                             'coin pause after a close': 'пауза монеты', 'stop beyond liquidation': 'стоп дальше ликвидации',
                             'already open': 'монета уже в сделке S3'}.get(why, why), side=side)
        if fresh and self.real.armed and real_follows(self, stakan3.STRATEGY) and self.real.free_slots() > 0 \
                and sym not in self.real.state['positions'] and not (mine.keys() - stale) \
                and not any(it.get('symbol') == sym for it in self.real.state.get('intents', {}).values()) \
                and not ((q['ask'] <= e) if sd > 0 else (q['bid'] >= e)):
            # owner 22.11 17:43 PC: real = the same limit and ladder of limit takes (real.s3_*), no stop of the strategy
            # (only the emergency stop just before this coin's liquidation), closed at market after 24 h
            rd = dict(dec, stop_before_liq=True)
            try:
                if await self.real.enter(sym, side, stakan3.ESTOP_PCT, rd):
                    k.note(sym, 'реал: лимитка', side=side, price=e)
            except Exception as exc:
                self.real.error(exc)

    # ------------------------------------------------------------------ «Нейросеть НС-29» (owner 27.11, ns29.py)
    async def ns29_loop(self):
        """Every 5 s: the PC service is started when it does not run; a new fresh signals file -> every passing E1 signal
        on a free coin enters at market (paper NS29, and real when it follows «Нейросеть НС-29»)."""
        k = self.ns29
        coins = None
        while True:
            try:
                now = time.time()
                k.launch(now)
                if k.read(now):
                    if k.coins() != coins:
                        coins = k.coins()
                        await self.follow_held()
                    await self.ns29_cycle(now)
            except Exception as exc:
                self.errors['ns29'] = type(exc).__name__ + ': ' + str(exc)[:160]
            await asyncio.sleep(5)

    async def ns29_cycle(self, now):
        """sim97 at one 15-minute boundary (exit E1): the best estimate first; one trade per coin until it ends."""
        k, s = self.ns29, self.settings
        if PAUSE.exists():
            k.note('', 'пауза владельца (pause.flag): без входов')
            return
        for r in k.todo():
            sym = r['sym']
            try:
                await self.ns29_coin(sym, r, now)
            except Exception as exc:
                self.errors['ns29'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'

    async def ns29_coin(self, sym, r, now):
        k, s = self.ns29, self.settings
        side = 'LONG' if int(r['side']) > 0 else 'SHORT'
        dec = ns29.decision(r, now, k.T, (k.sig or {}).get('model'))
        q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
        if not (q and 0 < q['bid'] <= q['ask'] and now - q['t'] <= 30):
            k.note(sym, 'нет свежей цены: вход пропущен', side=side, bv=r['bv'])
            return
        k.count('signal', now)
        stop = s.ns29_stop(dec['stop_pct'], s.ns29_account().leverage)
        why = None
        if self.paper.positions.get(ns29.ACCOUNT, {}).get(sym):
            why = 'монета уже в сделке NS29'
        elif self.paper.open(ns29.ACCOUNT, sym, side, q['bid'], q['ask'], stop, now, dict(dec, stop_pct=stop)):
            k.count('paper', now)
            why = f'вход по рынку (оценка {r["bv"]:+.2f} %, стоп {stop:.2f} %, тейк {dec["take_pct"]:.2f} %)'
        else:
            w = self.paper.can_open(ns29.ACCOUNT, sym, stop, now) or 'бумага не открыла'
            why = {'max positions': f'нет свободного места на бумаге ({s.ns29_positions} сделок)',
                   'coin pause after a close': 'пауза монеты', 'stop beyond liquidation': 'стоп дальше ликвидации',
                   'already open': 'монета уже в сделке NS29'}.get(w, w)
        if self.real.armed and real_follows(self, ns29.STRATEGY) and self.real.free_slots() > 0 \
                and sym not in self.real.state['positions']:
            try:
                if await self.real.enter(sym, side, dec['stop_pct'], dict(dec)):
                    why += ' + реал'
                    k.count('real', now)
            except Exception as exc:
                self.real.error(exc)
        k.note(sym, why, side=side, price=q['ask'] if side == 'LONG' else q['bid'], bv=r['bv'])

    # ------------------------------------------------------------------ «Ложный перелом» (owner 25.11, lozhnyj.py)
    async def lozhnyj_loop(self):
        """Every 5 s: the PC service is started when it does not run; a fresh signals file -> every passing break not handled
        yet gets its paper limit on LP (the 20 training coins) or LP2 (the 17 others). Paper only."""
        k = self.lozhnyj
        coins = None
        while True:
            try:
                now = time.time()
                k.launch(now)
                k.read(now)
                if k.sig is not None and k.coins() != coins:
                    coins = k.coins()
                    await self.follow_held()
                if k.sig is not None and now - float(k.sig.get('t') or 0) <= lozhnyj.FRESH_S:
                    self.lozhnyj_cycle(now)
            except Exception as exc:
                self.errors['lozhnyj'] = type(exc).__name__ + ': ' + str(exc)[:160]
            await asyncio.sleep(5)

    def lozhnyj_cycle(self, now):
        """The passing rows of the signals file not handled yet: a paper limit (LP / LP2) while the limit is alive; a row
        without a fresh quote waits for the next loop (its limit is still alive)."""
        k = self.lozhnyj
        if PAUSE.exists():
            return
        changed = False
        for acc, r in sorted(k.todo(now), key=lambda x: -(x[1].get('rkE') or 0)):
            sym, wid = r['sym'], f"{r['sym']}:{r['t']}:{int(r['tr'])}"
            dec = lozhnyj.decision(r, now)
            changed = True
            if dec is None:
                k.done.add(wid)
                continue
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if not (q and 0 < q['bid'] <= q['ask'] and now - q['t'] <= 30):
                continue
            k.done.add(wid)
            w = int(r['tr'])
            if (q['ask'] <= dec['limit_price']) if w > 0 else (q['bid'] >= dec['limit_price']):
                # the price already went through the limit: research counts this as a fill at the limit (touch); a resting
                # order cannot be placed there, so paper takes it at market like an exchange would fill a marketable limit
                dec = dict(dec, market=True, late=True)
            if acc not in self.paper.accounts:
                continue
            p = self.paper.open(acc, sym, r['side'], q['bid'], q['ask'], lozhnyj.ESTOP_PCT, now, dec)
            if p:
                k.count('limit' if not dec.get('market') else 'market', now)
                k.note(sym, f"{acc}: {'лимитка' if not dec.get('market') else 'вход по рынку (цена уже за лимиткой)'} с трендом "
                       f"(ранг E {r.get('rkE') or 0:.2f}, L {r.get('rkL') or 0:.2f})", side=r['side'], price=dec['limit_price'],
                       take=dec['take_v'])
            else:
                why = self.paper.can_open(acc, sym, lozhnyj.ESTOP_PCT, now) or 'бумага не открыла'
                k.note(sym, {'max positions': f'{acc}: нет свободного места (10 сделок)', 'coin pause after a close': 'пауза монеты',
                             'already open': f'монета уже в сделке {acc}'}.get(why, why), side=r['side'])
        if changed:
            k.keep()

    # ------------------------------------------------------------------ «Поджатие (ProScalping)» (owner 25.11, podzhatie.py)
    def minute_podz_manage(self, sym, t, h, l, now):
        """A closed minute of a PZ trade: +3R -> half closed by limit (maker), +1R -> the stop to the entry (research sim).
        The stop / liquidation (Paper.bar, Paper.tick), the +6R take (resting limit) and the 24 h timer are the paper's."""
        p = self.paper.positions.get(podzhatie.ACCOUNT, {}).get(sym)
        if not p or p.get('pending') or t < p['opened']:
            return
        try:
            for what, price in podzhatie.manage(p, h, l):
                if what == 'half':
                    self.paper.partial(podzhatie.ACCOUNT, sym, price, 0.5, 'HALF_3R', now, maker=True)
                    self.podz.note(sym, 'половина закрыта на +3R', side=p['side'], price=price)
                elif what == 'be':
                    d = 1 if p['side'] == 'LONG' else -1
                    if d * (price - p['stop']) > 0:
                        p['stop'], p['be_on'] = price, True
                        self.store.event('LADDER', dict(account=podzhatie.ACCOUNT, symbol=sym, t=now, stop=price, rung=1, pz=True))
                        self.podz.note(sym, 'стоп в безубыток (+1R)', side=p['side'], price=price)
            self.paper.save()
            self.podz.save()
        except Exception as exc:
            self.errors['podzhatie'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'

    async def minute_podz(self, sym, b, now):
        """b: the 15-minute close just reached. History once (15m KEEP15 bars + 1h DAYS1H days), then the new 15m bars and the
        hourly bars once an hour; the research check of the bar just closed; a signal -> PZ at market."""
        k = self.podz
        k.running.add(sym)
        try:
            c = k.coins.get(sym)
            if c is None:
                if not k.need_history(sym, now):
                    return
                k.loading.add(sym)
                try:
                    r15 = await self.feed.get('/fapi/v1/klines', weight=2, symbol=sym, interval='15m', limit=podzhatie.KEEP15)
                    r1 = await self.feed.get('/fapi/v1/klines', weight=5, symbol=sym, interval='1h', limit=podzhatie.DAYS1H * 24)
                except Exception as exc:
                    k.failed[sym] = now
                    self.errors['podzhatie'] = f'{sym}: история: {type(exc).__name__}: {str(exc)[:100]}'
                    return
                finally:
                    k.loading.discard(sym)
                c = podzhatie.Coin()
                c.rows = podzhatie.kl(r15, b)
                c.h1, c.h1_t = podzhatie.kl(r1, b), now
                k.coins[sym] = c
            else:
                r15 = await self.feed.get('/fapi/v1/klines', weight=1, symbol=sym, interval='15m', limit=4)
                c.rows = podzhatie.merge(c.rows, podzhatie.kl(r15, b), podzhatie.KEEP15)
                if now - c.h1_t >= 3600:
                    r1 = await self.feed.get('/fapi/v1/klines', weight=1, symbol=sym, interval='1h', limit=3)
                    c.h1 = podzhatie.merge(c.h1, podzhatie.kl(r1, b), podzhatie.DAYS1H * 24)
                    c.h1_t = now
            if not len(c.rows) or int(c.rows[-1, 0]) + podzhatie.Q15 != b:
                return                                   # the bar just closed is not there yet
            g, why = k.check(sym, now, self.settings.podz_min_turnover_usdt)
            if g is None:
                if why:
                    k.why[sym] = why
                return
            k.count('signal', now)
            await self.enter_podz(sym, g, now)
            k.save()
            if str(self.errors.get('podzhatie', '')).startswith(sym + ': '):
                self.errors.pop('podzhatie', None)
        except Exception as exc:
            self.errors['podzhatie'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
        finally:
            k.running.discard(sym)

    async def enter_podz(self, sym, g, now):
        """A «Поджатие» signal: PZ at market (paper only). Stop = the research stop for the real entry price, leverage 10x
        lowered so the stop lies before the liquidation, take +6R (resting limit), 24 h."""
        k, s = self.podz, self.settings
        side = 'LONG' if g['side'] == 1 else 'SHORT'
        if PAUSE.exists():
            k.note(sym, 'пауза владельца (pause.flag): без входа', side=side)
            return
        q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
        if not (q and 0 < q['bid'] <= q['ask'] and now - q['t'] <= 30):
            k.note(sym, 'нет свежей цены: без входа', side=side)
            return
        e = (q['ask'] if g['side'] == 1 else q['bid']) * (1 + g['side'] * s.slippage)
        st = podzhatie.stop_from(g, e)
        if st is None:
            k.note(sym, 'цена уже за стопом: без входа', side=side, price=e)
            return
        R = abs(e - st)
        stop_pct = round(R / e * 100, 4)
        lev = podzhatie.leverage_for(stop_pct, s.round_trip_cost(), s.maintenance_margin)
        take_pct = round(podzhatie.TAKE_R * stop_pct, 4)
        dec = dict(target=scalp.TARGET, strategy=podzhatie.STRATEGY, market=True, t=now, model=None, version=podzhatie.VERSION,
                   recipe='podzhatie_v1', expected_pct=None, stop_pct=stop_pct, fixed_take_pct=take_pct, take_pct=take_pct,
                   hold_min=podzhatie.HOLD_MIN, leverage=lev, entry_v=e, stop_v=st, r_v=R,
                   take_v=e + g['side'] * podzhatie.TAKE_R * R, half_v=e + g['side'] * podzhatie.HALF_R * R,
                   level=g['level'], signal_t=g['t'], signal_price=g['close'], rng_pct=g['rng_pct'], imp=g['imp'],
                   impx=g['impx'], touches=g['touches'], sq=g['sq'])
        p = self.paper.open(podzhatie.ACCOUNT, sym, side, q['bid'], q['ask'], stop_pct, now, dec)
        if p:
            p['decision']['entry_v'] = p['entry']          # the paper's own fill (with its slippage) is the R base
            k.count('paper', now)
            k.note(sym, f'вход по рынку: стоп {stop_pct:.2f} %, плечо {lev}x, тейк +6R', side=side, price=p['entry'],
                   stop=st, take=dec['take_v'])
        else:
            why = self.paper.can_open(podzhatie.ACCOUNT, sym, stop_pct, now, lev) or 'бумага не открыла'
            k.note(sym, {'max positions': 'нет свободного места на бумаге (10 сделок)', 'coin pause after a close': 'пауза монеты',
                         'stop beyond liquidation': 'стоп дальше ликвидации', 'already open': 'монета уже в сделке PZ'}.get(why, why),
                   side=side)

    # ------------------------------------------------------------------ «Шорт над EMA100 4ч» (owner 7.11, ema_short.py)
    def minute_emashort(self, s, t, row, ring, now):
        """Every closed minute of a coin with a ring: the 4h klines come from Binance once (in the background), then the
        5-minute / 4h state steps on; a signal on a fresh minute of a coin of the list with a calm last hour opens paper E
        (and real when ticked)."""
        e = self.emashort
        if s not in e.coins:
            if e.need_history(s, now):
                e.loading.add(s)
                asyncio.get_running_loop().create_task(self.load_emashort(s))
            return
        try:
            g = e.step(s, int(t), float(row[C['low']]), float(row[C['close']]))
        except Exception as exc:
            self.errors['emashort'] = f'{s}: {type(exc).__name__}: {str(exc)[:120]}'
            return
        if not g:
            return
        if self.universe and s not in self.universe:
            return                                   # the check: only coins of the list of that day
        tt, xx = ring.peek()
        vr = ema_short.vol_ratio(tt, xx, int(t), C['quote_volume'])
        g['vr'] = None if vr is None else round(vr, 3)
        e.count('signal', now)
        if vr is None or vr > self.settings.ema_vol_ratio_max:
            e.count('skip_vol', now)
            e.note(s, 'всплеск объёма: пропуск' if vr is not None else 'мало минут для объёма: пропуск', dev=g['dev'], vr=g['vr'])
            e.save()
            return
        if now - (t + 60) >= 120:                    # only a fresh minute opens a trade (not a backfill)
            e.note(s, 'сигнал на старой минуте: пропуск', dev=g['dev'])
            return
        asyncio.get_running_loop().create_task(self.enter_emashort(g, now))

    async def load_emashort(self, sym):
        """Binance 4h klines of the coin (1000 = ~166 days, enough for the EMA 100 to settle), then the ring's minutes are
        replayed so the coin knows whether its current excursion above the EMA has already given its signal."""
        e = self.emashort
        try:
            rows = await self.feed.get('/fapi/v1/klines', weight=5, symbol=sym, interval='4h', limit=1000)
            ring = self.rings.get(sym)
            if ring is None or not ring.n:
                e.failed[sym] = self.feed.now()
                return
            tt, xx = ring.peek()                     # no await from here: the next minute continues where this stops
            e.load(sym, rows, tt, xx, C['close'], C['low'])
        except Exception as exc:
            self.errors['emashort'] = f'{sym}: история 4h: {type(exc).__name__}: {str(exc)[:100]}'
            e.failed[sym] = self.feed.now()
        finally:
            e.loading.discard(sym)

    async def enter_emashort(self, g, now):
        """A signal of «Шорт над EMA100 4ч»: SHORT at market on paper E and, when the owner ticked it for real and real is
        on, on Binance (the owner's sum and leverage). Stop ema_stop_pct % (never beyond the liquidation), take
        ema_take_pct % as a resting limit, timer ema_hold_min (30 days: in effect none)."""
        s, sym, e = self.settings, g['symbol'], self.emashort
        if PAUSE.exists():
            e.note(sym, 'пауза владельца (pause.flag): без входа', dev=g['dev'])
            e.save()
            return
        try:
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if not q or not 0 < q['bid'] <= q['ask'] or now - q['t'] > 30:
                e.note(sym, 'нет котировки', dev=g['dev'])
                e.save()
                return
            bid, ask = q['bid'], q['ask']
            stop = s.ema_stop(s.rules_leverage)      # paper E: 9 %, at 10x just before the liquidation (~8.8 %)
            dec = dict(target=scalp.TARGET, strategy=ema_short.STRATEGY, market=True, t=now, model=None, version='правило',
                       recipe='emashort', expected_pct=None, stop_pct=s.ema_stop_pct, stop_cap_liq=True,
                       fixed_take_pct=s.ema_take_pct, take_pct=s.ema_take_pct, take_through=s.ema_take_through_pct / 100,
                       hold_min=s.ema_hold_min,            # paper E: the rule account standard (fixed margin, no reinvest)
                       signal_t=g['t'], signal_price=g['close'], ema=round(g['ema'], 8),
                       dev=g['dev'], vr=g['vr'])
            p = self.paper.open(ema_short.ACCOUNT, sym, 'SHORT', bid, ask, stop, now, dict(dec, stop_pct=stop))
            if p:
                e.count('paper', now)
            why = 'вход по рынку' if p else {'already open': 'сделка уже открыта', 'max positions': 'нет свободного места',
                                             'coin pause after a close': 'пауза монеты',
                                             'stop beyond liquidation': 'стоп дальше ликвидации'}.get(
                self.paper.can_open(ema_short.ACCOUNT, sym, stop, now) or '', 'нет свободного депозита')
            if self.real.armed and real_follows(self, ema_short.STRATEGY) and self.real.free_slots() > 0:
                try:
                    if await self.real.enter(sym, 'SHORT', s.ema_stop_pct, dict(dec)):
                        why += ' + реал'
                except Exception as exc:
                    self.real.error(exc)
            e.note(sym, why, dev=g['dev'], vr=g['vr'], price=bid)
            e.save()
        except Exception as exc:
            self.errors['emashort'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            e.note(sym, 'ошибка')
            e.save()

    # ------------------------------------------------------------------ «Лесенка по стакану» (owner 8.11 22:50 PC, stakan.py)
    async def stakan_loop(self):
        """Listens on localhost UDP (stakan_port) for the per-second rows of the deep book recorder (deep_book.py,
        Recorder.publish). The recorder down -> no rows -> the rule idles (the status shows the age of the last row)."""
        eng = self

        class Rows(asyncio.DatagramProtocol):
            def datagram_received(self, data, addr):
                try:
                    eng.on_book_row(data)
                except Exception as exc:
                    eng.errors['stakan'] = f'{type(exc).__name__}: {str(exc)[:120]}'

        while True:
            try:
                transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                    Rows, local_addr=('127.0.0.1', self.settings.stakan_port))
            except OSError as exc:
                self.errors['stakan'] = f'порт {self.settings.stakan_port}: {type(exc).__name__}: {str(exc)[:100]}'
                if self.stakan is not None:
                    self.stakan.listening = False
                await asyncio.sleep(60)
                continue
            if self.stakan is not None:
                self.stakan.listening = True
            try:
                await asyncio.Event().wait()
            finally:
                transport.close()

    def on_book_row(self, data):
        """One row of the recorder: manages the open trades of the rule on this coin, then looks for an entry."""
        got = stakan.unpack(data)
        if got is None:
            return
        sym, row = got
        now = self.feed.now()
        self.on_fade_row(sym, row, now)
        st = self.stakan
        if st is None:
            return
        # the open trades first (paper C and the real ones of this rule), whatever the list of coins does now
        for account, p in [(a, self.paper.positions.get(a, {}).get(sym)) for a in stakan.ACCOUNTS] + \
                          [('REAL', self.real.state['positions'].get(sym))]:
            if not p or p.get('closing') or p.get('pending') or (p.get('decision') or {}).get('strategy') != stakan.STRATEGY:
                continue
            act = st.manage(sym, p, row, now)
            if not act:
                continue
            if act.get('close'):
                self.book_close(st, account, sym, p, act['close'], row, now)
            elif act.get('stop') is not None:
                if account == 'REAL':
                    asyncio.get_running_loop().create_task(self.real_trail_safe(sym, float(act['stop'])))
                else:
                    p['stop'], p['trailed'] = float(act['stop']), True
                    self.store.event('LADDER', dict(account=account, symbol=sym, t=now, stop=p['stop'], rule=stakan.STRATEGY))
                    self.paper.save()
        open_now = sym in self.paper.positions.get(stakan.ACCOUNT, {})
        if st.was_open.get(sym) and not open_now:       # closed by any exit (stop, timer, ladder, wall): the pause starts
            st.closed(sym, now)
        st.was_open[sym] = open_now
        if self.universe and sym not in self.universe:
            return
        sig = st.on_row(sym, row, now)
        if sig and not open_now:
            asyncio.get_running_loop().create_task(self.enter_stakan(sig, now))

    BOOK_CLOSE_RU = {'WALL_EATEN': 'стенку съели — выход', 'TAKE_LADDER': 'откат к пробитой полосе — тейк',
                     'FLOW_SLOW': 'стакан перестали разъедать — выход в плюс (безубыток уже стоял)'}

    def book_close(self, live, account, sym, p, reason, row, now):
        """A book rule closes its trade: real through the exchange, paper at the fresh quote of our side (else the mid)."""
        if account == 'REAL':
            asyncio.get_running_loop().create_task(self.real_close_safe(sym, reason))
            return
        q = self.feed.quotes.get(sym)
        fresh = q and 0 < q['bid'] <= q['ask'] and now - q['t'] <= 10
        price = (q['bid'] if p['side'] == 'LONG' else q['ask']) if fresh else float(row['mid'])
        trade = self.paper.close(account, sym, price, reason, now)
        self.store.event('CLOSE', trade)
        live.count(reason.lower(), now)
        live.note(sym, self.BOOK_CLOSE_RU.get(reason, reason), price=price)
        live.save()

    def on_fade_row(self, sym, row, now):
        """Owner 10.11 14:32 PC «Возврат после съедания стены» (stakan_fade.py) on the same row: the pause after an exit,
        then the event -> an entry against the break. Its trades are run by the stop and the timer alone (exit loop)."""
        fd = self.fade
        if fd is None:
            return
        try:
            open_now = sym in self.paper.positions.get(stakan_fade.ACCOUNT, {})
            if fd.was_open.get(sym) and not open_now:
                fd.closed(sym, now)
            fd.was_open[sym] = open_now
            for account, p in [(stakan_fade.ACCOUNT, self.paper.positions.get(stakan_fade.ACCOUNT, {}).get(sym)),
                               ('REAL', self.real.state['positions'].get(sym))]:
                if not p or p.get('closing') or p.get('pending') or (p.get('decision') or {}).get('strategy') != stakan_fade.STRATEGY:
                    continue
                act = fd.manage(sym, p, row, now)          # owner 10.11 17:43 PC: the flow slowed after break-even -> out
                if act and act.get('close'):
                    self.book_close(fd, account, sym, p, act['close'], row, now)
            sig = fd.on_row(sym, row, now)
            if sig and (not self.universe or sym in self.universe) and not open_now:
                asyncio.get_running_loop().create_task(self.enter_fade(sig, now))
        except Exception as exc:
            self.errors['stakan_fade'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'

    async def enter_fade(self, g, now):
        """A signal of «Возврат после съедания стены»: at market on paper R (and on Binance when ticked and real is on),
        stop fade_stop_pct before the liquidation, no take, timer fade_hold_min."""
        s, sym, fd, side = self.settings, g['symbol'], self.fade, g['side']
        what = f"{side.lower()} против пробоя: {'красную' if side == 'SHORT' else 'зелёную'} стену {g['wall_size'] / 1e6:.2f} млн съели"
        if PAUSE.exists():
            fd.note(sym, f'{what}: пауза владельца (pause.flag), без входа', price=g['price'])
            fd.save()
            return
        try:
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if not q or not 0 < q['bid'] <= q['ask'] or now - q['t'] > 30:
                fd.note(sym, f'{what}: нет котировки', price=g['price'])
                fd.save()
                return
            bid, ask = q['bid'], q['ask']
            stop = s.fade_stop(s.fade_leverage)
            dec = dict(target=scalp.TARGET, strategy=stakan_fade.STRATEGY, market=True, t=now, model=None, version='правило',
                       recipe='stakan_fade', expected_pct=None, stop_pct=stop, stop_cap_liq=True, no_take=True,
                       hold_min=s.fade_hold_min, wall=g['wall'], wall_price=g['wall_price'], wall_size=g['wall_size'],
                       stood_s=g['stood_s'], flow_ratio=g['flow_ratio'], signal_price=g['price'])
            p = self.paper.open(stakan_fade.ACCOUNT, sym, side, bid, ask, stop, now, dict(dec))
            if p:                           # break-even at +be_price_pct like every trade (owner 10.11 17:43 PC)
                self.paper.save()
                fd.count('paper', now)
            why = 'вход по рынку' if p else {'already open': 'сделка уже открыта', 'max positions': 'нет свободного места',
                                             'coin pause after a close': 'пауза монеты',
                                             'stop beyond liquidation': 'стоп дальше ликвидации'}.get(
                self.paper.can_open(stakan_fade.ACCOUNT, sym, stop, now) or '', 'нет свободного депозита')
            if self.real.armed and real_follows(self, stakan_fade.STRATEGY) and self.real.free_slots() > 0:
                try:
                    if await self.real.enter(sym, side, stop, dict(dec)):
                        why += ' + реал'
                except Exception as exc:
                    self.real.error(exc)
            fd.note(sym, f'{what}, стоп {stop:.2f} %, {s.fade_hold_min} мин: {why}', price=bid if side == 'SHORT' else ask)
            fd.save()
        except Exception as exc:
            self.errors['stakan_fade'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            fd.note(sym, 'ошибка')
            fd.save()

    async def real_close_safe(self, sym, reason):
        try:
            await self.real.ai_close(sym, reason)
        except Exception as exc:
            self.real.error(exc)

    async def real_trail_safe(self, sym, level):
        try:
            await self.real.trail(sym, level)
        except Exception as exc:
            self.real.error(exc)

    async def enter_stakan(self, g, now):
        """A signal of «Лесенка по стакану»: at market on paper C and, when the owner ticked it for real and real is on, on
        Binance (the owner's sum and leverage). Stop just behind the band (g['stop_pct'] %), no resting take (the ladder
        of bands closes at market), timer stakan_hold_min."""
        s, sym, st, side = self.settings, g['symbol'], self.stakan, g['side']
        kind = 'под стенкой' if g['kind'] == 'wall' else 'в пустой стакан'
        if PAUSE.exists():
            st.note(sym, f'{side.lower()} {kind}: пауза владельца (pause.flag), без входа', price=g['price'])
            st.save()
            return
        try:
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if not q or not 0 < q['bid'] <= q['ask'] or now - q['t'] > 30:
                st.note(sym, f'{side.lower()} {kind}: нет котировки', price=g['price'])
                st.save()
                return
            bid, ask = q['bid'], q['ask']
            stop = round(min(g['stop_pct'], s.ladder_stop_pct(s.stakan_leverage)), 4)
            dec = dict(target=scalp.TARGET, strategy=stakan.STRATEGY, market=True, t=now, model=None, version='правило',
                       recipe='stakan', expected_pct=None, stop_pct=stop, stop_cap_liq=True, no_take=True,
                       hold_min=s.stakan_hold_min, share_pct=round(100 / s.stakan_positions, 4),
                       kind=g['kind'], lean=g['lean'], lean_size=g['lean_size'], signal_price=g['price'],
                       stop_price=round(g['stop'], 10))
            dec.update(n_appr=g.get('n_appr'), intact=g.get('intact'))
            p = self.paper.open(stakan.ACCOUNT, sym, side, bid, ask, stop, now, dict(dec))
            if p:                           # the rule moves the stop behind the bands; break-even at +be_price_pct (owner 10.11)
                self.paper.save()
                st.count('paper', now)
            # owner 10.11 19:42 PC: the variants, one extra condition each — C2 only the first approach to this wall, C3 only a
            # wall still >= stakan_intact of its biggest size (recordings: both together 24 trades +0.20 % vs +0.09 %)
            took = []
            for acc, ok in (('C2', (g.get('n_appr') or 1) == 1), ('C3', (g.get('intact') if g.get('intact') is not None else 1.0) >= s.stakan_intact)):
                if ok and acc in self.paper.accounts and self.paper.open(acc, sym, side, bid, ask, stop, now, dict(dec)):
                    took.append(acc)
            if took:
                self.paper.save()
            why = ('вход по рынку' + (f" (+ {', '.join(took)})" if took else '')) if p else {'already open': 'сделка уже открыта', 'max positions': 'нет свободного места',
                                             'coin pause after a close': 'пауза монеты',
                                             'stop beyond liquidation': 'стоп дальше ликвидации'}.get(
                self.paper.can_open(stakan.ACCOUNT, sym, stop, now) or '', 'нет свободного депозита')
            if self.real.armed and real_follows(self, stakan.STRATEGY) and self.real.free_slots() > 0:
                try:
                    if await self.real.enter(sym, side, stop, dict(dec)):
                        why += ' + реал'
                except Exception as exc:
                    self.real.error(exc)
            st.note(sym, f'{side.lower()} {kind}, стоп {stop:.2f} %: {why}', price=bid if side == 'SHORT' else ask)
            st.save()
        except Exception as exc:
            self.errors['stakan'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            st.note(sym, 'ошибка')
            st.save()

    # ------------------------------------------------------------------ «Шорт после фандинга» (owner 5.11, funding_short.py)
    async def server_ms(self):
        """Binance serverTime (ms), one round trip on the feed's open connection (clock of «Шорт после фандинга»)."""
        await self.feed.weight.take(1)
        r = await self.feed.client.get('/fapi/v1/time')
        r.raise_for_status()
        return r.json()['serverTime']

    async def fundshort_loop(self):
        while True:
            try:
                await self.fundshort_round()
                self.errors.pop('fundshort', None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.errors['fundshort'] = type(exc).__name__ + ': ' + str(exc)[:160]
                await asyncio.sleep(30)

    async def fundshort_round(self):
        """One settlement: wait until SYNC_BEFORE_S before it, measure the Binance clock, read the predicted rates
        funding_decide_s before it and enter the coin with the most negative rate <= funding_rate_max (enter_fundshort)."""
        f, s = self.fundshort, self.settings
        now = self.feed.now()
        universe = set(self.universe)
        f.look(self.feed.mark, universe, now)
        settle = f.next_settlement(self.feed.mark, universe, now)
        f.next_t = settle
        if settle is None:
            await asyncio.sleep(30)
            return
        lead = settle - now
        if lead > funding_short.SYNC_BEFORE_S + 5:
            await asyncio.sleep(min(lead - funding_short.SYNC_BEFORE_S, 300))
            return
        if lead < s.funding_decide_s + 1:              # too close (a start right before it): the next one
            await asyncio.sleep(lead + 2)
            return
        await f.sync(self.server_ms)
        await asyncio.sleep(max(0.0, f.local(settle - s.funding_decide_s) - time.time()))
        got = f.candidates(self.feed.mark, set(self.universe), settle, f.server_now())
        f.look(self.feed.mark, set(self.universe), f.server_now())
        if got:
            await self.enter_fundshort(got[0], settle, others=[g['symbol'] for g in got[1:]])
        await asyncio.sleep(max(0.0, f.local(settle) + 2 - time.time()))

    async def enter_fundshort(self, g, settle, others=()):
        """Predicted funding <= funding_rate_max: SHORT so the order reaches Binance funding_arrive_s after the settlement.
        Real (when the owner picked «Шорт после фандинга» or «Авто» and real is on): Real.enter prepares at once and sends
        the market order at decision['send_at'] (no entry when more than funding_late_s late). Paper G: at the live bid
        funding_paper_lag_s after the arrival. No take, no stop of the rule (emergency stop just before the liquidation),
        exit at market funding_hold_min after the entry; paper and real alike."""
        f, s, sym = self.fundshort, self.settings, g['symbol']
        kw = dict(rate=g['rate'], settle=settle, others=list(others)[:5])
        if PAUSE.exists():
            f.done(sym, 'пауза владельца (pause.flag): без входа', **kw)
            return
        try:
            arrive = settle + s.funding_arrive_s
            stop = s.ladder_stop_pct(s.funding_leverage)        # paper G: ~8.8 % at 10x
            decision = dict(target=scalp.TARGET, strategy=funding_short.STRATEGY, market=True, no_take=True, t=arrive,
                            model=None, version='правило', recipe='fundshort', stop_pct=stop, expected_pct=None,
                            rate=g['rate'], settle_t=settle, hold_min=s.funding_hold_min, max_leverage=s.funding_leverage,
                            stop_before_liq=True, send_at=f.send_at(settle), late_s=s.funding_late_s,
                            one_way_ms=round((f.one_way or 0) * 1000))
            real_task = None
            if self.real.armed and real_follows(self, 'fundshort') and self.real.free_slots() > 0 \
                    and sym not in self.real.state['positions']:
                real_task = asyncio.get_running_loop().create_task(self.real.enter(sym, 'SHORT', stop, dict(decision)))
            await asyncio.sleep(max(0.0, f.local(arrive + s.funding_paper_lag_s) - time.time()))
            q = self.feed.quotes.get(sym)
            now = self.feed.now()
            p = None
            if q and 0 < q['bid'] <= q['ask'] and now - q.get('t', 0) <= 10:
                p = self.paper.open(funding_short.ACCOUNT, sym, 'SHORT', q['bid'], q['ask'], stop, now, dict(decision))
                why = 'вход' if p else {'already open': 'сделка уже открыта', 'max positions': 'нет свободного места',
                                        'coin pause after a close': 'пауза монеты', 'stop beyond liquidation': 'стоп дальше ликвидации'}.get(
                    self.paper.can_open(funding_short.ACCOUNT, sym, stop, now) or '', 'нет свободного депозита')
            else:
                why = 'нет котировки'
            if real_task is not None:
                try:
                    if await real_task:
                        why += ' + реал'
                    else:
                        last = (self.real.skipped or [{}])[-1]
                        if last.get('symbol') == sym:
                            why += ' · реал: ' + str(last.get('reason'))
                except Exception as exc:
                    self.real.error(exc)
            f.done(sym, why, **kw)
        except Exception as exc:
            self.errors['fundshort'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            f.done(sym, 'ошибка', **kw)

    # ------------------------------------------------------------------ «Каскадный лонг» (owner 4.11 00:43 PC, cascade.py)
    async def enter_cascade(self, g, now):
        """A coin dumped at its storm start during a cascade (cascade.Live.minute): LONG at market on paper L and, when the
        owner picked «Каскадный лонг» for real (or «Авто») and real is on, on Binance with the owner's real settings.
        Stop cascade_stop_pct %, timer cascade_hold_min, no take."""
        s, sym = self.settings, g['symbol']
        try:
            q = self.feed.quotes.get(sym) if getattr(self, 'feed', None) is not None else None
            if g.get('wide') and (not q or now - q.get('t', 0) > 10):
                # a coin outside the list has no quote stream: its best bid / ask from REST (weight 2)
                r = await self.feed.get('/fapi/v1/ticker/bookTicker', weight=2, symbol=sym)
                q = dict(bid=float(r['bidPrice']), ask=float(r['askPrice']), t=self.feed.now())
                if 0 < q['bid'] <= q['ask']:
                    self.feed.quotes[sym] = q
            if not q or not 0 < q['bid'] <= q['ask']:
                self.cascade.done(sym, 'нет котировки')
                return
            bid, ask = q['bid'], q['ask']
            decision = dict(target=scalp.TARGET, strategy='cascade', market=True, no_take=True, t=now, model=None,
                            version='правило', recipe='cascade', stop_pct=s.cascade_stop_pct, expected_pct=None,
                            drop_pct=g['drop_pct'], atr1m_pct=g['atr1m_pct'], cascade=g['cascade'],
                            small=bool(g.get('small')),    # owner 4.11 01:23: a smaller fall inside a cascade
                            share_pct=s.cascade_share_pct, signal_t=g['t'],
                            max_leverage=s.cascade_leverage)   # owner 4.11: real enters at most at cascade_leverage (10x)
            p = self.paper.open(cascade.ACCOUNT, sym, 'LONG', bid, ask, s.cascade_stop_pct, now, dict(decision))
            why = 'вход' if p else {'already open': 'сделка уже открыта', 'max positions': 'нет свободного места',
                                    'coin pause after a close': 'пауза монеты', 'stop beyond liquidation': 'стоп дальше ликвидации'}.get(
                self.paper.can_open(cascade.ACCOUNT, sym, s.cascade_stop_pct, now) or '', 'нет свободного депозита')
            if self.real.armed and real_follows(self, 'cascade') and self.real.free_slots() > 0:
                try:
                    if await self.real.enter(sym, 'LONG', s.cascade_stop_pct, dict(decision)):
                        why += ' + реал'
                except Exception as exc:
                    self.real.error(exc)
            if g.get('wide') and (p or '+ реал' in why):
                why += ' (монета вне списка 100)'
                await self.follow_held()       # quotes and minutes of the coin while the trade is open (stop, timer)
            self.cascade.done(sym, why, drop_pct=g['drop_pct'], cascade=g['cascade'])
        except Exception as exc:
            self.errors['cascade'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
            self.cascade.done(sym, 'ошибка')

    # ------------------------------------------------------------------ «Контр-пробой» (owner 1.11, contra.py)
    async def enter_contra(self, boundary):
        """Entry round every minute: the last closed minute of every coin of the list is checked by the rule (contra.Live.signal);
        a signal passes the filter ladder and the evaluator, then enters paper account K and, with real entries on, real
        (the owner's real settings), best evaluator score first. Stop contra_stop_pct, exit at minute contra_hold_min
        (exits_contra). One signal per coin per hour; the ladder moves once an hour by the entries of K."""
        s, live, started = self.settings, self.contra, time.time()
        live.load_model()
        lap = lambda: round(time.time() - boundary, 1)
        coins = [c for c in self.universe if c in self.ready and c in self.rings]
        if len(coins) < 0.9 * len(self.universe):
            self.last_round = dict(t=boundary, candidates=[], opened=[], coins=len(coins), signals=0,
                                   note=f'история монет ещё загружается ({len(coins)} из {len(self.universe)}): раунд пропущен')
            return
        late = [c for c in coins if self.rings[c].last != boundary - MINUTE]
        for _ in range(6):
            if not late:
                break
            await asyncio.sleep(1)
            late = [c for c in late if self.rings[c].last != boundary - MINUTE]
        late_n = len(late)
        if late:
            await self.repair(late, boundary - 10 * MINUTE, boundary)
        coins = [c for c in coins if self.rings[c].last == boundary - MINUTE]
        now = self.feed.now()
        signals = []
        for sym in coins:
            t, x = self.rings[sym].peek()
            try:
                sig = live.signal(sym, t, x, now, btc=lambda t=t: self.ref('BTCUSDT', t))
            except Exception as exc:
                self.errors['decide'] = f'{sym}: {type(exc).__name__}: {str(exc)[:120]}'
                continue
            if sig:
                signals.append(sig)
        timing = dict(signals_s=lap())
        stale = [g['symbol'] for g in signals if not (q := self.feed.quotes.get(g['symbol'])) or now - q['t'] > 10]
        if stale:
            try:
                await self.feed.rest_quotes(stale)
                self.errors.pop('quotes', None)
            except Exception as exc:
                self.errors['quotes'] = type(exc).__name__ + ': ' + str(exc)[:160]
        now = self.feed.now()
        opened, real_wanted, table = [], [], []
        model = live.model
        named = dict(model=model['id'] if model else None, version=model['version'] if model else 'правило', recipe=contra.TARGET,
                     target=contra.TARGET, t=boundary, stop_pct=s.contra_stop_pct)
        for sig in signals:
            sym, side = sig['symbol'], sig['side']
            pred = float(contra.predict(model['booster'], sig['feats'][None])[0]) if model else None
            why = None
            if not live.passes(sig['feats']):
                why = 'фильтр: ' + contra.LEVEL_TITLE[sig['level']]
            elif s.contra_eval and pred is not None and not pred > s.contra_eval_min_pct:
                why = 'оценщик: ждёт ' + f'{pred:+.2f} %'
            q = self.feed.quotes.get(sym)
            if why is None and (not q or now - q['t'] > 10):
                why = 'нет свежей цены'
            taken = taken2 = False
            spiky = bool(sig.get('spike_ok'))                # owner 1.11: K2 and real «с фильтром» need the run before the entry
            why2 = why if why is not None else None if spiky else \
                f'рывок {sig["spike_pct"]:+.1f} % за {s.contra_spike_min} мин < {s.contra_min_spike_pct:g} %'
            decision = dict(named, expected_pct=pred, level=sig['level'], filters=sig['filters'],
                            atr28_pct=round(sig['atr28_pct'] * 100, 3), spike_pct=round(sig['spike_pct'], 3), spike_ok=spiky)
            not_opened = lambda account: {'already open': 'сделка по монете уже открыта', 'max positions': 'нет свободного места',
                                          'coin pause after a close': 'пауза монеты после сделки'}.get(
                self.paper.can_open(account, sym, s.contra_stop_pct, now) or '', 'бумага не открыла')
            if why is None:
                p = self.paper.open('K', sym, side, q['bid'], q['ask'], s.contra_stop_pct, now, dict(decision))
                if p:
                    taken = True
                    opened.append(dict(account='K', symbol=sym, side=side, stop_pct=p['stop_pct'], expected_pct=pred))
                else:
                    why = not_opened('K')
                if spiky and 'K2' in self.paper.accounts:
                    p2 = self.paper.open('K2', sym, side, q['bid'], q['ask'], s.contra_stop_pct, now, dict(decision, variant='spike'))
                    if p2:
                        taken2 = True
                        opened.append(dict(account='K2', symbol=sym, side=side, stop_pct=p2['stop_pct'], expected_pct=pred))
                    else:
                        why2 = not_opened('K2')
                variant = getattr(getattr(self.real, 'limits', None), 'entry_variant', 'base')
                if self.real.armed and (variant != 'spike' or spiky):
                    real_wanted.append((pred if pred is not None else 0.0, sym, side, s.contra_stop_pct, dict(decision, variant=variant)))
            live.note(sig, taken, why, pred, taken2, why2)
            table.append(dict(symbol=sym, side=side, stop_pct=s.contra_stop_pct, expected_pct=None if pred is None else round(pred, 3),
                              taken=taken, why=why, taken2=taken2, why2=why2, spike_pct=round(sig['spike_pct'], 3), **sig['filters']))
        for value, sym, side, stop_pct, decision in sorted(real_wanted, key=lambda r: -r[0]):
            if not self.real.armed or self.real.free_slots() <= 0:
                break
            try:
                if await self.real.enter(sym, side, stop_pct, decision):
                    opened.append(dict(account='REAL', symbol=sym, side=side, stop_pct=stop_pct, expected_pct=value))
            except Exception as exc:
                self.real.error(exc)
                break
        # the filter ladder, once an hour, by the entries of K in the window (open and closed)
        window = now - s.contra_ladder_window_h * 3600
        entries = sum(1 for t in self.store.trades('K', limit=500) if t['opened'] >= window) + \
            sum(1 for p in self.paper.positions.get('K', {}).values() if p['opened'] >= window)
        live.ladder_tick(now, entries)
        timing['end_s'] = lap()
        self.last_round = dict(t=boundary, candidates=table, opened=opened, coins=len(coins), signals=len(signals),
                               late_candles=late_n, note=None, level=live.level_name())
        if signals or boundary % 300 == 0:
            self.round_log(dict(boundary=boundary, coins=len(coins), signals=len(signals), opened=len(opened),
                                real=sum(1 for o in opened if o['account'] == 'REAL'), level=live.level_name(),
                                late_candles=late_n, seconds=round(time.time() - started, 1), timing=timing))

    async def exits_contra(self, boundary=None):
        """Every minute: a trade of the rule is closed at market at minute Settings.contra_hold_min (reason TIME_60), paper
        and real alike; before that only the hard stop (paper: quotes and candle wicks, real: the exchange stop)."""
        s, now = self.settings, self.feed.now()
        limit = s.contra_hold_min
        books = list(self.paper.positions.items()) + [('REAL', self.real.state['positions'])]
        age_of = lambda p: round(((boundary or now) - ((p.get('decision') or {}).get('t') or p['opened'])) / 60)
        due = [(a, sym, p) for a, book in books for sym, p in list(book.items()) if not p.get('closing') and age_of(p) >= limit]
        stale = sorted({sym for _, sym, _ in due if not (q := self.feed.quotes.get(sym)) or now - q['t'] > 10})
        if stale:
            try:
                await self.feed.rest_quotes(stale)
                self.errors.pop('quotes', None)
            except Exception as exc:
                self.errors['quotes'] = type(exc).__name__ + ': ' + str(exc)[:160]
        now = self.feed.now()
        decisions = []
        for account, sym, p in due:
            q = self.feed.quotes.get(sym)
            if not q or now - q['t'] > 10:
                continue
            reason = f'TIME_{limit}'
            decisions.append(dict(account=account, symbol=sym, minute=age_of(p), action='CLOSE', reason=reason))
            if account == 'REAL':
                try:
                    await self.real.ai_close(sym, reason)
                except Exception as exc:
                    self.real.error(exc)
            elif sym in self.paper.positions.get(account, {}):
                trade = self.paper.close(account, sym, q['bid'] if p['side'] == 'LONG' else q['ask'], reason, now)
                self.store.event('CLOSE', trade)
        self.last_exit = dict(t=now, decisions=decisions, note=None)

    async def exits_scalp(self, boundary=None):
        """«Скальп 15» exit (owner 28.10): every minute the exit AI's prediction of holding to the end minus closing now
        (after fees, with its penalties); below 0 -> closed at market, owner 29.10: not before minute
        scalp.EXIT_MIN_CLOSE_MIN (the prediction is still shown from minute 1). Owner 31.10: closed at market at minute Settings.scalp_time_limit_min
        (240) at the latest, reason TIME_240. Owner 31.10: a spike in our favour closes it too (spike_close, reason SPIKE). No
        trailing, no break-even; the hard stop (paper / exchange) stays as protection."""
        m, now = self.model or dict(exit=None), self.feed.now()       # owner 3.11: no model while «1 к 3» is conserved
        self.mark_exit(dict(goal='scalp' if m['exit'] is not None else 'TIME', version=m.get('version')))
        books = list(self.paper.positions.items()) + [('REAL', self.real.state['positions'])]
        # 28.10: right after a restart a coin's history may not be loaded yet (KeyError 'QUSDT' stopped the whole exit
        # round): such a trade waits for its ring, the 60-minute close and the stop still apply
        held = sorted({sym for _, book in books for sym, p in book.items()
                       if (p.get('decision') or {}).get('target') == scalp.TARGET and not p.get('closing')} & set(self.rings))
        loop = asyncio.get_running_loop()
        rows = dict(zip(held, await asyncio.gather(*(loop.run_in_executor(self.pool, self.market_row, s) for s in held))))
        decisions, cost = [], self.settings.round_trip_cost()
        for account, book in books:
            for sym, p in list(book.items()):
                d0 = p.get('decision') or {}
                if d0.get('target') != scalp.TARGET or p.get('closing') or p.get('pending'):
                    continue
                q = self.feed.quotes.get(sym)
                if not q or now - q['t'] > 10:
                    continue
                if account != 'REAL' and self.paper.old_rules(account, p):   # owner 1.11: fresh start, old trades closed
                    trade = self.paper.close(account, sym, q['bid'] if p['side'] == 'LONG' else q['ask'], 'PLAN_RESET', now)
                    self.store.event('CLOSE', trade)
                    continue
                # owner 3.11 «Шпильки»: its timer counts from the fill of the limit, not from the order
                age = round(((boundary or now) - (p['opened'] if d0.get('strategy') in ('wick', 'ladder', 'majors', 'urovni_st_dv', treug.STRATEGY, kanal.STRATEGY, stakan3.STRATEGY, podzhatie.STRATEGY, lozhnyj.STRATEGY) + urovni.STRATEGIES else d0.get('t') or p['opened'])) / 60)
                d = 1 if p['side'] == 'LONG' else -1
                base = (p.get('fair_entry') or p['entry']) if account != 'REAL' else p['entry']
                mid = (q['bid'] + q['ask']) / 2
                hold, reason = None, None
                # rule trades: only their stop, their take and their timer. owner 5.11 20:10 PC: «Шорт пампа» / «Шорт буря»
                # (and the old «Нож») are removed; owner 5.11 20:45 PC (card «Закрыть по рынку»): a trade of theirs still
                # open (real; paper H / T are dropped at the start) is closed at market at the first exit check (REMOVED).
                # owner 6.11 03:57 PC: «Шорт дисконт→премиум» (D) removed too; a real trade of it still open finishes on
                # the stop and the 720-minute timer it was opened with (paper D is dropped at the start)
                # owner 10.11 23:30 PC: «Лесенка Шпилек», «Шорт при открытии спота», «Шпильки на крупных монетах», «Шорт
                # над EMA100 4ч» and «X+» removed too; a real trade of theirs still open is closed at market (REMOVED)
                ruled = d0.get('strategy') in ('pump', 'knife', 'wick', 'storm', 'cascade', 'premium', 'ladder', 'spotopen', 'majors', 'fundshort', 'urovni',
                                             'urovni_st', 'emashort', 'urovni_dv', 'urovni_st_dv', 'urovni_wz', 'urovni_sr',
                                             'stakan', 'stakan_fade', treug.STRATEGY, kanal.STRATEGY, stakan3.STRATEGY, podzhatie.STRATEGY, lozhnyj.STRATEGY, ns29.STRATEGY)
                spike = self.spike_close(p, age, mid, base, d) if not ruled else False
                deep = self.min5_rule(account, p, q, age) if not ruled else None
                limit = ({'pump': 480, 'storm': 480,
                          'wick': self.settings.wick_hold_min, 'cascade': self.settings.cascade_hold_min,
                          'premium': 720,
                          'fundshort': self.settings.funding_hold_min,
                          'urovni': self.settings.urovni_hold_min,
                          'urovni_st': self.settings.urovni_hold_min,
                          'urovni_dv': self.settings.urovni_hold_min,       # owner 8.11 «V+»
                          'urovni_wz': self.settings.urovni_hold_min,       # owner 8.11 «V широкие зоны»
                          'urovni_sr': self.settings.urovni_hold_min,       # owner 8.11 «после роста»
                          'stakan': self.settings.stakan_hold_min,          # owner 8.11 «Лесенка по стакану»
                          'stakan_fade': self.settings.fade_hold_min,
                          'treug': self.settings.treug_hold_min,            # owner 20.11 «Треугольник v61»: 3 days
                          'kanal': self.settings.kanal_hold_min,            # owner 21.11 «Канал: модель 20 %»: 3 days
                          'stakan3': stakan3.HOLD_MIN,                      # owner 22.11 «Стакан v3»: 24 h, paper and real
                          podzhatie.STRATEGY: podzhatie.HOLD_MIN,           # owner 25.11 «Поджатие»: 24 h (paper only)
                          lozhnyj.STRATEGY: lozhnyj.HOLD_MIN,               # owner 25.11 «Ложный перелом»: 72 h from the fill
                          ns29.STRATEGY: ns29.HOLD_MIN,                     # owner 27.11 «Нейросеть НС-29»: 48 h, paper and real
                          'emashort': self.settings.ema_hold_min}.get(d0.get('strategy'), 240)   # owner 7.11: no timer (30 days)
                         if ruled else self.settings.scalp_time_limit_min)
                if ruled and d0.get('hold_min'):         # owner 4.11: the timer the trade was opened with
                    limit = int(d0['hold_min'])
                if d0.get('strategy') in (treug.STRATEGY, kanal.STRATEGY) and account == 'REAL':
                    limit = None                         # owner 21.11 real «Канал»: only the trailing take, the owner exits himself
                if d0.get('strategy') == treug.STRATEGY and account == 'REAL':
                    limit = None                         # owner 19.11: real «Треугольник» — only the take, the owner exits himself
                if account == 'REAL' and d0.get('adopted') and d0.get('owner_stop'):
                    limit = None                         # owner 19.11 05:48 PC: a position opened by hand — no timer either
                # owner 4.11 ~11:56 PC: once, at minute check_min, a trade still against us is closed (paper and
                # real alike; a trade seen first more than 5 minutes late, e.g. after a restart, is not checked any more)
                check = int(d0.get('check_min') or 0)
                checked = False
                if check and age >= check and not p.get('checked'):
                    p['checked'] = True
                    checked = age < check + 5 and d * (mid / base - 1) < 0
                if d0.get('strategy') in ('pump', 'storm', 'knife', 'ladder', 'spotopen', 'majors', 'urovni_st_dv'):   # 11.11: E is back
                    reason = 'REMOVED'
                elif limit and age >= limit:             # owner 31.10: whatever the exit AI says, paper and real alike
                    reason = f'TIME_{limit}'
                elif checked:
                    reason = f'CHECK_{check}'
                elif deep:                               # owner 1.11: deep against us at minute 5
                    reason = 'MIN5'
                elif d0.get('strategy') == stakan3.STRATEGY:    # owner 22.11 «Стакан v3»: the ladder (minute_stakan3 / real), 24 h
                    pass
                elif d0.get('strategy') == kanal.STRATEGY:      # owner 21.11 «Канал»: stop / take / 3 days (real: trailing take)
                    pass
                elif d0.get('strategy') == treug.STRATEGY:      # owner 20.11 «Треугольник v61»: stop / take / 3 days; trailing in treug_15
                    pass
                elif d0.get('strategy') in urovni.STRATEGIES:   # owner 6.11 «Уровни v5т» (+ стакан; 8.11 V+ / X+): zone break / 8 h rule
                    reason = self.urovni_exit(account, sym, p, d, age, boundary, mid)
                elif ruled or not self.settings.scalp_exit_ai:    # owner 2.11 «1 к 3» / rules: only the stop, the take and the time limit
                    pass
                elif m['exit'] is None and age >= 60:    # no exit AI yet
                    reason = 'TIME_60'
                elif m['exit'] is not None and age >= 1 and rows.get(sym) is not None:
                    names, vec, _, _ = rows[sym]
                    rel = lambda price: (d * (price / base - 1) - cost) * 100
                    state = [rel(mid), age, max(rel(p['best']), rel(mid)), min(rel(p['worst']), rel(mid)),
                             float(d0.get('expected_pct') or 0), d, p['stop_pct'], (d * (mid / base - 1) + p['stop_pct'] / 100) * 100]
                    px = (m.get('prev') or {}).get('exit') if account.startswith('PX') else None    # owner 30.10: rollback
                    out = scalp.exit_predict(px['exit'] if px else m['exit'], px['names'] if px else m['meta']['exit_names'],
                                             names, vec, np.array(state, np.float32))
                    if out is not None:
                        hold = float(out[0])
                        p['exit_ai_pct'] = round(hold, 3)
                        asked = age <= 60 or age % scalp.EXIT_STEP_MIN == 0      # the minutes it learned
                        reason = 'AI_EXIT' if hold < 0 and age >= scalp.EXIT_MIN_CLOSE_MIN and asked else None
                        pg = (m.get('prev') or {}).get('exit_gate') if account.startswith('PG') else None   # owner 30.10 (2.7)
                        gate = pg['model_'] if pg else m.get('exit_gate')
                        if not self.settings.scalp_exit_eval:    # owner 1.11: exit evaluator off, even in an older model
                            gate = None
                        if reason and gate is not None:      # owner 30.10: paper and real alike
                            score = scalp.exit_gate_score(gate, names, vec, state, [hold])
                            if score is not None:
                                p['exit_eval_pct'] = round(float(score[0]), 3)
                                reason = None if score[0] > 0 else reason
                reason = reason or ('SPIKE' if spike else None)
                decisions.append(dict(account=account, symbol=sym, minute=age, hold_value_pct=None if hold is None else round(hold, 3),
                                      action='CLOSE' if reason else 'HOLD', reason=reason))
                if account == 'REAL':       # owner 29.10: every check of a real trade is kept with the trade
                    self.real.exit_seen(sym, age, hold, q['bid'], q['ask'], reason or 'HOLD')
                if not reason:
                    continue
                if account == 'REAL':
                    try:
                        await self.real.ai_close(sym, reason)
                    except Exception as exc:
                        self.real.error(exc)
                else:
                    trade = self.paper.close(account, sym, q['bid'] if d == 1 else q['ask'], reason, now)
                    self.store.event('CLOSE', trade)
        self.last_exit = dict(t=now, decisions=decisions, note=None if m['exit'] is not None else
                              'ИИ выхода ещё не обучен: закрытие по стопу или через 60 минут')

    def urovni_exit(self, account, sym, p, d, age, boundary, mid):
        """Owner 6.11 «Уровни v5т», on the 5-minute closes (like its check): the close beyond the far edge of the zone by
        1 ATR (at most 5 % from the entry) -> ZONE_BREAK at market; 8 h after the fill once: in plus by more than 0.15 % ->
        break-even (a later 5-minute close at +0.15 % or less -> BE_8H at market), else the take moves to the entry +0.05 %
        (a resting limit; real re-places its take order on the next quote, reason ZERO_8H). Paper and real alike."""
        if not boundary or boundary % 300:
            return None
        dec, close = p.get('decision') or {}, mid
        ring = self.rings.get(sym)
        if ring is not None and ring.n and ring.last == boundary - MINUTE:
            c = float(ring.x[ring.n - 1, C['close']])
            close = c if math.isfinite(c) else mid
        entry = float(p['entry'])
        if dec.get('zlo') and dec.get('atr'):
            far = float(dec['zlo'] if d == 1 else dec['zhi'])
            if d * (close - urovni.break_price(d, far, float(dec['atr']), entry)) < 0:
                return 'ZONE_BREAK'
        fav = d * (close / entry - 1)
        if p.get('u_be') and fav <= 0.0015:
            return 'BE_8H'
        if age >= self.settings.urovni_be_after_min and not p.get('u_be') and not p.get('u_zero'):
            if fav > 0.0015:
                p['u_be'] = True
            else:
                p.update(take_pct=0.05, u_zero=True)
            if account == 'REAL':
                self.real.save()
            else:
                self.paper.save()
            self.store.event('UROVNI_8H', dict(account=account, symbol=sym, fav_pct=round(fav * 100, 3), mode='be' if p.get('u_be') else 'zero'))
        return None

    async def exits(self, boundary=None):
        self.load_model()
        if self.settings.contra():
            return await self.exits_contra(boundary)
        if self.settings.scalp() and (self.model or self.settings.ai_off()):
            return await self.exits_scalp(boundary)
        if not self.model or self.model['exit'] is None:
            self.mark_exit(self.model and dict(goal='RULE', version=self.model.get('version')))
            self.last_exit = dict(t=self.feed.now(), decisions=[], note='выход по стопу и безубытку (ИИ выхода не лучше правила)')
            return
        self.mark_exit(dict(goal=self.model.get('exit_goal'), version=self.model.get('version')))
        symbols = sorted((self.paper.open_symbols() | set(self.real.state['positions'])) & set(self.rings))
        loop = asyncio.get_running_loop()
        rows = await asyncio.gather(*(loop.run_in_executor(self.pool, self.market_row, s) for s in symbols))
        decisions = []
        now = self.feed.now()
        threshold = self.model['exit_threshold']
        for sym, r in zip(symbols, rows):
            if r is None:
                continue
            names, vec, _, _ = r
            cols = None if self.model.get('exit_trail') else \
                train.columns(names + train.STATE, self.model['meta'].get('exit_names') or [])
            if cols is None and not self.model.get('exit_trail'):
                continue
            q = self.feed.quotes.get(sym)
            if not q or now - q['t'] > 10:
                continue
            books = list(self.paper.positions.items()) + [('REAL', self.real.state['positions'])]
            for account, book in books:
                p = book.get(sym)
                if not p or p.get('closing'):
                    continue
                price = q['bid'] if p['side'] == 'LONG' else q['ask']
                state = self.position_state(p, (q['bid'] + q['ask']) / 2)
                trail = self.model.get('exit_trail')
                if trail:
                    hold, dist = self.trail_decision(self.model, names, vec, state)
                    if hold is None:
                        continue
                else:
                    x = np.concatenate([vec, np.array(state, dtype=np.float32)])[None, cols]
                    hold, dist = float(self.model['exit'].predict(x)[0]), None
                p['exit_ai_pct'] = round(hold, 3)
                # checked like in training (labels.checkpoint_minutes): every minute for the first EXIT_FAST minutes
                # after the entry, then every EXIT_STEP minutes (entries are on 5m boundaries). Counted from the
                # round's boundary: the trade opens 5-25 s after it (the round takes that long), so until 27.10
                # "now - opened >= 300" failed at minute 5 and the first check was at minute 10.
                start = (p.get('decision') or {}).get('t') or p['opened']
                age = round(((boundary or now) - start) / 60)
                due = age >= 1 and labels.is_checkpoint(age, train.EXIT_STEP, train.EXIT_FAST)
                close = due and hold < -threshold
                if trail and due and not close and dist:
                    p['trail'], p['trail_goal'] = dist, trail.get('goal')     # the AI's distance until its next check
                moved = None
                if trail and not close:     # every minute: the stop follows the best price (only tighter)
                    base = (p.get('fair_entry') or p['entry']) if account != 'REAL' else p['entry']
                    moved = self.trail_level(p, base, trail.get('after_profit'))
                decisions.append(dict(account=account, symbol=sym, hold_value_pct=round(hold, 3),
                                      action='CLOSE' if close else 'TRAIL' if moved else 'HOLD',
                                      trail_pct=round(100 * p['trail'], 3) if trail and p.get('trail') else None))
                if moved and account == 'REAL':
                    try:
                        await self.real.trail(sym, moved)
                    except Exception as exc:
                        self.real.error(exc)
                elif moved:
                    p['stop'], p['trailed'] = moved, True
                    self.paper.save()
                if close and account == 'REAL':
                    try:
                        await self.real.ai_close(sym)
                    except Exception as exc:
                        self.real.error(exc)
                elif close:
                    trade = self.paper.close(account, sym, price, 'AI_EXIT', now)
                    self.store.event('CLOSE', trade)
        self.last_exit = dict(t=now, decisions=decisions, note=None)

    # ------------------------------------------------------------------ schedule
    async def clockwork(self):
        """Exit AI every minute, entry round every 5 minutes, a few seconds after the minute closes."""
        while True:
            now = self.feed.now()
            nxt = (int(now) // MINUTE + 1) * MINUTE
            await asyncio.sleep(max(0.5, nxt + 4 - now))
            boundary = nxt
            try:
                await self.exits(boundary)
                self.errors.pop('exit', None)      # 28.10: a passing round clears an old error (it hung on after a restart)
            except Exception as exc:
                self.errors['exit'] = type(exc).__name__ + ': ' + str(exc)[:160]
            every = MINUTE if self.settings.contra() else \
                self.settings.scalp_decision_every_s if self.settings.scalp() else self.settings.decision_every_s
            if boundary % every == 0 and not self.settings.ai_off():     # owner 3.11: «1 к 3» conserved, no AI entries
                try:
                    await self.decide(boundary)
                    self.errors.pop('decide', None)
                except Exception as exc:
                    self.errors['decide'] = type(exc).__name__ + ': ' + str(exc)[:160]

    def resume_schedule(self):
        """Owner 29.10 (CPU): a restart keeps the training schedule. The last training's start (its report) counts as
        last_start, so a restart no longer starts a training at once (00:04 and 00:19 PC each added one beside the
        schedule); without a report (never trained) the first one starts as before."""
        try:
            report = contra.last_report() if self.settings.contra() else scalp.last_report() if self.settings.scalp() else (
                json.loads(train.REPORT.read_text(encoding='utf8')) if train.REPORT.exists() else None)
        except (OSError, ValueError):
            report = None
        if isinstance(report, dict) and isinstance(report.get('started'), (int, float)):
            self.training['last_start'] = min(float(report['started']), time.time())
            self.training['last_report'] = report

    async def trainer_loop(self):
        while True:
            try:
                running = self.trainer is not None and self.trainer.poll() is None
                # refused because another training held the lock (e.g. one left over from a restart): not a start,
                # try again in 10 minutes instead of the next hour / 6 h (27.10)
                if self.trainer is not None and self.trainer.poll() == train.BUSY:
                    long = self.training.get('kind') == 'long'
                    wait = 6 * 3600 if long else self.train_every()
                    self.training['long_last_start' if long else 'last_start'] = time.time() - wait + 600
                    self.trainer = None
                # owner 27.10: a training started by hand (or left from before a restart) holds train.lock too: show it as
                # running and do not start another one beside it
                outside = not running and train.lock_holder_alive()
                if outside and not self.training.get('outside'):
                    self.training['kind'] = self.train_kind()
                self.training['outside'] = outside
                running = running or outside
                self.training['running'] = running
                # owner 28.10: «Скальп 15» trains every scalp_train_every_s (owner 29.10 21:37 PC: 1 h), not more often when nothing
                # traded; owner 30.10 22:01 PC: also after a training where a version kept its model (no 30-minute retry,
                # an older report's next_every_s 1800 is ignored)
                every = self.train_every()
                due = not self.training['last_start'] or time.time() - self.training['last_start'] >= every
                self.training['requested'] = TRAIN_NOW.exists()     # owner 2.11: «Обучить сейчас» asked, not started yet
                due = due or self.training['requested']
                # long variants (60 ... 360 days): every settings.long_every_s (12 h), and as soon as another 30 days of history are loaded
                # for 90 % of the coins (one attempt per 6 h at most)
                last_long = train.long_report()
                ready = self.deep.get('days_ready', 0)
                self.training['long_off'] = not self.settings.long_training
                long_due = (self.settings.long_training and not self.settings.scalp() and not self.settings.contra() and ready >= 60 and time.time() - self.training.get('long_last_start', 0) >= 6 * 3600
                            and (time.time() - last_long.get('started', 0) >= self.settings.long_every_s
                                 or ready // 30 > last_long.get('depth', 0) // 30))
                self.training['paused'] = PAUSE.exists()
                try:
                    self.training['train_paused_since'] = TRAIN_PAUSE.stat().st_mtime
                except OSError:
                    self.training['train_paused_since'] = None
                self.training['train_paused'] = self.training['train_paused_since'] is not None
                # owner 1.11 (plan «путь к $1500», stage 3): the yearly training runs once when asked (the file
                # scalp_year.REQUEST), before the hourly one; it holds train.lock, so the hourly training waits for it
                year_due = self.settings.scalp() and scalp_year.REQUEST.exists() and self.deep.get('state') == 'READY'
                # owner 1.11 20:13 PC: the year model to work (all models new), once when asked (scalp_year.LIVE_REQUEST)
                live_due = (self.settings.scalp() and not year_due and scalp_year.LIVE_REQUEST.exists()
                            and self.deep.get('state') == 'READY')
                self.training['ai_off'] = self.settings.ai_off()      # owner 3.11: «1 к 3» conserved, nothing to train
                if self.training['ai_off'] != AI_OFF.exists():
                    AI_OFF.write_text('«1 к 3» законсервирован', encoding='utf8') if self.training['ai_off'] else AI_OFF.unlink(missing_ok=True)
                if not running and not self.training['ai_off'] and not self.training['paused'] and not self.training['train_paused'] and (due or long_due or year_due or live_due) and self.backfill['state'] == 'READY':
                    self.flush()
                    log = open(HOME / 'train.log', 'a', encoding='utf8')
                    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
                    args = [sys.executable, '-m', 'backend.vivaly.contra'] if self.settings.contra() else \
                        [sys.executable, '-m', 'backend.vivaly.train'] + (['--year'] if year_due else ['--year-live'] if live_due else ['--long', str(ready)] if long_due else [])
                    if year_due:          # the request file goes when the run has the lock (scalp_year.run)
                        self.store.event('YEAR_TRAIN', dict(started=time.time()))
                    if live_due:
                        self.store.event('YEAR_LIVE', dict(started=time.time()))
                    try:
                        self.trainer = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=log, creationflags=flags,
                                                        env=procs.without_blas_limit())
                    finally:
                        log.close()     # 30.10: the trainer has its own copy; this one stayed open, one per training
                    if not year_due:      # the year model's start is a training too: the next hourly one an hour later
                        self.training['long_last_start' if long_due else 'last_start'] = time.time()
                    if not (year_due or live_due or long_due):
                        TRAIN_NOW.unlink(missing_ok=True)       # owner 2.11: the asked training is this one
                        self.training['requested'] = False
                    self.training['kind'] = 'year' if year_due else 'long' if long_due else self.train_kind()
                if train.LONG_REPORT.exists():
                    self.training['long_report'] = json.loads(train.LONG_REPORT.read_text(encoding='utf8'))
                if self.settings.contra():
                    self.training['last_report'] = contra.last_report()
                elif self.settings.scalp():
                    self.training['last_report'] = scalp.last_report()
                elif train.REPORT.exists():
                    self.training['last_report'] = json.loads(train.REPORT.read_text(encoding='utf8'))
            except Exception as exc:
                self.errors['train'] = type(exc).__name__ + ': ' + str(exc)[:160]
            await asyncio.sleep(30)

    def train_every(self):
        s = self.settings
        return s.contra_train_every_s if s.contra() else s.scalp_train_every_s if s.scalp() else s.train_every_s

    def train_kind(self):
        return 'contra' if self.settings.contra() else 'scalp' if self.settings.scalp() else 'hourly'

    def pause_training(self, on):
        """Owner 30.10: «Пауза обучения» in the panel. On: no new training starts and the one the bot started is stopped
        (with its worker processes), its half-done run leaves the working models as they are; trading goes on. Off: the
        next training starts as soon as it is due (at once when the hour has passed)."""
        stopped = False
        if on:
            TRAIN_PAUSE.write_text(time.strftime('%Y-%m-%d %H:%M:%S'), encoding='utf8')
            trainer = self.trainer
            if trainer is not None and trainer.poll() is None:
                stopped = True
                if os.name == 'nt':           # the training has its own process pool: stop the whole tree
                    subprocess.run(['taskkill', '/F', '/T', '/PID', str(trainer.pid)], capture_output=True,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                else:
                    trainer.kill()
                try:
                    trainer.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                self.trainer = None
                train.PROGRESS.unlink(missing_ok=True)
                train.LOCK.unlink(missing_ok=True)
                self.training['running'] = False
                self.store.event('TRAIN_STOPPED', dict(reason='пауза обучения'))
        else:
            TRAIN_PAUSE.unlink(missing_ok=True)
        self.training['train_paused'] = on
        self.training['train_paused_since'] = time.time() if on else None
        return dict(train_paused=on, stopped=stopped, outside=bool(self.training.get('outside')))

    def train_now(self):
        """Owner 2.11 (01:18 PC): «Обучить сейчас» in the panel: the hourly training starts within half a minute (the flag
        TRAIN_NOW, read by trainer_loop) instead of waiting for its hour; one already running or the training pause is
        left as it is. Returns what the page shows."""
        if self.settings.ai_off():
            return dict(requested=False, running=False, note='ИИ входа законсервирован: обучать нечего')
        if self.training.get('running'):
            return dict(requested=False, running=True, note='обучение уже идёт')
        if self.training.get('train_paused') or self.training.get('paused'):
            return dict(requested=False, paused=True, note='обучение на паузе: сначала снимите паузу')
        TRAIN_NOW.write_text(time.strftime('%Y-%m-%d %H:%M:%S'), encoding='utf8')
        self.training['requested'] = True
        self.store.event('TRAIN_REQUESTED', dict(at=time.time()))
        return dict(requested=True, running=False, note='обучение начнётся в течение минуты')

    async def universe_loop(self):
        reuse = True
        while True:
            try:
                await self.feed.clock()
                await self.refresh_universe(reuse)
            except Exception as exc:
                self.errors['universe'] = type(exc).__name__ + ': ' + str(exc)[:160]
                await asyncio.sleep(60)
                continue
            reuse = False
            # the new day's list a few minutes after 00:00 UTC, when the 1d klines of yesterday are closed (until 27.10
            # 24 h after the start, so after a restart in the day the new list came only the next afternoon)
            now = self.feed.now()
            await asyncio.sleep((int(now) // 86400 + 1) * 86400 + 180 - now)

    async def status_loop(self):
        while True:
            try:
                (HOME / 'status.tmp').write_text(json.dumps(self.status(), ensure_ascii=False, default=float), encoding='utf8')
                (HOME / 'status.tmp').replace(HOME / 'status.json')
            except Exception as exc:
                self.errors['status'] = str(exc)[:160]
            await asyncio.sleep(30)

    async def run(self):
        if self.settings.feature_processes and not self.settings.contra():    # owner 1.11: the rule needs no feature processes
            try:
                self.start_feature_processes()
            except Exception as exc:                  # the entry round falls back to threads (market_rows)
                self.errors['features'] = 'процессы признаков: ' + type(exc).__name__ + ': ' + str(exc)[:120]
        tasks = [self.universe_loop(), self.fill_history(), self.clockwork(), self.trainer_loop(), self.flusher(),
                 self.status_loop(), self.real.loop(), self.gap_repair()]
        if self.fundshort is not None:
            tasks.append(self.fundshort_loop())
        if self.kanal is not None:
            tasks.append(self.kanal_loop())
        if self.stakan3 is not None:
            tasks.append(self.stakan3_loop())
        if self.lozhnyj is not None:
            tasks.append(self.lozhnyj_loop())
        if self.ns29 is not None:
            tasks.append(self.ns29_loop())
        if self.wide is not None:
            tasks.append(self.wide.loop())
        if self.stakan is not None or self.fade is not None:      # owner 10.11: the deep book rows feed both rules
            tasks.append(self.stakan_loop())
        await asyncio.gather(*tasks)

    # ------------------------------------------------------------------ status
    def status(self):
        now = self.feed.now()
        accounts = {}
        for name, acc in self.paper.accounts.items():
            # owner 27.10: «Сегодня» from midnight of the PC clock (was UTC midnight = 02:00 PC)
            lt = time.localtime(now)
            day = int(now) - (lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)
            since = self.paper.since(name)      # owner 1.11: the plan's fresh start of the account (None: all its history)
            accounts[name] = dict(settings=acc.model_dump(), all=self.store.summary(name, opened_since=since),
                                  today=self.store.summary(name, day, opened_since=since),
                                  positions=list(self.paper.positions[name].values()),
                                  unrealized=sum(p.get('unrealized', 0) for p in self.paper.positions[name].values()),
                                  since=since, start=self.paper.start(name) or acc.margin, fixed=self.paper.fixed(name),
                                  deposit=self.paper.deposit(name) if since and not self.paper.fixed(name) else None)
        m = self.model
        return dict(now=now, started=self.started, universe=len(self.universe), ready=len(self.ready),
                    backfill=self.backfill, deep=self.deep, ws=self.feed.ws_state, ws_messages=dict(self.feed.counts),
                    ws_errors=self.feed.last_error, ws_url=self.feed.ws_url, feed_errors=dict(self.feed.errors), errors=self.errors,
                    feed_health=dict(self.feed.health(self.universe), repaired=self.repaired),
                    model=dict(id=m['id'], exit_mode=m['meta'].get('exit_mode'), entry_variant=m['meta'].get('entry_variant'),
                               trained=m['meta'].get('trained'),
                               features=len(m['meta']['names']) if 'names' in m['meta'] else
                               max((len(v) for v in m['meta'].get('entries', {}).values()), default=0),
                               days=sorted(m['entries']) if 'entries' in m else None,
                               book_days=sorted(m.get('book') or {}),
                               exit_threshold=m.get('exit_threshold'), version=m.get('version'), recipe=m.get('recipe'),
                               target=m.get('target'), target_title=m.get('target_title'), exit_goal=m.get('exit_goal')) if m else None,
                    # owner 28.10: the running training's phase and step for the panel's progress bar
                    training=dict(self.training, progress=train.read_progress() if self.training.get('running') else None),
                    scalp=dict(now=self.scalp_now, history=self.scalp_history, exit_max_min=scalp.EXIT_MAX_MIN,
                               title=scalp.TITLE, pick=self.scalp_pick, days=list(self.settings.scalp_days),
                               launch=self.store.get('scalp_launch')) if self.settings.scalp() else None,
                    contra=self.contra.status() if self.contra is not None else None,
                    wick=self.wick.status() if self.wick is not None else None,
                    fundshort=self.fundshort.status() if self.fundshort is not None else None,
                    urovni=self.urovni.status() if self.urovni is not None else None,
                    urovni_st=self.urovni_st.status() if self.urovni_st is not None else None,
                    urovni_dv=self.urovni_dv.status() if self.urovni_dv is not None else None,
                    urovni_wz=self.urovni_wz.status() if self.urovni_wz is not None else None,
                    urovni_sr=self.urovni_sr.status() if self.urovni_sr is not None else None,
                    emashort=self.emashort.status() if self.emashort is not None else None,
                    stakan=self.stakan.status() if self.stakan is not None else None,
                    stakan_fade=self.fade.status() if self.fade is not None else None,
                    treug=self.treug.status() if self.treug is not None else None,
                    kanal=self.kanal.status() if self.kanal is not None else None,
                    stakan3=self.stakan3.status() if self.stakan3 is not None else None,
                    podzhatie=self.podz.status() if self.podz is not None else None,
                    lozhnyj=self.lozhnyj.status() if self.lozhnyj is not None else None,
                    ns29=self.ns29.status() if self.ns29 is not None else None,
                    cascade=dict(self.cascade.status(), wide=self.wide.status() if self.wide is not None else None)
                    if self.cascade is not None else None,
                    accounts=accounts,
                    real=dict(connected=self.real.client is not None, armed=self.real.armed, note=self.real.note,
                              positions=len(self.real.state['positions']), settings=self.real.limits.model_dump()), last_round=self.last_round, last_exit=self.last_exit, limit_stats=self.misses.status(),
                    settings=self.settings.model_dump(), trades=[t for t in self.store.trades(limit=100, opened_since=max(
                        (self.paper.reinvest_since if self.settings.scalp() else None) or 0, cfg.CLEAN_SINCE) or None)
                            if t.get('account') in self.paper.accounts])   # owner 19.11: only the running accounts, clean panel
