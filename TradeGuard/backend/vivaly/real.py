"""Real trading of the new AI on Binance USDT-M (owner 25.10.2026: switch real to the new AI as soon as it is ready).

Owner's parameters: margin per trade (USDT), leverage, «активные боты» = how many positions at once (max 30 since owner 23.11; was 10; always
different coins). Default 10 USDT, 1x, 1. The AI never lowers leverage or margin: a trade whose AI stop is beyond
liquidation is skipped. Every position has a stop on the exchange from the first second (the AI stop); at +1R it is
moved to break-even (entry + both fees; not with «Скальп 15»). The exit AI may close earlier. After any trade the coin is
paused 15 min (owner 28.10; was 1 h after a loss).

Safety, as in the old real module (the old scanner's binance_live.py; its Binance client now lives in binance.py):
- the key lives in memory (optionally DPAPI-saved on this PC, keystore.py); it is never logged or returned;
- connecting never enables entries: only the owner's «Запустить» does;
- the API key and the account belong to the bot only (owner 29.10): a position on the account that the bot has no record
  of (opened by hand, or by the bot when its answer got lost) is taken over at the next sync («подхвачена»): booked
  with the exchange's entry price and opening time, an exchange stop by the «Скальп 15» rule, the exit AI closes it
  (from minute 5, at minute 60 at the latest, both counted from the exchange's opening); a bot position resized by hand
  is followed (new size and stop) instead of stopping entries. Foreign orders without a position still block «Запустить»;
- one-way and hedge position mode both work (hedge: orders carry positionSide instead of reduceOnly);
- every market order is written down (intent) before it is sent; an unknown result is resolved by its client ID, never resent;
- settings change only with entries stopped and no open position;
- margin mode is the owner's choice (isolated by default, or cross); the liquidation check stays the isolated one, which
  is the stricter of the two;
- «после стопа: остановить» (owner 26.10, off by default): a losing trade closed by the bot (exchange stop or exit AI;
  owner 27.10: the bot kept trading after a losing exit-AI close) or closed from outside switches new entries off until
  «Запустить»; a start that finds such a trade while syncing refuses, so the owner sees it instead of it being overridden;
- open trades are always managed (exchange stop, break-even, exit AI) whether entries are on or off; after a restart new
  entries come back on by themselves only if they were on when the scanner stopped (owner 27.10) and the start checks pass;
- no internet / Binance not answering (owner 27.10: everything must come back by itself after an outage): a saved key is
  connected again every minute until it works (also when the scanner starts while the internet is still down), and a
  network failure or Binance 5xx only PAUSES new entries; they come back on by themselves through the same start checks
  once a sync works again. A protection that fires meanwhile (a losing stop booked after the outage) still stops them.
"""
import asyncio
import time
import uuid
from decimal import Decimal
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .binance import Client, LiveError, quantize
from . import keystore
from . import config as cfg
from .config import HOME, Settings
from .paper import Store, laddered, stop_reason
from . import ladder


def day_start(now=None):
    """Midnight of the PC clock (owner 27.10: «Сегодня» from 00:00 PC, like the paper accounts; was UTC midnight)."""
    now = time.time() if now is None else now
    lt = time.localtime(now)
    return int(now) - (lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)


# owner 28.10: any close blocks the coin 15 min, a loss too (was 1 h after a loss since 27.10; he stops the bot himself)
PAUSE_AFTER_CLOSE_S = 0      # owner 1.11 16:40 PC: no pause after a trade at all, paper and real alike (was 900)
PAUSE_AFTER_LOSS_S = PAUSE_AFTER_CLOSE_S
TRAIL_MIN_MOVE = 0.0002       # real.trail: smaller stop moves (fraction of the entry price) wait for the next minute
ORDER_LOOKUP_WAITS = (0.3, 0.7, 2.0, None)   # resolve: pauses between GETs of a fresh order that Binance does not show yet
REJECT_PAUSE_S = 900
SETUP_TTL_S = 3600            # open(): margin mode + leverage confirmed for a coin are reused this long (owner 29.10: faster entry)
ADOPT_LOOKBACK_S = 24 * 3600  # adopt(): fills searched this far back for the opening of a position taken over
ADOPT_TARGET = 'scalp15'      # = scalp.TARGET: the exit AI manages trades of this goal (not imported: real.py stays light)
ADOPT_VERSION = 'подхвачена'
EXIT_LOG_MAX = 70             # exit_seen(): per-minute exit-AI decisions kept per trade (60 minutes at most)
FALLBACK_MMR = 0.025
FINAL = ('FILLED', 'CANCELED', 'EXPIRED', 'REJECTED', 'EXPIRED_IN_MATCH')
TEXT = {'BELOW_EXCHANGE_MINIMUM': 'объём меньше биржевого минимума', 'STOP_BEYOND_LIQUIDATION': 'стоп ИИ дальше ликвидации',
        'LEVERAGE_NOT_CONFIRMED': 'биржа не подтвердила плечо', 'NOT_ENOUGH_BALANCE': 'не хватает свободного баланса',
        'SYMBOL_UNAVAILABLE': 'монета не торгуется', 'COIN_PAUSED': 'пауза по монете: 15 мин после любой сделки',
        'EXCHANGE_NOTIONAL_LIMIT': 'объём выше биржевого предела для этого плеча',
        'ORDER_REJECTED': 'биржа отклонила ордер входа, монета пропущена на 15 мин',
        'LIMIT_WAITING': 'лимитный вход не выставлен: цена ушла',
        'COIN_BUSY': 'по монете уже стоит заявка бота',
        'TOO_LATE': 'опоздали к расчёту фандинга: ордер ушёл бы позже окна',
        'STRATEGY_NOT_ACTIVE': 'стратегия не допущена к реалу (законсервирована или не в списке реала)'}


def watch_every(every, waiting):
    """Owner 23.11 03:04 PC (up to 30 real trades at once): each waiting limit entry asks Binance about itself; with many
    waiting at once the pause grows so that all of them together stay ~160 order queries a minute (weight 1 each):
    up to 4 limits every 1.5 s as before, 30 limits every ~11 s each (was 1.5 s = 1200 a minute, near the IP limit)."""
    return min(15.0, every * max(1.0, waiting / 4.0))


def real_allowed(decision) -> bool:
    """Owner 19.11: may real open a trade for this decision? Only a strategy on config.REAL_ACTIVE and not conserved; a
    decision without a strategy name is refused too."""
    st = decision.get('strategy') if isinstance(decision, dict) else None
    return bool(st) and st in cfg.REAL_ACTIVE and st not in cfg.CONSERVED


class Skip(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


# strategies removed completely (owner 5.11, 6.11, 10.11): a saved choice falls back to «Авто», a tick is dropped, an open
# real trade of one of them is closed at market at the first exit check (engine.exits_scalp, REMOVED)
REMOVED = ('knife', 'pump', 'storm', 'premium', 'ladder', 'spotopen', 'majors', 'urovni_st_dv')   # owner 11.11: 'emashort' is back


class RealSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    margin_usdt: float = Field(10, gt=0, le=100000)
    leverage: int = Field(1, ge=1, le=125, strict=True)
    active_bots: int = Field(1, ge=1, le=30, strict=True)   # owner 23.11 03:04 PC: up to 30 (was 10)
    margin_mode: Literal['ISOLATED', 'CROSSED'] = 'ISOLATED'
    stop_after_stop: bool = Field(False, strict=True)
    # owner 1.11: which «Контр-пробой» variant real follows: 'base' = every signal (like paper K), 'spike' = only signals
    # with the run before the entry (like paper K2, Settings.contra_min_spike_pct)
    entry_variant: Literal['base', 'spike'] = 'base'
    # owner 3.11: which strategy real follows: 'scalp' = the entry AI («1 к 3»).
    # owner 5.11 20:10 PC: «Шорт пампа» ('pump', paper H) and «Шорт буря» ('storm', paper T) were removed completely; a saved
    # 'pump' / 'storm' (or the older 'knife', «Нож») becomes 'auto'.
    # owner 3.11: 'wick' = «Шпильки» (paper account W, wick.py)
    # owner 3.11 12:36 PC: 'auto' = real follows every strategy that runs (each signal of any rule, while slots are free);
    # new strategies join 'auto' by themselves (Engine.real_rules)
    # owner 4.11 00:43 PC: 'cascade' = «Каскадный лонг» (paper account L, cascade.py)
    # owner 6.11 03:57 PC: «Шорт дисконт→премиум» ('premium', paper D) was removed completely; a saved 'premium' becomes 'auto'
    # owner 10.11 23:30 PC: «Лесенка Шпилек» ('ladder', Y), «Шорт при открытии спота» ('spotopen', Z), «Шпильки на крупных
    # монетах» ('majors', M), «Шорт над EMA100 4ч» ('emashort', E) and «X+» ('urovni_st_dv', Q) were removed completely;
    # a saved choice of one of them becomes 'auto', a tick of one of them is dropped
    # owner 11.11 15:25 PC: 'emashort' = «Шорт над EMA100 4ч» (paper account E, ema_short.py) is back, real on its tick
    # owner 5.11: 'fundshort' = «Шорт после фандинга» (paper account G, funding_short.py)
    # owner 06.11 04:02 PC: 'some' = real follows only the strategies ticked in the panel (`strategies`), any number of them
    # owner 6.11 05:52 PC: 'urovni' = «Уровни v5т» (paper account V, urovni.py)
    # owner 6.11 16:35 PC: 'urovni_st' = «Уровни v5т + стакан» (paper account X, urovni.py BookFilter)
    # owner 8.11 00:23 PC: 'urovni_dv' = «V+» (paper U): + RSI divergence (urovni.DivFilter)
    # owner 8.11 15:11 PC: 'urovni_wz' = «V широкие зоны» (paper P): zones wider than 2.67 % (urovni.WideFilter)
    # owner 8.11 15:11 PC: 'urovni_sr' = «Шорт от уровня после роста» (paper J, urovni.py RostFilter)
    # owner 8.11 22:50 PC: 'stakan' = «Лесенка по стакану» (paper C, stakan.py)
    # owner 10.11 14:32 PC: 'stakan_fade' = «Возврат после съедания стены» (paper R, stakan_fade.py)
    # owner 19.11 03:13 PC: 'treug' = «Треугольник» (20.11: v61, paper T6, treug.py; v35 / p72 removed): real = the entry and the take only, the owner
    # sets the stop himself (only the emergency stop just before the liquidation)
    strategy: Literal['auto', 'some', 'scalp', 'wick', 'cascade', 'fundshort', 'urovni', 'urovni_st', 'urovni_dv',
                      'urovni_wz', 'urovni_sr', 'stakan', 'stakan_fade', 'emashort', 'treug', 'kanal', 'stakan3',
                      'ns29'] = 'scalp'
    # owner 27.11 02:14 PC: 'ns29' = «Нейросеть НС-29» (paper NS29, ns29.py): real = market entry, stop k x ATR(1h) <= 9 %
    # (never beyond the liquidation at the owner's leverage), take 2 stops as a resting limit, closed at market after 48 h
    # owner 22.11 17:43 PC: 'stakan3' = «Стакан v3: 104 монеты» (paper S3, stakan3.py): real = the limit, a ladder of post-only
    # reduce-only takes at the levels (equal parts), BE / pull-up / ½ at BE by plan, emergency stop 9 %, 24 h (s3_* below)
    # owner 21.11 15:14 PC: 'kanal' = «Канал: модель 20 %» (paper KN, kanal.py): real = the limit and the take as a trailing
    # stop on Binance (decision['trail_cb']), no stop of the strategy (only the emergency stop before the liquidation)
    strategies: list[str] = Field(default_factory=list, max_length=20)

    @field_validator('strategy', mode='before')
    @classmethod
    def _removed(cls, v):
        # owner 19.11: a saved choice of a conserved strategy (config.CONSERVED) becomes «Авто» like a removed one
        return 'auto' if v in REMOVED or v in cfg.CONSERVED else v

    @field_validator('strategies', mode='before')
    @classmethod
    def _names(cls, v):
        # names only (letters / digits / _), each once, in the order ticked; a removed strategy simply never runs
        out = []
        for x in v or []:
            x = str(x)[:20]
            if x.replace('_', '').isalnum() and x not in out and x not in REMOVED and x not in cfg.CONSERVED:
                out.append(x)
        return out


def s3(p):
    """Owner 22.11: a «Стакан v3» trade (its takes are the ladder of levels, stakan3.py)."""
    return (p.get('decision') or {}).get('strategy') == 'stakan3'


def by_client_id(p, cid):
    """Owner 23.11 18:47 PC: the reason of a close the bot did not send itself, from the client ID of the closing order.
    Its «Стакан v3» ladder takes (vv-s3…) = тейк; its exchange stop (vv-s-…, Binance sends the triggered stop with the same
    ID) = стоп / безубыток; a liquidation by Binance (autoclose-…) = ликвидация. Anything else (web_…, ios_…,
    android_… = the Binance site or app) stays for closed_by(): a profit far from the stop is «закрыта не ботом»."""
    if not cid:
        return None
    if cid.startswith('vv-s3'):
        return 'TAKE'
    if cid.startswith('vv-s-'):
        return stop_reason(p)
    if cid.startswith('autoclose'):
        return 'LIQUIDATION'
    return None


class Real:
    RETRY_NET_S = 60             # saved key not connected: no internet / Binance down -> try again in 1 min
    RETRY_OTHER_S = 600          # any other refusal (key, IP, permissions) -> in 10 min
    RETRY_LIMIT_S = 60           # owner 22.11: Binance -1003 / 429 / 418 (IP over its weight) -> in 1 min, or Binance's Retry-After

    def __init__(self, settings: Settings, path=None):
        self.settings = settings
        self.store = Store(path or HOME / 'real.sqlite')
        self.limits = RealSettings(**self.store.get('limits', {}))
        self.entry_days = self.store.get('entry_days', settings.scalp_real_entry_days)  # owner 30.10: 0 = every version
        if self.entry_days and self.entry_days not in settings.scalp_days:   # owner 1.11: a version that no longer exists
            self.entry_days = settings.scalp_real_entry_days if settings.scalp_real_entry_days in settings.scalp_days else 0
        self.state = self.store.get('state', {})
        for k in ('positions', 'intents', 'pauses'):
            self.state.setdefault(k, {})
        self.client = None
        self.armed = False
        self.lock = asyncio.Lock()
        self.note = 'Ключ не подключён'
        self.available = None
        self.exchange = {}
        self.exchange_time = 0.0
        self.brackets = {}
        self.last_sync = 0.0
        self.skipped = []
        self.be_tasks = {}
        self.watchers = {}             # owner 1.11 stage 1c: watch_limit tasks of waiting limit entries
        self.misses = None             # owner 1.11 stage 1c: limits.Misses, set by the engine
        self.max_leverage = {}         # owner 1.11: the coin's highest leverage from Binance's brackets (entry filter)
        self.brackets_read = 0.0
        self.hedge = False
        self.stops = 0               # how often a protection switched new entries off (see arm())
        self.link_down = None        # time the link to Binance failed while entries were on (see error())
        self.auto_connect = True     # the saved key is (re)connected by loop() until the owner disconnects it
        self.prepared = {}           # symbol -> (margin mode, leverage, maxNotionalValue, time) the exchange confirmed
        self.stop_hint = None        # engine: symbol -> stop % by the «Скальп 15» rule (2 x ATR15, 0.4..10 %) or None
        self.on_adopt = None         # engine: a position was taken over (its coin must be in the feed for the exit AI)
        self.adopt_target = ADOPT_TARGET   # engine sets contra.TARGET with «Контр-пробой» (owner 1.11)
        # owner 1.11: the old AI trades leave the pages; the tab counts from the first start with «Контр-пробой»
        self.since = self.store.get('contra_since') if settings.contra() else None
        if settings.contra() and self.since is None:
            self.since = time.time()
            self.store.set('contra_since', self.since)
        # owner 19.11: the real tab counts from the clean panel (config.CLEAN_SINCE); older trades stay in real.sqlite
        self.since = max(self.since or 0, cfg.CLEAN_SINCE) or None

    def pside(self, side):
        return side if self.hedge else 'BOTH'

    def save(self):
        self.store.set('state', self.state)

    def disarm(self, protective=False):
        """New entries off; also after a restart (the owner's «Запустить» is needed again).
        protective: a safety switched them off (a losing trade, a position changed by someone else), so a start that
        runs into it must refuse instead of turning entries on again (audit 27.10)."""
        self.armed = False
        if protective:
            self.stops += 1
        if self.store.get('entries_on'):
            self.store.set('entries_on', False)

    async def withdraw_limits(self, only=None, quiet=False):
        """Owner 1.11 stage 1c: waiting limit entries are cancelled now (what filled is booked and managed as a trade).
        only: just these intents (owner 5.11 «Шпильки + фильтр»); quiet: not counted as a missed limit (limits.Misses).
        Returns how many were withdrawn."""
        if not self.client:
            return 0
        n = 0
        for cid, it in list(self.state['intents'].items()):
            if cid not in self.state['intents']:   # 21.11: settled meanwhile (its watch_limit / reconcile): nothing to withdraw
                continue
            if it.get('limit') and (only is None or cid in only):
                it['expires'] = 0
                if quiet and self.misses is not None and self.misses.shadows.pop(cid, None) is not None:
                    self.misses.save()
                try:
                    await self.resolve(cid)
                    n += 1
                except LiveError as exc:
                    self.store.event('REAL_LIMIT_WATCH', dict(symbol=it['symbol'], error=str(exc)[:200]))
        return n

    async def withdraw_own(self, cids):
        """Owner 21.11 («реал сам выключается»): a strategy («Треугольник», «Канал») withdraws its own waiting limits under
        the lock, like every other change of the intents. Without it the limit's watch_limit (at its expiry, the same
        5-minute boundary) settled the order while this withdrawal waited for Binance, the second one hit a KeyError and
        Engine called real.error(): entries off (21.11 17:55:01 TRUMPUSDT, 21:30:01 PUMPUSDT)."""
        async with self.lock:
            cids = {c for c in cids if c in self.state['intents']}
            if not cids:
                return 0
            return await self.withdraw_limits(only=cids, quiet=True)

    async def withdraw_wick(self, cids):
        """Owner 5.11 «Шпильки + фильтр»: the «Шпильки» limit of a coin whose spot fell as deep is cancelled now."""
        async with self.lock:
            cids = [c for c in cids if c in self.state['intents']]
            if not cids:
                return 0
            for c in cids:
                self.store.event('REAL_LIMIT_SPOT_WITHDRAW', dict(symbol=self.state['intents'][c]['symbol'], cid=c))
            return await self.withdraw_limits(only=set(cids), quiet=True)

    def managed_note(self):
        n = len(self.state['positions'])
        how = '(стоп на бирже, лесенка защиты, ИИ выхода, предел времени)'
        return f'; открытая сделка ведётся до закрытия {how}' if n == 1 else \
            f'; открытые сделки ({n}) ведутся до закрытия {how}' if n else ''

    # ------------------------------------------------------------------ owner's controls
    def status(self):
        return dict(connected=self.client is not None, armed=self.armed, note=self.note, key_saved=keystore.saved(),
                    link_down=self.link_down,
                    position_mode='HEDGE' if self.hedge else 'ONE_WAY',
                    settings=self.limits.model_dump(), entry_days=self.entry_days, available_usdt=self.available, last_sync=self.last_sync,
                    positions=list(self.state['positions'].values()), pending=len(self.state['intents']),
                    pauses={s: u for s, u in self.state['pauses'].items() if u > time.time()},
                    skipped=self.skipped[-20:],
                    trades=[{k: v for k, v in t.items() if k != 'exit_log'} for t in self.store.trades(limit=200, since=self.since)],
                    since=self.since,
                    summary=dict(all=self.store.summary('REAL', self.since or 0),
                                 today=self.store.summary('REAL', max(self.since or 0, day_start()))))

    async def connect(self, key=None, secret=None, remember=False):
        async with self.lock:
            if self.client:
                raise LiveError('ALREADY_CONNECTED')
            saved_key = key is None
            if key is None:
                saved = keystore.load()
                if not saved:
                    raise LiveError('NO_SAVED_KEY')
                key, secret = saved
            c = Client(key, secret)
            try:
                await c.clock()
                config = await c.call('GET', '/fapi/v1/accountConfig')
                if config.get('canTrade') is False:
                    raise LiveError('TRADING_PERMISSION_REQUIRED')
                # Hedge mode is the owner's account setting: orders then carry positionSide and no reduceOnly.
                hedge = bool((await c.call('GET', '/fapi/v1/positionSide/dual')).get('dualSidePosition'))
                if (await c.call('GET', '/fapi/v1/multiAssetsMargin')).get('multiAssetsMargin') is True:
                    raise LiveError('SINGLE_ASSET_MODE_REQUIRED')
                self.client, self.hedge = c, hedge
                await self.refresh_exchange(force=True)
                before = self.note
                await self.reconcile()
            except Exception:
                self.client = None
                await c.close()
                raise
            self.auto_connect = True
            self.prepared = {}
            self.store.event('REAL_CONNECTED', dict(hedge=hedge, positions=len(self.state['positions']), saved_key=saved_key))
            if remember and keystore.available():
                keystore.save(key, secret)
            if self.note == before:          # keep a note set while syncing (stopped after a stop, position changed, ...)
                self.note = 'Подключено. Новые реальные входы выключены, нажмите «Запустить»' + self.managed_note()

    async def arm(self, on, by='owner'):
        """«Запустить» / «Остановить». by: 'owner' (the panel buttons, written to the events log, owner 29.10) or
        'resume' (after a restart / lost link, logged as REAL_RESUMED by resume())."""
        try:
            await self._arm(on)
        except Exception as exc:
            if by == 'owner' and on:
                self.store.event('REAL_ARM_REFUSED', dict(error=str(exc)[:200]))
            raise
        if by == 'owner':
            self.store.event('REAL_ARM' if on else 'REAL_DISARM', dict(by=by, positions=len(self.state['positions']),
                                                                       settings=self.limits.model_dump()))

    async def _arm(self, on):
        async with self.lock:
            if not on:
                self.disarm()
                await self.withdraw_limits()      # owner 1.11 stage 1c: a waiting limit entry is not left behind
                self.note = 'Новые реальные входы остановлены' + (self.managed_note() or '; открытых сделок нет')
                return
            if not self.client:
                raise LiveError('CONNECT_KEY_FIRST')
            stops = self.stops
            await self.reconcile()
            # The sync may switch entries off itself (a losing trade booked only now, a position changed by someone
            # else). Arming on would silently override that protection, so the start refuses: the note says what
            # happened and «Запустить» works on the second press (audit 27.10).
            if self.stops != stops:
                raise LiveError('STOPPED_WHILE_STARTING')
            if any(p.get('uncertain') for p in self.state['positions'].values()):
                raise LiveError('POSITION_CHANGED_OUTSIDE')
            # owner 23.11 (thread «Проверить пульт на баги после выкладок»): a limit entry still resting on Binance (a «Стакан v3»
            # limit lives up to 4 h) is a known order, watched by watch_limit — it no longer blocks the start / the resume after
            # a restart; only an order of unknown result does
            now = time.time()
            if any(not (it.get('limit') and it.get('expires', 0) > now) for it in self.state['intents'].values()):
                raise LiveError('UNRESOLVED_ORDER')
            await self.ensure_exclusive()
            self.armed = True
            self.store.set('entries_on', True)
            self.note = 'Реальная торговля включена'

    async def resume(self, after='перезапуска'):
        """After a restart or a lost link: entries back on only if they were on before (same checks as «Запустить»)."""
        if not self.client or not self.store.get('entries_on'):
            if self.client:
                self.link_down = None          # entries were switched off meanwhile (a protection): nothing to resume
            return
        try:
            await self.arm(True, by='resume')
        except Exception as exc:
            if isinstance(exc, LiveError) and exc.unknown:     # the link failed again: loop() tries once more later
                self.error(exc)
                return
            self.disarm()
            self.note = f'После {after} реальные входы не включились ({exc}); нажмите «Запустить»' + self.managed_note()
            self.store.event('REAL_RESUME_FAILED', dict(error=str(exc)[:200]))
            return
        self.link_down = None
        self.note = f'После {after} реальная торговля включена снова (была включена до этого)' + self.managed_note()
        self.store.event('REAL_RESUMED', dict(positions=len(self.state['positions']), after=after))

    async def configure(self, values):
        async with self.lock:
            if self.armed or self.state['positions'] or self.state['intents']:
                raise LiveError('STOP_AND_CLOSE_BEFORE_SETTINGS')
            before = self.limits.model_dump()
            self.limits = RealSettings.model_validate(values)
            self.store.set('limits', self.limits.model_dump())
            self.prepared = {}
            if self.limits.model_dump() != before:
                self.store.event('REAL_SETTINGS', dict(before=before, after=self.limits.model_dump()))

    async def set_entry_days(self, days):
        """Which version's entries real takes (owner 30.10, button in the panel): 0 = every version, like O7 / O14 / O30.
        Unlike configure() it works while trading: only next entries use it, open trades stay as they are."""
        if days and days not in self.settings.scalp_days:
            raise LiveError('INVALID_SETTINGS', 'версия')
        async with self.lock:
            if days != self.entry_days:
                self.store.event('REAL_ENTRY_DAYS', dict(before=self.entry_days, after=days, positions=len(self.state['positions'])))
                self.entry_days = days
                self.store.set('entry_days', days)

    async def close_all(self):
        async with self.lock:
            self.disarm()
            if not self.client:
                raise LiveError('CONNECT_KEY_FIRST')
            await self.withdraw_limits()
            self.store.event('REAL_CLOSE_ALL', dict(symbols=sorted(self.state['positions'])))
            for sym in list(self.state['positions']):
                await self.close_position(sym, 'MANUAL_CLOSE')
            self.last_sync = 0
            self.note = 'Все сделки бота закрыты по рынку вашей кнопкой; новые входы остановлены'

    async def close_one(self, symbol):
        """Owner 30.10: one trade closed at market by its own button in the panel; entries and the other trades go on."""
        async with self.lock:
            if not self.client:
                raise LiveError('CONNECT_KEY_FIRST')
            if symbol not in self.state['positions']:
                raise LiveError('POSITION_NOT_FOUND')
            self.store.event('REAL_CLOSE_ONE', dict(symbol=symbol))
            await self.close_position(symbol, 'MANUAL_CLOSE')

    async def disconnect(self, forget=False):
        async with self.lock:
            self.disarm()
            self.store.event('REAL_DISCONNECT', dict(forget=forget, positions=len(self.state['positions'])))
            self.auto_connect = False
            self.link_down = None
            if forget:
                keystore.forget()
            if self.client and not self.state['positions']:
                await self.client.close()
                self.client = None
                self.note = 'Ключ отключён'

    def error(self, exc):
        if isinstance(exc, LiveError) and exc.unknown and self.store.get('entries_on'):
            # no internet, a timeout or Binance 5xx: entries only pause (until 27.10 one timeout switched real off until
            # «Запустить», ~2 h on 26.10); loop() turns them on again after the next good sync, through arm()'s checks
            self.armed = False
            if not self.link_down:
                self.link_down = time.time()
                self.store.event('REAL_LINK_DOWN', dict(error=str(exc)[:200]))
            self.note = f'Нет связи с Binance ({exc}); новые входы на паузе и включатся сами, когда связь вернётся' + \
                '; стопы открытых сделок стоят на бирже'
            return
        self.link_down = None
        self.disarm()
        self.note = (str(exc) if isinstance(exc, LiveError) else 'Сбой реального режима') + \
            '; новые входы остановлены, стопы открытых сделок стоят на бирже'
        self.store.event('REAL_ERROR', dict(error=str(exc)[:200]))

    # ------------------------------------------------------------------ exchange helpers
    async def ensure_exclusive(self):
        mine = {(s, p['position_side']) for s, p in self.state['positions'].items()}
        for r in await self.client.call('GET', '/fapi/v3/positionRisk'):
            if float(r['positionAmt']) and (r['symbol'], r.get('positionSide', 'BOTH')) not in mine:
                raise LiveError('OTHER_ACCOUNT_POSITIONS', r['symbol'])
        # owner 19.11: the owner's own orders (his stop, his take) on a position he opened by hand are his, not foreign
        hand = {s for s, p in self.state['positions'].items() if (p.get('decision') or {}).get('owner_stop')}
        if any(not str(r.get('clientOrderId', '')).startswith('vv-') and r.get('symbol') not in hand
               for r in await self.client.call('GET', '/fapi/v1/openOrders')):
            raise LiveError('OTHER_ACCOUNT_ORDERS')       # owner 1.11 stage 1c: the bot's own limit orders are fine
        guards = {p.get('guard') for p in self.state['positions'].values()}
        for r in await self.client.call('GET', '/fapi/v1/openAlgoOrders'):
            if r.get('clientAlgoId') not in guards and r.get('symbol') not in hand:
                raise LiveError('OTHER_ACCOUNT_ALGO_ORDERS', r.get('symbol', ''))

    async def refresh_exchange(self, force=False):
        if not force and time.time() - self.exchange_time < 6 * 3600:
            return
        try:
            rows = (await self.client.call('GET', '/fapi/v1/exchangeInfo', signed=False))['symbols']
        except (LiveError, KeyError, TypeError):
            if force:
                raise
            return
        self.exchange = {r['symbol']: r for r in rows}
        self.exchange_time = time.time()

    async def mmr(self, symbol, notional):
        cached = self.brackets.get(symbol)
        if not cached or time.time() - cached[0] > 6 * 3600:
            try:
                r = await self.client.call('GET', '/fapi/v1/leverageBracket', {'symbol': symbol})
                row = next(x for x in (r if isinstance(r, list) else [r]) if x.get('symbol') == symbol)
                tiers = sorted((float(b['notionalCap']), float(b['maintMarginRatio'])) for b in row['brackets'])
                self.max_leverage[symbol] = max(int(b.get('initialLeverage', 0)) for b in row['brackets'])
                cached = self.brackets[symbol] = (time.time(), tiers)
            except (LiveError, StopIteration, KeyError, ValueError, TypeError):
                return FALLBACK_MMR
        return next((m for cap, m in cached[1] if cap >= notional), cached[1][-1][1])

    async def read_brackets(self):
        """Owner 1.11: every coin's margin tiers and highest leverage in one call, every 6 h while a key is connected
        (the entry filter «монета даёт 10x» of paper and real; until the first read every coin passes)."""
        if not self.client or time.time() - self.brackets_read < 6 * 3600:
            return
        self.brackets_read = time.time()
        try:
            rows = await self.client.call('GET', '/fapi/v1/leverageBracket', {})
        except Exception:             # never in the way of the account sync: tried again in 6 h, mmr() reads per coin
            return
        for row in rows if isinstance(rows, list) else []:
            try:
                sym, br = row['symbol'], row['brackets']
                self.brackets[sym] = (time.time(), sorted((float(b['notionalCap']), float(b['maintMarginRatio'])) for b in br))
                self.max_leverage[sym] = max(int(b.get('initialLeverage', 0)) for b in br)
            except (KeyError, ValueError, TypeError):
                continue

    def stop_ok(self, stop_pct, mmr, lev=None):
        """Isolated liquidation must lie beyond the AI stop (with costs); at 1x a long cannot be liquidated."""
        lev = lev or self.limits.leverage
        if lev == 1:
            return True
        return stop_pct / 100 + self.settings.round_trip_cost() + 0.002 < 1 / lev - mmr

    def free_slots(self):
        return self.limits.active_bots - len(self.state['positions']) - len(self.state['intents'])

    # ------------------------------------------------------------------ entry
    async def enter(self, symbol, side, stop_pct, decision):
        """Called by the engine for an AI entry. Returns True when a position was opened."""
        async with self.lock:
            if not self.armed or not self.client or self.free_slots() <= 0 or symbol in self.state['positions']:
                return False
            try:
                if self.state['pauses'].get(symbol, 0) > time.time():
                    raise Skip('COIN_PAUSED')
                # owner 5.11: one coin = one position on Binance (one-way); a coin with an order of the bot waiting (e.g. the
                # rungs of «Лесенка Шпилек») gets no second entry, its fill would merge into a position the bot books once
                if any(it.get('symbol') == symbol for it in self.state['intents'].values()):
                    raise Skip('COIN_BUSY')
                await self.open(symbol, side, stop_pct, decision)
                return symbol in self.state['positions']
            except Skip as s:
                if s.code in ('ORDER_REJECTED', 'LEVERAGE_NOT_CONFIRMED', 'EXCHANGE_NOTIONAL_LIMIT'):
                    self.prepared.pop(symbol, None)
                if s.code == 'ORDER_REJECTED':
                    self.state['pauses'][symbol] = time.time() + REJECT_PAUSE_S
                    self.save()
                self.skipped.append(dict(t=time.time(), symbol=symbol, side=side, reason=TEXT.get(s.code, s.code)))
                self.skipped = self.skipped[-50:]
                # owner 6.11 13:44 PC: every skip in the journal too (the list above lives only until a restart)
                self.store.event('REAL_SKIP', dict(symbol=symbol, side=side, code=s.code, reason=TEXT.get(s.code, s.code),
                                                   strategy=decision.get('strategy') if isinstance(decision, dict) else None))
                return False

    async def open(self, symbol, side, stop_pct, decision):
        """Owner 29.10: the entry must go out right after the signal. The quote, the margin tier, the balance and the
        coin's margin mode + leverage are asked from Binance at once (they do not depend on each other), and a margin
        mode + leverage the exchange confirmed in the last SETUP_TTL_S is not sent again (the account is the bot's only;
        new settings, a refused order or a leverage error ask again)."""
        started = time.time()
        # owner 19.11 (thread «Очистить пульт под новые стратегии»): the last gate before any entry order — a strategy that is
        # conserved, or not on the hard real list (config.REAL_ACTIVE), never reaches Binance, whatever the panel choice,
        # «Авто» or a saved setting says (an earlier bug: a conserved strategy still entered real)
        if not real_allowed(decision):
            raise Skip('STRATEGY_NOT_ACTIVE')
        await self.refresh_exchange()
        info = self.exchange.get(symbol, {})
        if info.get('status') != 'TRADING' or info.get('quoteAsset') != 'USDT':
            raise Skip('SYMBOL_UNAVAILABLE')
        lev, margin = self.limits.leverage, self.limits.margin_usdt
        # owner 4.11 PC «Каскадный лонг»: its trades use min(owner's leverage, decision['max_leverage']) (10x, the -8.5 %
        # stop fits inside liquidation up to it); the owner's margin stays, at a higher owner leverage the position is smaller
        cap = decision.get('max_leverage') if isinstance(decision, dict) else None
        if cap:
            lev = max(1, min(lev, int(cap)))
        # owner 3.11 15:20 PC «Шпильки»: in a cascade the owner's margin times decision['size_x'] (at most the free balance)
        size_x = float(decision.get('size_x') or 1) if isinstance(decision, dict) else 1.0
        # owner 5.11 «Лесенка Шпилек»: a rung takes its share of the owner's sum (margin_x = 1 / number of rungs)
        if isinstance(decision, dict) and decision.get('margin_x'):
            margin = margin * min(1.0, float(decision['margin_x']))
        base = margin
        margin = margin * max(1.0, size_x)
        notional = margin * lev
        got = await asyncio.gather(
            self.client.call('GET', '/fapi/v1/ticker/bookTicker', {'symbol': symbol}, signed=False),
            self.mmr(symbol, notional), self.client.call('GET', '/fapi/v3/account'), self.prepare(symbol, lev),
            return_exceptions=True)
        for x in got:                   # the first failure, in the order the checks had before
            if isinstance(x, BaseException):
                raise x
        q, mmr, account, max_notional = got
        bid, ask = float(q['bidPrice']), float(q['askPrice'])
        if not 0 < bid <= ask:
            raise Skip('SYMBOL_UNAVAILABLE')
        own = decision.get('limit_price') if isinstance(decision, dict) else None    # owner 3.11 «Шпильки»: its own price
        limit = isinstance(decision, dict) and laddered(dict(decision=decision)) and \
            (self.settings.scalp_limit_entry or bool(own)) and not decision.get('market')   # a rule may enter at market (decision['market'])
        price = float(own) if limit and own else (bid if side == 'LONG' else ask) if limit else (ask if side == 'LONG' else bid)
        if own and limit and (price >= bid if side == 'LONG' else price <= ask):
            if not decision.get('reprice'):
                raise Skip('LIMIT_WAITING')       # the price is already at the order: post-only would be refused
            # owner 6.11 13:44 PC «Уровни v5т»: the price moved past the order while it was prepared (BEAT 6.11 12:22 PC:
            # +0.02 % in ~0.5 s, paper V filled, real skipped): the order goes at the best price of our side instead (still
            # post-only, maker); the take stays at the zone's target decision['tg'] (its % from the new price)
            price = bid if side == 'LONG' else ask
            tg = decision.get('tg')
            if tg:
                d = 1 if side == 'LONG' else -1
                pct = round(d * (float(tg) / price - 1) * 100, 4)
                decision = dict(decision, limit_price=price, fixed_take_pct=pct, take_pct=pct)
            else:
                decision = dict(decision, limit_price=price)
        if isinstance(decision, dict) and decision.get('stop_before_liq'):
            # no stop of the rule, only the emergency stop just before this coin's liquidation (Settings.ladder_stop_pct)
            stop_pct = self.settings.ladder_stop_pct(lev, mmr)
        elif isinstance(decision, dict) and decision.get('stop_cap_liq'):
            # owner 5.11 «Шорт при открытии спота»: the rule's stop (+15 %), but never beyond this coin's liquidation
            # owner 5.11 20:12 PC «Шпильки + фильтр» at 10x alike: −20 %, but never beyond this coin's liquidation
            stop_pct = min(stop_pct, self.settings.ladder_stop_pct(lev, mmr))
        if not self.stop_ok(stop_pct, mmr, lev):
            raise Skip('STOP_BEYOND_LIQUIDATION')
        self.available = float(account['availableBalance'])
        if margin > base and self.available < margin * 1.02 + notional * 0.001:    # a cascade stake: what the balance allows
            margin = max(base, (self.available * 0.95) / (1.02 + lev * 0.001))
            notional = margin * lev
        if self.available < margin * 1.02 + notional * 0.001:
            raise Skip('NOT_ENOUGH_BALANCE')
        f = {v['filterType']: v for v in info['filters']}
        lot = f['LOT_SIZE'] if limit else f.get('MARKET_LOT_SIZE', f['LOT_SIZE'])
        if float(lot['stepSize']) <= 0:
            lot = f['LOT_SIZE']
        qty = quantize(min(notional / price, float(lot['maxQty'])), lot['stepSize'])
        minimum = float(f.get('MIN_NOTIONAL', {}).get('notional', f.get('NOTIONAL', {}).get('minNotional', 0)))
        if float(qty) < float(lot['minQty']) or float(qty) * price < minimum:
            raise Skip('BELOW_EXCHANGE_MINIMUM')
        if float(qty) * price > max_notional:
            raise Skip('EXCHANGE_NOTIONAL_LIMIT')
        # owner 5.11 «Шорт после фандинга»: the order leaves at decision['send_at'] (PC time) so it reaches Binance right
        # after the funding settlement, never before it (then we would pay the funding); too late -> no entry
        send_at = decision.get('send_at') if isinstance(decision, dict) else None
        if send_at:
            wait = float(send_at) - time.time()
            if wait < -float(decision.get('late_s') or 0.15):
                raise Skip('TOO_LATE')
            if wait > 0:
                await asyncio.sleep(max(0.0, wait - 0.03))
            while time.time() < float(send_at):     # the event loop may wake up to a timer tick early (Windows ~16 ms)
                await asyncio.sleep(0)
        # owner 29.10: what the bot saw when it sent the order (slippage and delay of every real entry)
        sent = time.time()
        quote = dict(bid=bid, ask=ask, t=round(sent, 3), prep_s=round(sent - started, 3),
                     after_signal_s=round(sent - decision['t'], 3) if isinstance(decision, dict) and decision.get('t') else None)
        ctx = dict(side=side, stop_pct=stop_pct, decision=decision, tick=f['PRICE_FILTER']['tickSize'],
                   step=lot['stepSize'], margin=margin, leverage=lev, position_side=self.pside(side), quote=quote)
        if limit:                    # owner 1.11 stage 1c: a limit at the best price of our side, maker fee
            await self.limit_entry(symbol, side, qty, quantize(price, ctx['tick'], up=side != 'LONG'), dict(ctx, limit=True),
                                   life_s=decision.get('limit_s') if own else None)
            return
        r = await self.market('entry', symbol, 'BUY' if side == 'LONG' else 'SELL', qty, ctx['position_side'], ctx)
        if r:
            await self.book_entry(symbol, r, ctx)

    async def prepare(self, symbol, lev=None):
        """Margin mode and leverage of the coin as the owner set them (or the trade's own lower leverage, owner 4.11
        «Каскадный лонг»); returns the exchange's maxNotionalValue."""
        mode, lev = self.limits.margin_mode, lev or self.limits.leverage
        known = self.prepared.get(symbol)
        if known and known[:2] == (mode, lev) and time.time() - known[3] < SETUP_TTL_S:
            return known[2]
        try:
            await self.client.call('POST', '/fapi/v1/marginType', {'symbol': symbol, 'marginType': mode})
        except LiveError as exc:
            if exc.code != -4046:          # already in this mode
                raise
        try:
            confirmed = await self.client.call('POST', '/fapi/v1/leverage', {'symbol': symbol, 'leverage': lev})
        except LiveError as exc:
            if exc.code == -4028:
                raise Skip('LEVERAGE_NOT_CONFIRMED') from None
            raise
        if confirmed.get('leverage') != lev:
            raise Skip('LEVERAGE_NOT_CONFIRMED')
        max_notional = float(confirmed.get('maxNotionalValue', 'inf'))
        self.prepared[symbol] = (mode, lev, max_notional, time.time())
        return max_notional

    async def market(self, kind, symbol, side, qty, position_side, ctx=None):
        """Market order with a durable intent. Returns the final order, or None when nothing was executed."""
        cid = 'vv-' + kind[:2] + '-' + uuid.uuid4().hex[:24]
        params = dict(symbol=symbol, side=side, type='MARKET', quantity=qty, positionSide=position_side, newClientOrderId=cid,
                      newOrderRespType='RESULT')
        if kind != 'entry' and position_side == 'BOTH':
            params['reduceOnly'] = 'true'
        self.state['intents'][cid] = dict(kind=kind, symbol=symbol, created=time.time(), ctx=ctx)
        self.save()
        try:
            sent = await self.client.call('POST', '/fapi/v1/order', params)
        except LiveError as exc:
            if isinstance(exc.code, int) and exc.code < 0 and not exc.unknown:
                self.state['intents'].pop(cid)
                self.save()
                self.store.event('REAL_ORDER_REJECTED', dict(kind=kind, symbol=symbol, code=exc.code))
                if kind == 'entry':
                    # refused by the exchange, nothing executed: skip this coin for a while instead of stopping
                    # all real entries (audit 26.10)
                    raise Skip('ORDER_REJECTED')
                return None
            self.disarm()
            self.note = 'Проверяем неизвестный результат ордера; новые входы остановлены'
            return await self.resolve(cid)
        # newOrderRespType RESULT: a market order answers with its final state, so no GET is needed before the
        # exchange stop is placed (owner 29.10: faster); anything else is asked by its client ID as before
        if isinstance(sent, dict) and sent.get('status') in FINAL and 'executedQty' in sent:
            return await self.settle(cid, sent)
        return await self.resolve(cid)

    async def limit_entry(self, symbol, side, qty, price, ctx, life_s=None):
        """Owner 1.11 stage 1c: post-only limit entry (GTX: never a taker) living Settings.scalp_limit_entry_s, a durable
        intent like a market order; watch_limit books it once filled, or cancels it at its expiry (what filled by then is
        booked). Refused because it would take at once (-5022): a miss."""
        cid = 'vv-el-' + uuid.uuid4().hex[:24]
        now = time.time()
        params = dict(symbol=symbol, side='BUY' if side == 'LONG' else 'SELL', type='LIMIT', timeInForce='GTX', price=price,
                      quantity=qty, positionSide=ctx['position_side'], newClientOrderId=cid, newOrderRespType='RESULT')
        self.state['intents'][cid] = dict(kind='entry', symbol=symbol, created=now, ctx=ctx, limit=True,
                                          expires=now + (life_s or self.settings.scalp_limit_entry_s))
        self.save()
        q = ctx.get('quote') or {}
        if self.misses is not None:
            self.misses.placed(cid, 'REAL', symbol, side, q.get('bid', float(price)), q.get('ask', float(price)), ctx['stop_pct'], now)
        try:
            sent = await self.client.call('POST', '/fapi/v1/order', params)
        except LiveError as exc:
            if isinstance(exc.code, int) and exc.code < 0 and not exc.unknown:
                self.state['intents'].pop(cid)
                self.save()
                self.store.event('REAL_ORDER_REJECTED', dict(kind='limit_entry', symbol=symbol, code=exc.code))
                if self.misses is not None:
                    self.misses.missed(cid)
                if exc.code == -5022:            # the price moved: it would have taken at once
                    raise Skip('LIMIT_WAITING') from None
                raise Skip('ORDER_REJECTED') from None
            self.disarm()
            self.note = 'Проверяем неизвестный результат ордера; новые входы остановлены'
            return await self.resolve(cid)
        self.store.event('REAL_LIMIT_PLACED', dict(symbol=symbol, side=side, price=price, qty=qty, cid=cid))
        if isinstance(sent, dict) and sent.get('status') == 'FILLED':
            return await self.settle(cid, sent)
        self.watchers[cid] = asyncio.get_running_loop().create_task(self.watch_limit(cid))

    async def watch_limit(self, cid, every=1.5):
        """Owner 1.11 stage 1c: asks Binance about a waiting limit entry every `every` s (without holding the lock while it
        waits) until it is filled or expired; reconcile does the same for a watch that died (e.g. a restart)."""
        try:
            while True:
                await asyncio.sleep(watch_every(every, sum(1 for x in self.state['intents'].values() if x.get('limit'))))
                async with self.lock:
                    it = self.state['intents'].get(cid)
                    if not it or not self.client:
                        return
                    try:
                        if time.time() >= it['expires']:
                            await self.resolve(cid)          # cancels what is left and books what filled
                            return
                        r = await self.order_status(it, cid)
                        if r.get('status') in FINAL:
                            await self.settle(cid, r)
                            return
                    except LiveError as exc:
                        self.store.event('REAL_LIMIT_WATCH', dict(symbol=it['symbol'], error=str(exc)[:200]))
                        if time.time() >= it['expires'] + 60:
                            return
        finally:
            self.watchers.pop(cid, None)

    async def resolve(self, cid):
        it = self.state['intents'].get(cid)
        if it is None:                     # 21.11: already settled by another path (watch_limit, reconcile, withdrawal)
            return None
        try:
            r = await self.order_status(it, cid)
        except LiveError as exc:
            if exc.code == -2013 and time.time() - it['created'] > 30:
                self.state['intents'].pop(cid)
                self.save()
                self.store.event('REAL_ORDER_NOT_FOUND', dict(kind=it['kind'], symbol=it['symbol']))
                return None
            self.disarm()
            raise LiveError('ORDER_RESULT_UNKNOWN', str(exc.code)) from None
        if r['status'] not in FINAL:
            await self.client.call('DELETE', '/fapi/v1/order', dict(symbol=it['symbol'], origClientOrderId=cid))
            r = await self.client.call('GET', '/fapi/v1/order', dict(symbol=it['symbol'], origClientOrderId=cid))
            if r['status'] not in FINAL:
                raise LiveError('ORDER_NOT_FINAL')
        return await self.settle(cid, r)

    async def settle(self, cid, r):
        """A final order: the intent is done; an entry is booked."""
        it = self.state['intents'].pop(cid, None)
        if it is None:                     # 21.11: settled meanwhile by another path: booked once, nothing more to do
            return None
        self.save()
        if it.get('limit') and self.misses is not None:      # owner 1.11 stage 1c
            (self.misses.filled if float(r.get('executedQty', 0)) > 0 else self.misses.missed)(cid)
        if float(r.get('executedQty', 0)) <= 0:
            if it.get('limit'):
                self.store.event('REAL_LIMIT_MISS', dict(symbol=it['symbol'], cid=cid))
            return None
        if it['kind'] == 'entry' and it['symbol'] not in self.state['positions']:
            await self.book_entry(it['symbol'], r, it['ctx'])
        return r

    async def book_entry(self, symbol, r, ctx):
        if symbol in self.state['positions']:
            return
        price = float(r.get('avgPrice') or 0)
        if price <= 0:
            # 29.10 15:57 PC INITUSDT: the order's answer had no fill price, the bot stopped with FILL_PRICE_UNKNOWN and the
            # filled position stayed on Binance without a record and without a stop; the price is asked from the exchange
            price = await self.fill_price(symbol, r, ctx.get('position_side', 'BOTH'))
        s = self.settings
        d = 1 if ctx['side'] == 'LONG' else -1
        dist = ctx['stop_pct'] / 100
        p = dict(account='REAL', symbol=symbol, side=ctx['side'], qty=r['executedQty'], entry=price,
                 opened=float(r.get('updateTime', time.time() * 1000)) / 1000, entry_order_id=r['orderId'],
                 margin=ctx['margin'], leverage=ctx['leverage'], stop_pct=ctx['stop_pct'],
                 position_side=ctx.get('position_side', 'BOTH'),
                 stop=price * (1 - d * dist), initial_stop=price * (1 - d * dist),
                 be_trigger=price * (1 + d * s.be_dist(dist)), be_stop=price * (1 + d * s.round_trip_cost()), be_on=False,
                 tick=ctx['tick'], step=ctx['step'], best=price, worst=price, decision=ctx['decision'], unrealized=0.0)
        if ctx.get('limit'):
            p['fee_in'] = s.maker_fee
        if laddered(p):                     # owner 1.11: take and ladder of the trade, like paper
            ladder.setup(p, s)
        quote = ctx.get('quote')
        if quote:
            # owner 29.10: the entry's real cost and delay: the side of the book the bot saw vs the fill, seconds after
            # the signal's minute closed
            seen = quote['ask'] if d == 1 else quote['bid']
            p['entry_quote'] = dict(quote, slip_pct=round(100 * d * (price / seen - 1), 4),
                                    filled_after_signal_s=round(p['opened'] - ctx['decision']['t'], 3)
                                    if isinstance(ctx['decision'], dict) and ctx['decision'].get('t') else None)
        self.state['positions'][symbol] = p
        self.save()
        self.store.event('REAL_ENTRY', p)
        for attempt in (1, 2):
            try:
                await self.protect(p)
                break
            except LiveError as exc:
                self.store.event('REAL_PROTECTION_FAILURE', dict(symbol=symbol, attempt=attempt, error=str(exc)))
        else:
            self.disarm()
            self.note = f'Биржа не подтвердила стоп по {symbol}: сделка закрыта, новые входы остановлены'
            await self.close_position(symbol, 'PROTECTION_FAILURE')
            return
        if s3(p):                           # owner 22.11 «Стакан v3»: the ladder of takes at the levels
            try:
                await self.s3_place(p)
            except LiveError as exc:
                self.store.event('REAL_TAKE_FAILURE', dict(symbol=symbol, error=str(exc)[:200], s3=True))
            return
        await self.place_take(p)

    async def place_take(self, p):
        """Owner 1.11 stage 1c: the take as a resting post-only limit order (reduce only), maker fee. Moved (new order first,
        then the old one cancelled) when the take moves (minute 5: break-even) or the size changed. Refused because the
        price is already past it (-5022): closed at market (TAKE). Any other failure: logged, tried again by reconcile."""
        s = self.settings
        if not (laddered(p) and s.scalp_limit_take and ladder.has_take(p) and self.client) or p.get('closing'):
            return
        if (p.get('decision') or {}).get('trail_cb'):     # owner 21.11 «Канал»: the take as a trailing stop on Binance
            await self.place_trail(p)
            return
        long = p['side'] == 'LONG'
        level = quantize(ladder.take_price(p, s), p['tick'], up=long)
        if p.get('take_at') == level and p.get('take_qty') == p['qty'] and p.get('take_order'):
            return
        cid = 'vv-tp-' + uuid.uuid4().hex[:24]
        params = dict(symbol=p['symbol'], side='SELL' if long else 'BUY', type='LIMIT', timeInForce='GTX', price=level,
                      quantity=p['qty'], positionSide=p['position_side'], newClientOrderId=cid)
        if p['position_side'] == 'BOTH':
            params['reduceOnly'] = 'true'
        try:
            sent = await self.client.call('POST', '/fapi/v1/order', params)
        except LiveError as exc:
            if exc.code == -5022:                 # the price is already past the take: take it at market
                self.store.event('REAL_TAKE_AT_MARKET', dict(symbol=p['symbol'], take=level))
                await self.close_position(p['symbol'], ladder.take_reason(p))
                return
            self.store.event('REAL_TAKE_FAILURE', dict(symbol=p['symbol'], error=str(exc)[:200]))
            return
        old = p.get('take_order')
        p.update(take_order=cid, take_order_id=(sent or {}).get('orderId'), take_at=level, take_qty=p['qty'])
        self.save()
        self.store.event('REAL_TAKE', dict(symbol=p['symbol'], price=level, qty=p['qty'], be=bool(p.get('take_be'))))
        if old:
            await self.cancel_order(p['symbol'], old)

    async def place_trail(self, p):
        """Owner 21.11 14:44 PC «Канал»: «тейк поставить с помощью трейлинга на Binance». A TRAILING_STOP_MARKET (reduce
        only) activated at the take price, callback decision['trail_cb'] % (0.1 = the smallest Binance allows; the best in the
        1-minute check: +0.5 ... +1 USDT a trade against the plain take). Placed once; reconcile places it again when it is
        gone while the position stays. Refused because the price is already past the activation: closed at market (TAKE)."""
        if p.get('trail_algo'):
            return
        long = p['side'] == 'LONG'
        level = quantize(ladder.take_price(p, self.settings), p['tick'], up=long)
        cb = float(p['decision']['trail_cb'])
        cid = 'vv-tr-' + uuid.uuid4().hex[:24]
        params = dict(symbol=p['symbol'], side='SELL' if long else 'BUY', algoType='CONDITIONAL', type='TRAILING_STOP_MARKET',
                      quantity=p['qty'], activatePrice=level, callbackRate=f'{cb:g}', workingType='CONTRACT_PRICE',
                      positionSide=p['position_side'], clientAlgoId=cid)
        if p['position_side'] == 'BOTH':
            params['reduceOnly'] = 'true'
        try:
            await self.client.call('POST', '/fapi/v1/algoOrder', params)
        except LiveError as exc:
            if exc.code == -2021:                 # the price is already past the activation: take it at market
                self.store.event('REAL_TAKE_AT_MARKET', dict(symbol=p['symbol'], take=level))
                await self.close_position(p['symbol'], 'TAKE')
                return
            self.store.event('REAL_TAKE_FAILURE', dict(symbol=p['symbol'], error=str(exc)[:200], trail=True))
            return
        p.update(trail_algo=cid, take_at=level, take_qty=p['qty'])
        self.save()
        self.store.event('REAL_TRAIL_TAKE', dict(symbol=p['symbol'], activate=level, callback=cb, qty=p['qty']))

    async def cancel_order(self, symbol, cid):
        try:
            await self.client.call('DELETE', '/fapi/v1/order', dict(symbol=symbol, origClientOrderId=cid))
        except LiveError as exc:
            if exc.code not in (-2011, -2013):
                raise

    async def move_take(self, symbol):
        async with self.lock:
            p = self.state['positions'].get(symbol)
            if p:
                try:
                    await self.place_take(p)
                except LiveError as exc:
                    self.store.event('REAL_TAKE_FAILURE', dict(symbol=symbol, error=str(exc)[:200]))

    async def fill_price(self, symbol, r, position_side):
        """Average fill price of an entry order whose answer did not carry it: the order itself, its fills, the position."""
        for wait in (0.3, 0.7, 2.0):
            await asyncio.sleep(wait)
            try:
                got = await self.client.call('GET', '/fapi/v1/order', dict(symbol=symbol, orderId=r['orderId']))
                if float(got.get('avgPrice') or 0) > 0:
                    return float(got['avgPrice'])
                fills = await self.client.call('GET', '/fapi/v1/userTrades', dict(symbol=symbol, orderId=r['orderId']))
                qty = sum(float(f['qty']) for f in fills)
                if qty > 0:
                    return sum(float(f['price']) * float(f['qty']) for f in fills) / qty
            except (LiveError, KeyError, ValueError, TypeError):
                pass
        try:
            for row in await self.client.call('GET', '/fapi/v3/positionRisk', {'symbol': symbol}):
                if row.get('positionSide', 'BOTH') == position_side and float(row.get('entryPrice') or 0) > 0:
                    return float(row['entryPrice'])
        except (LiveError, KeyError, ValueError, TypeError):
            pass
        raise LiveError('FILL_PRICE_UNKNOWN')

    async def order_status(self, it, cid):
        """GET of an order just sent. Binance may answer -2013 (no such order) for a moment after a fill (28.10 GRASS:
        the trailing close filled, the GET right after said -2013 and new real entries were stopped); asked again for ~3 s."""
        for wait in ORDER_LOOKUP_WAITS:
            try:
                return await self.client.call('GET', '/fapi/v1/order', dict(symbol=it['symbol'], origClientOrderId=cid))
            except LiveError as exc:
                if exc.code != -2013 or wait is None:
                    raise
            await asyncio.sleep(wait)

    async def protect(self, p):
        """Stop on the exchange at p['stop']. The previous stop is cancelled only after the new one is confirmed."""
        level = quantize(p['stop'], p['tick'], up=p['side'] == 'LONG')
        if level == p.get('exchange_stop') and p.get('guard'):
            return
        cid = 'vv-s-' + uuid.uuid4().hex[:24]
        params = dict(symbol=p['symbol'], side='SELL' if p['side'] == 'LONG' else 'BUY', algoType='CONDITIONAL',
                      type='STOP_MARKET', quantity=p['qty'], triggerPrice=level, workingType='CONTRACT_PRICE',
                      positionSide=p['position_side'], clientAlgoId=cid)
        if p['position_side'] == 'BOTH':
            params['reduceOnly'] = 'true'
        try:
            created = await self.client.call('POST', '/fapi/v1/algoOrder', params)
        except LiveError as exc:
            if exc.code == -2021:          # the stop would trigger at once: price is already there
                # also when moving to break-even: price fell back past it before the new stop was placed; leaving
                # the old stop would keep the initial risk while the bot shows break-even (audit 26.10)
                if not p.get('guard') or p['be_on'] or p.get('trailed'):
                    await self.close_position(p['symbol'], stop_reason(p))
                return
            raise
        status = created.get('algoStatus') if isinstance(created, dict) else None
        for wait in (0, .3, .7, 1.5):
            if status in ('NEW', 'WORKING'):
                break
            await asyncio.sleep(wait)
            try:
                status = (await self.client.call('GET', '/fapi/v1/algoOrder', {'clientAlgoId': cid})).get('algoStatus')
            except LiveError as exc:
                if exc.code not in (-2013, -2011):
                    raise
        else:
            raise LiveError('STOP_NOT_CONFIRMED', f'algoStatus={status}')
        old = p.get('guard')
        p['guard'], p['exchange_stop'] = cid, level
        self.save()
        if old:
            await self.cancel_algo(old)

    async def cancel_algo(self, cid):
        try:
            await self.client.call('DELETE', '/fapi/v1/algoOrder', {'clientAlgoId': cid})
        except LiveError as exc:
            if exc.code not in (-2011, -2013):
                raise

    # ------------------------------------------------------------------ management
    def on_quote(self, symbol, bid, ask, now):
        """Marks on every quote; a laddered trade moves its exchange stop by the ladder. No other break-even (owner 19.11)."""
        p = self.state['positions'].get(symbol)
        if not p or not self.client or not 0 < bid <= ask:
            return
        d = 1 if p['side'] == 'LONG' else -1
        price = bid if d == 1 else ask
        p['price'] = price
        p['best'] = max(p['best'], price) if d == 1 else min(p['best'], price)
        p['worst'] = min(p['worst'], price) if d == 1 else max(p['worst'], price)
        if laddered(p):                     # owner 1.11 plan stage 1b: take and protection ladder, like paper (ladder.py)
            if p.get('closing') or symbol in self.be_tasks or p.get('be_retry', 0) > now:
                return
            before = p.get('rung', 0), p.get('ladder_t', 0)
            reason, level = ladder.update(p, price, self.settings, now)
            if reason and self.settings.scalp_limit_take and p.get('take_order'):
                reason = None                     # owner 1.11 stage 1c: the take order on Binance fills by itself
            if reason and p.get('trail_algo'):
                reason = None                     # owner 21.11 «Канал»: the trailing stop on Binance takes the profit
            want = p.get('take_price')
            if self.settings.scalp_limit_take and ladder.has_take(p) and want and level is None \
                    and quantize(want, p['tick'], up=d == 1) != p.get('take_at'):
                job = self.move_take(symbol)      # the take moved (minute 5: break-even)
            elif reason:
                job = self.ai_close(symbol, reason)
            elif level is not None:
                job = self.ladder_stop(symbol, level, before)
            else:
                return
            task = asyncio.get_running_loop().create_task(job)
            self.be_tasks[symbol] = task
            task.add_done_callback(lambda _t: self.be_tasks.pop(symbol, None))
            return
        # owner 19.11: no break-even on top of the strategy's own exit any more (the «always on» protection is removed),
        # exactly like paper

    async def ladder_stop(self, symbol, level, before):
        """Owner 1.11 (ladder.py): the exchange stop moves to the ladder's level (break-even +0.02 %, +0.07 %, trailing);
        when Binance does not confirm, the old stop stays and the ladder tries again in 10 s (before: rung and time)."""
        async with self.lock:
            p = self.state['positions'].get(symbol)
            if not p or p.get('closing') or not self.client:
                return
            d = 1 if p['side'] == 'LONG' else -1
            if d * (level - p['stop']) <= 0:
                return
            old = p['stop'], p['be_on'], p.get('trailed')
            p['stop'], p['be_on'], p['trailed'] = level, True, p.get('rung') == 3
            try:
                await self.protect(p)
                self.store.event('REAL_LADDER', dict(symbol=symbol, stop=level, before=old[0], rung=p.get('rung')))
            except LiveError as exc:
                self.store.event('REAL_PROTECTION_FAILURE', dict(symbol=symbol, error=str(exc)))
                p['stop'], p['be_on'], p['trailed'] = old
                p['rung'], p['ladder_t'] = before
                p['be_retry'] = time.time() + 10
            self.save()

    async def trail(self, symbol, level):
        """Trailing exit AI (owner 27.10: the bot may move stops on the exchange): the exchange stop moves to `level`
        (only tighter, engine.trail_level). At most once a minute (the exit AI runs every minute) and only for a move
        of at least TRAIL_MIN_MOVE of the price, so Binance gets no stream of tiny stop changes."""
        async with self.lock:
            p = self.state['positions'].get(symbol)
            if not p or p.get('closing') or not self.client:
                return
            d = 1 if p['side'] == 'LONG' else -1
            if d * (level - p['stop']) <= abs(p['entry']) * TRAIL_MIN_MOVE:
                return
            old, was = p['stop'], p.get('trailed')
            p['stop'], p['trailed'] = level, True
            try:
                await self.protect(p)
                self.store.event('REAL_TRAIL', dict(symbol=symbol, stop=p['stop'], before=old))
            except LiveError as exc:
                self.store.event('REAL_PROTECTION_FAILURE', dict(symbol=symbol, error=str(exc)))
                p['stop'], p['trailed'] = old, was      # the old stop stays on the exchange
            self.save()

    def exit_seen(self, symbol, minute, hold, bid, ask, action):
        """Owner 29.10: every exit-AI check of a real trade is kept with the trade (minute, the AI's value, the quote,
        HOLD / CLOSE), so a closed trade shows what the AI thought along the way."""
        p = self.state['positions'].get(symbol)
        if not p:
            return
        log = p.setdefault('exit_log', [])
        log.append(dict(m=minute, t=round(time.time()), v=None if hold is None else round(float(hold), 3), bid=bid, ask=ask,
                        a=action))
        del log[:-EXIT_LOG_MAX]
        self.save()

    async def ai_close(self, symbol, reason='AI_EXIT'):
        async with self.lock:
            if symbol in self.state['positions'] and self.client:
                await self.close_position(symbol, reason)

    async def close_position(self, symbol, reason):
        p = self.state['positions'].get(symbol)
        if not p or p.get('closing'):
            return
        p['close_reason'] = reason
        p['closing'] = True
        self.save()
        p.setdefault('entry_qty', p['qty'])
        # Owner 27.10: a close order filled only in part must not leave a piece of the position open. The rest is sent
        # again at market (at most 3 orders in all, no spam for Binance); what is still left after that keeps its own
        # exchange stop and is closed again on the next sync.
        left = Decimal(p['qty'])
        for attempt in range(3):
            r = await self.market('exit', symbol, 'SELL' if p['side'] == 'LONG' else 'BUY', format(left, 'f'),
                                  p['position_side'])
            if r is None:                   # refused / nothing filled: the exchange stop may have closed it already
                break
            left -= Decimal(str(r.get('executedQty', '0')))
            if left <= 0:
                break
            self.store.event('REAL_PARTIAL_CLOSE', dict(symbol=symbol, left=format(left, 'f'), attempt=attempt + 1))
        if left > 0:
            if left != Decimal(p['qty']):
                p['qty'] = format(left, 'f')
                p.pop('exchange_stop', None)        # the stop is placed again for the rest
                try:
                    await self.protect(p)
                except LiveError as exc:
                    self.store.event('REAL_PROTECTION_FAILURE', dict(symbol=symbol, error=str(exc)))
            p['closing'] = False
            self.save()
        self.last_sync = 0

    # ------------------------------------------------------------------ owner 22.11 «Стакан v3»: the ladder of takes
    async def s3_place(self, p):
        """After the fill: the ladder state (stakan3.ladder_state) and a post-only reduce-only limit at every level."""
        from . import stakan3 as S3
        if p.get('s3') is None:
            p['s3'] = S3.ladder_state(p['decision'], p['entry'], p['opened'])
            p['s3_qty0'] = p['qty']
            p['s3_rungs'] = [dict(price=x, cid=None, qty=None, done=False) for x in p['s3']['lv']]
            self.save()
        await self.s3_orders(p)

    def s3_qtys(self, p):
        """The size of every level not yet taken: original size x the ladder's part (the last level: what is left)."""
        L, rungs = p['s3'], p['s3_rungs']
        rest = [i for i, r in enumerate(rungs) if not r['done']]
        left = Decimal(p['qty'])
        out = {}
        for j, i in enumerate(rest):
            if j == len(rest) - 1:
                q = left
            else:
                q = min(left, Decimal(quantize(float(p['s3_qty0']) * L['w'], p['step'])))
            out[i] = q
            left -= q
        return out

    async def s3_order(self, p, price, qty, tag):
        """One reduce-only limit (post-only; when the price is already past it: an ordinary limit that fills at once)."""
        long = p['side'] == 'LONG'
        level = quantize(price, p['tick'], up=long)
        for tif in ('GTX', 'GTC'):
            cid = 'vv-s3' + tag + '-' + uuid.uuid4().hex[:20]
            params = dict(symbol=p['symbol'], side='SELL' if long else 'BUY', type='LIMIT', timeInForce=tif, price=level,
                          quantity=format(qty, 'f'), positionSide=p['position_side'], newClientOrderId=cid)
            if p['position_side'] == 'BOTH':
                params['reduceOnly'] = 'true'
            try:
                await self.client.call('POST', '/fapi/v1/order', params)
                return cid
            except LiveError as exc:
                if exc.code == -5022 and tif == 'GTX':       # the price is already past the level: take it now
                    continue
                self.store.event('REAL_TAKE_FAILURE', dict(symbol=p['symbol'], error=str(exc)[:200], s3=True, price=level))
                return None
        return None

    async def s3_orders(self, p):
        """Every level not taken and without an order gets one (its size from s3_qtys); an order of another size is replaced."""
        if p.get('closing') or not self.client:
            return
        for i, q in self.s3_qtys(p).items():
            r = p['s3_rungs'][i]
            if q <= 0:
                continue
            if r.get('cid') and r.get('qty') == format(q, 'f'):
                continue
            if r.get('cid'):
                await self.cancel_order(p['symbol'], r['cid'])
                r['cid'] = None
            cid = await self.s3_order(p, r['price'], q, 't%d' % (i + 1))
            r.update(cid=cid, qty=format(q, 'f') if cid else None)
            if cid:
                self.store.event('REAL_TAKE', dict(symbol=p['symbol'], price=r['price'], qty=format(q, 'f'), level=i + 1, s3=True))
        self.save()

    async def s3_sync(self, p, amount):
        """Reconcile of a «Стакан v3» trade: which takes filled (the stop then moves by the plan: BE after the first level,
        the previous level from the second), the ½ at BE of plan 2, the size of what is left."""
        if p.get('s3') is None:
            await self.s3_place(p)
            return
        L, rungs = p['s3'], p['s3_rungs']
        changed = False
        # owner 23.11 03:04 PC (up to 30 real trades at once): ONE openOrders call per coin (weight 1) instead of one order
        # query per waiting take (up to 5 per trade every ~20 s); only a take no longer open is asked by its client ID
        try:
            live = {o.get('clientOrderId') for o in (await self.client.call('GET', '/fapi/v1/openOrders', {'symbol': p['symbol']}) or [])}
        except LiveError:
            live = set()
        for r in rungs + ([p['s3_resc']] if p.get('s3_resc') else []):
            if r.get('done') or not r.get('cid'):
                continue
            if r['cid'] in live:                   # still on the book (NEW or PARTIALLY_FILLED): nothing to do, as before
                continue
            try:
                o = await self.client.call('GET', '/fapi/v1/order', dict(symbol=p['symbol'], origClientOrderId=r['cid']))
            except LiveError as exc:
                if exc.code == -2013:
                    r['cid'] = None
                    continue
                raise
            st = o.get('status')
            if st == 'FILLED':
                r['done'] = True
                changed = True
                self.store.event('REAL_S3_TAKE', dict(symbol=p['symbol'], price=r['price'], qty=o.get('executedQty'),
                                                      rescue=r is p.get('s3_resc')))
            elif st in ('CANCELED', 'EXPIRED', 'REJECTED', 'EXPIRED_IN_MATCH'):
                r['cid'] = None
        if abs(amount) < float(p['qty']):
            p['qty'] = quantize(abs(amount), p['step'])
            p.pop('exchange_stop', None)           # protect() places the stop again for the smaller size
        k = sum(1 for r in rungs if r['done'])
        if p.get('s3_resc', {}).get('done') and not L['resc']:
            # ½ closed at break-even: the rest spread over the same levels (sim_ladder: w = (1 - done) / nlv)
            L['resc'] = True
            L['done'] += 0.5
            L['w'] = (1.0 - L['done']) / L['nlv']
            for r in rungs:
                if r.get('cid') and not r['done']:
                    await self.cancel_order(p['symbol'], r['cid'])
                    r['cid'] = None
        if k != L['k']:
            L['k'] = k
            d = 1 if p['side'] == 'LONG' else -1
            stop = p['stop']
            if L['be'] == 1 and k >= 1:
                stop = max(stop, L['bep']) if d == 1 else min(stop, L['bep'])
            if L['pull'] == 1 and k >= 2:
                pv = L['lv'][k - 2]
                stop = max(stop, pv) if d == 1 else min(stop, pv)
            if stop != p['stop']:
                p['stop'], p['be_on'] = stop, True
                p.pop('exchange_stop', None)
                self.store.event('REAL_LADDER', dict(symbol=p['symbol'], stop=stop, rung=k, s3=True))
        # plan 2: a trade >= 3 zones against before any level closes ½ at the entry + 0.10 % when the price comes back
        if L['rescue'] == 1 and not L['resc'] and not p.get('s3_resc') and k == 0:
            d = 1 if p['side'] == 'LONG' else -1
            adv = (L['e'] - p['worst']) if d == 1 else (p['worst'] - L['e'])
            if adv >= L['R3']:
                q = Decimal(quantize(float(p['s3_qty0']) * 0.5, p['step']))
                if 0 < q < Decimal(p['qty']):
                    cid = await self.s3_order(p, L['bep'], q, 'r')
                    p['s3_resc'] = dict(price=L['bep'], cid=cid, qty=format(q, 'f'), done=False)
                    self.store.event('REAL_S3_RESCUE', dict(symbol=p['symbol'], price=L['bep'], qty=format(q, 'f')))
        self.save()
        await self.s3_orders(p)

    async def reconcile(self):
        """Balance, open positions, fills of closed trades, missing stops. Every ~20 s and before entries."""
        if not self.client:
            return
        for cid in list(self.state['intents']):
            if self.state['intents'][cid].get('expires', 0) > time.time():     # a limit entry still waiting (watch_limit)
                continue
            await self.resolve(cid)
        account = await self.client.call('GET', '/fapi/v3/account')
        self.available = float(account['availableBalance'])
        rows = {(r['symbol'], r.get('positionSide', 'BOTH')): r for r in await self.client.call('GET', '/fapi/v3/positionRisk')}
        await self.adopt_unknown(rows)
        if not self.state['positions']:
            self.last_sync = time.time()
            return
        algos = {r.get('clientAlgoId') for r in await self.client.call('GET', '/fapi/v1/openAlgoOrders')}
        now = time.time()
        for sym, p in list(self.state['positions'].items()):
            row = rows.get((sym, p['position_side']), {})
            amount = float(row.get('positionAmt', 0))
            if amount == 0:
                await self.book_close(p, now)
                continue
            if p.get('closing') and not self.state['intents']:
                # a close that did not finish (its result was found only now, or it filled in part): close the rest
                p['closing'] = False
                p['qty'] = quantize(abs(amount), p['step'])
                await self.close_position(sym, p.get('close_reason') or 'AI_EXIT')
                continue
            if s3(p) and not p.get('closing'):
                # owner 22.11 «Стакан v3»: a smaller position = takes of the ladder filled (not a change by hand)
                try:
                    await self.s3_sync(p, amount)
                except LiveError as exc:
                    self.store.event('REAL_TAKE_FAILURE', dict(symbol=sym, error=str(exc)[:200], s3=True))
            expected = float(p['qty']) * (1 if p['side'] == 'LONG' else -1)
            if any(it.get('symbol') == sym for it in self.state['intents'].values()):
                # owner 5.11 «Лесенка Шпилек»: a rung of this coin is still waiting; one that filled just now is booked by
                # its own watch (add_rung), not taken for a change by hand
                p['unrealized'] = float(row.get('unRealizedProfit', 0))
                if p.get('guard') not in algos:
                    p.pop('exchange_stop', None)
                    p.pop('guard', None)
                await self.protect(p)
                continue
            takes = laddered(p) and self.settings.scalp_limit_take and ladder.has_take(p)
            open_ = None
            if takes:
                try:
                    open_ = {r.get('clientOrderId') for r in await self.client.call('GET', '/fapi/v1/openOrders', {'symbol': sym})}
                except LiveError as exc:
                    self.store.event('REAL_TAKE_FAILURE', dict(symbol=sym, error=str(exc)[:200]))
            if abs(amount - expected) > abs(expected) * 1e-6 and amount * expected > 0 and abs(amount) < abs(expected) \
                    and open_ is not None and p.get('take_order') in open_:
                # 1.11 (live ALT): the bot's own limit take filled in part. Not a change by hand: the same order stays on the
                # exchange for the rest, so no second take (Binance refused it, -2022, every sync) and no «resized» mark
                self.store.event('REAL_TAKE_PARTIAL', dict(symbol=sym, before=p['qty'], after=abs(amount)))
                p['qty'] = quantize(abs(amount), p['step'])
                p['take_qty'] = p['qty']
                p.pop('exchange_stop', None)       # protect() checks the exchange stop against the smaller size
                p.pop('uncertain', None)
            elif abs(amount - expected) > abs(expected) * 1e-6 and amount * expected > 0:
                # owner 29.10: everything on the key is the bot's: a size changed by hand is followed (the exchange's
                # size and entry price, the stop moved to the new size) instead of stopping entries
                self.store.event('REAL_POSITION_RESIZED', dict(symbol=sym, before=p['qty'], after=abs(amount)))
                p['qty'] = quantize(abs(amount), p['step'])
                if float(row.get('entryPrice') or 0) > 0:
                    p['entry'] = float(row['entryPrice'])
                p['resized'] = True
                p.pop('exchange_stop', None)
                p.pop('uncertain', None)
            elif abs(amount - expected) > abs(expected) * 1e-6:
                # the other side now (a one-way position turned over from outside): the bot cannot tell what happened
                self.disarm(protective=True)
                p['uncertain'] = True
                self.note = f'Позиция {sym} изменена не ботом; новые входы остановлены'
            else:
                p.pop('uncertain', None)
            p['unrealized'] = float(row.get('unRealizedProfit', 0))
            await self.refit_adopted(p, row)         # owner 19.11: a hand position keeps only the emergency stop
            if p.get('guard') not in algos:
                p.pop('exchange_stop', None)
                p.pop('guard', None)
            # the exchange stop must match the bot's stop (break-even included); protect() does nothing when it does
            await self.protect(p)
            if takes and open_ is not None:   # owner 1.11 stage 1c
                try:
                    if p.get('take_order') not in open_:
                        p.pop('take_order', None)
                    if p.get('trail_algo') and p['trail_algo'] not in algos:
                        p.pop('trail_algo', None)       # owner 21.11 «Канал»: the trailing take is gone, the position stays
                    await self.place_take(p)
                except LiveError as exc:
                    self.store.event('REAL_TAKE_FAILURE', dict(symbol=sym, error=str(exc)[:200]))
        self.save()
        self.last_sync = time.time()

    async def adopt_unknown(self, rows):
        """Owner 29.10: the key is the bot's only, so every open position on it is the bot's: one without a record (opened
        by hand, or by the bot when the order's answer got lost) is taken over. The other side of a coin the bot already
        holds (hedge mode) is not: one record per coin, so «Запустить» keeps refusing it."""
        mine = {(s, p['position_side']) for s, p in self.state['positions'].items()}
        waiting = {it['symbol'] for it in self.state['intents'].values()}     # a limit entry filling right now is the bot's
        for (sym, ps), row in rows.items():
            if sym in waiting:
                continue
            try:
                amount = float(row.get('positionAmt') or 0)
            except (TypeError, ValueError):
                continue
            if amount and (sym, ps) not in mine and sym not in self.state['positions']:
                await self.adopt(sym, ps, amount, row)

    async def adopt(self, symbol, position_side, amount, row):
        await self.refresh_exchange()
        info = self.exchange.get(symbol)
        entry = float(row.get('entryPrice') or 0)
        if not info or entry <= 0:
            self.store.event('REAL_ADOPT_FAILED', dict(symbol=symbol, why='нет данных биржи по монете' if not info else 'нет цены входа'))
            return
        f = {v['filterType']: v for v in info['filters']}
        lot = f.get('MARKET_LOT_SIZE', f['LOT_SIZE'])
        if float(lot['stepSize']) <= 0:
            lot = f['LOT_SIZE']
        side = 'LONG' if amount > 0 else 'SHORT'
        now = time.time()
        opened, order_id = await self.opening_fill(symbol, position_side, amount, now)
        notional = abs(amount) * entry
        initial = float(row.get('initialMargin') or 0)
        margin = float(row.get('isolatedWallet') or 0) or initial or notional / self.limits.leverage
        leverage = max(1, round(notional / initial)) if initial > 0 else self.limits.leverage
        # owner 19.11 05:48 PC: a position opened by hand gets the take of the «Скальп 15» rule (scalp_rr x its ATR stop,
        # as before) but NOT that stop: only the emergency stop just before the liquidation (the owner sets his own stop),
        # no timer, and the owner's own orders on the coin stay (owner_stop)
        rule_pct = self.adopt_stop_pct(symbol, entry, row)
        stop_pct = await self.adopt_emergency_pct(symbol, entry, row, leverage, notional)
        s, d = self.settings, 1 if side == 'LONG' else -1
        stop = entry * (1 - d * stop_pct / 100)
        decision = dict(target=self.adopt_target, recipe=self.adopt_target, version=ADOPT_VERSION, adopted=True,
                        t=opened or now - ADOPT_LOOKBACK_S, expected_pct=None, stop_pct=stop_pct, owner_stop=True,
                        rule_stop_pct=rule_pct, fixed_take_pct=self.adopt_take_pct(rule_pct))
        p = dict(account='REAL', symbol=symbol, side=side, qty=quantize(abs(amount), lot['stepSize']), entry=entry,
                 opened=decision['t'], entry_order_id=order_id, margin=margin, leverage=leverage,
                 stop_pct=stop_pct, position_side=position_side, stop=stop, initial_stop=stop,
                 be_trigger=entry * (1 + d * s.be_dist(stop_pct / 100)), be_stop=entry * (1 + d * s.round_trip_cost()),
                 be_on=False, tick=f['PRICE_FILTER']['tickSize'], step=lot['stepSize'], best=entry, worst=entry,
                 decision=decision, unrealized=float(row.get('unRealizedProfit') or 0), adopted=now,
                 opened_known=opened is not None)
        self.state['positions'][symbol] = p
        self.save()
        self.store.event('REAL_ADOPTED', p)
        self.note = f'Позиция {symbol.removesuffix("USDT")} без записи бота подхвачена: стоп на бирже, закроет бот' + \
            ('' if opened is not None else ' (время открытия не найдено: закроется как после 60 минут)')
        if self.on_adopt:
            self.on_adopt(symbol)
        for attempt in (1, 2):
            try:
                await self.protect(p)
                break
            except LiveError as exc:
                self.store.event('REAL_PROTECTION_FAILURE', dict(symbol=symbol, attempt=attempt, error=str(exc)))
        else:
            self.disarm()
            self.note = f'Биржа не подтвердила стоп подхваченной позиции {symbol}: она закрыта, новые входы остановлены'
            await self.close_position(symbol, 'PROTECTION_FAILURE')
            return
        if symbol in self.state['positions'] and p.get('guard') and not decision.get('owner_stop'):
            await self.cancel_foreign_orders(p)

    async def opening_fill(self, symbol, position_side, amount, now):
        """Time and order of the fill that opened the current position: going back through the fills, the latest one
        from which on they add up to the position (the account was flat right before it). (None, None) if not found."""
        try:
            fills = await self.client.call('GET', '/fapi/v1/userTrades', dict(
                symbol=symbol, startTime=int((now - ADOPT_LOOKBACK_S) * 1000), limit=1000))
        except LiveError:
            return None, None
        fills = sorted((r for r in fills if r.get('positionSide', 'BOTH') == position_side), key=lambda r: r.get('time', 0))
        want, run = Decimal(str(amount)), Decimal(0)
        for r in reversed(fills):
            run += Decimal(str(r['qty'])) * (1 if r['side'] == 'BUY' else -1)
            if run == want:
                return float(r['time']) / 1000, r['orderId']
        return None, None

    def adopt_take_pct(self, rule_pct):
        """Owner 19.11: the take of a position opened by hand, as the «Скальп 15» rule gave it before (ladder.setup with
        the rule's ATR stop); None = no take."""
        return ladder.setup(dict(side='LONG', entry=1.0, stop_pct=rule_pct, stop=1 - rule_pct / 100), self.settings).get('take_pct')

    async def adopt_emergency_pct(self, symbol, entry, row, leverage, notional):
        """Owner 19.11: the emergency stop of a position opened by hand: Settings.ladder_stop_pct (just before the
        liquidation at its leverage and the coin's maintenance rate), and never beyond the exchange's own liquidation
        price minus costs and ladder_liq_gap_pct (a hand position may have another margin)."""
        s = self.settings
        try:
            mmr = await self.mmr(symbol, notional)
        except Exception:
            mmr = FALLBACK_MMR
        pct = s.ladder_stop_pct(leverage, mmr)
        liq = float(row.get('liquidationPrice') or 0)
        if liq > 0 and entry > 0:
            pct = min(pct, 100 * abs(entry - liq) / entry - s.round_trip_cost() * 100 - s.ladder_liq_gap_pct)
        return round(max(0.5, pct), 3)

    async def refit_adopted(self, p, row):
        """Owner 19.11: a position taken over before this fix (stop of the «Скальп 15» rule, timer) moves to the hand rule
        once: its take stays where it is, its stop goes to the emergency stop just before the liquidation."""
        dec = p.get('decision') or {}
        if not dec.get('adopted') or dec.get('owner_stop'):
            return
        lev = p.get('leverage') or self.limits.leverage
        pct = await self.adopt_emergency_pct(p['symbol'], p['entry'], row, lev, float(p['qty']) * p['entry'])
        if pct <= float(p['stop_pct']):
            dec['owner_stop'] = True
            return
        d = 1 if p['side'] == 'LONG' else -1
        if p.get('take_pct') is not None:
            dec['fixed_take_pct'] = p['take_pct']
        dec.update(owner_stop=True, rule_stop_pct=p['stop_pct'], stop_pct=pct)
        p['decision'] = dec
        p['stop_pct'] = pct
        p['stop'] = p['initial_stop'] = p['entry'] * (1 - d * pct / 100)
        self.store.event('REAL_ADOPTED_REFIT', dict(symbol=p['symbol'], stop=p['stop'], stop_pct=pct, take_pct=p.get('take_pct')))
        self.save()

    def adopt_stop_pct(self, symbol, entry, row):
        """Stop of a position taken over: the «Скальп 15» rule (scalp_stop_atr15 x ATR15, scalp_stop_min_pct ..
        scalp_stop_max_pct) from the engine, scalp_stop_max_pct while the coin's history is not loaded; always inside
        the liquidation price (a position opened by hand may have another leverage)."""
        s = self.settings
        pct = None
        if self.stop_hint:
            try:
                pct = self.stop_hint(symbol)
            except Exception:
                pct = None
        if pct is None or not pct == pct or pct <= 0:
            pct = s.scalp_stop_max_pct
        liq = float(row.get('liquidationPrice') or 0)
        if liq > 0:
            pct = min(pct, 0.8 * 100 * abs(entry - liq) / entry)
        return round(pct, 3)

    async def cancel_foreign_orders(self, p):
        """Orders on the coin that are not the bot's (e.g. a stop set by hand in the app before the bot took the position
        over): cancelled once the bot's own stop is confirmed, so the bot alone manages it and «Запустить» is not refused."""
        gone = []
        try:
            for r in await self.client.call('GET', '/fapi/v1/openOrders', {'symbol': p['symbol']}):
                if r.get('symbol', p['symbol']) == p['symbol']:
                    await self.client.call('DELETE', '/fapi/v1/order', dict(symbol=p['symbol'], orderId=r['orderId']))
                    gone.append(r.get('type', 'ORDER'))
            for r in await self.client.call('GET', '/fapi/v1/openAlgoOrders'):
                if r.get('symbol') == p['symbol'] and r.get('clientAlgoId') != p['guard']:
                    await self.cancel_algo(r['clientAlgoId'])
                    gone.append(r.get('orderType') or r.get('type') or 'STOP')
        except LiveError as exc:
            self.store.event('REAL_ADOPT_ORDERS_LEFT', dict(symbol=p['symbol'], error=str(exc)[:200]))
        if gone:
            self.store.event('REAL_ADOPT_ORDERS_CANCELLED', dict(symbol=p['symbol'], orders=gone))

    async def book_close(self, p, now):
        fills = await self.client.call('GET', '/fapi/v1/userTrades',
                                       dict(symbol=p['symbol'], startTime=int(p['opened'] * 1000) - 5000, limit=1000))
        fills = [r for r in fills if r.get('positionSide', 'BOTH') == p['position_side']]
        net = sum(float(r['qty']) * (1 if r['side'] == 'BUY' else -1) for r in fills)
        if not any(r['orderId'] == p['entry_order_id'] for r in fills) or abs(net) > 1e-9:
            first = p.setdefault('flat_seen', now)
            if now - first < 120:           # Binance shows the closing fill a few seconds after the position is flat
                return
            self.store.event('REAL_FILLS_INCOMPLETE', dict(symbol=p['symbol']))
        if p.get('guard'):
            await self.cancel_algo(p['guard'])
        if p.get('take_order'):                   # owner 1.11 stage 1c: the take order of a closed trade goes too
            await self.cancel_order(p['symbol'], p['take_order'])
        if p.get('trail_algo'):                   # owner 21.11 «Канал»: the trailing take of a closed trade goes too
            await self.cancel_algo(p['trail_algo'])
        for r in (p.get('s3_rungs') or []) + [p.get('s3_resc')]:     # owner 22.11 «Стакан v3»: its takes left on the coin
            if r and r.get('cid') and not r.get('done'):
                await self.cancel_order(p['symbol'], r['cid'])
        rates = {}
        for r in fills:
            a = r.get('commissionAsset')
            if a and a != 'USDT' and a not in rates:
                try:
                    rates[a] = float((await self.client.call('GET', '/fapi/v1/ticker/price', {'symbol': a + 'USDT'}, signed=False))['price'])
                except (LiveError, KeyError, ValueError):
                    rates[a] = None
        fees = sum(float(r['commission']) * (1 if r.get('commissionAsset') == 'USDT' else (rates.get(r['commissionAsset']) or 0)) for r in fills)
        gross = sum(float(r['realizedPnl']) for r in fills)
        funding = 0.0
        try:
            income = await self.client.call('GET', '/fapi/v1/income', dict(symbol=p['symbol'], incomeType='FUNDING_FEE',
                                                                           startTime=int(p['opened'] * 1000), limit=1000))
            funding = sum(float(r['income']) for r in income if r.get('asset') == 'USDT')
        except LiveError:
            pass
        # closing side, not «every order but the entry»: a position taken over or resized by hand has several entry orders
        exits = [r for r in fills if r['side'] == ('SELL' if p['side'] == 'LONG' else 'BUY')]
        qty = sum(float(r['qty']) for r in exits)
        exit_price = sum(float(r['price']) * float(r['qty']) for r in exits) / qty if qty else None
        took = p.get('take_order_id') is not None and any(r['orderId'] == p['take_order_id'] for r in exits)
        reason = p.get('close_reason') or (ladder.take_reason(p) if took else None)
        if reason is None:
            # owner 23.11 «А кем закрыта если не ботом?»: Binance itself says who sent the last closing order (its client ID)
            reason = by_client_id(p, await self.closer_id(p, exits)) or self.closed_by(p, exit_price)
        if not p.get('close_reason') and p.get('trail_algo') and exit_price and \
                (1 if p['side'] == 'LONG' else -1) * (exit_price - p['entry']) > 0:
            reason = 'TAKE_TRAIL'                 # owner 21.11 «Канал»: the trailing take on Binance closed it in profit
        pnl = gross - fees + funding
        d = 1 if p['side'] == 'LONG' else -1
        trade = {k: v for k, v in p.items() if k not in ('closing', 'flat_seen')}
        trade.update(closed=now, exit=exit_price, reason=reason, gross=gross, fees=fees, funding=funding, pnl=pnl,
                     pnl_pct_margin=100 * pnl / p['margin'],
                     move_pct=100 * d * (exit_price / p['entry'] - 1) if exit_price else None,
                     fills=[{k: r.get(k) for k in ('orderId', 'price', 'qty', 'commission', 'commissionAsset', 'realizedPnl', 'time')} for r in fills])
        self.store.add_trade(trade)
        self.state['positions'].pop(p['symbol'])
        # owner 28.10: a trade closed because a new entry model took over leaves the coin free for the new model
        if reason != 'MODEL_CHANGE' and (PAUSE_AFTER_LOSS_S if pnl < 0 else PAUSE_AFTER_CLOSE_S):
            until = now + (PAUSE_AFTER_LOSS_S if pnl < 0 else PAUSE_AFTER_CLOSE_S)
            self.state['pauses'][p['symbol']] = max(self.state['pauses'].get(p['symbol'], 0), until)
        self.state['pauses'] = {s: u for s, u in self.state['pauses'].items() if u > now}
        # any losing trade the bot closed counts, the exchange stop and the exit AI alike (owner 27.10); also when it was
        # booked right after a restart, before entries came back on
        if reason in ('STOP', 'TRAIL', 'AI_EXIT', 'EXCHANGE_CLOSE') and pnl < 0 and self.limits.stop_after_stop \
                and (self.armed or self.store.get('entries_on')):
            self.disarm(protective=True)
            how = {'STOP': 'стоп на бирже', 'TRAIL': 'трейлинг-стоп', 'AI_EXIT': 'выход ИИ'}.get(reason, 'закрыта не ботом')
            self.note = f'Остановлено после стопа: убыточная сделка {p["symbol"].removesuffix("USDT")} ({how}, {pnl:+.2f} USDT), ' \
                        'ваша настройка. Нажмите «Запустить», чтобы продолжить'
            self.store.event('REAL_STOPPED_AFTER_STOP', dict(symbol=p['symbol'], pnl=pnl, reason=reason))
        self.save()
        self.store.event('REAL_CLOSE', dict(symbol=p['symbol'], reason=reason, pnl=pnl))

    async def closer_id(self, p, exits):
        """Client ID of the order that made the last closing fill (one query; None when Binance does not answer)."""
        if not exits:
            return None
        last = max(exits, key=lambda r: (r.get('time') or 0, r['orderId']))
        try:
            o = await self.client.call('GET', '/fapi/v1/order', dict(symbol=p['symbol'], orderId=last['orderId']))
        except LiveError:
            return None
        cid = (o or {}).get('clientOrderId') if isinstance(o, dict) else None
        return str(cid) if cid else None

    @staticmethod
    def closed_by(p, exit_price):
        """A position the bot did not close itself: its stop on the exchange, or a close from outside (the owner in the
        Binance app, the exchange). Honest statistics need the difference: a trade that ended far from the stop, in
        profit, is not a stop (audit 27.10). Stop fills can slip past the level, which stays on the stop side here."""
        d = 1 if p['side'] == 'LONG' else -1
        if exit_price is None or d * (exit_price - p['stop']) <= abs(p['stop']) * 0.003:
            return stop_reason(p)
        return 'EXCHANGE_CLOSE'

    async def loop(self, wait=20):
        """Connect the saved key (at start, and again every minute while it fails: e.g. the PC rebooted and the internet
        is not up yet; every 10 min for other errors), entries back on only if they were on before; keep the account in
        sync and turn paused entries on again once the link to Binance works (owner 27.10)."""
        next_try = 0.0
        while True:
            if self.client is None and self.auto_connect and keystore.saved() and time.time() >= next_try:
                try:
                    await self.connect()
                    await self.resume('перезапуска' if self.link_down is None else 'обрыва связи')
                except Exception as exc:
                    if self.client is None:
                        net = isinstance(exc, LiveError) and exc.unknown
                        limited = isinstance(exc, LiveError) and getattr(exc, 'rate_limited', False)
                        if limited:
                            # owner 22.11 19:01 PC: the IP limit lifts by itself in a minute (or after Binance's own
                            # Retry-After for a ban); waiting 10 min kept «Запустить» grey long after it was over
                            wait = self.RETRY_LIMIT_S if exc.retry_after is None else \
                                min(self.RETRY_OTHER_S, max(self.RETRY_LIMIT_S, exc.retry_after + 5))
                            next_try = time.time() + wait
                            self.note = f'Binance временно ограничил запросы с этого ПК ({exc}); ключ подключится сам ' \
                                        f'через {max(1, round(wait / 60))} мин' + self.managed_note()
                        else:
                            next_try = time.time() + (self.RETRY_NET_S if net else self.RETRY_OTHER_S)
                            self.note = f'Сохранённый ключ не подключился ({exc}); пробую снова через {1 if net else 10} мин' + \
                                self.managed_note()
            await asyncio.sleep(wait)
            if not self.client:
                continue
            try:
                await self.read_brackets()
                async with self.lock:
                    await self.reconcile()
            except Exception as exc:
                if self.armed or self.state['positions'] or self.link_down:
                    self.error(exc)
                continue
            if self.link_down and not self.armed:
                await self.resume('обрыва связи')

    async def shutdown(self):
        self.armed = False
        self.save()
        if self.client:
            await self.client.close()
