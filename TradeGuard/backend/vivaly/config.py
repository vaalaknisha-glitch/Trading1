"""Settings of the new AI bot (owner's decisions 25.10.2026).

No fixed ATR stop, take, time limit, trailing, spread filter or per-coin loss pause: the entry AI picks side and
stop, the exit AI decides when to close. Kept: break-even at +1R, 15 min pause on a coin after any closed paper trade (owner 27.10),
one trade per coin, honest fees/slippage/funding.
"""
import os
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get('VIVALY_HOME') or ROOT / 'data' / 'vivaly')    # the env: a replay run from a copy of the code
PORT = 8800

# Stop distances (% of entry price) the entry AI chooses from. Not a rule: the AI scores every level for every
# candidate and takes the one with the best expected result after costs.
STOP_GRID_PCT = (0.4, 0.6, 0.9, 1.3, 2.0, 3.0, 4.5, 7.0)
TIMEFRAMES = (1, 5, 15, 60, 240)

# Owner 19.11.2026 01:57 PC (thread «Очистить пульт под новые стратегии»): every strategy until 19.11 is CONSERVED. Its code,
# settings, models and trades stay (git branch archive/strategii-2026-11-19; the trades stay in the bases as history), but it
# does not run: no scanner, no paper account, no entry, no exit, not on the panel, and real never takes it (Real.open refuses
# every strategy outside REAL_ACTIVE). A saved setting (kv 'settings') cannot switch a conserved strategy on. Bringing one
# back = remove its key here and add it to REAL_ACTIVE, in its own PR.
CONSERVED = frozenset({
    'scalp',          # ИИ входа «1 к 3» (paper S/O/F/B accounts, A/B legacy)
    'contra',         # «Контр-пробой» (K, K2)
    'wick',           # «Шпильки + фильтр» (W)
    'cascade',        # «Каскадный лонг» (L)
    'fundshort',      # «Шорт после фандинга» (G)
    'urovni',         # «Уровни v5т» (V)
    'urovni_st',      # «Уровни v5т + стакан» (X)
    'urovni_dv',      # «V+» (U)
    'urovni_wz',      # «V широкие зоны» (P)
    'urovni_sr',      # «Шорт от уровня после роста» (J)
    'emashort',       # «Шорт над EMA100 4ч» (E)
    'stakan',         # «Лесенка по стакану» (C, C2, C3)
    'stakan_fade',    # «Возврат после съедания стены» (R)
    # Owner 27.11.2026 00:44 PC (thread «Убрать минусовые стратегии из пульта»): «там все в минусе и результаты плохие» — the
    # five strategies of 20–25.11 are conserved the same way (code, settings, models and trades stay; their PC services
    # stakan3_live.py / lozhnyj_live.py are not started by the bot any more, the S3 nightly retrain goes with its service)
    'treug',          # «Треугольник v61: возврат к дальнему уровню» (T6)
    'kanal',          # «Канал: модель 20 %» (KN, weekly kanal_train)
    'stakan3',        # «Стакан v3: 104 монеты» (S3, PC service stakan3_live.py)
    'podzhatie',      # «Поджатие (ProScalping)» (PZ)
    'lozhnyj',        # «Ложный перелом» (LP, LP2, PC service lozhnyj_live.py)
    # Owner 27.11.2026 11:22 PC (thread «Обсуждение бота»): «Бумажный бот тоже выключи … можешь его удалить из трейдинговой
    # панели» — the net is conserved the same way (code, the 5 nets, settings and the NS29 trades stay; the bot does not start
    # the PC service ns29_live.py any more)
    'ns29',           # «Нейросеть НС-29» (NS29, PC service ns29_live.py)
})
# The strategies real may take at all (a hard list, checked at the order itself). Empty = real opens nothing, whatever the
# panel choice. A new strategy joins here only when the owner approves it for real.
# Owner 19.11.2026 03:13 PC: 'treug' may reach real — the entry and the take only, the owner sets the stop himself; real still
# takes it only when ticked in the panel and real is armed by the owner. Owner 20.11 04:07 PC: 'treug' is now «Треугольник v61»
# (v35 / p72 removed)
# Owner 21.11 15:14 PC: 'kanal' («Канал: модель 20 %») may reach real too — the limit, the trailing take on Binance, no stop of
# the strategy (only the emergency stop before the liquidation); only when ticked and armed by the owner
# Owner 22.11 17:43 PC: 'stakan3' («Стакан v3: 104 монеты») may reach real — the limit, the ladder of limit takes, BE and
# pull-up, ½ at BE; no stop of the strategy (only the emergency stop before the liquidation); only when ticked and armed
# Owner 27.11 00:44 PC: treug / kanal / stakan3 conserved (see CONSERVED) -> real takes nothing until a new strategy is approved
# Owner 27.11.2026 02:14 PC (thread «Запустить НС-29 в пульте на бумаге и реале»): 'ns29' («Нейросеть НС-29») may reach real —
# entry at market, stop k x ATR(1h) <= 9 % (never beyond the liquidation), take 2 stops as a resting limit, 48 h; only when
# ticked in the panel and armed by the owner (never in «Авто»)
# Owner 27.11 11:22 PC: 'ns29' conserved too (see CONSERVED; real was never armed for it) -> real takes nothing again
REAL_ACTIVE: frozenset = frozenset()
# Owner 19.11: the panel's statistics (paper and real) count from here: 2026-11-19 00:00 PC (older trades stay in the bases)
CLEAN_SINCE = 1795039200.0


class Account(BaseModel):
    name: str
    margin: float = Field(gt=0)          # USDT per trade
    leverage: float = Field(ge=1, le=50)
    max_positions: int = Field(10, ge=1, le=50)


class Settings(BaseModel):
    # Owner 26.10: the coins are chosen by volatility (mean daily range over vol_days), among coins with a median
    # daily turnover of at least min_turnover_usdt (honest slippage); the same rule for every past day (universe.py).
    # Owner 1.11 («Контр-пробой») asked for every coin with the turnover; on the history that gave +0.07 % per trade against
    # +0.47 % on the top 100 by range (contra_check 1.11), so the list stays the top 100 by range
    universe_size: int = Field(100, ge=10, le=600)
    min_turnover_usdt: float = 10e6
    vol_days: int = 14
    min_listing_days: int = Field(30, ge=0)          # owner 28.10: coins younger than about a month are not traded
    accounts: list[Account] = [
        Account(name='A', margin=100, leverage=1),
        Account(name='B', margin=10, leverage=5),
    ]
    # Bybit fees agreed by the owner 25.10 (Binance is cheaper: 0.05/0.02), plus slippage on market orders.
    taker_fee: float = 0.00055
    maker_fee: float = 0.0002
    # Owner 26.10: a bit more slippage in paper and training until real trades show the per-coin truth (was 0.0002)
    slippage: float = 0.0005
    maintenance_margin: float = 0.005    # liquidation estimate for isolated margin
    # Middle selectivity (owner 25.10): enter when the AI expects at least this net result after costs.
    min_edge_pct: float = 0.10
    # Owner 26.10: gated recipes also need this plain net result after costs (not "better than the typical coin")
    min_net_pct: float = 0.0
    # Owner 26.10 (thread "Fix stop placement for scalping"): the AI may not pick a stop narrower than this many
    # 15-minute ATRs of the coin (feature m15_atr_14). Paper 26.10: half of the stops at <= 1.5 ATR15 were hit in
    # minutes; on 80 coins x 10 days ordinary noise reaches 1 ATR15 within 30 min in 25 % of cases, 2 ATR15 in 5 %.
    # 0 = no floor. Training reports the 48 h test also with STOP_FLOOR_CHECK floors, so the number can be revised.
    stop_floor_atr15: float = Field(2.0, ge=0)
    be_at_r: float = 1.0                  # break-even after +1R (R = distance to the AI stop)
    # Owner 19.11: be_price_pct / be_stop_share / be_near_stop_pct now only set the be_trigger a conserved book rule
    # (C/R slow_exit) reads; paper and real no longer move any stop to break-even by them.
    # (History) Owner 10.11 17:43 PC: break-even for EVERY trade, paper and real alike (rules and AI): once the price is
    # be_price_pct % in our favour the stop moves to the entry + the round trip (0 = the old rule alone: +1R, which
    # «Скальп 15» never reaches). Per-second replay 04-10.11: R +0.22 -> +0.12 %/trade, trades not in minus 65 -> 76 %;
    # C 25 -> 40 %. The owner wants the share of trades without a loss, not the mean.
    be_price_pct: float = Field(0.3, ge=0)
    # Owner 11.11 16:03 PC («да, делай как предложил»): break-even as a SHARE OF THE STOP for the strategies with a near
    # stop. Per-second replay 04-10.11: with a 1-1.5 % stop the price breathes +-0.3 % around the entry, so +0.3 % is noise
    # and break-even cuts the winners (fade of a break with flow >= 20x: +0.19 -> 0.00 %/trade; of the 44 trades it closed
    # 61 % were in plus at 15 min and only a quarter would have reached the stop); with a far stop (V/J/P -8 %, E -9 %) one
    # saved stop pays for a dozen knocked-out trades. Rule: stop nearer than be_near_stop_pct -> the trigger is
    # max(be_price_pct, be_stop_share x stop); stop be_near_stop_pct or farther -> be_price_pct as before. 0 = off.
    be_stop_share: float = Field(0.5, ge=0, le=1)      # trigger = this share of the stop distance (near stops)
    be_near_stop_pct: float = Field(3.0, ge=0)         # a stop nearer than this is «near»
    # (be_delay_s, the delay of the always-on break-even, went with it on 19.11.)
    # the FLOW_SLOW close of the book rules (conserved C/C2/C3, R) not before this many seconds after the entry: the
    # burst of the first minute would be the peak and the exit would fire at minute 1 (HOT +1.9 instead of +5.4)
    flow_exit_delay_s: int = Field(300, ge=0)
    # Owner 19.11.2026 02:49 PC (thread «Удалить выход «защита, работает всегда»»): the ONE exit for every open trade
    # (10.11 #323-#337: break-even at +be_price_pct, the stop behind the nearest dense band, FLOW_SLOW) is REMOVED — paper
    # and real alike, no break-even or book trail on top of a strategy's own exit. A new strategy brings its own exit.
    # Owner 27.10: paper has no loss pause; after ANY closed paper trade (stop, break-even, exit AI, manual) the coin is
    # not entered again in that account for this long (paper 26-27.10: 30 of 283 exit AI closes were reopened on the
    # same coin within 90 s, paying the round trip again). The training portfolio uses the same pause. Real keeps its
    # own 1 h pause after a losing trade (real.py).
    # Owner 1.11 (16:40 PC, plan «путь к $1500»): no pause after a trade at all, paper and real (0 = off; was 900 s).
    pause_after_close_s: int = Field(0, ge=0)
    decision_every_s: int = 300          # entry decisions on closed 5m boundaries
    exit_every_s: int = 60               # exit loop every minute; the exit AI decides at labels.checkpoint_minutes
    exit_margin_pct: float = 0.3         # closing threshold until training has picked one (champion.json exit_threshold)
    label_horizon_min: int = 360         # entry labels: hold with stop/BE up to 6 h (labelling only, not a trade limit)
    # Owner 26.10 (thread "Choose new AI models and training approaches"): three entry targets compete as recipes.
    # goal: plain net result after costs (no typical coin subtracted), the trade held with stop / break-even up to
    # goal_horizon_min; fast: +fast_take_pct net before the stop within fast_horizon_min (else closed at market).
    # fast only shapes what the entry AI learns; its trades are ordinary ones (stop, break-even, exit AI, no take or
    # time limit, owner 26.10) and are scored as such (train.trade_of).
    goal_horizon_min: int = 720
    fast_take_pct: float = Field(1.0, gt=0)
    fast_horizon_min: int = Field(15, ge=5)
    # Owner 28.10: goals 1 and 2 learn how good the entry was within its first hour: the trade with stop / break-even,
    # closed at market after this many minutes, no exit AI (its trailing noise made good entries look bad). Their
    # trades on the tests are still ordinary ones (stop, break-even, exit AI), scored with label_horizon_min /
    # goal_horizon_min.
    entry_label_min: int = Field(60, ge=5)
    # Owner 28.10, goal 4 (only what the entry AI learns, the trades are closed by the exit AI like the others): a grid
    # of grid_parts equal take orders at +1, +2 ... x grid_step_pct net, the stop one step behind the last take
    # (first take -> break-even), the rest closed at market after entry_label_min (labels.grid_labels).
    grid_parts: int = Field(50, ge=1)
    grid_step_pct: float = Field(1.0, gt=0)
    exit_horizon_min: int = 240          # exit labels: value of holding 4 h more
    # Owner 26.10 (audit): a fast big result is good, a long hold to break-even is bad, a long hold is not good just
    # because it ends in a big result. Training values every trade as net result minus this much per hour held (the
    # slot could have been used for other trades); recipes with other values compete, the statistics decide.
    hold_cost_pct_per_h: float = 0.05
    exit_trade_min: int = 720            # exit AI learns and is checked on trades up to 12 h old (entry labels: 6 h)
    train_every_s: int = 3600
    train_days: int = 30
    # Owner 26.10 (audit): not one 6 h window. Recipes are compared on the last 48 h none of them saw (portfolio of at
    # most 10 positions, one per coin) and, once they have 24 h of it, on what their deployed models did in the hours
    # after they were trained (last 72 h). The winner is retrained up to now - 6 h before it trades.
    test_hours: int = 48
    ledger_hours: int = 72
    ledger_min_hours: int = 24
    switch_margin_pct: float = 0.1       # owner 26.10: a recipe replaces the current one only when its mean per trade
                                         # is better by this many %
    # Owner 26.10 (three entry targets): recipes trade at different frequencies and hold times, so they are compared on
    # % of the deposit per day (deposit = 10 equal positions); a recipe replaces the current one when better by this
    switch_margin_day_pct: float = 0.1
    history_days: int = 21               # minutes kept in memory per coin (4h indicators need ~9 days)
    # Owner 29.10 (audit П4): the entry round computes the coins' features in this many processes (PC: 12 logical CPUs;
    # training runs beside it every scalp_train_every_s). 4 threads took ~14 s after the minute close. 0 = threads as before.
    feature_processes: int = Field(8, ge=0, le=32)
    history_parallel: int = 8            # coins loaded at once after a restart (until 27.10 one at a time: ~5 min)
    # Owner 26.10: also train on long history (other market regimes): a year is downloaded in the background in
    # 30-day steps after the normal history; variants 60 ... 360 days join as their history arrives, retrain every
    # 2 days (owner 28.10: was 12 h; every long variant was negative and a run took ~3 h of CPU; and after every new
    # 30 days) and compete with 7/14/30 every hour.
    long_days: int = 365
    long_every_s: int = 172800
    # Owner 28.10 (speed): the long run is off: all its variants lost on the new hours (-2 ... -11 % of the deposit a
    # day, never above zero). Off = no long run and the hourly one neither tests nor ranks the long variants.
    long_training: bool = False
    deep_parallel: int = 16              # coins downloaded at once for the long history (owner 27.10: 16; 1 took ~30 s/step)
    deep_retry_s: int = 900              # a coin whose download failed (connection, DNS) is tried again after 15 min

    # Owner 28.10: a trailing stop of the exit AI is never closer than this many round-trip costs (5 x 0.21 % = 1.05 %)
    # to the best price; 0.3-0.6 % closed most trades within 1-3 minutes on noise and the fees ate the result.
    trail_min_costs: float = 5.0
    # Owner 28.10: when a new entry model takes over, the open trades of older models are closed at market (reason
    # MODEL_CHANGE, no coin pause) and the new model opens its own. 'version': every new model (hourly retrain too),
    # 'recipe': only when another recipe wins, 'off': never. new_model_close_real: the same for the real account.
    # Owner 29.10: off on paper and real; a trade of an older model stays with the exit AI (up to 60 min in «Скальп 15»).
    new_model_close: Literal['version', 'recipe', 'off'] = 'off'
    new_model_close_real: bool = False

    # Owner 28.10 (project chat, agreed spec): ONE entry goal «Скальп 15» replaces the entry goals 1-4 and the exit
    # goals (their code is kept, switched off: entry_mode 'goals' brings them back). The entry AI learns, every minute
    # per coin and for LONG and SHORT, the net result after costs of a trade closed at market scalp_hold_min minutes
    # after the entry, or at its hard stop when that comes first: scalp_stop_atr15 x the coin's 15-minute ATR, at least
    # scalp_stop_min_pct and at most scalp_stop_max_pct of the price. Losses count x scalp_loss_mult, stop-outs x
    # scalp_stop_mult, profits as they are (regression, the bigger the better, no take grid). An entry needs a
    # prediction of at least scalp_min_pred_pct. Training every scalp_train_every_s builds one entry model per version in
    # scalp_days (trained on the last 7 / 14 / 30 days). Every version trades on paper at once, each on its own account
    # S7 / S14 / S30: at most scalp_positions at once, scalp_leverage x, each position scalp_deposit_share of
    # scalp_paper_deposit (no reinvest, owner 28.10). Real trades ONE version, the best on paper (engine.real_version):
    # before paper trades the best on the scalp_test_hours check no model saw, then the % of deposit since the launch,
    # after scalp_pick_window_h the last scalp_pick_window_h hours; once versions have scalp_pick_min_trades trades only
    # those compete and the real version changes only for a lead of scalp_pick_margin_pct % of deposit. Real uses the
    # owner's own real settings (margin, leverage, «активные боты»). No break-even, no trailing (owner 28.10).
    # The exit AI (scalp.py, one for all versions) may hold a trade up to scalp.EXIT_MAX_MIN (60) minutes. Decision rows
    # every scalp_every_min minutes (4: every phase of the 5 and 15 minute candles).
    # Owner 1.11 (13:02 PC, thread «Найти прибыльную стратегию скальпинга»): «Контр-пробой» (K, K2) is conserved in its turn
    # and the AI (entry, entry evaluator, exit AI, exit evaluator, accounts O7 / O14 / O30 and the shadows) is back:
    # entry_mode 'contra' brings the rule back.
    entry_mode: Literal['contra', 'scalp15', 'goals'] = 'scalp15'
    # Owner 3.11 (06:38 PC): «1 к 3» (the entry AI, paper O7 and its real entries) is conserved: it lost the deposit. False =
    # the entry AI does not load, train or trade; only the rules trade (paper and real). Its code, models and
    # trades stay; True brings it back.
    scalp_ai: bool = False
    # Owner 2.11 (13:15 PC), strategy «1 к 3»: the trade is the stop (scalp_stop_atr15 = 1 x ATR15) and a take at scalp_rr x
    # the stop (a resting limit), closed at minute scalp_time_limit_min (240) at the latest; nothing else (no 0.28 take, no
    # ladder, no break-even, no minute-5 rule, no spike, no exit AI, no evaluator). The entry AI learns exactly that trade
    # (scalp_label_rules: scalp.rule_path, its net % after fees, slippage and funding, no penalties: loss / stop mult 1) and
    # enters above 0 (scalp_min_pred_pct). scalp_hold_min = the label's reach (240). Paper starts again (scalp_plan).
    # The rules before: vivaly_defaults.PLAN_1_11 in the tests (scalp_rr None, scalp_label_rules False, ...).
    scalp_rr: float | None = Field(3.0, gt=0)          # take = scalp_rr x the stop, no ladder; None = take / ladder of 1.11
    scalp_label_rules: bool = True                     # entry label = the live-rule trade (rule_path); False = 15 min / stop
    scalp_exit_ai: bool = False                        # the exit AI closes trades (paper, real, checks); False = only the rules
    scalp_plan: str = 'rr3'                            # a new value starts the paper accounts again (paper.reinvest_since)
    scalp_hold_min: int = Field(240, ge=2, le=240)
    scalp_stop_atr15: float = Field(1.0, gt=0)
    scalp_stop_min_pct: float = Field(0.4, gt=0)
    scalp_stop_max_pct: float = Field(10.0, gt=0)
    # owner 29.10 (audit П5): no entry when the stop (scalp_stop_atr15 x ATR15) is wider than this % of the price; paper,
    # real and training alike (such rows are not learned or tested either). QUSDT 28-29.10: 2 stops at 10 % x 5x cost
    # -45 USDT, more than its 7 winning trades made. None = off.
    scalp_skip_stop_pct: float | None = 8.0
    scalp_loss_mult: float = Field(1.0, ge=1)          # owner 2.11: no penalties (was 2)
    scalp_stop_mult: float = Field(1.0, ge=1)          # owner 2.11: no penalties (was 3)
    # Owner 29.10 (07:34 UTC, year walk-forward 29.09-27.10): S7 / S14 / S30 enter from -0.2 (was +0.5). The prediction is
    # on the penalised label scale (median about -0.5): above about -0.4 the real net was positive in every version and
    # week, +0.5 gave only 3-108 trades. Owner 30.10: with scalp_eval on nobody trades from it any more (the evaluator
    # decides); it stays for the version rows of the check (K- / K+) and as the rule with scalp_eval off.
    scalp_min_pred_pct: float = 0.0                    # owner 2.11: honest «above 0» (was -0.2 on the penalised scale)
    # Owner 28.10 (19:14 PC): every version also trades on paper WITHOUT the threshold, accounts F7 / F14 / F30: entry on
    # any prediction above scalp_free_min_pred_pct (0: any expected profit), deposit scalp_free_deposit, same positions /
    # leverage / exit AI / coin pause as S7 / S14 / S30 (was one account F for the real version). They never steer real
    # or the choice of the real version. None switches them off.
    scalp_free_min_pred_pct: float | None = None       # owner 2.11: off (was 0.0)
    scalp_free_deposit: float = Field(500.0, gt=0)
    # Owner 28.10 15:55 UTC (few trades, he wants to see real work): real takes the signals of ALL versions above
    # scalp_real_min_pred_pct (0: any expected profit, no +0.5 % threshold); one coin once, the higher prediction wins.
    # 'best' = only the version real_version picks, from scalp_min_pred_pct (the scheme before).
    # Owner 29.10 (11:34 PC): 'fixed' = only version scalp_real_days (7 days), from scalp_real_min_pred_pct (-0.2, as
    # paper S7). In 'all' the threshold is "above", in 'fixed' "at least" (like the paper accounts).
    # Owner 29.10 (17:52 PC): 'mean' = real takes ONE of the versions scalp_real_pick_days (7 / 14), strictly above
    # scalp_real_min_pred_pct (0.0), the one whose 48 h check held by the exit AI above 0 (the grey row «выше 0 %, держит
    # ИИ выхода») gives more net % per trade after fees; re-picked after every training. No trades / a tie: keep the current.
    # Owner 30.10 (14:38 PC): 'eval' = real takes the evaluator's signals of every version, like O7 / O14 / O30; one coin
    # once, the higher evaluator score wins. Needs scalp_eval. Margin, leverage and places stay real's own settings.
    scalp_real_versions: Literal['all', 'best', 'fixed', 'mean', 'eval'] = 'fixed'   # owner 2.11: no evaluator (was 'eval')
    # Owner 30.10 (21:30 PC): which version's entries real takes, a button in the panel (real.py keeps his choice), this is
    # only the start value: 30 days (K- 0.13 there). 0 = every version. Same entry and exit logic as paper O<d>, the rule
    # scalp_eval_version_min_trades stays; open trades are not touched when it changes.
    scalp_real_entry_days: int = 7      # owner 1.11: one version (7 days) until the year model of stage 3
    scalp_real_days: int = 7
    scalp_real_pick_days: list[int] = [7, 14]
    # Owner 30.10 (01:59 PC, audit C-1): a version takes part in that choice only with at least this many trades on the
    # check (29.10 night: 14 days won on 4 trades +1.52 % against 7 days on 20 trades +0.41 %: noise)
    scalp_real_pick_min_trades: int = Field(10, ge=1)
    scalp_real_min_pred_pct: float = 0.0
    # Owner 1.11 (16:10 PC): paper = ONE trade at a time on the whole account, 100 USDT margin, 10x, profit reinvested
    # (scalp_reinvest); was 10 trades x 50 USDT, 5x. Real keeps the owner's own settings.
    scalp_positions: int = Field(1, ge=1, le=10)
    scalp_leverage: int = Field(10, ge=1, le=20)
    scalp_deposit_share: float = Field(1.0, gt=0, le=1)
    # Owner 1.11: the margin of a paper trade = deposit + every closed trade's result of that account since the switch
    # (kv 'reinvest_since', set at the first start of this code); never below 1 USDT. False = fixed margin.
    scalp_reinvest: bool = True
    scalp_paper_deposit: float = Field(100.0, gt=0)     # paper account S (owner 2.11: 100 USDT, was 500)
    scalp_train_every_s: int = Field(3600, ge=600)       # owner 29.10 21:37 PC: every hour, all versions (was 2 h, before 30 min)
    # owner 29.10 21:37 PC: the versions 7 / 14 / 30 (S, F, real) and the exit AI also learn the live order book,
    # liquidations and premium (train.LIVE_ONLY; recorded since 26.10 00:16 PC, empty in older rows): such a feature
    # enters when known on at least this share of the training rows (was train.LIVE_MIN_FINITE 0.8, ~1.11 for d7)
    scalp_live_min_finite: float = Field(0.02, ge=0, le=1)
    scalp_every_min: int = Field(4, ge=1)
    scalp_test_hours: int = Field(48, ge=6)
    # Owner 1.11 (16:40 PC): ONE entry version; 14 and 30 days are mothballed (a list [7, 14, 30] brings them back).
    # Temporary 7 days until the year model (plan stage 3) wins its shadow day.
    scalp_days: list[int] = [7]
    # Owner 29.10 (20:48 PC): the champion rule for the entry models. Every training also checks each version's working
    # model (its checking model, which learned before its own test and so never saw today's scalp_test_hours) on the
    # same test as the new one. The new model replaces it only with at least scalp_champion_min_per_day trades a day on
    # the test and a mean net % per trade (of the price, after fees) at least scalp_champion_margin_pct higher; a
    # champion below that many trades counts as 0 %. Otherwise the version keeps its model. False: every training
    # replaces the models (the scheme before).
    scalp_champion: bool = True
    scalp_champion_min_per_day: float = Field(5.0, ge=0)
    scalp_champion_margin_pct: float = Field(0.1, ge=0)
    # Owner 29.10 (23:09 PC), the ENTRY models only (the exit AI keeps scalp_champion_min_per_day): a new entry model
    # also needs at least scalp_champion_entry_min_per_day trades a day on the test (10 = 20 in 48 h) and two hard bars
    # on its test trades (15 minutes after entry, scalp.k_coefs): mean K- (how far the price went against the trade, in
    # parts of its own stop, 1 = stop) at most scalp_champion_k_minus_max and mean K+ (how far it went our way, in parts
    # of the take = 2 stops, 1 = take) at least scalp_champion_k_plus_min; None = that bar off. When a version keeps its
    # model (the new one did not pass), the next training still waits the full scalp_train_every_s (owner 30.10 22:01 PC:
    # always once an hour, the 30-minute retry loaded the PC too much).
    scalp_champion_entry_min_per_day: float = Field(10.0, ge=0)
    scalp_champion_k_minus_max: float | None = None   # owner 29.10 00:22 PC: the bars 0.3 / 0.9 off (were the defaults)
    scalp_champion_k_plus_min: float | None = None
    # Owner 29.10 (00:22 PC): K+ / K- against the working model, so the AI progresses step by step: the new entry model
    # needs a mean K+ above the working model's and a mean K- not above it (on the same test). False: no comparison.
    scalp_champion_k_relative: bool = True
    # Owner 30.10 (02:05 PC, audit C-2): 'k_plus' = a new entry model replaces the working one when it has at least
    # scalp_champion_entry_min_per_day trades a day on the test and a mean K+ at least scalp_champion_k_plus_step above
    # the working model's; the +scalp_champion_margin_pct % per trade and K- are no longer asked (they stay for the exit
    # AI). A working model below that many trades counts as none. 'full' = the rule before (bars, relative K, money).
    # Owner 30.10 (14:07 PC): 'deposit' = a new entry model replaces the working one with at least
    # scalp_champion_entry_min_per_day trades a day on the test and a total % of deposit over all test trades at least
    # scalp_champion_deposit_step above the working model's (a working model below that many trades counts as none), and
    # above it in both halves of the test. K+ stays on the panels as information.
    # Owner 30.10 (14:35 PC): with the evaluator on, these numbers come from the trades an O account would take on the test
    # (scalp.eval_hold: the working evaluator's and exit AI's checking models, both models of the comparison by the same
    # pair) and the minimum is scalp_champion_held_min_trades trades of the version. Without such a pair: the 15-minute test.
    scalp_champion_entry_rule: Literal['deposit', 'k_plus', 'full'] = 'deposit'
    scalp_champion_deposit_step: float = Field(0.1, ge=0)
    scalp_champion_held_min_trades: int = Field(10, ge=1)
    scalp_champion_k_plus_step: float = Field(0.01, ge=0)
    # Owner 30.10: the models no longer learn the 1-minute candles (train.MINUTE_BARS). True = a working entry or exit
    # model that still uses them counts as none: the first new model with enough check trades (entry: the
    # scalp_champion_entry_min_per_day, exit: scalp_champion_min_per_day) takes over, without the K+ / +0.1 % step.
    # False = the old models compete by the usual champion rule and stay until a new one beats them.
    scalp_champion_replace_minute: bool = True
    # Owner 29.10 (18:08 PC): two more paper versions B7 / B14 (7 and 14 days, no 30) on the same features PLUS the live
    # order book, liquidations and premium, which the other versions drop below train.LIVE_MIN_FINITE (recorded live
    # only since 26.10 00:16 PC, the Binance archive has none). In older rows of the window they are empty. Entry from
    # scalp_book_min_pred_pct (at least, like S); their check (the exam) is the last scalp_book_test_hours, so the
    # checking model has the recorded days before it. Same exit AI, positions, leverage and coin pause as S. Paper only:
    # they never steer real or the choice of the real version. None switches them off (owner 29.10 21:37 PC: off, the
    # order book, liquidations and premium went into the versions 7 / 14 / 30 and the exit AI, scalp_live_min_finite).
    scalp_book_min_pred_pct: float | None = None
    scalp_book_days: list[int] = [7, 14]
    scalp_book_test_hours: int = Field(24, ge=6)
    scalp_book_deposit: float = Field(500.0, gt=0)
    # Owner 30.10 (13:22 PC): the entry evaluator («ИИ-оценщик», scalp.py) decides the paper entries instead of a fixed
    # threshold. The entry AI gives candidates from scalp_eval_floor_pct; one evaluator, learned on such trades and their
    # real result under the exit AI, takes those it expects above scalp_eval_min_pct net. Accounts O7 / O14 / O30 replace
    # S and F (their trades are archived in vivaly.sqlite). Real keeps its own rule (scalp_real_*) until the owner moves it.
    # A new evaluator replaces the working one with at least scalp_eval_min_trades check trades (all versions together) and
    # scalp_champion_deposit_step % of deposit more in total and in both halves of the check; a working one below that many
    # trades counts as none.
    scalp_eval: bool = False                            # owner 2.11: the entry evaluator off (paper account S7)
    scalp_eval_floor_pct: float = -0.7                 # owner 1.11 20:07 PC: -0.7 (more trades for the evaluator); 19:12 PC: -0.49 (quiet market, no candidates at -0.4); 17:05 PC -0.4 (was -0.6)
    scalp_eval_min_pct: float = -0.1                   # owner 2.11 00:17 PC: -0.1 (evaluator v1 on live-rule labels took no trade above 0; was 0.0)
    scalp_eval_deposit: float = Field(100.0, gt=0)     # owner 1.11: 100 USDT, easy to count (was 500)
    # Owner 2.11 (00:37 PC): at least this many trades a day. Every training picks the evaluator's threshold itself: the
    # highest value not above scalp_eval_min_pct at which the working evaluator's 48 h check (one trade at a time, held by
    # the live rules) gives scalp_eval_min_per_day x 2 trades; none reaches it = every candidate from scalp_eval_floor_pct.
    # The picked threshold (meta eval_threshold, report evaluator.threshold) is the one paper, real and the check use.
    # None = the fixed scalp_eval_min_pct as before.
    scalp_eval_min_per_day: float | None = Field(30.0, ge=0)
    scalp_eval_min_trades: int = Field(20, ge=1)
    # Owner 30.10 (16:20 PC, point 2.6): a version enters through the evaluator (O<d>, its background accounts and real
    # alike) only with at least this many trades of its own on the evaluator's last 48 h check (the working evaluator's
    # checking model under the working exit AI); fewer = no entries of that version until a training gives it more.
    # No check numbers (a training without a check): no limit. 0 = off.
    scalp_eval_version_min_trades: int = Field(10, ge=0)
    # Owner 30.10 (14:39 PC): the exit evaluator («оценщик выхода», scalp.py): when the exit AI says close, it decides close
    # or hold on (paper and real alike). Replaces its working one (the first goes in with enough trades) by the
    # exit AI's rule: scalp_champion_min_per_day trades, scalp_champion_margin_pct % per trade more, in both check halves.
    scalp_exit_eval: bool = False      # owner 1.11 16:10 PC: the exit evaluator is switched off (code kept)
    # Owner 31.10 (03:29 PC): every trade of «Скальп 15» is closed at market at this minute at the latest, paper and real
    # alike, whatever the exit AI says (like the check, which ends at scalp.EXIT_MAX_MIN). None = no closing by time.
    scalp_time_limit_min: int | None = Field(240, ge=1)   # owner 2.11: 4 hours (1.11 17:05 PC: 60)
    # Owner 31.10 (13:55 PC): close on a spike. The mid price moved our way by at least scalp_spike_stop of the trade's stop
    # within scalp_spike_min minutes and the trade is above 0 after costs: closed at market (reason SPIKE), paper and real
    # alike, the exit evaluator is not asked. Best of 29 rules on the month replay with the timer: better on O7, O14, O30 and
    # real, in both halves. None = off.
    scalp_spike_stop: float | None = None               # owner 2.11: off (was 0.5)
    scalp_spike_min: int = Field(5, ge=1)
    # Owner 1.11 plan «путь к $1500», stage 1b (ladder.py), paper and real alike; % of the price; step = stop / scalp_stop_atr15
    # (the coin's usual 15-minute move). Take: max(scalp_take_min_pct, scalp_take_steps x step) from the entry, None = no take.
    scalp_take_min_pct: float | None = Field(0.28, gt=0)
    scalp_take_steps: float = Field(0.5, gt=0)
    # ladder when the take is above the minimum: break-even + scalp_be_net_pct after costs from +scalp_take_min_pct, then
    # scalp_lock_steps further a stop at + scalp_lock_net_pct, then trailing scalp_trail_steps behind the best price
    scalp_be_net_pct: float = 0.02
    scalp_lock_steps: float = Field(0.5, gt=0)
    scalp_lock_net_pct: float = 0.07
    scalp_trail_steps: float = Field(0.5, gt=0)
    # minute scalp_min5_min: below scalp_min5_deep_pct after costs closed (MIN5), below 0 the take moves to break-even
    # + scalp_be_net_pct (TAKE_BE); None = off
    scalp_min5_min: int | None = None                   # owner 2.11: off (was 5)
    scalp_min5_deep_pct: float = -0.6
    # entry filters (engine.scalp_filters): the coin gives scalp_need_leverage (known from Binance's brackets once a key is
    # connected), its 24 h turnover is at least scalp_min_volume_x x the position, no entry scalp_funding_skip_s before its
    # funding, none when a 1-minute candle of the last scalp_anomaly_min minutes spanned scalp_anomaly_atr x ATR15 or more.
    # None = that filter off.
    scalp_need_leverage: int | None = Field(10, ge=1)
    scalp_min_volume_x: float | None = Field(500.0, gt=0)
    scalp_funding_skip_s: int | None = Field(180, ge=1)
    scalp_anomaly_atr: float | None = Field(1.5, gt=0)
    scalp_anomaly_min: int = Field(5, ge=1)
    # Owner 1.11 plan stage 1c: limit orders, paper and real alike (maker fee, no slippage on a limit fill). Entry: a limit at
    # the best price of our side (bid of a long, ask of a short) living scalp_limit_entry_s; not filled -> missed (counted,
    # and followed for scalp_miss_follow_min minutes: «a good miss» reached the take a market entry would have had).
    # Take: a resting limit at the take (paper: filled once the price trades past it). False = at market as in stage 1b.
    scalp_limit_entry: bool = True
    scalp_limit_entry_s: int = Field(60, ge=5)
    # Owner 6.11 06:13 PC: a paper limit (entry or ladder rung) fills only on quotes at least paper_limit_delay_s after it
    # was placed: a real limit reaches Binance 0.9-1.9 s after the signal (AERO 6.11 03:14 PC: paper Y/W filled within 10 ms
    # on a sub-second wick, real missed). The ladder research used +1 s alike. 0 = the old instant paper fill.
    paper_limit_delay_s: float = Field(1.0, ge=0)
    scalp_miss_follow_min: int = Field(15, ge=1)
    scalp_limit_take: bool = True
    # Owner 31.10 (01:45 PC): the held loss in the exit AI's label grows with its size, in % of the price: below 1 % x1, from
    # 1 % x2, from 3 % x3, from 4 % x4 (was a flat x1 since 29.10: the exit AI held trades from +17 % of margin to the stop; a
    # flat x2 before that closed too early). Settings, so that a replay can try other values (paper and real: one exit AI).
    scalp_exit_held_edges: tuple[float, ...] = (1.0, 3.0, 4.0)
    scalp_exit_held_mults: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    # Owner 30.10 (13:53 PC): safeguards of the champion rule, entry and exit AI. Halves: the new model must also be better
    # in each 24 h half of the 48 h check (entry: total % of deposit, exit: mean net %; the full check keeps its own bars). Rollback:
    # the model a new one replaced trades on in the background, paper accounts PE<d> (previous entry model) and PX<d>
    # (the same entries, previous exit AI), hidden on the panels. Once both sides have scalp_rollback_trades trades, the
    # next training compares them: the new one worse by scalp_rollback_margin_pct % per trade or more goes back, else the
    # previous model is dropped. 0 trades = no rollback. Owner 30.10 (16:20 PC, 2.7): the same for both evaluators,
    # accounts PV<d> (the version's candidates through the previous entry evaluator) and PG<d> (O's entries held with the
    # previous exit evaluator), compared with O7 + O14 + O30 together.
    scalp_champion_halves: bool = True
    # Owner 31.10 (15:00 PC, «честная проверка»): the champion rule compares the new and the working model only on the
    # check hours after the working one went to work (it was chosen on the earlier ones, so there it always looked best),
    # both on the same hours, halves = the two halves of those hours. Entry, entry evaluator, exit AI and exit evaluator.
    # While the working one has fewer than the needed trades on those hours it stays («рано судить»). False = as before.
    scalp_champion_fresh: bool = True
    scalp_rollback_trades: int = Field(25, ge=0)
    scalp_rollback_margin_pct: float = Field(0.3, ge=0)
    scalp_pick_window_h: float = Field(72, gt=0)
    scalp_pick_min_trades: int = Field(30, ge=1)
    scalp_pick_margin_pct: float = Field(1.0, ge=0)
    # Owner 1.11 (22:25 PC, plan stage 3 «дообучение по дням»): the hourly challenger does not learn from scratch on its
    # days; it is the working model plus scalp_fine_rounds more trees learned on those days (LightGBM init_model), the same
    # features as the working model — so the year's knowledge stays and the fresh days (with the recorded order book)
    # are added on top. Entry AI (working and checking model) and exit AI alike; the champion rule still decides whether
    # the fine-tuned challenger goes to work. False = from scratch as before. Rows above scalp_fine_rows are sampled
    # (the fine-tune reads its rows into memory, the from-scratch training does not).
    scalp_fine_tune: bool = True
    scalp_fine_rounds: int = Field(60, ge=1)
    scalp_fine_rows: int = Field(300_000, ge=10_000)
    # Owner 1.11 (22:25 PC): the yearly training takes the live-only features (order book, liquidations, premium) when known
    # on this share of the year's rows (recorded since 26.10: ~7 of 365 days = 1.9 %, under the 2 % of the hourly training,
    # so the year model of 1.11 learned none of them). Empty rows are NaN, which LightGBM handles.
    scalp_year_live_min_finite: float = Field(0.01, ge=0, le=1)
    # Owner 31.10 (12:15 PC): the entry round every 5 minutes, on closed 5-minute candles (was every minute): the evaluator
    # looks at all coins at once and takes the best first, so a weak signal no longer fills a place a minute before a stronger
    # one. Paper and real alike. The exit AI still runs every minute.
    scalp_decision_every_s: int = Field(300, ge=60)

    # Owner 1.11.2026 («Контр-пробой», contra.py, thread «Найти прибыльную стратегию скальпинга»): the AI models (entry, entry
    # evaluator, exit AI, exit evaluator) are conserved: entry_mode 'scalp15' brings them back, their code and models stay.
    # One rule, paper and real alike: an explosive minute (ATR of contra_atr_min minutes / price in the coin's top
    # contra_quantile over contra_lookback_days, one signal per contra_dedupe_min) that closed above the previous day's high
    # -> SHORT, below its low -> LONG (levels contra_level_lag_min earlier); market entry, stop contra_stop_pct of the price on
    # the exchange, closed at market after contra_hold_min minutes. Paper account K: contra_positions x contra_margin USDT at
    # contra_leverage. The filter ladder (contra.LEVELS) is automatic: every hour one step stricter with at least
    # contra_ladder_up_trades entries of K in the last contra_ladder_window_h hours, one step looser with none. The evaluator
    # (contra_eval): a signal enters only when the evaluator expects more than contra_eval_min_pct % net; trained once a day
    # (contra_train_every_s) on the signals of the last contra_eval_days, a new one replaces the working one by the honest
    # rule (contra.champion_step: at least contra_eval_min_fresh signals since the working one went to work, the candidate
    # sorts them better by contra_eval_step_pct). The bot keeps contra_history_days of minutes per coin in memory.
    contra_atr_min: int = Field(28, ge=5)
    contra_quantile: float = Field(0.995, gt=0.9, lt=1)
    contra_lookback_days: int = Field(14, ge=3)
    contra_min_minutes: int = Field(2000, ge=100)
    contra_dedupe_min: int = Field(60, ge=1)
    contra_level_lag_min: int = Field(240, ge=0)
    contra_stop_pct: float = Field(5.0, gt=0)
    # owner 1.11 (spike_check on a year, 6529 signals): the signal counts only when the price ran at least
    # contra_min_spike_pct % in the breakout's direction over the last contra_spike_min minutes (the signal minute included):
    # +1.23 % per trade on 28 % of the signals, 11 of 12 months positive; the rest gave +0.09 %. 0 switches the filter off.
    # owner 1.11 (spike_check on a year, 6529 signals): paper account K2 («Контр-пробой +1,8») takes the signal only when the
    # price ran at least contra_min_spike_pct % in the breakout's direction over the last contra_spike_min minutes (the
    # signal minute included): +1.23 % per trade on 28 % of the signals, 11 of 12 months positive; the rest gave +0.09 %.
    # K takes every signal as before; real follows the owner's choice (RealSettings.entry_variant). 0 = K2 takes everything.
    contra_min_spike_pct: float = Field(1.8, ge=0)
    contra_spike_min: int = Field(5, ge=1)
    contra_hold_min: int = Field(60, ge=5)
    contra_margin: float = Field(50.0, gt=0)
    contra_leverage: int = Field(5, ge=1, le=20)
    contra_positions: int = Field(10, ge=1, le=10)
    contra_filter_atr15_pct: float = Field(1.0, gt=0)
    contra_filter_move4h_pct: float = Field(10.0, gt=0)
    contra_filter_volume: float = Field(2.0, gt=0)
    contra_ladder_window_h: float = Field(6.0, gt=0)
    contra_ladder_up_trades: int = Field(3, ge=1)
    contra_eval: bool = True
    contra_eval_min_pct: float = 0.0
    contra_eval_days: int = Field(45, ge=7)
    contra_eval_min_fresh: int = Field(60, ge=10)
    contra_eval_step_pct: float = Field(0.0, ge=0)
    contra_train_every_s: int = Field(86400, ge=3600)
    contra_history_days: int = Field(16, ge=9)

    # Owner 5.11 20:10 PC: «Шорт пампа» (pump.py, paper H) and «Шорт буря» (paper T) were removed completely: no scanner,
    # no entry, no exit, no paper account, no real. Their old saved settings (pump_*, storm_*) are ignored.
    # scalp_skip_stop_pct below is the AI's (entry AI «1 к 3»).

    # Owner 4.11 00:43 PC «Каскадный лонг» (cascade.py): LONG at market when a coin turns stormy (its 1-minute ATR(14)
    # crosses cascade_atr1m_pct %, once per cascade_cooldown_min) after falling >= cascade_drop_pct % in the last hour, and
    # at least cascade_n OTHER coins did the same in the cascade_window_min minutes before (a crash cascade). Stop
    # cascade_stop_pct %, timer cascade_hold_min, no take. Year check 11.2025-10.2026 (burya_long_2026-11-03/otchet.md):
    # ticks = 1-minute candles (entry 1-30 s after the minute +2.9..3.0 % per trade on every such dump), no survivor bias
    # (923 coins incl. delisted); cascades only: +5.2 % per trade, 10/13 months, +2.9 % without the 4 best days. Paper L:
    # 100 USDT, up to 10 trades, 10 % each. Owner 4.11 00:54 PC: 10x with stop -8.5 % (the -18 % stop fits only up to 5x),
    # paper and real alike: +3.9 % of the price per trade, 16 % stopped, 100 -> 681 USDT a year, drawdown -83 % (5x/-18 %
    # would give 100 -> 1354, -35 %). Real enters these trades at min(owner's leverage, cascade_leverage).
    # owner 4.11 ~04:10 PC (card «Выключить совсем»): MOTHBALLED. Out-of-sample check 01.2024-10.2025 (587 coins incl.
    # delisted, Binance ticks, stop -8.5 %): 2024 -0.02 %, 01-10.2025 -0.46 % a trade; the +3.6 % of 11.2025-10.2026 was luck
    # with the crash days (poisk_2026-11-04/otchet.md). True brings it back (paper L, real choice 'cascade', «Авто»).
    cascade: bool = False
    cascade_atr1m_pct: float = Field(1.234, gt=0)
    cascade_drop_pct: float = Field(9.56, gt=0)       # the fall over the last 60 min, % of the price
    # owner 4.11 01:23 PC: inside a cascade (another coin's >= cascade_drop_pct dump in the window) a smaller fall from
    # cascade_small_drop_pct % enters too (it is not a dump itself: it does not start a cascade). Year ticks: 805 trades,
    # +2.7 % per trade (+2.5 % with the -8.5 % stop), 82 % in plus, 10/12 months, +1.1 % without the 4 best days. 0 = off.
    cascade_small_drop_pct: float = Field(5.0, ge=0)
    # owner 4.11 PC: the rule also on every other USDT perpetual with a 24 h turnover from this (cascade_wide.py), not only
    # on the list of 100 coins (turnover from 10 M): ticks, turnover from 2 M: 659 cascade trades a year +5.9 % vs 325
    # owner 4.11 PC: out-of-sample check 01.2024-10.2025 (587 coins incl. delisted, ticks): 2024 -0.02 %, 2025 -0.46 % a
    # trade -> real «Авто» does not take cascade trades; paper L keeps counting them (poisk_2026-11-04/otchet.md)
    cascade_in_auto: bool = False
    cascade_wide: bool = True
    cascade_wide_min_turnover_usdt: float = Field(2e6, ge=0)
    cascade_window_min: int = Field(30, ge=1)         # other coins' dumps counted in the minutes before
    cascade_n: int = Field(1, ge=0)                   # at least x other coins
    cascade_cooldown_min: int = Field(240, ge=0)      # a coin's storm start counts once per x min
    cascade_stop_pct: float = Field(8.5, gt=0)
    cascade_hold_min: int = Field(60, ge=1)
    cascade_deposit: float = Field(100.0, gt=0)
    cascade_leverage: int = Field(10, ge=1, le=20)
    cascade_positions: int = Field(10, ge=1, le=10)
    cascade_share_pct: float = Field(10.0, gt=0, le=100)

    def cascade_on(self) -> bool:
        return self.cascade and self.scalp() and self.live('cascade')

    def cascade_account(self) -> Account:
        return self.rule_account('L')

    # Owner 3.11 «Шпильки» (wick.py): a LONG limit order deep below the price during a crash, beside the entry AI, paper
    # account W; real follows it only when the owner picks it (RealSettings.strategy). Year check on Binance ticks: +1.29 %
    # of the price per trade, both halves positive, ~4-5 trades a day (razgon_200_1000_2026-11-03/zacepka_shpilki.md).
    wick: bool = True
    wick_trigger_pct: float = Field(3.0, gt=0)        # the bid fell x % below the last minute's close -> the order goes out
    wick_depth_pct: float = Field(8.0, gt=0)          # limit BUY x % below the last minute's close
    wick_take_pct: float = Field(12.0, gt=0)          # take (resting limit order), % of the fill
    wick_stop_pct: float = Field(20.0, gt=0)          # emergency stop on the exchange, % of the fill
    wick_hold_min: int = Field(30, ge=5)              # timer
    wick_cooldown_min: int = Field(60, ge=0)          # no new order on the coin for x min after a fill
    # paper W: up to 10 trades at once, 100 USDT split in ten. Owner 5.11 20:12 PC: «плечо шпилек W ... на 10x» (real holds
    # 10 USDT for a test, the owner accepts losing it). At 10x the 20 % emergency stop lies beyond liquidation, so the stop is
    # min(wick_stop_pct, ladder_stop_pct(leverage, maintenance)) (wick_stop): 10x paper ~8.8 %, real with the coin's own
    # bracket, 3x and below 20 %. The take stays +wick_take_pct % of the fill (decision['fixed_take_pct']), not rr x stop.
    # Ticks (shpilki_vyhod_be_2026-11-05): at 10x ~35-40 % of the trades hit that stop, still positive overall.
    wick_deposit: float = Field(100.0, gt=0)
    wick_leverage: int = Field(10, ge=1, le=20)
    wick_positions: int = Field(10, ge=1, le=10)
    # owner 3.11 15:20 PC (card «Да, отдельный PR»): stake by cascade. A trade takes wick_share_pct % of the W deposit
    # (deposit = wick_deposit + every result of W), wick_cascade_share_pct % when at least wick_cascade_n OTHER coins
    # pierced their -wick_depth_pct % level in the last wick_cascade_min minutes (a liquidation cascade); never more than
    # the free deposit. Year on ticks, 3x: flat 10 % -> 200 to ~2050 USDT, drawdown -48 %; 5 % / 30 % -> ~2070, -28 %.
    # Cascade trades +4.7 % each (89 % in plus, 13 of 14 days), plateau over 10-60 min and 2-8 coins.
    # Real: the owner's margin is the ordinary stake; in a cascade it is multiplied by cascade/ordinary share (x6), at most
    # the free balance.
    wick_share_pct: float = Field(5.0, gt=0, le=100)
    wick_cascade_share_pct: float = Field(30.0, gt=0, le=100)
    wick_cascade_n: int = Field(3, ge=1)
    wick_cascade_min: int = Field(30, ge=1)
    # owner 5.11 03:30 PC «Шпильки + фильтр» (spot.py): the order goes out only on a coin with a Binance spot pair, and is
    # withdrawn once spot falls wick_depth_pct - wick_spot_gap_pct % (6 %) below its own close of the reference minute
    # (the futures must fall at least 2 % more than spot). Ticks 11.2024-10.2026, 1x: +2.57 % per trade, ~1.4 a day,
    # against +0.94 % and ~5.8 a day without it; all 4 half-years better. Paper W and real alike.
    wick_spot: bool = True
    wick_spot_gap_pct: float = Field(2.0, ge=0)

    def wick_on(self) -> bool:
        return self.wick and self.scalp() and self.live('wick')

    def wick_stop(self, leverage: float, maintenance: float | None = None) -> float:
        """The emergency stop of «Шпильки + фильтр»: wick_stop_pct, but never beyond the liquidation (ladder_stop_pct),
        Paper with Settings.maintenance_margin, real with the coin's own rate."""
        return round(min(self.wick_stop_pct, self.ladder_stop_pct(leverage, maintenance)), 4)

    def wick_account(self) -> Account:
        return self.rule_account('W')

    # «Лесенка Шпилек» (paper Y) was removed by the owner 10.11 23:30 PC; ladder_stop_pct stays: it is the emergency stop
    # just before the liquidation that «Шпильки», «Шорт после фандинга», «Уровни v5т», R and others share.
    ladder_stop_max_pct: float = Field(90.0, gt=0)    # emergency stop at 1x (in effect no stop)
    ladder_liq_gap_pct: float = Field(0.5, ge=0)      # with leverage: the emergency stop x % (of the price) before liquidation

    def ladder_stop_pct(self, leverage: float, maintenance: float | None = None) -> float:
        """The emergency stop (% of the entry) just before the liquidation (first written for «Лесенка Шпилек», 5.11): liquidation distance - round trip costs - ladder_liq_gap_pct, at most ladder_stop_max_pct (1x).
        Paper with Settings.maintenance_margin, real with the coin's own maintenance rate (Binance bracket)."""
        if leverage <= 1:
            return self.ladder_stop_max_pct
        mm = self.maintenance_margin if maintenance is None else maintenance
        pct = (liquidation_distance(leverage, mm) - self.round_trip_cost()) * 100 - self.ladder_liq_gap_pct
        return round(max(0.5, min(self.ladder_stop_max_pct, pct)), 4)

    # Owner 5.11 20:08 PC «Шорт после фандинга» (funding_short.py): when a coin of the bot's list of 100 has a predicted
    # funding rate <= funding_rate_max (-1 %: shorts pay longs) seconds before the settlement, SHORT it right AFTER the
    # settlement (the order reaches Binance funding_arrive_s after the mark, never before: before it we would pay the
    # funding) and exit at market funding_hold_min later; no stop of the rule, only the emergency stop just before the
    # liquidation (ladder_stop_pct, ~8.8 % at 10x). Check 05.11 (fanding_short_2026-11-05 and fanding_zaderzhka_2026-11-05):
    # Binance ticks 04-10.2026, bot list, rate <= -1 %, 0.2 % costs, 1x: ~46 trades a month, +1.52 % a trade with the entry
    # 0.15 s after the mark, +0.89 % at 0.3 s, ~+0.5 % at 0.5 s (the edge is gone by ~0.35 s), every month positive at
    # 0.15 s; worst trade -43 % (squeeze) -> the emergency stop. Owner's PC measured 05.11: order one way ~0.13 s, so the
    # order is sent by a timer on the Binance clock (Live.sync), not after the markPrice stream shows the settlement (that
    # comes 1.2-2 s late). Paper G (owner: 100 USDT, 10x, one trade) enters at the live bid funding_paper_lag_s after the
    # arrival (the quote stream reaches the PC ~0.2 s after Binance). Real on its choice 'fundshort' and in «Авто».
    fundshort: bool = True
    funding_rate_max: float = Field(-0.01, lt=0)        # predicted rate at most this (fraction: -0.01 = -1 %)
    funding_decide_s: float = Field(2.5, gt=0.5, le=20)  # the rate is read x s before the settlement
    funding_arrive_s: float = Field(0.10, ge=0.03, le=1)  # the order reaches Binance x s after the settlement
    funding_late_s: float = Field(0.15, ge=0, le=2)     # real: the order would leave more than x s late -> no entry
    funding_paper_lag_s: float = Field(0.2, ge=0, le=2)  # paper takes the live bid x s after the arrival (stream delay)
    funding_hold_min: int = Field(5, ge=1)              # exit at market x min after the entry
    funding_in_auto: bool = True
    funding_deposit: float = Field(100.0, gt=0)
    funding_leverage: int = Field(10, ge=1, le=20)
    funding_positions: int = Field(1, ge=1, le=10)

    def funding_on(self) -> bool:
        return self.fundshort and self.scalp() and self.live('fundshort')

    def funding_account(self) -> Account:
        return self.rule_account('G')

    # Owner 6.11 05:52 PC «Уровни v5т» (urovni.py): zones of the 4h / 1d (and 1h) pivots of 60 days, a fresh one-sided
    # touch, a resting limit 10 % inside the zone (4h/1d) or a market entry on the 5-minute confirmation (1h zones), take at
    # the next zone, exits on the 5-minute closes, 8 h rule, hard stop urovni_stop_pct (never beyond the liquidation).
    # Check 06.11 (urovni_htf_2026-11-05/otchet.md parts 15-17): 1m candles 11.2024-11.2026, the bot's list, fees, 1x:
    # 4.5 trades a day +0.62 % a trade with unlimited parallel trades; one trade at a time ~1.2 a day +0.52 %.
    # Paper V (owner 6.11: «100 USDT, 10 плечо, одна сделка»). Real on its tick (or «Авто»), the owner's sum and leverage.
    urovni: bool = True
    urovni_stop_pct: float = Field(8.0, gt=0)          # hard exchange stop x % from the entry (capped before liquidation)
    urovni_limit_min: int = Field(360, ge=5)           # the resting limit entry lives x min
    urovni_fill_through_pct: float = Field(0.05, ge=0)  # paper: the limit fills once the price traded x % through it
    urovni_be_after_min: int = Field(480, ge=5)        # x min after the fill: break-even (in plus) / exit order at the entry
    urovni_hold_min: int = Field(43200, ge=60)         # the check's last resort: 30 days
    urovni_in_auto: bool = False                       # owner 6.11: real takes it only when ticked
    urovni_deposit: float = Field(100.0, gt=0)
    urovni_leverage: int = Field(10, ge=1, le=20)
    urovni_positions: int = Field(1, ge=1, le=10)

    def urovni_on(self) -> bool:
        return self.urovni and self.scalp() and self.live('urovni')

    def urovni_account(self) -> Account:
        return self.rule_account('V')

    def urovni_stop(self, leverage: float, maintenance: float | None = None) -> float:
        """The hard stop of «Уровни v5т»: urovni_stop_pct, never beyond the liquidation (ladder_stop_pct)."""
        return round(min(self.urovni_stop_pct, self.ladder_stop_pct(leverage, maintenance)), 4)

    # Owner 6.11 16:35 PC «Уровни v5т + стакан» (urovni.py BookFilter): the same setups as «Уровни v5т», taken only when
    # the ±1 % book on the side the price has to go to thinned over the 5 minutes before the signal and / or the top
    # traders cut their long/short ratio over the hour before the touch (urovni_st_mode: 'any' either, 'both', 'book').
    # Tick check 06.11 (stakan_tiki_2026-11-06/otchet.md), no leverage: 'any' 3.3 a day +0.56 %, 'both' 1.1 a day +0.88 %,
    # 'book' 2.2 a day +0.66 % (all v5т on ticks +0.40 %). Paper X like V (100 USDT, 10x, one trade), the same exits;
    # real only on its own tick. Needs the book recorder «depth» (book_depth.py, PR #308) running.
    urovni_st: bool = True
    urovni_st_mode: Literal['any', 'both', 'book'] = 'any'
    urovni_st_in_auto: bool = False                    # owner rule: real takes it only when ticked
    urovni_st_deposit: float = Field(100.0, gt=0)
    urovni_st_leverage: int = Field(10, ge=1, le=20)
    urovni_st_positions: int = Field(1, ge=1, le=10)

    def urovni_st_on(self) -> bool:
        return self.urovni_st and self.urovni_on() and self.live('urovni_st')

    def urovni_st_account(self) -> Account:
        return self.rule_account('X')

    # Owner 8.11 00:23 PC «V+» / «X+» (urovni.py DivFilter): the setups of «Уровни v5т» (V) and «Уровни v5т + стакан» (X)
    # taken only when RSI 14 of the 15-minute candles showed a divergence on one of the 6 candles before the signal
    # (thread «Проверить дивергенцию RSI как фильтр уровней», rsi_div_urovni_2026-11-08/otchet.md; verdict WEAK, a paper
    # test). Ticks, no leverage: V + divergence 2.4 a day +0.59 % (V without it +0.17 %), X ('any') + divergence 1.8 a day
    # +0.79 % (without it +0.28 %). Paper U (V+) like V (100 USDT, 10x, one trade), the same exits; real only on its own
    # tick. «X+» (paper Q) was removed by the owner 10.11 23:30 PC.
    urovni_dv: bool = True
    urovni_dv_in_auto: bool = False                    # owner rule: real takes it only when ticked
    urovni_dv_deposit: float = Field(100.0, gt=0)
    urovni_dv_leverage: int = Field(10, ge=1, le=20)
    urovni_dv_positions: int = Field(1, ge=1, le=10)

    def urovni_dv_on(self) -> bool:
        return self.urovni_dv and self.urovni_on() and self.live('urovni_dv')

    # Owner 8.11 15:11 PC «V широкие зоны» (urovni.py WideFilter): the setups of «Уровни v5т» (V) taken only when the zone
    # is wider than urovni_wz_min_pct % of the planned entry (the median of year 1 in the check; thread «Перепроверить
    # Уровни v5т в новом формате», urovni_v5t_2026-11-08/otchet.md, tick recheck urovni_wz_2026-11-08/otchet.md). Ticks,
    # no leverage: 2.2 a day +0.73 % a trade (year 1 +0.88, year 2 +0.55), random wide zones +0.02. Paper P like V
    # (100 USDT, 10x, one trade), the same exits; real only on its own tick.
    urovni_wz: bool = True
    urovni_wz_min_pct: float = Field(2.67, gt=0)
    urovni_wz_in_auto: bool = False                    # owner rule: real takes it only when ticked
    urovni_wz_deposit: float = Field(100.0, gt=0)
    urovni_wz_leverage: int = Field(10, ge=1, le=20)
    urovni_wz_positions: int = Field(1, ge=1, le=10)

    def urovni_wz_on(self) -> bool:
        return self.urovni_wz and self.urovni_on() and self.live('urovni_wz')

    def urovni_wz_account(self) -> Account:
        return self.rule_account('P')

    def urovni_dv_account(self) -> Account:
        return self.rule_account('U')

    # Owner 8.11 15:11 PC «Шорт от уровня после роста» (urovni.py RostFilter): the SHORT setups of «Уровни v5т» taken
    # only when the coin rose more than urovni_sr_rise_pct % over the last 7 days (the close of the minute the trade is
    # placed vs the close 7 days before) and the zone is wider than urovni_sr_zone_pct % (thresholds of year 1 of the
    # check, thread «Найти стратегию под шорт» 07.11; tick recheck 08.11 short_ot_urovnya_tiki_2026-11-08/otchet.md).
    # Ticks, no leverage, fees, V exits: 0.67 a day, +1.05 % a trade (year 1 +0.95, year 2 +1.17, without the 10 best
    # days +0.31); random (shifted) zones with the same filter -0.16 %. Paper J (100 USDT, 10x, one trade), the same exits
    # as V; real only on its own tick.
    urovni_sr: bool = True
    urovni_sr_in_auto: bool = False                    # owner rule: real takes it only when ticked
    urovni_sr_deposit: float = Field(100.0, gt=0)
    urovni_sr_leverage: int = Field(10, ge=1, le=20)
    urovni_sr_positions: int = Field(1, ge=1, le=10)
    urovni_sr_rise_pct: float = Field(26.4, ge=0)      # the coin's 7-day rise must be above this
    urovni_sr_zone_pct: float = Field(2.94, ge=0)      # the zone (zhi / zlo - 1) must be wider than this

    def urovni_sr_on(self) -> bool:
        return self.urovni_sr and self.urovni_on() and self.live('urovni_sr')

    def urovni_sr_account(self) -> Account:
        return self.rule_account('J')

    # Owner 7.11 17:41 PC «Шорт над EMA100 4ч» (ema_short.py): a 5-minute close >= ema_dev_pct % above the live EMA ema_n of
    # the 4h closes, the first since the price last touched the EMA, with the last hour's turnover at most
    # ema_vol_ratio_max x the coin's average hourly turnover of 14 days -> SHORT at market, stop ema_stop_pct % (never
    # beyond the liquidation: ~8.8 % at 10x), take ema_take_pct % (a resting limit; paper fills it only ema_take_through_pct
    # through, like the check), no timer (ema_hold_min = 30 days, the last resort). Check 07.11
    # (vozvrat_ema4h_2026-11-07/otchet.md), 1m candles 11.2024-10.2026, fees, 1x: the bot's list ~11 trades a day,
    # +0.18 % a trade in year 1 and +0.31 % in year 2 (random entry -0.14 % / -0.30 %); all coins with 10M+ turnover ~15 a
    # day, +0.47 % / +0.45 %. Removed 10.11 23:30 PC (#329); owner 11.11 15:25 PC: returned to paper (E, the rule account
    # standard: rules_positions x rules_deposit / rules_positions USDT, rules_leverage, no reinvest) and to the real tick.
    # Its open trades get the one book exit like every other trade (stakan.manage_any: break-even +0.3 % at once, the
    # stop behind the nearest wall, the close when the flow slows) on the coins the book feed covers.
    emashort: bool = True
    ema_n: int = Field(100, ge=10, le=500)             # EMA length (4h bars)
    ema_dev_pct: float = Field(3.0, gt=0)              # the 5-minute close at least x % above the live EMA
    ema_vol_ratio_max: float = Field(1.35, gt=0)       # last hour's turnover / the average hourly one of 14 days, at most
    ema_stop_pct: float = Field(9.0, gt=0)             # stop x % above the entry (capped just before the liquidation)
    ema_take_pct: float = Field(5.0, gt=0)             # take x % below the entry (resting limit)
    ema_take_through_pct: float = Field(0.05, ge=0)    # paper: the take fills once the price traded x % through it
    ema_hold_min: int = Field(43200, ge=60)            # no timer in the check: 30 days, the last resort
    ema_in_auto: bool = False                          # owner 7.11: real takes it only when ticked

    def ema_on(self) -> bool:
        return self.emashort and self.scalp() and self.live('emashort')

    def ema_account(self) -> Account:
        return self.rule_account('E')

    def ema_stop(self, leverage: float, maintenance: float | None = None) -> float:
        """The stop of «Шорт над EMA100 4ч»: ema_stop_pct, never beyond the liquidation (ladder_stop_pct)."""
        return round(min(self.ema_stop_pct, self.ladder_stop_pct(leverage, maintenance)), 4)

    # Owner 20.11.2026 04:07 PC (thread «Заменить треугольник v35 на v61 в боте»): «Треугольник v61: возврат к дальнему
    # уровню» (treug.py, core treug_v61.py = the research code) replaces «Треугольник v35 / p72» (paper TR, removed). Paper T6:
    # up to 10 trades x 100 USDT x 10x (owner), the limit on the far level, stop -9 % of the price, take = the g66 take,
    # break-even + trailing by the zone levels, treug_hold_min (3 days). Real (owner 20.11: «в реальной торговле вообще стоп
    # не ставь»): the same limit and the take only, NO stop of the strategy, no timer, no trailing; only the emergency stop
    # just before this coin's liquidation. Coins: the list of 100 with a median daily turnover of at least
    # treug_min_turnover_usdt over 30 days (owner 11.11: tests only on live liquid coins, 48 M a day and more).
    treug: bool = True
    treug_in_auto: bool = False                        # real takes it only when ticked (and once it is on REAL_ACTIVE)
    treug_min_turnover_usdt: float = Field(48e6, ge=0)
    treug_hold_min: int = Field(4320, ge=60)           # v61: 288 bars of 15 minutes = 3 days

    def treug_on(self) -> bool:
        return self.treug and self.scalp() and self.live('treug')

    def treug_account(self) -> Account:
        """Owner 20.11: paper T6 = 10 trades x 100 USDT x 10x (a fresh account; v35's TR is gone with its statistics)."""
        return Account(name='T6', margin=100.0, leverage=10, max_positions=10)

    # Owner 21.11.2026 15:14 PC (thread «Разработать стратегию канала»): «Канал: модель 20 %» (kanal.py, core kanal_core.py =
    # the research code, model kanal_train.py retrained every kanal_train_every_s on strict labels). Paper KN: 10 trades x
    # 100 USDT x 10x, the limit on the channel line, stop behind the line, take = the first target, kanal_hold_min (3 days).
    # Real (owner 14:44 PC): the same limit, NO stop of the strategy (only the emergency stop just before this coin's
    # liquidation), the take as a trailing stop on Binance (activation at the take, callback kanal_trail_cb %), no timer.
    # The owner chose it knowing the strict check found no edge («все равно поставь»).
    kanal: bool = True
    kanal_in_auto: bool = False                        # real takes it only when ticked (and armed)
    kanal_min_turnover_usdt: float = Field(48e6, ge=0)
    kanal_hold_min: int = Field(4320, ge=60)           # the research label: 3 days
    kanal_trail_cb: float = Field(0.1, ge=0.1, le=5)   # Binance callbackRate %, 0.1 = the smallest (best in the 1-minute check)
    kanal_train_every_s: int = Field(7 * 86400, ge=3600)

    def kanal_on(self) -> bool:
        return self.kanal and self.scalp() and self.live('kanal')

    def kanal_account(self) -> Account:
        """Owner 21.11: paper KN = 10 trades x 100 USDT x 10x."""
        return Account(name='KN', margin=100.0, leverage=10, max_positions=10)

    # Owner 25.11.2026 ~18:30 PC (card «Бумажные боты 1+2»): «Поджатие (ProScalping)» (podzhatie.py, step 42 v1) on PAPER
    # only: account PZ = 10 trades x 100 USDT, 10x lowered per trade so the stop lies before the liquidation. Real never takes
    # it (not in REAL_ACTIVE, not in engine.real_rules).
    podzhatie: bool = True
    podz_min_turnover_usdt: float = Field(48e6, ge=0)

    def podz_on(self) -> bool:
        return self.podzhatie and self.scalp() and self.live('podzhatie')

    def podz_account(self) -> Account:
        """Owner 25.11: paper PZ = 10 trades x 100 USDT x 10x (a trade's own leverage may be lower: decision['leverage'])."""
        return Account(name='PZ', margin=100.0, leverage=10, max_positions=10)

    # Owner 25.11.2026 ~18:30 PC (card «Бумажные боты 1+2»): «Ложный перелом» (lozhnyj.py) on PAPER only: LP = the 20 coins of
    # the models' training, LP2 = 17 liquid coins outside it; 10 trades x 100 USDT x 10x each. The signals come from the PC
    # service lozhnyj_script (the research code: breaks, 38 features, the month's XGBoost models, E10L); the bot starts it
    # with stakan3_python when its lock is stale. Real never takes it (not in REAL_ACTIVE, not in engine.real_rules).
    lozhnyj: bool = True
    lozhnyj_autostart: bool = True
    lozhnyj_script: str = r'E:\VivaBook\research\idealnye_2026\kod\lozhnyj_live.py'

    def lozhnyj_on(self) -> bool:
        return self.lozhnyj and self.scalp() and self.live('lozhnyj')

    def lozhnyj_accounts(self) -> list:
        """Owner 25.11: paper LP (the 20 training coins) and LP2 (17 coins outside the training), 10 x 100 USDT x 10x each."""
        return [Account(name=n, margin=100.0, leverage=10, max_positions=10) for n in ('LP', 'LP2')]

    # Owner 22.11.2026 17:43 PC (thread «Обучить XGBoost на паттернах 2026 (v3)»): «Стакан v3» (stakan3.py). The model runs
    # on the owner's PC (stakan3_live.py, the research code with xgboost on the GPU) and writes the signals every 15 minutes;
    # the bot starts it when it is not running. Paper S3: stakan3_positions x 100 USDT x 10x. Real: the same limit and
    # ladder of takes, no stop of the strategy, 24 h; only when ticked and armed by the owner.
    stakan3: bool = True
    stakan3_in_auto: bool = False                      # real takes it only when ticked (and armed)
    stakan3_positions: int = Field(30, ge=1, le=50)
    stakan3_python: str = r'E:\VivaBook\venv_ii\Scripts\python.exe'
    stakan3_script: str = r'E:\VivaBook\research\idealnye_2026\kod\stakan3_live.py'
    stakan3_autostart: bool = True                     # the bot starts the PC service when its signals are stale

    def stakan3_on(self) -> bool:
        return self.stakan3 and self.scalp() and self.live('stakan3')

    def stakan3_account(self) -> Account:
        """Owner 22.11: paper S3 = stakan3_positions trades x 100 USDT x 10x."""
        return Account(name='S3', margin=100.0, leverage=10, max_positions=self.stakan3_positions)

    # Owner 27.11.2026 02:14 PC (thread «Запустить НС-29 в пульте на бумаге и реале»): «Нейросеть НС-29» (ns29.py). The net
    # runs on the owner's PC (scripts/ns29_live.py with the research venv: torch, the 5 nets y97s*) and writes the signals
    # every 15 minutes; the bot starts it when it is not running. Paper NS29: ns29_positions x 100 USDT x 10x. Real: the same
    # market entry, stop, take and 48 h; only when ticked and armed by the owner.
    ns29: bool = True
    ns29_in_auto: bool = False                         # real takes it only when ticked (and armed), never in «Авто»
    ns29_positions: int = Field(30, ge=1, le=50)
    ns29_python: str = r'E:\VivaBook\venv_ii\Scripts\python.exe'
    ns29_script: str = r'C:\Trading\TradeGuard\scripts\ns29_live.py'
    ns29_signals: str = r'E:\VivaBook\ns29\signals.json'
    ns29_autostart: bool = True                        # the bot starts the PC service when its lock is stale
    ns29_skip: list[str] = Field(default_factory=lambda: ['TON'])   # thread «Найти идеальные быстрые сделки»: TON stands in Nov

    def ns29_on(self) -> bool:
        return self.ns29 and self.scalp() and self.live('ns29')

    def ns29_account(self) -> Account:
        """Owner 27.11: paper NS29 = ns29_positions trades x 100 USDT x 10x (the research: 100 USDT x 10x a trade)."""
        return Account(name='NS29', margin=100.0, leverage=10, max_positions=self.ns29_positions)

    def ns29_stop(self, stop_pct: float, leverage: float = 10, maintenance: float | None = None) -> float:
        """The net's stop (k x ATR(1h), at most 9 %), never beyond the liquidation (ladder_stop_pct)."""
        return round(min(float(stop_pct), self.ladder_stop_pct(leverage, maintenance)), 4)

    # Owner 8.11 22:50 PC «Лесенка по стакану» (stakan.py): a rule on the per-second deep book alone (the rows of the deep
    # book recorder over localhost UDP, port stakan_port), no chart levels. Bands of 0.1 % of the price; a dense band =
    # stakan_k x the typical band of its side over 4 minutes and at least stakan_min_usdt, standing stakan_hold_s. SHORT
    # right under a dense red band (within stakan_near_pct) when the buying stalled and no dense green band lies within
    # stakan_empty_pct below; LONG mirrored; «пустой стакан»: the band leaned on (within stakan_lean_pct) melts to
    # stakan_vanish of its biggest size -> enter towards the empty side. Stop behind the band (+stakan_buffer_pct, at most
    # stakan_stop_max_pct), moved behind a closer band of our side; band eaten to stakan_eaten -> close. Take = the ladder
    # of the other colour's dense bands: passed by stakan_break_pct -> exit level, a pullback closes. Timer stakan_hold_min.
    # Owner 8.11: paper C = 1 trade x 100 USDT, 10x; real only on its tick, the owner's sum. Hand-picked examples only so
    # far (PEPE +0.79, NEAR +0.96, UNI +0.49, AIN +4.76 %): «хочу сам посмотреть, как это будет на бумаге».
    stakan: bool = True
    stakan_port: int = Field(8806, ge=1024, le=65535)   # localhost UDP from deep_book.py
    # Owner 10.11 06:15 PC after the paper review (518 trades, -106 USDT): entries only from a BIG wall, 5-10 x the
    # average band, no «пустой стакан» entries, a pause after an exit too, a wall must have stood a minute, «eaten» only
    # after 10 s running, an option «only round prices».
    stakan_k: float = Field(5.0, gt=1)                 # dense band = k x the average band of its side (owner: 5-10 x)
    stakan_min_usdt: float = Field(500000.0, gt=0)     # and at least this many USDT in the 0.1 % band
    # owner 10.11 17:43 PC: after break-even, buys/sells in our direction over 60 s below stakan_slow_exit of their
    # peak since the entry while the price is still >= be_price_pct in our favour -> out at market (FLOW_SLOW); 0 = off
    stakan_slow_exit: float = Field(0.5, ge=0, lt=1)
    stakan_hold_s: int = Field(900, ge=1)              # the band must have stood this long (owner 10.11 15:54 PC: only OLD walls, 15 min)
    stakan_empty_entry: bool = False                   # «пустой стакан» entries (owner 10.11: off, never asked for)
    stakan_round_only: bool = False                    # only walls holding a round price (2 significant digits or a half)
    stakan_eaten_s: int = Field(10, ge=1)              # the wall must be below stakan_eaten this long running -> close
    stakan_near_pct: float = Field(0.15, gt=0)         # the price within x % of the band to enter
    stakan_empty_pct: float = Field(0.5, gt=0)         # no dense band of the target colour within x % on the target side
    stakan_lean_pct: float = Field(0.3, gt=0)          # «eaten» / «vanished» count only while the price is within x %
    stakan_vanish: float = Field(0.3, gt=0, lt=1)      # the band leaned on melted to below x of its biggest size -> entry
    stakan_eaten: float = Field(0.5, gt=0, lt=1)       # our band eaten to below x of its biggest size -> close (owner 10.11 19:42: half gone = eaten, out)
    stakan_buffer_pct: float = Field(0.1, ge=0)        # the stop this far behind the band's far edge
    stakan_stop_max_pct: float = Field(2.0, gt=0)      # a stop further than x % -> no trade
    stakan_break_pct: float = Field(0.1, ge=0)         # a take band counts as passed x % beyond its far edge
    stakan_move_max_pct: float = Field(3.0, gt=0)      # not against a move of x %+ over 30 minutes
    stakan_cooldown_s: int = Field(600, ge=0)          # a pause per coin after a signal and after an exit
    stakan_hold_min: int = Field(30, ge=1)             # the timer
    stakan_in_auto: bool = False                       # owner 8.11: real takes it only when ticked
    # owner 10.11 15:28 PC: 10 trades x 100 USDT, 10x, every trade the same margin (no reinvest, no deposit shown); the
    # account's summary starts fresh from stakan_since (older trades of the old rule stay in the base as history)
    stakan_deposit: float = Field(1000.0, gt=0)
    stakan_leverage: int = Field(10, ge=1, le=20)
    stakan_positions: int = Field(10, ge=1, le=10)
    stakan_since: float = Field(1794317400.0, ge=0)   # 2026-11-10 15:30 PC: the fresh start of account C (0 = all history)

    def stakan_on(self) -> bool:
        return self.stakan and self.scalp() and self.live('stakan')

    def stakan_account(self) -> Account:
        return self.rule_account('C')

    # Owner 10.11 19:42 PC: the same rule with one extra condition each, its own paper account, to see which one holds
    # (recordings 04-10.11, strategiya1_otskok: first approach to the wall + wall intact >= 80 % gave 24 trades +0.20 %
    # against +0.09 % for all old walls). C2 = only the FIRST approach to this wall since it became dense; C3 = the wall
    # still holds stakan_intact of its biggest size at the entry. Real takes C only (its own tick), the variants are paper.
    stakan_variants: bool = True
    stakan_intact: float = Field(0.8, gt=0, le=1)

    def stakan_variant_accounts(self) -> list:
        return [self.rule_account(n) for n in ('C2', 'C3')] if self.stakan_variants else []

    # Owner 10.11 14:32 PC «Возврат после съедания стены» (stakan_fade.py): the same per-second deep book. A wall (a 0.1 %
    # band >= fade_k x the average band of its side and >= fade_min_usdt, within fade_near_pct of the price, stood
    # fade_hold_s) is eaten by market orders (below fade_drop of its biggest size for fade_confirm_s running, the flow into
    # it over 10 s >= fade_flow x the wall, the price reached the band) -> a trade AGAINST the break at market (red wall
    # eaten -> SHORT, green -> LONG), stop fade_stop_pct (not beyond the liquidation), no take, timer fade_hold_min.
    # 7 days of recordings (stakan_sobytiya_2026-11-10): 50 events, +0.28 % a trade at 15 min, 76 % came back; a wall
    # pulled without fills (185) gave nothing, so only eaten walls count. Paper R: fade_positions x fade_deposit, the margin
    # fixed (no reinvest). Real only when ticked.
    fade: bool = True
    fade_k: float = Field(5.0, gt=1)
    fade_min_usdt: float = Field(1000000.0, gt=0)
    fade_near_pct: float = Field(0.5, gt=0)
    fade_hold_s: int = Field(60, ge=1)
    fade_drop: float = Field(0.3, gt=0, lt=1)
    fade_confirm_s: int = Field(3, ge=1)
    fade_flow: float = Field(0.7, gt=0)
    fade_stop_pct: float = Field(1.5, gt=0)
    fade_hold_min: int = Field(15, ge=1)
    fade_cooldown_s: int = Field(600, ge=0)
    # owner 10.11 15:27 PC: only walls that stood <= fade_max_stood_min minutes (0 = any). Replay 04-10.11: walls <= 15 min
    # 37 trades +0.32 %, 73 % wins; older walls 9 trades -0.20 % (an old wall is real support: its break goes on)
    fade_max_stood_min: int = Field(15, ge=0)
    # owner 10.11 17:43 PC «стакан разъедают быстро, потом замедляется — выходим»: after break-even, the flow in our
    # direction over 60 s below fade_slow_exit of its peak since the entry, price still >= be_price_pct in plus -> out
    # (FLOW_SLOW). Replay: with BE +0.3 alone +0.12 %/trade (median +0.02), with this exit +0.06 (median +0.17). 0 = off
    fade_slow_exit: float = Field(0.5, ge=0, lt=1)
    fade_in_auto: bool = False
    fade_deposit: float = Field(100.0, gt=0)           # per trade, every time the same (no reinvest)
    fade_leverage: int = Field(10, ge=1, le=20)
    fade_positions: int = Field(5, ge=1, le=10)

    def fade_on(self) -> bool:
        return self.fade and self.scalp() and self.live('stakan_fade')

    def fade_account(self) -> Account:
        return self.rule_account('R')

    def fade_stop(self, leverage: float, maintenance: float | None = None) -> float:
        """The stop of «Возврат после съедания стены»: fade_stop_pct, never beyond the liquidation."""
        return round(min(self.fade_stop_pct, self.ladder_stop_pct(leverage, maintenance)), 4)

    # Owner 10.11 23:35 PC: every rule strategy in paper the same way — rules_positions trades at once, each exactly
    # rules_deposit / rules_positions USDT at rules_leverage, the margin never changes (no reinvest, no deposit shown), and
    # every account counts its trades from rules_since (the fresh start after the day's changes; older trades stay in the
    # base as history, an open trade from before is closed at market, PLAN_RESET). The real account is not touched.
    rules_deposit: float = Field(500.0, gt=0)
    rules_leverage: int = Field(10, ge=1, le=20)
    rules_positions: int = Field(5, ge=1, le=10)
    rules_since: float = Field(CLEAN_SINCE, ge=0)    # owner 19.11: 2026-11-19 00:00 PC, the clean panel (was 11.11; 0 = all history)

    def rule_account(self, name: str) -> Account:
        return Account(name=name, margin=self.rules_deposit / self.rules_positions, leverage=self.rules_leverage,
                       max_positions=self.rules_positions)

    def contra(self) -> bool:
        return self.entry_mode == 'contra' and self.live('contra')

    @staticmethod
    def live(key: str) -> bool:
        """Owner 19.11: False for a conserved strategy (CONSERVED) — whatever its own switch or a saved setting says."""
        return key not in CONSERVED

    def contra_account(self) -> Account:
        return Account(name='K', margin=self.contra_margin, leverage=self.contra_leverage, max_positions=self.contra_positions)

    def contra_accounts(self) -> list:
        """Paper accounts of the rule (owner 1.11): K takes every signal, K2 only the signals with the spike (contra_min_spike_pct)."""
        return [self.contra_account(),
                Account(name='K2', margin=self.contra_margin, leverage=self.contra_leverage, max_positions=self.contra_positions)]

    def ring_days(self) -> int:
        """Minutes per coin kept in memory (days)."""
        return self.contra_history_days if self.contra() else self.history_days

    def disk_days(self) -> int:
        """Days of minutes loaded per coin after a start (the rule needs its lookback, the AI its training window)."""
        return self.contra_lookback_days + 2 if self.contra() else self.train_days + self.history_days + 2

    def scalp(self) -> bool:
        return self.entry_mode == 'scalp15'

    def ai_off(self) -> bool:
        """Owner 3.11: the entry AI («1 к 3») conserved, only the rules trade (owner 19.11: CONSERVED, a saved scalp_ai cannot
        bring it back)."""
        return self.scalp() and not (self.scalp_ai and self.live('scalp'))

    def scalp_accounts(self) -> list[Account]:
        """Paper accounts of «Скальп 15»: O7, O14, O30 behind the evaluator (owner 30.10), with scalp_eval off two per
        version, S7, S14, S30 from the threshold and F7, F14, F30 above the free one; plus B7, B14 with the order book
        (accounts A, B and F keep their history, they no longer open trades)."""
        name, deposit = ('O', self.scalp_eval_deposit) if self.scalp_eval else ('S', self.scalp_paper_deposit)
        out = [Account(name=f'{name}{d}', margin=round(deposit * self.scalp_deposit_share, 4),
                       leverage=self.scalp_leverage, max_positions=self.scalp_positions) for d in self.scalp_days]
        if self.scalp_eval and self.scalp_rollback_trades:    # owner 30.10: the replaced models trade on in the background
            out += [Account(name=f'{tag}{d}', margin=round(deposit * self.scalp_deposit_share, 4), leverage=self.scalp_leverage,
                            max_positions=self.scalp_positions) for tag in ('PE', 'PX', 'PV', 'PG') for d in self.scalp_days]
        if not self.scalp_eval and self.scalp_free_min_pred_pct is not None:   # owner 28.10: every version without the threshold too
            out += [Account(name=f'F{d}', margin=round(self.scalp_free_deposit * self.scalp_deposit_share, 4),
                            leverage=self.scalp_leverage, max_positions=self.scalp_positions) for d in self.scalp_days]
        if self.scalp_book_min_pred_pct is not None:          # owner 29.10: + order book, liquidations, premium
            out += [Account(name=f'B{d}', margin=round(self.scalp_book_deposit * self.scalp_deposit_share, 4),
                            leverage=self.scalp_leverage, max_positions=self.scalp_positions) for d in self.scalp_book_days]
        return out

    def be_dist(self, dist: float) -> float:
        """Distance of the break-even trigger (price fraction): be_price_pct (owner 10.11) or the old +1R, the nearer.
        Owner 11.11 16:03 PC: with a stop nearer than be_near_stop_pct the trigger is at least be_stop_share of the stop."""
        r = dist * self.be_r()
        if self.be_price_pct <= 0:
            return r
        be = self.be_price_pct / 100
        if self.be_stop_share > 0 and 0 < dist < self.be_near_stop_pct / 100:
            be = max(be, dist * self.be_stop_share)
        return min(r, be)

    def be_r(self) -> float:
        """Break-even trigger in R; «Скальп 15» has none (far away = never reached)."""
        return 1000.0 if self.scalp() or self.contra() else self.be_at_r

    def round_trip_cost(self) -> float:
        return 2 * (self.taker_fee + self.slippage)

    def trail_floor(self) -> float:
        """Smallest trailing distance (fraction of price), training and the bot alike."""
        return self.trail_min_costs * self.round_trip_cost()


def liquidation_distance(leverage: float, maintenance: float) -> float:
    """Adverse move (fraction of entry) that liquidates an isolated position; inf at 1x for longs is capped."""
    return max(0.0, 1.0 / leverage - maintenance)
