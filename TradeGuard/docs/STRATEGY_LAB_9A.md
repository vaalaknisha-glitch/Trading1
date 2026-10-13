# Strategy Lab 9A — отдельный offline evaluator

Это фундамент исследовательского модуля, не текущая live-стратегия TradeGuard
и не экспорт в Veles API. Нет поиска, ранжирования, оптимизации или исполнения ордеров.
Live Decision, STRICT, HISTORICAL_CORE_V1, Shadow, Bybit, журнал и planner/simulator не менялись.

## Запуск из Windows PowerShell

Из `C:\Trading\TradeGuard`:

```powershell
.venv\Scripts\python -m backend.strategy_lab evaluate backend/strategy_lab/fixtures/long.json --start 2026-09-21T00:20:00Z --end 2026-09-22T00:20:00Z
```

Дополнительно: `--symbol`, `--cache`, `--output` (новая, ещё не существующая папка).
Вывод CLI: компактная статистика, hash, отдельный timing. В output сохраняются
полные сделки/сигналы/summary в result.json, runtime.json и человекочитаемый strategy.txt.
Данные читаются через существующий ParquetCandleStore. Сеть не используется.
При отсутствии данных диапазон не сокращается автоматически: неполный entry range
или разрывы свечей вызывают ошибку. Отсутствующий warmup/устаревший HTF даёт None,
условие не проходит; это не ноль. Используются все доступные предшествующие свечи
кэша, поэтому одинаковое начало warmup является частью требования одинаковых данных.

## Контракт

StrategyDefinition: id, name, direction LONG/SHORT, entry_timeframe,
context_timeframe, conditions, stop_loss_percent, take_profit_percent, costs.
Все conditions объединяются AND. Context — описание иерархии, не неявный фильтр:
каждое контекстное правило явно задаётся в conditions.

Condition: indicator, timeframe, parameters, left_source, component, shift,
operator и ровно одно из right_source / value. right_source имеет ту же структуру
Source: indicator, timeframe, parameters, left_source, component, shift.
left_source = indicator либо open/high/low/close/volume. Для candle-source indicator=null.
Shift — целое >=0, сдвигает назад серию соответствующего источника.
Неизвестные поля/параметры и NaN/Infinity отклоняются. JSON-schema лежит рядом с fixtures.

TF: 1m/5m/15m/1h. GT/LT строгие. CROSS_UP: ранее <=, сейчас >;
CROSS_DOWN: ранее >=, сейчас <. Cross сравнивает текущий и предыдущий закрытый бар
левого timeframe, правый источник as-of каждого соответствующего времени.
Cross выдаётся только в момент закрытия левого бара, не повторяется на каждом
младшем баре. Если событие между entry-bar closes, оно не удерживается до следующего сигнала.

## Индикаторы и параметры

Формулы не копируются: используются backend.indicators и State.

| Индикатор | Параметры 9A / component |
|---|---|
| EMA | period: целое 1..10000, default 20; SMA seed |
| RSI | period=14, Wilder; flat=50 |
| MACD | fast=12, slow=26, signal=9; component macd/signal/histogram |
| ADX | period=14, Wilder |
| ATR / ATR_PERCENT | period=14; percentage = 100×ATR/close |
| BOLLINGER_BANDS | period=20, stddev=2; upper/middle/lower |
| BOLLINGER_BAND_WIDTH | period=20, stddev=2; 100×(upper−lower)/middle |
| DONCHIAN | period=20, high/low; включает текущий закрытый бар |
| VOLUME | без параметров |
| VOLUME_SPIKE | period: целое 1..10000, default 20; volume/SMA(volume), включая текущий бар |

Параметры, кроме EMA/VOLUME_SPIKE, пока фиксированы возможностями существующих
формул. Другие значения явно отклоняются. Это не заявление о полном совпадении
seed/формул/исполнения с платформой Veles; pretty-printer отображает Veles-подобные правила.
Серии и семейства индикаторов предвычисляются один раз на экземпляр Evaluator;
повторные evaluate используют кэш. История не пересчитывается на каждую сделку.

## Исполнение и диапазон

В диапазон входят entry-TF бары с open >= start и close <= end.
Все решения используют только confirmed candles, доступные на момент их закрытия.
HTF становится доступен в open_time + timeframe. В незакрытом HTF данных нет.
Сигнал закрытого бара создаёт pending; вход на open следующего доступного бара
entry timeframe. В непрерывных данных signal_at равен entry_at по времени, но это
разные свечи. Одновременно одна позиция; сигналы при открытой позиции игнорируются.
После выхода на том же закрытии можно создать новый pending для следующего бара.
Последний pending и открытая позиция возвращаются отдельно, принудительного выхода нет.

SL/TP фиксируются от исходной цены открытия E. R = E×SL%/100, нормированная
позиция — одна единица актива. Проверяется весь OHLC входного бара и следующих баров.
Если SL и TP достигнуты в одном баре: STOP_AMBIGUOUS и стоп. Gap через стоп
исполняется по худшему open; TP ограничен заданным уровнем, без улучшения gap-fill.
Выход записан временем закрытия exit-бара: точное внутрисвечное время неизвестно.
Длительность в секундах — оценка до закрытия exit-бара.

## Стоимость

Конфигурация по сторонам: maker_fee_bps_per_side=2, taker_fee_bps_per_side=6,
slippage_bps_per_side=2, execution_mode=TAKER по умолчанию.
Это условный исследовательский стресс, не тариф/историческая истина Bybit.
MAKER выбирает только комиссию, не моделирует очередь и вероятность maker-fill.

Для d=+1 LONG / −1 SHORT, s=slippage_bps_per_side/10000 и f=выбранная комиссия/10000:

```
execution_entry = E × (1+d×s)
execution_exit  = X × (1−d×s)
gross_R        = d×(X−E)/R
fees_R         = f×(execution_entry+execution_exit)/R
slippage_R     = s×(E+X)/R
net_R          = gross_R−fees_R−slippage_R
```

Стоимость — overlay исходных фиксированных уровней; она не сдвигает триггеры
SL/TP и не меняет знаменатель R. Узкий стоп увеличивает стоимость в R.
Funding, spread, очередь исполнения, ликвидность и market impact не моделируются.

## Метрики и детерминизм

Только закрытые позиции: trades, wins/losses/breakeven по net_R, win_rate (0..1),
gross/net_total_R, gross/net_expectancy_R, profit_factor_net, max_drawdown_R
(реализованная cumulative net_R, начальный peak=0), последовательности побед/убытков,
average/median_trade_duration (секунды), fees/slippage_total_R и отдельные
TP/STOP/STOP_AMBIGUOUS counts. Без сделок mean/win_rate=null; без убытков PF=null,
не Infinity. Открытые позиции не входят в метрики и mark-to-market просадку.
Время выполнения отдельно от детерминированного результата и SHA256.

## Проверка 9A

Один запуск LONG test fixture: ADAUSDT, 2026-09-21 00:20 → 2026-09-22 00:20 UTC.
38 сигналов → 38 закрытых сделок, 0 открытых/ожидающих. TP=12, STOP=26,
STOP_AMBIGUOUS=0. Gross=-6R; комиссии=7.59640072R; slippage=2.53213333R;
net=-16.12853405R. Это техническая проверка цепочки, без интерпретации прибыльности.
Evaluation=0.511772s, загрузка=0.125059s, суммарно=0.636831s (один замер).
Два JSON fixture: LONG EMA50>EMA200 15m + RSI14>55 5m; зеркальный SHORT.
Fixtures не рекомендации. ADA запуск не повторялся и параметры не подбирались.

Для будущего 9B остаются отдельно авторизованные генерация кандидатов, управление
бюджетом поиска, масштабирование/ограничение кэша, хранение результатов и правила
оценки вне выборки. Ничего из этого в 9A не запускалось.
