# Historical Core Research — 8D-B

**Historical Core V1 is not equivalent to the current live TradeGuard strategy.**

Это отдельный offline-профиль `HISTORICAL_CORE_V1`, источник результатов
`HISTORICAL_CORE_RESEARCH`. STRICT_LIVE_EQUIVALENT за полные 60 дней по-прежнему
исторически не воспроизводим. Результаты двух профилей не объединяются.

## Контракт V1, зафиксированный до 60-дневного прогона

Обязательны: непрерывные подтверждённые свечи, прогретые индикаторы,
подтверждённая структура, MTF, точные исторические OI/ratio и пригодный Delta/CVD.
Проверки свежести, непрерывности и отсутствия будущих evidence переиспользованы.
Структурные уровни, свечные liquidity levels и CANDLE_APPROXIMATION Volume Profile
вычисляются существующими движками. Цена/OI сопоставляются по одним и тем же 5m
границам: используются только закрытые цены, известные к моменту решения.

Orderbook, wall lifecycle, current/predicted funding, liquidations, rolling CVD
конкретной live-сессии, CVD divergence и trade Volume Profile имеют явные флаги
`UNAVAILABLE_FOR_RESEARCH`. Эти данные удаляются из входных моделей до запуска
детекторов и расчёта решений. Стакан не подменяется нулевым spread или balanced
imbalance; ликвидации не подменяются нулевыми объёмами.

Settlement funding сохраняется как `SETTLEMENT_ONLY` — историческая статистика,
не прогнозный funding и не новый голос. Account ratio остаётся контекстом и
обязательным источником; ему не добавлен независимый вес. Отсутствующие live
модификаторы funding не участвуют в DERIVATIVES. Нет новых индикаторных формул.

### Scoring и actionability

- Market/Setup используют существующие `collect`, `weighted`, `setup_score`,
  неизменные `group_weights` и pattern-specific `setup_group_weights`.
- Знаменатель остаётся полным настроенным: отсутствующие группы перечисляются
  как missing, не получают вклад и не превращаются в отрицательное свидетельство.
  Доступные группы не масштабируются обратно до 100.
- Entry — отдельная формула Core V1. Из исходной шкалы 100 недоступная
  spread-компонента 20 баллов остаётся незаработанной, поэтому максимум **80/100**.
  Это не наблюдение «spread=0» и не переоценка оставшихся критериев.
  Вычеты за extension, risk/ATR, R/R, движение после подтверждения и extreme
  volatility совпадают с существующей Entry-формулой. Пороги 75/55 не изменены.
- Вход требует подтверждённого существующего setup, Setup >= 70, Entry >= 55,
  состояния GOOD/ACCEPTABLE и всех обязательных core-источников. Strong >= 85.
- Явный research risk contract запрещает неполные core-источники; сохраняет
  ограничения excessive extension, PARABOLIC, CLIMAX/POST_CLIMAX, extreme
  volatility и минимум R/R. Это отдельный контракт, а не снятие live hard gate.
- CONTEXT_ONLY identifiers не становятся самостоятельными сигналами.
  `LIQUIDATION_REVERSAL` и `CVD_DIVERGENCE` исключены ввиду отсутствующих источников.
  REVERSAL_WATCH не подтверждается как actionable без отсутствующей live-flow
  progression. Watch/confirmation scores не реконструируются.
- Research confidence не выдаётся за вероятность: LOW / 0, вне actionability.

Все значения берутся из неизменённого существующего config и сохраняются в summary.
Пороги, веса, часы, паттерны, TP/SL и stops по результатам не оптимизировались.

## Planner, simulation и изоляция

`ResearchReplay` наследует хронологический цикл `Replay`, но имеет собственные
Decision-контракт и offline chain. В live/API/Watcher отсутствует выбор этого
профиля; live Decision не принимает `profile`, live config не содержит такого поля.
Файлы live scoring, replay, planner, simulator, API, config и watcher не менялись.
Их SHA-256 до и после зафиксированы в `data/shadow_research/protected-*.json`.

Используются исходные `signal_from_decision`, `build_plan`, `ShadowSimulator`:
та же структурная invalidation, TP1, геометрия и R/R, dedup setup ID, pending expiry,
точный/зональный вход. Зональный вход наблюдается только по последующим закрытиям;
касание внутри OHLC не считается доказанным входом. STOP+TP в одной свече даёт
консервативный `STOP_AMBIGUOUS`, без зачёта её благоприятного экстремума.

Весь storage изолирован под `data/shadow_research`. Каждое Decision/Signal/Plan
содержит profile/research_profile и coverage_flags. У позиции флаги фиксируются
на момент сигнала: в SQLite через `research_identity(signal_id)` и общий
`research_run_contract`; в `positions.json` метки встроены в каждую позицию.
Внутреннюю таблицу состояния неизменного simulator нельзя интерпретировать отдельно
от этих метаданных. Она не записывается в live Shadow DB.

Не вызываются REST, WebSocket, private Bybit, account, journal или risk API.
Существующий simulator хранит внутренний PnL на единицу цены; отчёты и экспорт
позиций не выдают его за доллары. Нет баланса, капитала, sizing, fees/slippage
или funding cash-flow simulation. Единица результатов — R.

## Данные и честная полнота

ADAUSDT: **24.07.2026 00:20 → 22.09.2026 00:20 UTC**, setup 15m, entry 5m.
Повторно используется OHLCV-кэш и **1000 warmup свечей суммарно: по 200 на
1m/5m/15m/1h/4h**, как в существующем replay. Это не 1000 свечей на каждый timeframe.

OI/ratio: 100% ожидаемых 5m слотов. Settlement: 100% ожидаемых расчётов.
Public trades/Delta/UTC CVD: 99.97685185% по архивным разделам.
Последние 20 минут 22 сентября остаются отсутствующими. В эти моменты новые
research signals блокируются; уже открытые позиции продолжают наблюдаться по
полным OHLCV. Дополнительные моменты непригодного order flow (например, ранний
UTC CVD horizon или STALE) также не объявляются CORE_COMPLETE.

`CORE_COMPLETE` означает полноту только V1-контракта, не LIVE fidelity.
Event timestamps служат реконструкцией known-at; реальная задержка публикации
не записана. Закрытия свечей на границе OI не всегда равны первому тику новой
свечи live-адаптера. Дневной архив не доказывает отсутствие внутренних потерь биржи.

## Метрики

Performance включает только CLOSED позиции; OPEN/PENDING не принудительно закрыты
на конце периода. Expectancy = среднее реализованных R, без долларов. Win rate:
wins / closed (включая breakeven в знаменателе). Profit factor = positive R /
abs(negative R); если знаменатель отсутствует — null, не бесконечность.
Пустые средние/доли — null с count=0. Total R пустой выборки — 0.

Серии побед/убытков сортируются по UTC closed_at, затем стабильному ID при равенстве.
Сегменты: LONG/SHORT, фактический UTC час входа, Setup/Entry bands, существующие
regime и pattern identifiers на момент сигнала. Это описательная статистика,
без выбора лучших фильтров. При малых count различия ненадёжны.

MFE/MAE используют существующую консервативную OHLC-логику simulator. Exit-свеча
не даёт неизвестного благоприятного excursion до STOP; значит MFE не является
tick-exact максимумом и может быть занижен. Диагностика losing MFE и winning MAE
не меняет stops.

## Запуск и результаты

Из `C:\Trading\TradeGuard`:

```powershell
.venv\Scripts\python -m backend.shadow.research --start 2026-07-24T00:20:00Z --end 2026-09-22T00:20:00Z --output data/shadow_research/full
```

CLI читает только подготовленные кэши. Неполные OHLCV, включая warmup, приводят
к ошибке вместо сокращения диапазона. Run с тем же hash не перезаписывается.
Summary/deterministic hash исключают runtime duration; время записывается отдельно.

Два суточных запуска 21.09 00:20 → 22.09 00:20 совпали полностью:
`08a8be1bac032b8b3cae937ec11eec5f19f514b232e9da4c08308e09fa852515`.
Подтверждение: `data/shadow_research/determinism.json`.
Единственный полный прогон завершён; повторного запуска не было. Итоговые
`summary.json`, `positions.json` и `report.md` находятся в
`data/shadow_research/full/runs/e0da2b8c77d8496dfd45a894/`.

Итог: 17280 решений → 763 actionable → 293 signals → 106 valid plans →
106 entries → 106 closed. Wins/losses: 30/76; total −1.087199R;
expectancy −0.010257R; profit factor 0.985695.
SHA-256 защищённых файлов совпали; `data/shadow_research/validation.json`.

Целевые тесты: `test_historical_core.py`, `test_shadow_replay.py`,
`test_shadow_planner.py`, `test_shadow_simulator.py`, `test_historical_evidence.py`.
**94 passed**, 12.78 секунды. Полный suite и frontend build не запускались.
