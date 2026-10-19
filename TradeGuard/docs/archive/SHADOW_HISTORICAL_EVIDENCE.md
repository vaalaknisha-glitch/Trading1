# 8D-A2 — исторические evidence ADAUSDT

Запрос: **2026-07-24 00:20 → 2026-09-22 00:20 UTC**, setup 15m / entry 5m.
Изменены только offline-импорт и подключение импортированного evidence к существующему
HISTORICAL_REPLAY. Live engine, gates, веса, Shadow watcher и торговля не изменялись.

## Источники и покрытие

Официальные источники:
- [Open Interest](https://bybit-exchange.github.io/docs/v5/market/open-interest), `openInterest`, 5min.
- [Account ratio](https://bybit-exchange.github.io/docs/v5/market/long-short-ratio), 5min; доли аккаунтов, не объёма позиций.
- [Funding settlements](https://bybit-exchange.github.io/docs/v5/market/history-fund-rate).
- [Public trades ADAUSDT](https://public.bybit.com/trading/ADAUSDT/), дневные CSV.gz.
- [Каталог исторических данных Bybit](https://www.bybit.com/en/derivative-activity/history-data).

В таблице для всех строк запрошен полный диапазон выше. Для дискретных источников
покрытие считается по ожидаемым timestamp в `(start, end]`: 5 минут для OI/ratio,
8 часов для settlement funding в этом диапазоне. Пропуск — отсутствующий ожидаемый
слот, а не штатный интервал между публикациями. Для сделок измеряется покрытие
валидированными дневными разделами, а не непрерывность наличия отдельных сделок.

| Источник | Фактический диапазон UTC | Получено / ожидалось | Покрытие | Макс. пропуск | Качество |
|---|---|---:|---:|---|---|
| OI | 24.07 00:25 → 22.09 00:20 | 17280 / 17280 | 100% | 0 | реконструкция point-in-time |
| Account ratio | 24.07 00:25 → 22.09 00:20 | 17280 / 17280 | 100% | 0 | реконструкция point-in-time |
| Funding settlement | 24.07 08:00 → 22.09 00:00 | 180 / 180 | 100% | 0 | только settlement |
| Trades / Delta / UTC CVD | 24.07 00:20 → 22.09 00:00 | 17276 / 17280 окон | 99.97685185185185% | 20 минут | PARTIAL |
| Current/predicted funding | — | — | 0% | 60 дней | UNAVAILABLE |
| Orderbook / walls | — | — | 0% | 60 дней | UNAVAILABLE |
| Liquidations | — | — | 0% | 60 дней | UNAVAILABLE |

Есть также сутки warmup OI/ratio/settlements до начала запроса. OHLCV-кэш 8D-A
переиспользован без повторной загрузки; предыдущий аудит подтвердил весь диапазон.
Машиночитаемый итог: `docs/shadow-8da2-validation.json`.

### Обновление доступности 21–22 сентября

Ранее файл 21 сентября отсутствовал. Во время этого продолжения официальный каталог
уже содержал `ADAUSDT2026-09-21.csv.gz`: HTTP 200, **9 177 473 байта**, Last-Modified
**22 сентября 01:11:51 UTC**. Файл полностью скачан, проверен и импортирован;
247378 сделок. Это архивные данные, не подстановка live.

22 сентября: HTTP **404 / NoSuchKey**. Интервал `[22.09 00:00, 22.09 00:20)`
остаётся отсутствующим. Диапазон запроса не сокращён.

Всего: 60 дневных архивов, 9172338 сделок, 0 обнаруженных дубликатов,
**343724215 байт compressed / 1091771677 байт extracted**. Проверены gzip CRC/EOF,
размер, symbol, сторона агрессора, порядок времени, границы UTC-дня. При ошибке
раздел не становится покрытым. Сырой архив и SHA-256 сохранены для воспроизводимости.

## Orderbook: исследование без большой загрузки

Проверены HTTP Range-запросами ZIP central directory для 24.07, 15.08 и 20.09.
Пример: https://quote-saver.bycsi.com/orderbook/linear/ADAUSDT/2026-07-24_ADAUSDT_ob200.data.zip

Формат: ZIP с `.data`, JSONL; сообщения `snapshot` / `delta`,
`topic=orderbook.200.ADAUSDT`, массивы bids/asks, `u`, `seq`, `ts`.
В начальном snapshot образца **200 уровней с каждой стороны**. Последующие delta
в просмотренных первых 100 сообщениях идут примерно раз в **100 мс**; между первым
snapshot и delta — 1 мс. Это измерение образца, не гарантия cadence за весь период.

| День | Compressed bytes | Extracted bytes |
|---|---:|---:|
| 24.07 | 19691862 | 139309159 |
| 15.08 | 13735453 | 103560093 |
| 20.09 | 29674128 | 191809343 |

Оценка 60 дней по среднему трёх образцов: **1.26202886 GB compressed /
8.6935719 GB extracted** (десятичные GB). Сработал лимит **5 GB extracted**;
полные ZIP не загружены и стакан не импортирован. Наличие каждого дневного файла
за 60 дней не утверждается: проверены указанные образцы.

Действующий live gate требует валидный и свежий стакан и полное покрытие первого
окна 0.1%; окна 0.25%/0.5% также нельзя объявлять полными без достаточной глубины.
Live snapshot проверяет свежесть 10 секунд, сохраняются проверки sequence/reset.
Для persistent walls нужны непрерывные обновления минимум 10 секунд; отдельный
snapshot этого не доказывает. Нужны исходный snapshot, все delta, корректные reset,
контроль пропусков и достаточное покрытие окна. Replay-only ослабления gate нет.

## Ликвидации и семантические ограничения

В исследованных официальных источниках не найден проверенный публичный архив
исторических ликвидаций. [allLiquidation WebSocket](https://bybit-exchange.github.io/docs/v5/websocket/public/all-liquidation)
даёт live-события, не backfill. Поэтому `UNAVAILABLE`, не ноль.

Settlement funding хранится и доступен как историческая статистика, но
`current_funding=null`, quality funding `UNAVAILABLE`: эта история не эквивалентна
историческому текущему/прогнозному funding live Decision Engine.

OI/ratio допускаются только при наличии точного ожидаемого timestamp; отсутствующий
слот не forward-fill. Статистика обрезается до непрерывного суффикса, чтобы не
вычислять изменение через разрыв. Нет tick-level истории между 5m измерениями.

Trades проходят существующие normalizer / TradeAggregator / CVD-функции. Evidence
на закрытии свечи восстанавливает последний момент перед закрытием из уже
завершённых минут. Следующая минута не используется. Сохранены агрессорные Buy/Sell,
UTC-сброс CVD и live-порог STALE более 30 секунд без последней сделки. Отсутствующий
дневной архив даёт `GAPPED`, `UNAVAILABLE`, `bucket=null`, `current_cvd=null`.

Покрытие CVD — покрытие UTC-дневной реконструкции. Исторический rolling CVD конкретной
live-сессии, CVD divergence и trade Volume Profile не реконструированы; текущий
CANDLE_APPROXIMATION остаётся без изменений. Полнота файла предполагает полноту
публичного дневного раздела; внутреннюю потерю событий у биржи доказать нельзя.
Event timestamp используется как реконструкция known-at: реальные исторические
задержки публикации/доставки не записаны. Это дополнительное ограничение fidelity.

## Проверка

`python -m pytest tests/test_historical_evidence.py tests/test_shadow_replay.py -q`
→ **18 passed**, 6.27 s. Проверены pagination, границы времени, отсутствие будущих
данных, совпадение префикса с batch, дубликаты, пропуски, funding semantics,
сохранение hard gates и изоляция существующего replay. Полный suite не запускался.

Один суточный replay: **21.09 00:20 → 22.09 00:20 UTC**, 288 решений, 7.476 s.
OI/ratio READY: 288; order flow READY: 284, missing: 4.
**FULL=0, PARTIAL=0, INSUFFICIENT=288**, сигналов/позиций 0.
Digest: `61fff99569e5d03f36c4ded067b27c4957957e638819b1f80d1b86933e4881ab`.
Детерминизм и prefix/batch проверены целевыми тестами; повторный суточный production
прогон не запускался. Результат:
`data/shadow_replay_60d/runs/84291c39c40cae8049e7394e/summary.json`.

Новый 60-дневный прогон не запускался: обязательный book gate остаётся недоступным
на всём диапазоне, поэтому новый прогон не даст достоверного replay live-стратегии.

## Повторное использование кэша

Из `C:\Trading\TradeGuard`, без live-подключений:

```powershell
.venv\Scripts\python -m backend.shadow.replay --symbol ADAUSDT --start 2026-09-21T00:20:00Z --end 2026-09-22T00:20:00Z --output data/shadow_replay_60d --historical-cache data/shadow_replay_8da2/evidence --offline
```

Существующий run с тем же hash защищён от перезаписи. Для повторного идентичного
запуска нужен другой output с копией требуемого OHLCV-кэша.
Импорт можно продолжить через `python -m backend.shadow.replay.historical`
с `--inventory`, `--output`, `--symbol`, `--start`, `--end`; inventory предварительно
проверяется по размерам. Изолированные кэши и результаты не записываются в live DB.

**Можно ли достоверно replay CURRENT LIVE strategy за все 60 дней? NO.**
Импортировано больше истинных evidence, но отсутствуют обязательный стакан/walls,
current funding, ликвидации и последние 20 минут trades; часть live-derived
семантики и фактические arrival timestamps также не восстановлены.
