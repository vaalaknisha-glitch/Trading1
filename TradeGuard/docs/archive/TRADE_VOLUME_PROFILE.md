# Профиль по реальным сделкам

Phase 3 `CANDLE_APPROXIMATION` сохранён. Phase 4 добавляет `TRADE_BASED`: каждое фактическое исполнение помещается целиком в bin своей цены. Внутрисвечное распределение больше не предполагается равномерным.

Bin содержит lower/upper/center, total_volume (совместимый volume), buy_volume, sell_volume, delta и delta_percent. Объём — базовый актив. Дельта использует сторону taker, а не направление изменения цены. Количество наблюдавшихся сделок не гарантирует полного покрытия выбранного периода.

POC/VAH/VAL и HVN/LVN используют те же правила, что Phase 3: POC максимального bin, непрерывная Value Area от POC по соседним объёмам, доля 70%, локальные узлы. Для распределения по цене используется общий расчёт с плоскими ценовыми точками вместо диапазонов свечей. Сумма bins равна объёму принятых сделок; сохраняются объёмы каждой стороны.

```text
GET /markets/BTCUSDT/volume-profile?interval=5&method=trade_based&profile=rolling&bins=40&bars=200
GET /markets/BTCUSDT/volume-profile?interval=5&method=candle_approximation
```

Оба ответа сохраняют совместимые bins.volume, POC/VAH/VAL, profile_start/end, method и complete. Дополнительные buy/sell поля есть у trade-based. В UI включите **Volume Profile**, затем выберите **CANDLE** или **TRADES**. Rolling, UTC Session и Visible работают для обоих. Anchored доступен через API start/end, интерактивного якоря пока нет.

Rolling запрашивает interval×bars минут, но trades берутся только из ограниченного наблюдавшегося буфера. После запуска это часто несколько минут вместо всех 200 свечей. `complete=false` и подпись partial history явно показывают неполное покрытие. После разрыва недостающий trade volume не синтезируется из свечей. Профиль обновляется с ограничением частоты; не пересчитывается на каждую сделку.

Сравнивать CANDLE и TRADES нужно при одинаковых start/end, bins и полноте данных. Иначе разные POC могут объясняться разными выборками, а не ошибкой. Даже полный trade-based профиль — только наблюдавшиеся публичные исполнения Bybit, не совокупность бирж и не стакан. Обычные вертикальные Volume, RVOL, OBV, CMF, MFI и VWAP сохранены.
