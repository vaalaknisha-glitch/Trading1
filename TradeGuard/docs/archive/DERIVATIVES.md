# Производные данные: OI, funding, account ratio

Все источники публичные, API-ключи и доступ к аккаунту не нужны. Обновления каждой REST-серии независимы: ошибка funding не удаляет OI. Ответ содержит source timestamps, `data_quality` и `errors`; сохранённые устаревшие значения не подменяют свежие.

## Open Interest

OI — показатель открытых контрактов. Для выбранных linear USDT инструментов единица поля openInterest — базовый актив. Историческое поле сохраняется как прислал Bybit; текущий ticker OI указан отдельно и не подменяет исторический ряд. Источник: [Open Interest API](https://bybit-exchange.github.io/docs/v5/market/open-interest).

Поддержаны периоды 5, 15, 30, 60, 240, 1440 минут (Bybit 5min/15min/30min/1h/4h/1d). 1m OI не выдумывается: UI на 1m использует 5m. Получаются до 200 записей за запрос, объединяются по timestamp с сохранёнными, кэш до 1000. Обновление не чаще 60 секунд. Полной пагинации всей доступной OI-истории в UI пока нет.

Change — разность соседних OI; change_percent — 100×(current/previous−1). Горизонты 5m/15m/1h/4h требуют точного соответствующего timestamp: на редком периоде неподдержанный короткий горизонт остаётся null. Acceleration — изменение скорости OI в единицах базового актива/мин². При смене шага учитывается реальная длительность.

Среднее, population std, Z-score и percentile используют последние 100 наблюдений, включая текущее, минимум 20. Percentile — доля ниже текущего плюс половина равных. Нулевая дисперсия даёт null Z-score. RISING/FALLING требуют изменения более ±0.05%; иначе FLAT. Интенсивность уровня OI: |Z|≥2 ELEVATED, ≥3 EXTREME. EXTREME_INCREASE/DECREASE дополнительно требуют Z изменения OI ≥3/≤−3, минимум 20 изменений.

Price/OI сравнивает цену и OI на одинаковых двух временных отметках. Если цены не удалось совместить — UNDEFINED. Возможные контексты:

| Состояние | Осторожная интерпретация |
|---|---|
| PRICE_UP_OI_UP | Рост цены сопровождается увеличением участия |
| PRICE_UP_OI_DOWN | Возможно закрытие позиций, включая покрытие шортов |
| PRICE_DOWN_OI_UP | Падение сопровождается ростом открытых позиций |
| PRICE_DOWN_OI_DOWN | Возможно сокращение позиций/ликвидации лонгов |
| MIXED | Изменения слишком малы для направленного описания |

Это неоднозначные наблюдения: OI не раскрывает намерения участников и не даёт сторону будущей сделки.

## Funding

История содержит расчётные funding payments, текущая ставка ticker — отдельное изменяемое значение. Интервал funding зависит от инструмента; таймер берётся из nextFundingTime, а не жёстко заданных 8 часов. [Funding history API](https://bybit-exchange.github.io/docs/v5/market/history-fund-rate).

Рассчитываются previous/change, mean/std/Z/percentile; текущая ставка, если доступна, добавляется к статистической выборке как последнее предварительное наблюдение. Funding trend — знак изменения ставки. API хранит доли: 0.0001 = 0.01%. NEUTRAL — от −0.00001 до +0.00001; дальше POSITIVE/NEGATIVE. EXTREME_POSITIVE/NEGATIVE: |ставка|≥0.001 или |Z|≥3 с сохранением знака ставки. Это начальные описательные пороги, без автоматического контртрендового действия.

## Long/short ratio

Это доли **держателей аккаунтов**, а не размеров позиций: buyRatio→long_ratio, sellRatio→short_ratio, их частное→long_short_ratio. При short_ratio=0 частное null. LONG_HEAVY при long_ratio>0.55, SHORT_HEAVY <0.45, иначе BALANCED. Изменения по горизонтам выражены в долях, не в процентах объёма. [Account ratio API](https://bybit-exchange.github.io/docs/v5/market/long-short-ratio).

```text
GET /markets/BTCUSDT/derivatives?interval=5
GET /markets/BTCUSDT/open-interest?interval=15
GET /markets/BTCUSDT/funding
GET /markets/BTCUSDT/long-short?interval=5
```

DerivativesSnapshot содержит вложенные oi/funding Statistics, текущие ticker-значения, ratios, price_oi_state, participation_state, liquidations и data_quality по источникам. Никаких итоговых рекомендаций/баллов нет. Чистые функции поддерживают ограничение as_of для OI/funding; для replay передавайте только известную к тому моменту историю. Исторические API биржи могут задерживаться на экстремальных движениях; качество оценивается по timestamp, а не одному успешному HTTP-коду.
