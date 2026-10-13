# Описательное состояние рынка

`GET /markets/BTCUSDT/market-state?interval=15` возвращает типизированный MarketStateSnapshot. В нём есть symbol, interval, timestamp, status, trend_state, structure_state, market_phase, momentum_state, volatility_state, volume_state, extension_state, regime, reasons, вложенные structure, price_position и volume_profile.

Это детерминированные правила над свечами и существующими индикаторами. LLM, торговых рекомендаций и итогового scoring нет. Коррелирующие индикаторы остаются в своих логических группах и не считаются независимыми голосами.

## Правила состояний

Market phase: RANGING при активном диапазоне; TRENDING при направленной структуре; TRANSITION при смешанных swings/смене характера; иначе UNDEFINED.

Momentum использует |RSI−50|: STRONG от 15, WEAK до 5, иначе NORMAL. Падение этой величины на 3 относительно предыдущей свечи имеет приоритет и даёт COOLING. Оно не означает направление сделки.

Volatility: ATR относительно среднего последних до 50 подтверждённых ATR (минимум 20). LOW <0.75, NORMAL <1.5, HIGH <2.5, EXTREME ≥2.5. Недостаток истории — UNDEFINED.

Volume: RVOL ≥1.5 — EXPANDING; возвращение ниже 1.5 после такого значения — DECLINING_AFTER_EXPANSION; RVOL <0.5 — LOW; снижение минимум на 0.2 — DECLINING; иначе NORMAL. Живая свеча ещё не набрала полный объём, поэтому её LOW не следует сравнивать с закрытой свечой без учёта возраста.

Extension считается от EMA20 в ATR, пороги 1.5/2.5/4; расстояния до остальных ориентиров доступны отдельно. До прогрева — UNDEFINED/null.

## Regime: порядок правил

Выбирается первое подходящее правило:

1. CLIMAX: Volume Z-score ≥3 и EXTREME extension.
2. POST_CLIMAX: первая свеча после CLIMAX, если правило CLIMAX уже не выполняется.
3. BREAKOUT: подтверждённый BOS или RANGE_BREAK на текущей свече.
4. PARABOLIC: сильная направленная последовательность swings и EXTREME extension.
5. IMPULSE: тело свечи ≥1.5 ATR и RVOL ≥1.5.
6. COMPRESSION: активный диапазон и LOW volatility.
7. EXPANSION: HIGH/EXTREME volatility и EXPANDING volume.
8. PULLBACK: цена пересекла EMA20 против направления подтверждённой структуры.
9. CONSOLIDATION: активный диапазон.
10. BASE: ещё нет направленного структурного контекста.
11. TRANSITION: остальные случаи.

REACCUMULATION/REDISTRIBUTION оставлены для уточнения модели: в этой фазе движок их не выдаёт, чтобы не приписывать свечам недоказанный смысл. Regime — простая основа классификации, не распознавание всех рыночных фаз. `reasons` объясняет выбранное правило. Числовые пороги режима сейчас находятся в market_state.py; пользовательская конфигурация вынесена прежде всего для структурных правил и профиля.

Статус PROVISIONAL относится к текущему описанию: RSI, объём, extension и режим могут меняться внутри свечи. Вложенные структурные события при этом остаются CONFIRMED. См. STRUCTURE.md для времён подтверждения и гарантий неизменности событий.

## Как пользоваться

1. Запустите backend и frontend по README, откройте http://127.0.0.1:5173.
2. Найдите USDT perpetual через поле поиска или щёлкните строку scanner, выберите интервал.
3. Убедитесь, что API/REST/WebSocket online и Last update меняется.
4. Сначала смотрите чистые свечи. По необходимости включайте Swings, Structure, Support / Resistance, Liquidity, Volume Profile. EMA и VWAP можно выключить отдельно.
5. Под графиком находятся Market state, Structure, Liquidity и Rolling volume profile. Раскройте Zones, range and price distances для подробностей.
6. PROVISIONAL — текущая незакрытая свеча. CONFIRMED — выполнены условия подтверждения. Позднее появление swing на три свечи — ожидаемое поведение, защищающее от знания будущего.
7. RSI/MACD/Volume остаются отдельными панелями; подробные числовые индикаторы — ниже. Программа пока описывает наблюдаемые данные, решение о сделке не выдаёт.

Phase 4 добавляет OI, funding, trades Delta/CVD, liquidations и order book; см. PHASE4.md. Phase 5 отдельно объединяет пригодные наблюдения в DecisionSnapshot; см. PHASE5.md. Этот документ описывает базовый MarketState Phase 3.
