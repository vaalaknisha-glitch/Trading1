import {createContext,useContext,useState,type ReactNode} from 'react';
import {readLanguage,saveLanguage,type Language} from './decisionStrings';

const LanguageContext=createContext<{lang:Language;setLang:(lang:Language)=>void}|null>(null);
export function LanguageProvider({children}:{children:ReactNode}){
 const [lang,update]=useState<Language>(readLanguage);
 function setLang(value:Language){update(value);saveLanguage(value);}
 return <LanguageContext.Provider value={{lang,setLang}}>{children}</LanguageContext.Provider>;
}
// Exact presentation strings only: never rewrite API objects or diagnostic evidence.
const ru:Record<string,string>={
 "Market Structure":"Структура рынка",
 "Market state":"Состояние рынка",
 "Rolling volume profile":"Скользящий профиль объёма",
 "Indicators":"Индикаторы",
 "Last confirmed candle":"Последняя подтверждённая свеча",
 "Loading confirmed structure…":"Загрузка подтверждённой структуры…",
 "view · events are CONFIRMED":"снимок · события ПОДТВЕРЖДЕНЫ",
 "Pivot labels appear at confirmation, not at the earlier pivot.":"Метки пивотов появляются при подтверждении, а не на более раннем пивоте.",
 "Trend":"Тренд",
 "Market phase":"Фаза рынка",
 "Momentum":"Импульс",
 "Volatility":"Волатильность",
 "Volume":"Объём",
 "Extension":"Растянутость",
 "Regime":"Режим",
 "Last HH":"Последний HH",
 "Last HL":"Последний HL",
 "Last LH":"Последний LH",
 "Last LL":"Последний LL",
 "Protected high":"Защищённый максимум",
 "Protected low":"Защищённый минимум",
 "Latest BOS":"Последний BOS",
 "Latest CHOCH":"Последний CHOCH",
 "Latest sweep":"Последний сбор ликвидности",
 "Nearest HVN":"Ближайший HVN",
 "Nearest LVN":"Ближайший LVN",
 "Price / POC":"Цена относительно POC",
 "Price / value area":"Цена относительно зоны стоимости",
 "200 bars":"200 свечей",
 "Zones, range and price distances":"Зоны, диапазон и расстояния цены",
 "Range":"Диапазон",
 "Low":"Минимум",
 "High":"Максимум",
 "Width / ATR":"Ширина / ATR",
 "Price distances / ATR":"Расстояния цены / ATR",
 "Range confidence describes rule coverage, not trade probability.":"Уверенность диапазона отражает выполнение правил, а не вероятность сделки.",
 "pivots":"пивотов",
 "flips":"смен роли",
 "Waiting for indicator history…":"Ожидание истории для индикаторов…",
 "Closed candle":"Закрытая свеча",
 "Live candle · provisional":"Текущая свеча · предварительно",
 "All trend values":"Все значения тренда",
 "All momentum values":"Все значения импульса",
 "All volatility values":"Все значения волатильности",
 "All volume values":"Все значения объёма",
 "— = insufficient history or undefined denominator.":"— = недостаточно истории или знаменатель не определён.",
 "bars processed.":"свечей обработано.",
 "VWAP uses a partial UTC session.":"VWAP использует неполную сессию UTC.",
 "Groups contain related measurements, not independent votes.":"В группах объединены связанные показатели, а не независимые голоса.",
 'DEVELOPER DASHBOARD / PHASE 6':'Панель TradeGuard / Этап 6','Search USDT perpetuals…':'Поиск USDT-фьючерсов…','Search symbols':'Поиск инструментов','Market':'Рынок',
 '24H CHANGE':'Изменение за 24 ч','24H VOLUME':'Объём за 24 ч','LAST UPDATE':'Последнее обновление','API unavailable':'API недоступен',
 'Waiting for active instruments from Bybit…':'Ожидание списка инструментов Bybit…','System':'Система','Active subscriptions':'Активных подписок','Market update':'Обновление рынка','Receive delay, ms *':'Задержка приёма, мс *','Storage':'Хранилище','Stored candles':'Сохранено свечей','Latest candle (open)':'Последняя свеча (открытие)',
 '* Local receive time minus exchange timestamp; clocks may differ.':'* Время приёма минус время биржи; часы могут различаться.',
 'TRADER STATE':'СОСТОЯНИЕ ТРЕЙДЕРА','Local records and decision support only. No exchange orders.':'Локальный контроль риска и решений. Биржевые ордера отсюда не отправляются.',
 'Trades today':'Сделок сегодня','Realized PnL today':'Реализованный PnL сегодня','Consecutive losses':'Убыточных сделок подряд','Risk used today':'Использованный риск сегодня','Trader Risk':'Риск трейдера',
 'Risk profile':'Профиль риска','PLAN TRADE':'ПЛАН СДЕЛКИ','POSITION MANAGER':'СОПРОВОЖДЕНИЕ ПОЗИЦИИ','LOCAL JOURNAL':'ЛОКАЛЬНЫЙ ЖУРНАЛ',
 'Set your reference equity before calculating position size. No balance is read from Bybit.':'Укажите расчётный капитал для определения размера позиции. В этом расчёте баланс Bybit не используется.',
 'BYBIT ACCOUNT':'АККАУНТ BYBIT','READ ONLY':'ТОЛЬКО ЧТЕНИЕ','Last check':'Последняя проверка','Wallet':'Кошелёк','Equity USD':'Капитал, USD','Available USD':'Доступно, USD','Perp UPL USD':'Нереализованный PnL, USD',
 'OPEN POSITIONS':'ОТКРЫТЫЕ ПОЗИЦИИ','No open USDT positions.':'Нет открытых USDT-позиций.','POSITION SYNC':'СИНХРОНИЗАЦИЯ ПОЗИЦИЙ','REST FALLBACK':'Резервный REST',
 'Exchange sync':'Синхронизация биржи','Any positions below are last known snapshots, not confirmed open.':'Ниже показаны последние известные снимки; открытое состояние не подтверждено.',
 'Entry':'Вход','Mark':'Марк-цена','Size':'Размер','Leverage':'Плечо','Liquidation price':'Цена ликвидации','UPnL':'Нереализованный PnL','Observed MFE':'Наблюдаемый MFE','Observed MAE':'Наблюдаемый MAE','Current R':'Текущий R',
 'Structure (15m)':'Структура (15м)','Current structure thesis':'Состояние сценария','Original entry thesis':'Исходный сценарий входа','Early Exit Risk (if closing fully)':'Риск раннего выхода (при полном закрытии)','Exit advisory':'Рекомендация по сопровождению',
 'EXCHANGE POSITION':'БИРЖЕВАЯ ПОЗИЦИЯ','READ ONLY — TradeGuard cannot modify this position.':'ТОЛЬКО ЧТЕНИЕ — TradeGuard не может изменить эту позицию.',
 'Opposite confirmed structure':'Подтверждённая встречная структура','No event since observation':'Нет событий с начала наблюдения','Invalidation':'Отмена сценария','Distance to invalidation':'До отмены сценария','Relevant levels':'Значимые уровни','price units':'ед. цены','since':'с','mark samples':'наблюдений марк-цены','sampled REST observation':'периодическое наблюдение REST','Last observed':'Последнее наблюдение',
 'R uses the current usable SL/structure distance, not an unknown initial trade risk. No original entry thesis is inferred.':'R рассчитан по текущему доступному SL/структуре; исходный риск неизвестен. Исходный сценарий входа не восстанавливается.',
 'Data quality':'Качество данных','Reasons / limitations':'Причины / ограничения',
 'RECENT EXECUTIONS':'ПОСЛЕДНИЕ ИСПОЛНЕНИЯ','EXECUTION SYNC':'СИНХРОНИЗАЦИЯ ИСПОЛНЕНИЙ','Recent cached fills only; no local journal entries.':'Только последние сохранённые исполнения; без записей в локальный журнал.',
 'No executions in the observed recent window.':'Нет исполнений в наблюдаемом окне.','Execution history unavailable / initializing.':'История исполнений недоступна / загружается.',
 'Symbol':'Инструмент','Side':'Сторона','Qty':'Количество','Price':'Цена','Fee':'Комиссия','Maker/Taker':'Мейкер/Тейкер','Maker':'Мейкер','Taker':'Тейкер','Time':'Время',
 'ORDERS':'ОРДЕРА','ORDER SYNC':'СИНХРОНИЗАЦИЯ ОРДЕРОВ','Last known order states; executions remain the source of fills.':'Последние известные состояния ордеров; источник фактических исполнений — поток исполнений.',
 'No current or observed recent orders.':'Нет текущих или недавно наблюдавшихся ордеров.','Orders unavailable / initializing.':'Ордера недоступны / загружаются.','Type':'Тип','Status':'Статус','Filled':'Исполнено','Remaining':'Осталось','Avg fill':'Средняя цена исполнения','Trigger':'Триггер','Reduce Only':'Только сокращение','current state unknown':'текущее состояние неизвестно','Yes':'Да','No':'Нет',
 'Dashboard stream':'Поток панели','Swings':'Свинги','Structure':'Структура','Support / Resistance':'Поддержка / Сопротивление','Liquidity':'Ликвидность','Volume Profile':'Профиль объёма','Lower panes: RSI / MACD / Volume':'Нижние панели: RSI / MACD / Объём','UTC day':'День UTC',
 'Volume Profile mode':'Режим профиля объёма','Volume Profile method':'Источник профиля объёма','Rolling  /  200 bars':'Последние 200 свечей','UTC day / Session':'День UTC / Сессия','Visible range':'Видимая область',
};
const statuses:Record<string,string>={NORMAL:'НОРМАЛЬНЫЙ',VERIFIED:'ПРОВЕРЕН',NOTVERIFIED:'НЕ ПРОВЕРЕН',PARTIAL:'ЧАСТИЧНЫЕ ДАННЫЕ',LIVE:'ОНЛАЙН',ONLINE:'онлайн',OFFLINE:'офлайн',CONNECTING:'подключение',UNAVAILABLE:'НЕДОСТУПНО',INITIALIZING:'ИНИЦИАЛИЗАЦИЯ',GAPPED:'С РАЗРЫВАМИ',STALE:'УСТАРЕЛО',UNKNOWN:'НЕИЗВЕСТНО',RECONCILING:'СВЕРКА ДАННЫХ',BUY:'ПОКУПКА',SELL:'ПРОДАЖА',NEW:'НОВЫЙ',PARTIALLYFILLED:'ЧАСТИЧНО ИСПОЛНЕН',FILLED:'ИСПОЛНЕН',CANCELLED:'ОТМЕНЁН',CANCELED:'ОТМЕНЁН',REJECTED:'ОТКЛОНЁН',LIMIT:'ЛИМИТНЫЙ',MARKET:'РЫНОЧНЫЙ',STOP:'СТОП'};
export function appText(text:string,lang:Language){return lang==='ru'?ru[text]??text:text;}
export function statusText(text:string|null|undefined,lang:Language){if(text==null)return '—';return lang==='ru'?statuses[text.replace(/[ _-]/g,'').toUpperCase()]??text:text;}
export function useAppLanguage(){const context=useContext(LanguageContext);if(!context)throw Error('LanguageProvider missing');const {lang}=context;return {...context,tr:(text:string)=>appText(text,lang),st:(text:string|null|undefined)=>statusText(text,lang),tf:(value:string)=>({'1':'1','5':'5','15':'15'}[value]?value+(lang==='ru'?'м':'m'):({'60':'1','240':'4'}[value]??value)+(lang==='ru'?'ч':'h'))};}

// Finite display vocabulary from the structure models/description rules.
const marketStates:Record<string,string>={"BULLISH": "Бычий", "BEARISH": "Медвежий", "STRONG_BULLISH": "Сильно бычий", "STRONG_BEARISH": "Сильно медвежий", "RANGE": "Диапазон", "UNDEFINED": "Не определено", "TRENDING": "Трендовый рынок", "RANGING": "Рынок в диапазоне", "TRANSITION": "Переходный режим", "NORMAL": "Обычная", "HIGH": "Высокая", "LOW": "Низкая", "EXTREME": "Экстремальная", "EXPANDING": "Растёт", "DECLINING": "Снижается", "DECLINING_AFTER_EXPANSION": "Снижается после роста", "COOLING": "Ослабевает", "STRONG": "Сильный", "WEAK": "Слабый", "HIGHLY_EXTENDED": "Сильно растянут", "EXTENDED": "Растянут", "CLIMAX": "Кульминация", "POST_CLIMAX": "После кульминации", "BREAKOUT": "Пробой", "PARABOLIC": "Параболическое движение", "IMPULSE": "Импульс", "COMPRESSION": "Сжатие", "EXPANSION": "Расширение", "PULLBACK": "Откат", "CONSOLIDATION": "Консолидация", "BASE": "База", "ABOVE": "Выше", "BELOW": "Ниже", "AT": "На уровне", "ABOVE_VAH": "Выше VAH", "BELOW_VAL": "Ниже VAL", "INSIDE_VALUE_AREA": "Внутри зоны стоимости", "PROVISIONAL": "ПРЕДВАРИТЕЛЬНО", "CONFIRMED": "ПОДТВЕРЖДЕНО", "CANDLE_APPROXIMATION": "ПРИБЛИЖЕНИЕ ПО СВЕЧАМ", "TRADE_BASED": "ПО СДЕЛКАМ", "LIQUIDITY_SWEEP": "Сбор ликвидности", "SUPPORT": "Поддержка", "RESISTANCE": "Сопротивление"};
export function formatMarketState(value:string,lang:Language){return lang==='ru'?marketStates[value]??value:value;}
const marketTips:Record<string,[string,string]>={"Trend": ["Общее направление цены по подтверждённой структуре.", "Overall price direction from confirmed structure."], "Structure": ["Последовательность подтверждённых максимумов, минимумов и структурных пробоев.", "Sequence of confirmed highs, lows and structural breaks."], "Market phase": ["Тренд, диапазон или переходное состояние рынка.", "Trending, ranging or transitional market phase."], "Extension": ["Расстояние цены от EMA20 в единицах ATR.", "Price distance from EMA20 in ATR units."], "Regime": ["Обобщённое состояние рынка: контекст, а не отдельный сигнал.", "Overall market condition: context, not a separate signal."], "Last HH": ["Более высокий максимум.", "Higher high."], "Last HL": ["Более высокий минимум.", "Higher low."], "Last LH": ["Более низкий максимум.", "Lower high."], "Last LL": ["Более низкий минимум.", "Lower low."], "Latest BOS": ["Подтверждённый пробой структуры в направлении движения.", "Confirmed structural break in the direction of the move."], "Latest CHOCH": ["Изменение характера структуры; ранний признак возможной смены движения.", "Change of character; an early sign of a possible change in direction."], "Protected high": ["Структурный максимум; его пробой может отменить текущий структурный сценарий.", "Structural high whose break may invalidate the current structural scenario."], "Protected low": ["Структурный минимум; его пробой может отменить текущий структурный сценарий.", "Structural low whose break may invalidate the current structural scenario."], "PDH": ["Максимум предыдущего дня UTC.", "Previous UTC day high."], "PDL": ["Минимум предыдущего дня UTC.", "Previous UTC day low."], "PWH": ["Максимум предыдущей недели UTC.", "Previous UTC week high."], "PWL": ["Минимум предыдущей недели UTC.", "Previous UTC week low."], "EQH": ["Зона равных максимумов — возможная концентрация ликвидности.", "Equal-high zone: possible liquidity concentration."], "EQL": ["Зона равных минимумов — возможная концентрация ликвидности.", "Equal-low zone: possible liquidity concentration."], "Latest sweep": ["Выход за уровень ликвидности с возвратом. Сам по себе сбор ликвидности не подтверждает направление.", "Move beyond a liquidity level followed by a return. A sweep alone does not confirm direction."], "POC": ["Цена с наибольшим объёмом в выбранном профиле.", "Price with the most volume in the selected profile."], "VAH": ["Верхняя граница основной зоны стоимости.", "Upper boundary of the main value area."], "VAL": ["Нижняя граница основной зоны стоимости.", "Lower boundary of the main value area."], "Nearest HVN": ["Область повышенного объёма в профиле.", "High-volume region in the profile."], "Nearest LVN": ["Область низкого объёма в профиле.", "Low-volume region in the profile."], "adx": ["Сила тренда без указания его направления.", "Trend strength without direction."], "atr": ["Средний истинный диапазон; мера волатильности и расстояний.", "Average true range: a measure of volatility and distance."], "atr_percent": ["ATR относительно цены, в процентах.", "ATR relative to price, as a percentage."], "relative_volume": ["Текущий объём относительно обычного объёма.", "Current volume relative to typical volume."], "vwap": ["Средняя цена, взвешенная по объёму.", "Volume-weighted average price."], "volume_zscore": ["Насколько текущий объём отклоняется от обычного уровня, в стандартных отклонениях.", "Current volume deviation from its typical level, in standard deviations."]};
export function marketTooltip(key:string,lang:Language){return marketTips[key]?.[lang==='ru'?0:1];}
