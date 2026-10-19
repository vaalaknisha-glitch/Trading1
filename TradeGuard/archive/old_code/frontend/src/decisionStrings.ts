// Presentation only. API enums, scores, gates and request timeframes never change.
export type Language='ru'|'en';
const en={title:'TRADEGUARD DECISION',direction:'Direction',entry:'Entry quality',market:'Market context',setup:'Setup',watch:'Potential reversal signs',confirm:'Reversal structure confirmation',
 entryTimeframe:'Entry analysis timeframe',timeframeTip:'The top selector sets the chart/setup timeframe. This separate timeframe is used for entry price geometry and entry evidence.',
 loading:'Initializing confirmed multi-timeframe evidence…',unavailable:'Decision unavailable',for:'FOR',against:'AGAINST',waiting:'WAITING FOR',empty:'No recorded evidence',
 quality:'Data quality',sources:'Usable sources',confidence:'Classification confidence',scoreNote:'Scores measure rule agreement, not profit probability.',updated:'Updated',
 details:'Patterns, gates, score coverage and timeframes',progression:'Reversal stage',dominant:'Dominant timeframe',entryStructure:'Entry structure',invalidation:'Invalidation',levels:'Known levels',coverage:'Coverage',missing:'Missing',pattern:'Pattern',state:'State',stage:'Stage',match:'Match',gates:'Active restrictions',
 reversalNote:'The API does not expose the reversal target direction. It is not necessarily opposite to Direction (the selected setup direction).',
 marketTip:'How much the available market context supports the selected direction. Descriptions are presentation bands, not probabilities.',
 setupTip:'How closely the detected formation matches setup conditions. Not a probability of profit; descriptive bands use default 70/85 thresholds.',
 entryTip:'Entry quality now, using structure, price location, confirmations and R:R. The backend entry state remains authoritative.',
 watchTip:'Early signs: EMA20 extension, volume climax, CVD divergence and structure weakening. A score of 60 starts Watch; it does not confirm reversal or identify a side here.',
 confirmTip:'35 points for CHOCH, 35 for a later BOS, 30 for a held retest. The scenario targets the opposite of the earlier trend, or the latest CHOCH direction—not necessarily opposite to Direction.',
 absent:'Insufficient data',weakContext:'Weak support for the selected direction',moderateContext:'Moderate support for the selected direction',strongContext:'Strong support for the selected direction',
 weakSetup:'Weak formation match',validSetup:'Good formation match',strongSetup:'Strong formation match',watchNone:'No early signs recorded',watchEarly:'Early signs present',watchHigh:'Marked early signs; not confirmation',
 confirmNone:'Not confirmed',confirmChoch:'Initial structure change (CHOCH)',confirmBos:'CHOCH + BOS; awaiting held retest',confirmFull:'Structure and held retest confirmed',
 rsiLow:'Oversold RSI alone does not confirm a bullish reversal.',rsiHigh:'Overbought RSI alone does not confirm a bearish reversal.',rsiNeutral:'RSI alone does not confirm a reversal.',
 mtfOpposes:'opposes',mtfPullback:'possible pullback, not reversal confirmation',terms:'Terms',
};
const ru:Record<keyof typeof en,string>={title:'TRADEGUARD · РЕШЕНИЕ',direction:'Направление',entry:'Качество входа',market:'Рыночный контекст',setup:'Сетап',watch:'Признаки возможного разворота',confirm:'Структурное подтверждение разворота',
 entryTimeframe:'ТФ оценки входа',timeframeTip:'Верхний переключатель задаёт ТФ графика и сетапа. Этот отдельный ТФ используется для геометрии цены и подтверждений входа.',
 loading:'Подготовка подтверждённых данных нескольких ТФ…',unavailable:'Оценка недоступна',for:'За',against:'Против',waiting:'Ждём',empty:'Нет зафиксированных аргументов',
 quality:'Качество данных',sources:'Доступные источники',confidence:'Уверенность классификации',scoreNote:'Баллы отражают соответствие правилам, а не вероятность прибыли.',updated:'Обновлено',
 details:'Паттерны, ограничения, полнота данных и таймфреймы',progression:'Стадия разворота',dominant:'Старший опорный ТФ',entryStructure:'Структура входа',invalidation:'Уровень отмены сценария',levels:'Известные уровни',coverage:'Полнота данных',missing:'Отсутствуют',pattern:'Паттерн',state:'Состояние',stage:'Стадия',match:'Соответствие',gates:'Действующие ограничения',
 reversalNote:'API не передаёт сторону разворота. Она не обязательно противоположна «Направлению» — направлению выбранного сетапа.',
 marketTip:'Насколько доступный рыночный контекст поддерживает выбранное направление. Текстовые диапазоны — пояснение, не вероятность.',
 setupTip:'Насколько формация соответствует условиям сетапа. Не вероятность прибыли; текстовые диапазоны используют стандартные пороги 70/85.',
 entryTip:'Качество входа сейчас с учётом структуры, положения цены, подтверждений и R:R. Состояние входа берётся из backend.',
 watchTip:'Ранние признаки: удаление от EMA20, кульминация объёма, дивергенция CVD и ослабление структуры. От 60 баллов — наблюдение, а не подтверждение разворота; сторона здесь неизвестна.',
 confirmTip:'35 баллов за CHOCH, 35 за последующий BOS, 30 за удержанный ретест. Сценарий направлен против прежнего тренда либо по последнему CHOCH — не обязательно против «Направления».',
 absent:'Недостаточно данных',weakContext:'Слабо поддерживает выбранное направление',moderateContext:'Умеренно поддерживает выбранное направление',strongContext:'Сильно поддерживает выбранное направление',
 weakSetup:'Слабое соответствие формации',validSetup:'Хорошее соответствие формации',strongSetup:'Сильная формация',watchNone:'Ранние признаки не зафиксированы',watchEarly:'Есть ранние признаки',watchHigh:'Выраженные признаки; разворот не подтверждён',
 confirmNone:'Не подтверждён',confirmChoch:'Начальная смена структуры (CHOCH)',confirmBos:'CHOCH + BOS; ждём удержанный ретест',confirmFull:'Структура и удержанный ретест подтверждены',
 rsiLow:'Перепроданный RSI сам по себе не подтверждает бычий разворот.',rsiHigh:'Перекупленный RSI сам по себе не подтверждает медвежий разворот.',rsiNeutral:'RSI сам по себе не подтверждает разворот.',
 mtfOpposes:'противоречит',mtfPullback:'возможен откат, а не подтверждённый разворот',terms:'Термины',
};
export const decisionText={ru,en};
export function readLanguage():Language{try{return localStorage.getItem('tradeguard.decision.language')==='en'?'en':'ru';}catch{return 'ru';}}
export function saveLanguage(lang:Language){try{localStorage.setItem('tradeguard.decision.language',lang);}catch{/* Storage may be disabled. */}}
const enums:Record<string,string>={BULLISH:'Бычье',BEARISH:'Медвежье',NEUTRAL:'Нейтральное',STRONG_BULLISH:'Сильно бычье',STRONG_BEARISH:'Сильно медвежье',RANGE:'Диапазон',UNDEFINED:'Не определено',UNAVAILABLE:'Недоступно',UNKNOWN:'Неизвестно',
 STRONG_SETUP:'Сильный сетап',VALID_SETUP:'Подходящий сетап',WAIT_FOR_CONFIRMATION:'Ждём подтверждения',WAIT_FOR_RETEST:'Ждём ретеста',WAIT_FOR_BETTER_ENTRY:'Ждём лучшего входа',NO_ENTRY:'Нет входа',WATCH:'Наблюдать',WAIT:'Ждать',SKIP:'Пропустить',TRADE_BLOCKED:'Вход заблокирован',REVERSAL_WATCH:'Наблюдение за разворотом',REVERSAL_CONFIRMED:'Разворот подтверждён',STRUCTURE_WEAKENING:'Ослабление структуры',TREND_HEALTHY:'Тренд сохраняется',EXTENDED:'Цена растянута',RETEST:'Ретест',
 GOOD:'Хороший',ACCEPTABLE:'Приемлемый',POOR:'Слабый',CHASE:'Погоня за ценой',LATE:'Поздний вход',HIGH:'Высокая',MEDIUM:'Средняя',LOW:'Низкая',
 COMPLETE:'Полные',READY:'Готово',LIVE:'Актуально',PARTIAL:'Частичные',DEGRADED:'Ухудшены',UNUSABLE:'Непригодны',GAPPED:'С разрывами',STALE:'Устарели',FUTURE:'Время опережает снимок',INITIALIZING:'Подготовка',
 ALIGNED:'Согласованы',CONFLICTED:'Противоречивы',DEVELOPING:'Формируется',CONFIRMING:'Подтверждается',CONFIRMED:'Подтверждён',INVALIDATED:'Отменён',WEAKENING:'Ослабевает',
 TRENDING:'Тренд',TRANSITION:'Переход',BASE:'База',CLIMAX:'Кульминация',POST_CLIMAX:'После кульминации',PARABOLIC:'Параболическое движение',NORMAL:'Обычная',EXTREME:'Экстремальная',
 STRUCTURE:'Структура',TREND:'Тренд',MOMENTUM:'Импульс',VOLUME:'Объём',ORDER_FLOW:'Поток сделок',DERIVATIVES:'Деривативы',VOLATILITY:'Волатильность',LIQUIDITY:'Ликвидность',PRICE_LOCATION:'Положение цены',MARKET_REGIME:'Рыночный режим',
 DATA_UNUSABLE:'Данные непригодны',INSUFFICIENT_HISTORY:'Недостаточно истории',PROVISIONAL_STRUCTURE:'Структура не подтверждена',CVD_GAPPED:'Разрыв CVD',ORDERBOOK_UNAVAILABLE:'Стакан недоступен',EXTREME_EXTENSION:'Чрезмерное удаление цены',PARABOLIC_MARKET:'Параболический рынок',CLIMAX_ACTIVE:'Кульминация',VOLATILITY_SHOCK:'Скачок волатильности',POOR_RR_GEOMETRY:'Недостаточное R:R',STALE_PRICE:'Цена устарела',
 BREAKOUT_RETEST:'Пробой и ретест',RANGE_BREAKOUT:'Пробой диапазона',VOLATILITY_COMPRESSION_BREAKOUT:'Пробой сжатия волатильности',VOLUME_EXPANSION:'Расширение объёма',OI_EXPANSION:'Рост OI',CVD_DIVERGENCE:'Дивергенция CVD',LIQUIDATION_REVERSAL:'Разворот после ликвидаций',
};
export function stateLabel(value:string,lang:Language){return lang==='ru'?(enums[value.toUpperCase()]??value):value.replaceAll('_',' ');}
export function timeframe(value:string){return value==='60'?'1H':value==='240'?'4H':`${value}m`;}
export const termTips:Record<Language,Record<string,string>>={
 ru:{BOS:'Подтверждённый пробой структуры.',CHOCH:'Первый признак возможной смены структуры.',CVD:'Накопительная разница агрессивных покупок и продаж.',OI:'Открытый интерес: объём незакрытых деривативных позиций.',RVOL:'Объём относительно обычного объёма за сопоставимый период.',ATR:'Средний истинный диапазон; мера волатильности и расстояний.',EMA:'Экспоненциальная скользящая средняя.',VWAP:'Средняя цена, взвешенная по объёму.',POC:'Цена максимального объёма профиля.',VAH:'Верхняя граница области стоимости профиля.',VAL:'Нижняя граница области стоимости профиля.'},
 en:{BOS:'Confirmed break of structure.',CHOCH:'First sign of a possible structural change.',CVD:'Cumulative aggressive buy volume minus sell volume.',OI:'Open interest: outstanding derivatives positions.',RVOL:'Current volume relative to typical volume.',ATR:'Average true range: a volatility measure.',EMA:'Exponential moving average.',VWAP:'Volume-weighted average price.',POC:'Price with the largest profile volume.',VAH:'Upper value-area boundary.',VAL:'Lower value-area boundary.'},
};
const sentences:Record<string,string>={
 'EMA20/50/200 alignment (one TREND contribution)':'Согласованность EMA20/50/200 (один вклад группы тренда)',
 'Continuous observed Delta/CVD combined once':'Непрерывные наблюдаемые Delta/CVD учитываются совместно один раз',
 'Confirmed liquidity event; not standalone direction confirmation':'Подтверждено событие ликвидности, но само по себе оно не подтверждает направление.',
 'A confirmed structural setup':'Подтверждённый структурный сетап',
 'Opposite CHOCH, later BOS, then a held retest':'CHOCH против прежнего тренда, затем BOS и удержанный ретест',
 'Extension is not a confirmed reversal':'Удаление цены не означает подтверждённый разворот',
 'Core candle evidence is unusable':'Основные свечные данные непригодны',
 'Structure must be confirmed':'Нужно подтверждение структуры',
 'CVD confirmation is disabled after known observation gaps':'Подтверждение по CVD отключено: в истории наблюдения есть разрыв.',
 'Complete live book window is unavailable; entry geometry cannot be validated':'Нет полного актуального окна стакана — качество точки входа проверить нельзя.',
 'Price is too extended for a fresh entry':'Цена слишком далеко ушла для нового входа',
 'Parabolic expansion blocks a fresh entry':'Параболическое движение блокирует новый вход',
 'Climax context blocks a fresh entry':'Кульминация блокирует новый вход',
 'Extreme volatility':'Экстремальная волатильность',
 'Nearest known opposing level gives insufficient reward/risk geometry':'Ближайший встречный уровень даёт слишком слабое соотношение потенциальной прибыли к риску.',
 'Entry needs ATR, EMA20, structural invalidation and a live complete book window':'Для оценки входа нужны ATR, EMA20, уровень отмены сценария и полное актуальное окно стакана.',
 'Price is beyond invalidation':'Цена за уровнем отмены сценария',
 'No known opposing level for reward/risk geometry':'Нет известного встречного уровня для расчёта R:R',
 'Spread unavailable':'Спред недоступен',
 'Independent current location/spread/volatility/known-level geometry; no position sizing':'Независимая оценка цены, спреда, волатильности и уровней; без расчёта размера позиции',
 'Full configured denominator; missing groups earn no points and remain missing. Not probability.':'Полный знаменатель весов; отсутствующие группы не получают баллов. Это не вероятность.',
 'Insufficient directional evidence or available group weight':'Недостаточно направленных данных или веса доступных групп',
 'No recognizable setup':'Распознаваемого сетапа нет',
 'Fresh quote unavailable':'Свежая цена недоступна',
 'Fresh quote unavailable; entry disabled':'Свежая цена недоступна; вход отключён',
};
// Closed presentation vocabularies. Unknown diagnostics are returned byte-for-byte.
const qualityText:Record<string,[string,string]>={
 GAPPED:['Есть разрыв данных','Observation gap present'],PARTIAL:['Данные частичные','Partial data'],INITIALIZING:['Идёт накопление данных','Collecting data'],STALE:['Данные устарели','Stale data'],UNAVAILABLE:['Данные недоступны','Data unavailable'],FUTURE:['Некорректное временное состояние данных','Invalid data timestamp state'],READY:['Данные готовы','Data ready'],LIVE:['Данные актуальны','Live data'],
};
const priceOiText:Record<string,[string,string]>={
 PRICE_UP_OI_UP:['Цена растёт, OI растёт — новые позиции добавляются во время роста.','Price rising, OI rising — new positions are being added during the rise.'],
 PRICE_DOWN_OI_UP:['Цена снижается, OI растёт — новые позиции набираются на снижении.','Price falling, OI rising — new positions are being added during the decline.'],
 PRICE_UP_OI_DOWN:['Цена растёт, OI снижается — позиции закрываются во время роста.','Price rising, OI falling — positions are closing during the rise.'],
 PRICE_DOWN_OI_DOWN:['Цена снижается, OI снижается — позиции закрываются во время падения.','Price falling, OI falling — positions are closing during the decline.'],
};
const evidenceSources:Record<string,[string,string]>={order_flow:['Поток сделок','Trade flow'],orderbook:['Стакан','Order book'],liquidations:['Ликвидации','Liquidations'],liquidity:['Ликвидность','Liquidity']};
const structureText:Record<string,[string,string]>={BULLISH:['бычья','bullish'],BEARISH:['медвежья','bearish'],STRONG_BULLISH:['сильно бычья','strongly bullish'],STRONG_BEARISH:['сильно медвежья','strongly bearish'],NEUTRAL:['нейтральная','neutral'],RANGE:['диапазон','range'],UNDEFINED:['не определена','undefined']};
export function reasonText(text:string,lang:Language):string{
 const index=lang==='ru'?0:1;
 const pick=(ru:string,en:string)=>lang==='ru'?ru:en;
 const numeric=(v:string)=>lang==='ru'?v.replace('.',','):v;
 const rsi=text.match(/^RSI\s+(-?\d+(?:\.\d+)?);/);
 if(rsi){const v=Number(rsi[1]),t=decisionText[lang];return `RSI ${numeric(rsi[1])}; ${v<=30?t.rsiLow:v>=70?t.rsiHigh:t.rsiNeutral}`;}
 if(priceOiText[text])return priceOiText[text][index];
 if(qualityText[text])return qualityText[text][index];
 if(sentences[text])return lang==='ru'?sentences[text]:text;
 let m=text.match(/^Aligned price\/OI: (PRICE_(?:UP|DOWN)_OI_(?:UP|DOWN)); funding modifies only this group$/);
 if(m)return `${priceOiText[m[1]][index]} ${pick('Фандинг влияет только на эту группу.','Funding modifies only this group.')}`;
 m=text.match(/^(order_flow|orderbook|liquidations|liquidity): ([A-Z_]+)$/);
 if(m&&qualityText[m[2]])return `${evidenceSources[m[1]][index]}: ${qualityText[m[2]][index].toLowerCase()}.`;
 m=text.match(/^Previously confirmed zone rejected; (\d+) pivot touches$/);
 if(m)return pick(`Цена отреагировала от ранее подтверждённой зоны; касаний пивота: ${m[1]}.`,`Price reacted from a previously confirmed zone; pivot touches: ${m[1]}.`);
 m=text.match(/^EMA20 distance ([+-]?\d+(?:\.\d+)?) ATR$/);
 if(m){const value=Number(m[1]),distance=numeric(m[1].replace(/^[+-]/,''));return value===0?pick(`Цена на EMA20; расстояние ${distance} ATR.`,`Price at EMA20; distance ${distance} ATR.`):pick(`Цена находится на ${distance} ATR ${value<0?'ниже':'выше'} EMA20.`,`Price is ${distance} ATR ${value<0?'below':'above'} EMA20.`);}
 m=text.match(/^Closed candle RVOL (\d+(?:\.\d+)?)$/);
 if(m)return pick(`RVOL закрытой свечи: ${numeric(m[1])}.`,`Closed-candle RVOL: ${m[1]}.`);
 m=text.match(/^Confirmed structure: ([A-Z_]+)$/);
 if(m&&structureText[m[1]])return `${pick('Подтверждённая структура','Confirmed structure')}: ${structureText[m[1]][index]}.`;
 m=text.match(/^(Observed|Volatility) regime ([A-Z_]+)$/);
 if(m&&(m[2]==='CONSOLIDATION'||enums[m[2]]))return `${m[1]==='Observed'?pick('Текущий режим','Current regime'):pick('Режим волатильности','Volatility regime')}: ${m[2]==='CONSOLIDATION'?pick('консолидация','consolidation'):stateLabel(m[2],lang).toLowerCase()}.`;
 m=text.match(/^(\d+)m (BULLISH|BEARISH) with lower TF (BULLISH|BEARISH)$/);
 if(m&&m[2]!==m[3])return pick(`${timeframe(m[1]).replace('H','ч').replace('m','м')} остаётся ${m[2]==='BULLISH'?'бычьим':'медвежьим'}, младшие ТФ ${m[3]==='BULLISH'?'бычьи':'медвежьи'} — возможен откат внутри старшего движения.`,`${timeframe(m[1])} remains ${m[2].toLowerCase()}, lower timeframes are ${m[3].toLowerCase()} — a pullback within the higher-timeframe move is possible.`);
 m=text.match(/^Missing MTF: (\d+(?:, \d+)*)$/);
 if(m)return `${pick('Отсутствуют ТФ','Missing timeframes')}: ${m[1].split(', ').map(timeframe).join(', ')}`;
 m=text.match(/^Reversal progression: ([A-Z_]+); watch (\d+(?:\.\d+)?), structure confirmation (\d+(?:\.\d+)?)$/);
 if(m&&enums[m[1]])return pick(`Стадия разворота: ${stateLabel(m[1],lang)}; ранние признаки ${numeric(m[2])}, подтверждение структуры ${numeric(m[3])}`,`Reversal stage: ${stateLabel(m[1],lang)}; early signs ${m[2]}, structure confirmation ${m[3]}`);
 return text;
}
export function reasonRows(rows:string[],lang:Language){
 const groups=new Map<string,string[]>(),result:string[]=[];
 for(const text of rows){const m=text.match(/^(\d+)m (BULLISH|BEARISH) conflicts with (\d+)m (BULLISH|BEARISH); may be a pullback$/);
  if(m){const key=`${m[3]}|${m[4]}|${m[2]}`;groups.set(key,[...(groups.get(key)??[]),m[1]]);}else result.push(reasonText(text,lang));}
 for(const [key,frames] of groups){const [dominant,reference,other]=key.split('|'),t=decisionText[lang];result.push(`${timeframe(dominant)}: ${stateLabel(reference,lang)}; ${[...new Set(frames)].map(timeframe).join(', ')}: ${stateLabel(other,lang)} — ${t.mtfPullback}.`);}
 return result;
}
export function interpretation(metric:'market'|'setup'|'entry'|'watch'|'confirm',value:number|null,entryState:string,lang:Language){
 const t=decisionText[lang];if(value==null)return t.absent;
 // UI-only descriptive bands: market 40/70; setup copies backend defaults 70/85.
 // Entry uses backend state. Reversal uses progression.py's actual 60 and 35/70/100.
 if(metric==='market')return value>=70?t.strongContext:value>=40?t.moderateContext:t.weakContext;
 if(metric==='setup')return value>=85?t.strongSetup:value>=70?t.validSetup:t.weakSetup;
 if(metric==='entry')return stateLabel(entryState,lang);
 if(metric==='watch')return value>=60?t.watchHigh:value>0?t.watchEarly:t.watchNone;
 return value>=100?t.confirmFull:value>=70?t.confirmBos:value>=35?t.confirmChoch:t.confirmNone;
}
