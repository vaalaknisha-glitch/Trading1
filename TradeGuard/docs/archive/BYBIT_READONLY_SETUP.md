# Bybit READ-ONLY: подключение 6.1A

6.1A проверяет подключение через `GET /v5/user/query-api`. 6.1B добавляет чтение кошелька UNIFIED и открытых USDT perpetual позиций. Исполнений и приватного WebSocket нет. Статус LIVE означает успешную последнюю REST-проверку.

Создайте системный HMAC API-ключ Bybit с режимом **Read Only** в нужной среде. Программа принимает только целочисленное `readOnly == 1`; write-capable ключ получает UNSAFE_PERMISSIONS и дальше не используется. Пустая metadata permissions и ошибка доступа получают MISSING_PERMISSIONS. Права чтения кошелька/позиций проверяются ответами соответствующих endpoints; программа не расширяет права. Клиент содержит только три разрешённых GET, без методов торговли.

В PowerShell откройте корень проекта и введите значения скрытым вводом. Не вставляйте секрет в чат, файл исходного кода или команду с буквальным значением:

```powershell
cd C:\Trading\TradeGuard
$env:BYBIT_ENV = 'testnet'
$bybitKeyInput = Read-Host 'Read-only API key' -AsSecureString
$bybitSecretInput = Read-Host 'API secret' -AsSecureString
$env:BYBIT_API_KEY = [System.Net.NetworkCredential]::new('', $bybitKeyInput).Password
$env:BYBIT_API_SECRET = [System.Net.NetworkCredential]::new('', $bybitSecretInput).Password
Remove-Variable bybitKeyInput, bybitSecretInput
python scripts/check_bybit_readonly.py
python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

Для основного аккаунта используйте `mainnet` и ключ именно mainnet. Testnet и mainnet не смешиваются. Поддерживаются официальные стандартные домены api.bybit.com и api-testnet.bybit.com; региональные домены и RSA-ключи вне этой задачи.

Остановите прежний backend перед запуском на том же порту. Переменные действуют в данном PowerShell и дочернем backend. `.env` автоматически не загружается; `.env.example` содержит только placeholders. `.env` и его варианты исключены из Git. Хранения credentials на диске и формы их ввода в браузере нет.

Проверка печатает только безопасный статус и маску ключа. Без credentials вернётся DISABLED. `GET /account/status` читает последний результат; локальный `POST /account/check` повторяет ту же read-only проверку. При ошибках времени проверьте часы Windows; неверных ключах — среду, срок ключа и IP restrictions. Сырые сообщения Bybit и подписанные заголовки не возвращаются и не логируются.

Для отключения остановите backend, выполните `Remove-Item Env:BYBIT_API_KEY, Env:BYBIT_API_SECRET -ErrorAction SilentlyContinue` и запустите снова. Для отзыва удалите ключ в управлении API Bybit. Публичная часть работает и без ключей. Секреты остаются в памяти процесса/его окружении: не публикуйте дампы и не включайте стороннее логирование HTTP-заголовков.

Протокол: [Bybit V5 authentication](https://bybit-exchange.github.io/docs/v5/guide), [API key information](https://bybit-exchange.github.io/docs/v5/user/apikey-info).

## Данные 6.1B

`GET /account/summary` возвращает equity, wallet/available balance, perp UPL, initial/maintenance margin, среду, status и synced_at. Суммы account-wide — USD, не баланс конкретной монеты. Пустые поля становятся null/PARTIAL, без подстановки нуля. Источник: [wallet-balance](https://bybit-exchange.github.io/docs/v5/account/wallet-balance), `accountType=UNIFIED`.

`GET /account/positions` возвращает оболочку status/environment/synced_at и массив positions. Источник: [position/list](https://bybit-exchange.github.io/docs/v5/position), `category=linear&settleCoin=USDT`. Только ненулевые позиции символов, оканчивающихся на USDT; LONG/SHORT и positionIdx сохраняются раздельно. Пустая liquidation price — null; trade_mode не выводится как известный, поскольку поле deprecated для UTA 2.0. Cumulative realized PnL — значение биржи за всю историю, не результат текущей сделки. Пагинация до 20 страниц по 200; повтор курсора/превышение лимита даёт ошибку, а не ложный полный список.

Оба локальных endpoint используют общий кэш 5 секунд и одну последовательность REST-чтений. UI опрашивает примерно раз в 5 секунд после ответа. Каждый refresh сначала подтверждает readOnly. Ошибка одного источника обозначается явно; подтверждённая ошибка авторизации прекращает дальнейшее чтение. При потере данных UI показывает статус и «—», а не старые числа как актуальные.

Место в интерфейсе: **BYBIT ACCOUNT → OPEN POSITIONS · READ ONLY**, ниже TRADER STATE. Биржевые данные не записываются в журнал и не меняют ручной equity RiskProfile. Торговых действий, ордеров, изменения плеча/TP/SL нет.

После обновления перезапустите backend своим secure launcher. В PowerShell с настроенными переменными безопасная проверка:

```powershell
cd C:\Trading\TradeGuard
python scripts/check_bybit_readonly.py --data
```

Она выводит только статус, equity, число позиций и SYMBOL SIDE SIZE ENTRY MARK UPNL. Без переменных вернётся DISABLED; credentials другого уже запущенного процесса не считываются. При отказе Bybit выводится retCode и очищенное от credentials сообщение. Никакие права не меняются автоматически.

## READ-ONLY exchange position observation

6.1C-A автоматически наблюдает позиции через существующий REST-кэш (5 секунд). Endpoint `/account/positions/observed` отделяет биржевой снимок, наблюдение, advisory и качество данных. Идентичность: symbol + positionIdx + side; исчезновение из успешного полного ответа удаляет наблюдение, ошибка синка не считается закрытием.

В OPEN POSITIONS раскройте позицию: доступны наблюдаемые MFE/MAE, текущий R при известной пригодной границе, структура 15m и существующие Phase 6 advisories. Исходный тезис входа неизвестен. R использует текущую границу, а не неизвестный первоначальный риск. MFE/MAE учитывают только полученные mark prices с начала наблюдения; после перезапуска или изменения средней цены отсчёт экскурсий начинается заново. Между REST-опросами экстремумы и закрытие/переоткрытие того же symbol/index/side могут быть пропущены. Наблюдение идёт, пока интерфейс опрашивает аккаунт.

TradeGuard не может изменять позицию. Запись в журнал автоматически не создаётся; Trades Today, локальный PnL и лимиты риска не меняются. Отсутствующие рыночные данные и разрывы показываются отдельно от качества биржевого снимка.

## Private position realtime sync

6.1C-B использует только `position.linear` на private WebSocket Bybit; readOnly проверяется существующим REST-клиентом до подключения. REST-кэш остаётся: начальный снимок, повторная сверка после подписки/переподключения и сверка примерно каждые 5 секунд. WS и REST обновляют одно состояние BYBIT_POSITION. POSITION SYNC показывает отдельный статус private stream; при его недоступности работает REST FALLBACK. Обрыв или отсутствие сообщений не означает закрытия позиции.

Размер, mark price и формат числа entry не сбрасывают наблюдение. Фактическое изменение средней цены сбрасывает только отсчёт экскурсий, как в 6.1C-A; исполнений программа не выводит. Mark price дополнительно берётся раз в секунду из существующего свежего публичного ticker-кэша. Пропущенные экстремумы не восстанавливаются. При перезапуске наблюдение начинается заново. Торговых методов, execution/order/wallet подписок нет; журнал и риск остаются отдельными.

## Execution synchronization

6.1C-C добавляет `execution.linear` в то же private WS-соединение рядом с `position.linear`. Только фактические fills: каждый элемент сообщения нормализуется отдельно, `execId` удаляет повторы WS/REST; разные fills одного orderId сохраняются. BUY/SELL — сторона исполнения, не направление позиции. Позиции по исполнениям не реконструируются, записи локального журнала и счётчики риска не создаются.

`GET /account/executions` показывает последние записи (limit 1–200, необязательный symbol) и EXECUTION SYNC. В UI появился сворачиваемый RECENT EXECUTIONS · READ ONLY. Кэш только в памяти, максимум 2000 fills; перезапуск его очищает. REST `/v5/execution/list` читает только linear/USDT: при старте до 15 минут, при reconnect и фоновой сверке раз в минуту — окно с 30-секундным перекрытием, максимум 15 минут и 20 страниц по 100. Долгий разрыв, ошибка или предел ёмкости отмечаются явно; полной истории/статистики здесь нет. Неизвестные поля остаются null. Торговых методов и новых прав не добавлено.

## Order synchronization

6.1C-D добавляет `order.linear` в существующее соединение: теперь только position.linear, execution.linear, order.linear. Ордер идентифицируется по orderId; свежие updatedTime обновляют одну запись, старые сообщения и повторные Filled не создают новые ордера или исполнения. Позиции остаются отдельными, фактические fills берутся только из execution.linear. Связь TP/SL сохраняется лишь через переданные биржей поля, без догадок.

`GET /account/orders` (symbol/status/limit до 200) и ORDERS · READ ONLY показывают цену, объём, исполненный остаток, статус, trigger/TP/SL и reduce-only. REST `/v5/order/realtime`, linear/USDT/openOnly=0, сверяет текущие ордера при старте/reconnect и раз в минуту (до 20 страниц по 50). Исчезновение из полного списка отмечается NOT_IN_OPEN_SNAPSHOT: последний статус сохраняется, отмена или исполнение не выдумываются. История закрытых ордеров не скачивается; их финальный статус после пропущенного WS-события может остаться неизвестным.

Кэш ограничен 2000 записями и живёт только в памяти; активные записи имеют приоритет при вытеснении. Ошибки и ограничение ёмкости отображаются явно. TradeGuard не может создавать, отменять или изменять ордера/TP/SL; журнал и риск не изменяются.
