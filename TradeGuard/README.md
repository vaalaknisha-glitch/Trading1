# TradeGuard (Vivaly T-BOT) — что где лежит

Главный документ проекта — `C:\Trading\PROJECT_CONTEXT.md` (цель, правила, что выяснено, что запущено).
Журнал изменений — `CHANGELOG.md`. Правила для агентов — `AGENTS.md`.

## Кнопки запуска (.bat / .cmd в этой папке)
| Файл | Что делает |
|---|---|
| `..\Vivaly BOT.bat` | главная кнопка: запускает всё, что ещё не запущено (сторож, новый ИИ, запись данных, пульт) |
| `Restart-Panel.bat` | перезапустить пульт |
| `Start-Vivaly.bat` / `Restart-Vivaly.bat` | новый ИИ-бот (сканер, порт 8800: бумажные счета и реальная торговля) |
| `Start-Multi-Market.bat` / `Restart-Multi-Market.cmd` / `Stop-Scanner.bat` | старый сканер 5m (порт 8780), законсервирован 26.10.2026, обычно не нужен |
| `Restart-Flow-Recorder.bat` | перезапустить запись потока сделок (Bybit) |
| `Install-Restart-Helper.bat` | установить помощник перезапуска и сторожа |
| `Health-Check.bat` | проверка здоровья всех ботов |
| `Backup-Project.bat` | бекап проекта в `C:\Trading\_backups` |

## Рабочий код (`backend/`)
| Папка | Что это |
|---|---|
| `vivaly/` | новый ИИ-бот (с 26.10.2026): 100 монет, 500+ признаков, ИИ входа выбирает сторону и стоп, ИИ выхода, обучение каждый час, бумажные счета A и B |
| `multi_market/` | старый сканер 5m, законсервирован 26.10.2026; новый ИИ берёт отсюда клиент Binance (`binance_live.py`) и хранилище ключа (`keystore.py`) |
| `flow_recorder/` | запись потока сделок и стакана Bybit |
| `panel/` | пульт «Vivaly T-BOT» |
| `ada_bot/`, `strategy_lab/`, `structure/`, `patterns/`, `indicators/`, `market/`, `orderflow/`, `derivatives/` | общие признаки и расчёты, которые использует модель сканера |

Пути модулей в `backend/` не переносить: сохранённые модели (`data/multi_market/**/*.joblib`) ссылаются на
`backend.multi_market.action_learning`, а проверка версии признаков выхода (`sequential_exit_training.py`)
считает отпечаток по путям файлов признаков. Перенос сломает загрузку моделей.

Боты «Капитуляция» и «Ротация» удалены 26.10.2026 (решение владельца); их код остался на GitHub:
ветка `archive/capitulation-rotation`.

## Остальное
| Папка | Что это |
|---|---|
| `scripts/` | помощник перезапуска и сторож, проверка здоровья, бекап, установка задач Windows |
| `tests/` | тесты рабочего кода (`python -m pytest tests -q`, `node --test tests/*.cjs`) |
| `docs/` | описания работающих частей |
| `data/` | базы, модели, отчёты ботов (не в git) |
| `.secrets/`, `.venv/` | ключи и Python (не в git) |
