# TradeGuard (Vivaly T-BOT) — что где лежит

Главный документ проекта — `C:\Trading\PROJECT_CONTEXT.md` (цель, правила, что выяснено, что запущено).
Журнал изменений — `CHANGELOG.md`. Правила для агентов — `AGENTS.md`.

## Кнопки запуска (.bat / .cmd в этой папке)
| Файл | Что делает |
|---|---|
| `Trading-Panel.bat` | открыть пульт «Vivaly T-BOT» (порт 8790) |
| `Restart-Panel.bat` | перезапустить пульт |
| `Start-Vivaly.bat` / `Restart-Vivaly.bat` | новый ИИ-бот (PAPER, порт 8800, вкладка пульта «Новый ИИ») |
| `Start-Multi-Market.bat` | запустить сканер 5m (порт 8780) |
| `Restart-Multi-Market.cmd` | перезапустить сканер (с проверками безопасности) |
| `Stop-Scanner.bat` | остановить сканер (сторож его не поднимет) |
| `Scanner-Faster.bat` | 40 монет, до 8 позиций + перезапуск сканера |
| `Capitulation-Bot.bat` | запустить «Капитуляцию» и открыть отчёт |
| `Restart-Capitulation.bat` | перезапустить «Капитуляцию» |
| `Restart-Flow-Recorder.bat` | перезапустить запись потока сделок (Bybit) |
| `Capitulation-Check.bat` | один проход «Капитуляции» без запуска бота |
| `Rotation-Paper.bat` | пересчитать ротацию и открыть отчёты |
| `Rotation-Update.cmd` | ночной пересчёт ротации (задача Windows, 03:20) |
| `Flow-Recorder.bat` | запись потока сделок Bybit |
| `Install-Restart-Helper.bat` | установить помощник перезапуска и сторожа |
| `Health-Check.bat` | проверка здоровья всех ботов |
| `Backup-Project.bat` | бекап проекта в `C:\Trading\_backups` |

## Рабочий код (`backend/`)
| Папка | Что это |
|---|---|
| `vivaly/` | новый ИИ-бот (с 26.10.2026): 100 монет, 500+ признаков, ИИ входа выбирает сторону и стоп, ИИ выхода, обучение каждый час, бумажные счета A и B |
| `multi_market/` | сканер 5m: виртуальные сделки, модели входа и выхода, реальная торговля Binance (`binance_live.py`), страница сканера |
| `capitulation/` | бот «Капитуляция + ИИ» |
| `rotation/` | недельная ротация (`paper`, `compact30`) |
| `flow_recorder/` | запись потока сделок и стакана Bybit |
| `panel/` | пульт «Vivaly T-BOT» |
| `ada_bot/`, `strategy_lab/`, `structure/`, `patterns/`, `indicators/`, `market/`, `orderflow/`, `derivatives/` | общие признаки и расчёты, которые использует модель сканера |

Пути модулей в `backend/` не переносить: сохранённые модели (`data/multi_market/**/*.joblib`) ссылаются на
`backend.multi_market.action_learning`, а проверка версии признаков выхода (`sequential_exit_training.py`)
считает отпечаток по путям файлов признаков. Перенос сломает загрузку моделей.

## Остальное
| Папка | Что это |
|---|---|
| `scripts/` | помощник перезапуска и сторож, проверка здоровья, бекап, настройки сканера, установка задач Windows |
| `tests/` | тесты рабочего кода (`python -m pytest tests -q`, `node --test tests/*.cjs`) |
| `docs/` | описания работающих частей |
| `data/` | базы, модели, отчёты ботов (не в git) |
| `.secrets/`, `.venv/` | ключи и Python (не в git) |
