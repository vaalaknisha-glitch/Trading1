"""Бекап C:\\Trading в zip без больших баз и данных, которые можно скачать заново.

Запуск: Backup-Project.bat (или python scripts\\backup_project.py).
Архив кладётся в C:\\Trading\\_backups\\, хранятся последние KEEP архивов.
Что НЕ попадает в архив: база сканера state.sqlite (~6 ГБ, пересобирается),
записи потока data\\flow, старые эксперименты (ada_bot, shadow_*, strategy_lab,
opportunity_miner, market\\evidence, папки исследований сканера), .venv,
node_modules, данные _research, ключи .secrets и любые файлы больше 25 МБ.
Базы *.sqlite копируются через sqlite3 backup (целый снимок, даже пока бот пишет), -wal/-shm не нужны.
"""
import os, sqlite3, sys, tempfile, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'_backups'
KEEP = 5
MAX_FILE = 25*1024*1024
SKIP_NAMES = {'.venv', 'node_modules', '__pycache__', '.pytest_cache', '.git', '_backups', '.secrets'}
SKIP_DIRS = {
    '_research/data', '_research/csv', '_research/binance_flow', '_research/flow5m', '_research/flow5m2',
    '_research/binance_all', '_research/bybit_funding',
    'TradeGuard/data/flow', 'TradeGuard/data/ada_bot', 'TradeGuard/data/strategy_lab',
    'TradeGuard/data/opportunity_miner', 'TradeGuard/data/market/evidence',
    'TradeGuard/data/shadow_research', 'TradeGuard/data/shadow_replay_8da2',
    'TradeGuard/data/shadow_replay_60d', 'TradeGuard/data/shadow_replay_validation',
    'TradeGuard/data/multi_market/sequential_entry', 'TradeGuard/data/multi_market/sequential_exit_v1',
    'TradeGuard/data/multi_market/sequential_exit_v2', 'TradeGuard/data/multi_market/sequential_exit_cycles',
    'TradeGuard/data/multi_market/extended_features_v1', 'TradeGuard/data/multi_market/extended_features_v1_smoke',
    'TradeGuard/data/multi_market/aligned_entry_v1', 'TradeGuard/data/multi_market/lightgbm_forecast',
    'TradeGuard/data/multi_market/candles',
}
SKIP_FILES = {'TradeGuard/data/multi_market/state.sqlite', 'TradeGuard/data/multi_market/state.sqlite-wal',
              'TradeGuard/data/multi_market/state.sqlite-shm', '_research/bybit_funding_pack.tgz'}


def files():
    for dp, dn, fn in os.walk(ROOT):
        rel = Path(dp).relative_to(ROOT).as_posix()
        rel = '' if rel == '.' else rel
        dn[:] = [d for d in dn if d not in SKIP_NAMES and (rel + '/' + d).lstrip('/') not in SKIP_DIRS]
        for f in fn:
            r = (rel + '/' + f).lstrip('/')
            if r in SKIP_FILES or f.endswith(('.sqlite-wal', '.sqlite-shm')):
                continue
            p = Path(dp)/f
            try:
                if p.stat().st_size > MAX_FILE:
                    continue
            except OSError:
                continue
            yield p, r


def add(z, p, r, tmp):
    """Кладёт файл в архив; базу SQLite — согласованной копией через backup API, при ошибке — как есть."""
    if p.suffix == '.sqlite':
        copy = Path(tmp)/'copy.sqlite'
        try:
            src = sqlite3.connect(p.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
            try:
                dst = sqlite3.connect(copy)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
            finally:
                src.close()
            z.write(copy, r)
            return
        except sqlite3.Error:
            pass
        finally:
            copy.unlink(missing_ok=True)
    z.write(p, r)


def main():
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob('Trading_backup_*.tmp'):  # остаток прерванного бекапа
        old.unlink(missing_ok=True)
    name = OUT/time.strftime('Trading_backup_%Y-%m-%d_%H%M.zip')
    temp = name.with_suffix('.tmp')
    n = size = 0
    skipped = []
    try:
        with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z, tempfile.TemporaryDirectory() as tmp:
            for p, r in files():
                try:
                    add(z, p, r, tmp)
                    n += 1; size += p.stat().st_size
                except OSError as exc:  # файл занят другим процессом
                    skipped.append(f'{r}: {exc}')
            note = (f'Бекап {time.strftime("%Y-%m-%d %H:%M")}\nФайлов: {n}, исходный объём {size/1e6:.1f} МБ\n'
                    'Не включены: state.sqlite сканера, data\\flow, старые эксперименты, .venv, .secrets, файлы >25 МБ.\n')
            if skipped:
                note += 'Не прочитались:\n' + '\n'.join(skipped) + '\n'
            z.writestr('BACKUP_README.txt', note)
        temp.replace(name)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    for old in sorted(OUT.glob('Trading_backup_*.zip'))[:-KEEP]:
        old.unlink()
    print(f'{name} — {n} файлов, {size/1e6:.1f} МБ исходных, архив {name.stat().st_size/1e6:.1f} МБ')
    if skipped:
        print('Не прочитались:', *skipped, sep='\n  ')


if __name__ == '__main__':
    sys.exit(main())
