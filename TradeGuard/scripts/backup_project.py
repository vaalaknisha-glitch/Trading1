"""Бекап C:\\Trading в zip без больших баз и данных, которые можно скачать заново.

Запуск: Backup-Project.bat (или python scripts\\backup_project.py).
Архив кладётся в C:\\Trading\\_backups\\, хранятся последние KEEP архивов.
Копия последних CLOUD_KEEP архивов кладётся в OneDrive (папка Vivaly-Backups), если OneDrive есть на ПК:
так бекап переживёт поломку диска (решение владельца 26.10.2026).
Что НЕ попадает в архив: сырые записи потока data\\flow, .venv, node_modules, данные _research,
ключи .secrets, рабочие копии Claude (.claude), папки _to_delete_* и временные _research/*_tmp
(30.10.2026: вместе они раздували архив с 390 до 750 МБ), и любые файлы больше 25 МБ. Минутные данные нового ИИ (data\\vivaly\\bars) попадают
только с 25.10.2026, с запуска сервиса: стакан, ликвидации и премию с этого дня нельзя скачать заново. Более старые
дни сервис сам качает из архива Binance (год истории для ~100–300 монет — десятки ГБ, в OneDrive не влезут).
Базы *.sqlite копируются через sqlite3 backup (целый снимок, даже пока бот пишет), -wal/-shm не нужны.
Заодно удаляются резервные копии правок в _backups (папки *_before*, *_patch) старше KEEP_DAYS дней.
"""
import os, shutil, sqlite3, sys, tempfile, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'_backups'
KEEP = 5
CLOUD_KEEP = 2
KEEP_DAYS = 14
MAX_FILE = 25*1024*1024
SKIP_NAMES = {'.venv', 'node_modules', '__pycache__', '.pytest_cache', '.git', '_backups', '.secrets', '.claude'}
SKIP_DIRS = {
    '_research/data', '_research/csv', '_research/binance_flow', '_research/flow5m', '_research/flow5m2',
    '_research/binance_all',
    'TradeGuard/data/vivaly/book',          # per-second order book (owner 1.11): raw research data, ~0.5 GB a day
    'TradeGuard/data/vivaly/deep_book',     # full order book of 25 coins (owner 3.11): raw research data, ~0.5 GB a day
    'TradeGuard/data/vivaly/deep_book_15',  # full order book ±15 % of 50 coins (owner 4.11), if recordings.json is not set
    'TradeGuard/data/vivaly/book_depth',    # book depth ±0.2…5 % every 30 s (owner 6.11), if recordings.json is not set
    'TradeGuard/data/vivaly/liquidations',  # liquidations of all coins (owner 6.11), if recordings.json is not set
    'TradeGuard/data/vivaly/long_short',    # top-trader / global long-short of all coins (owner 6.11), same
    'TradeGuard/data/vivaly/liq_lsr/liquidations',  # the same two without any recordings folder
    'TradeGuard/data/vivaly/liq_lsr/long_short',
}
# Owner 4.11: with data/vivaly/recordings.json the recordings live on another drive (E:\VivaBook), outside this backup.
SKIP_FILES = set()
BARS = 'TradeGuard/data/vivaly/bars/'
BARS_FROM = '2026-10-25'          # older day files come from the Binance archive again (see the top)


def skip_dir(rel, d):
    """Folders left out: SKIP_NAMES anywhere, SKIP_DIRS, _to_delete_* (waiting for the owner's OK) and _research/*_tmp."""
    path = (rel + '/' + d).lstrip('/')
    return (d in SKIP_NAMES or path in SKIP_DIRS or d.startswith('_to_delete')
            or (rel == '_research' and d.endswith('_tmp')))


def files():
    for dp, dn, fn in os.walk(ROOT):
        rel = Path(dp).relative_to(ROOT).as_posix()
        rel = '' if rel == '.' else rel
        dn[:] = [d for d in dn if not skip_dir(rel, d)]
        for f in fn:
            r = (rel + '/' + f).lstrip('/')
            if r in SKIP_FILES or f.endswith(('.sqlite-wal', '.sqlite-shm')):
                continue
            if r.startswith(BARS) and f.endswith('.npy') and f[:10] < BARS_FROM:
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
                    'Не включены: data\\flow, данные экспериментов, .claude, _to_delete_*, .venv, .secrets, файлы >25 МБ.\n')
            if skipped:
                note += 'Не прочитались:\n' + '\n'.join(skipped) + '\n'
            z.writestr('BACKUP_README.txt', note)
        temp.replace(name)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    for old in sorted(OUT.glob('Trading_backup_*.zip'))[:-KEEP]:
        old.unlink()
    prune_edit_backups()
    cloud = cloud_copy(name)
    print(f'{name} — {n} файлов, {size/1e6:.1f} МБ исходных, архив {name.stat().st_size/1e6:.1f} МБ')
    print(cloud)
    if skipped:
        print('Не прочитались:', *skipped, sep='\n  ')


def prune_edit_backups():
    """Folders _backups/prNN_before_*, *_patch, ... older than KEEP_DAYS days: copies of files before an edit."""
    old = time.time() - KEEP_DAYS * 86400
    for d in OUT.iterdir():
        if d.is_dir() and ('_before' in d.name or d.name.endswith('_patch')) and d.stat().st_mtime < old:
            shutil.rmtree(d, ignore_errors=True)


def cloud_copy(name):
    """Copies the new archive to OneDrive/Vivaly-Backups (last CLOUD_KEEP kept). Returns a line for the log."""
    root = os.environ.get('OneDrive') or os.environ.get('OneDriveConsumer')
    root = Path(root) if root else Path.home() / 'OneDrive'
    if not root.is_dir():
        return 'OneDrive не найден: копия вне ПК не сделана'
    dest = root / 'Vivaly-Backups'
    try:
        dest.mkdir(exist_ok=True)
        tmp = dest / (name.name + '.tmp')
        shutil.copyfile(name, tmp)
        tmp.replace(dest / name.name)
        for old in sorted(dest.glob('Trading_backup_*.zip'))[:-CLOUD_KEEP]:
            old.unlink()
    except OSError as exc:
        return f'копия в OneDrive не удалась: {exc}'
    return f'копия в OneDrive: {dest / name.name}'


if __name__ == '__main__':
    sys.exit(main())
