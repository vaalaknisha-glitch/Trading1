"""Moves the order book recordings to another folder (owner 4.11.2026: «записи стакана на диск E, папка VivaBook»).

    python scripts/move_recordings.py E:\\VivaBook            copy + check, nothing is deleted
    python scripts/move_recordings.py E:\\VivaBook --delete   check every copy again, then delete the originals on C

Run it after `data/vivaly/recordings.json` points to the new folder and both recorders were restarted (they then write
there, so every day file left in data/vivaly/book and data/vivaly/deep_book is closed). What moves: the coin-day files
`<COIN>/<day>.f32` and `<COIN>/<day>*.f32.gz` of data/vivaly/book -> <dest>/book and data/vivaly/deep_book (the ±3 % files
of 3–4.11) -> <dest>/deep_book. The lock, status.json, recorder.log, coins.json and dynamic.json stay where they are.

A plain .f32 is written gzipped (same reader); a name that is already taken in the destination (today's file the restarted
recorder began there) gets the next free part name `<day>.2.f32.gz`, so nothing is ever overwritten: read every part of a
day and sort by `t`. Every copy is checked by SHA-256 of its rows (a .gz after unpacking) and listed in
<dest>/perenos_<date>.json; --delete checks them again from that list and deletes only those that match.
"""
import gzip
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HOME = Path(__file__).resolve().parents[1] / 'data' / 'vivaly'
KINDS = ('book', 'deep_book')


def rows_hash(path):
    """SHA-256 of the rows: of the bytes of a plain file, of the unpacked bytes of a .gz."""
    h = hashlib.sha256()
    with (gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb')) as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def free_name(folder, day):
    gz, k = folder / f'{day}.f32.gz', 2
    while gz.exists():
        gz, k = folder / f'{day}.{k}.f32.gz', k + 1
    return gz


def day_files(home=HOME):
    for kind in KINDS:
        for f in sorted((home / kind).glob('*/*.f32*')):
            if f.is_file() and (f.suffix == '.f32' or f.name.endswith('.f32.gz')):
                yield kind, f


def copy_all(dest, home=HOME, log=print):
    dest = Path(dest)
    if not dest.is_dir():
        raise SystemExit(f'нет папки {dest}: создай её сначала')
    done = []
    for kind, f in day_files(home):
        folder = dest / kind / f.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        day = f.name.split('.')[0]
        src_hash = rows_hash(f)
        same = [g for g in folder.glob(f'{day}*.f32.gz') if g.stat().st_size and rows_hash(g) == src_hash]
        if same:                                      # copied before (a second run): nothing to do
            out = same[0]
        else:
            out = free_name(folder, day) if f.suffix == '.f32' or (folder / f.name).exists() else folder / f.name
            tmp = out.with_suffix('.tmp')
            if f.suffix == '.f32':
                with f.open('rb') as a, gzip.open(tmp, 'wb', compresslevel=6) as b:
                    shutil.copyfileobj(a, b)
            else:
                shutil.copyfile(f, tmp)
            tmp.replace(out)
        ok = rows_hash(out) == src_hash
        done.append(dict(src=str(f), dst=str(out), bytes=f.stat().st_size, sha256=src_hash, ok=ok))
        if not ok:
            log(f'НЕ СОВПАЛО: {f} -> {out}')
    manifest = dest / f'perenos_{time.strftime("%Y-%m-%d")}.json'
    old = json.loads(manifest.read_text(encoding='utf8')) if manifest.exists() else []
    known = {d['src'] for d in done}
    manifest.write_text(json.dumps([d for d in old if d['src'] not in known] + done, indent=1, ensure_ascii=False),
                        encoding='utf8')
    bad = [d for d in done if not d['ok']]
    log(f'скопировано и проверено {len(done) - len(bad)} файлов, {sum(d["bytes"] for d in done) / 1e9:.2f} ГБ; '
        f'ошибок {len(bad)}; список {manifest}')
    return done, manifest


def delete_verified(manifest, log=print):
    """Deletes an original only when its copy is still there and its rows hash the same."""
    gone = kept = 0
    for d in json.loads(Path(manifest).read_text(encoding='utf8')):
        src, dst = Path(d['src']), Path(d['dst'])
        if not src.exists():
            continue
        if d.get('ok') and dst.exists() and rows_hash(dst) == d['sha256'] == rows_hash(src):
            src.unlink()
            gone += 1
        else:
            kept += 1
            log(f'оставлен (копия не совпала): {src}')
    log(f'удалено с исходного диска {gone} файлов, оставлено {kept}')
    return gone, kept


def main(argv):
    if not argv or argv[0].startswith('-'):
        print(__doc__)
        return 2
    done, manifest = copy_all(argv[0])
    if '--delete' in argv[1:]:
        if any(not d['ok'] for d in done):
            print('есть несовпадения: ничего не удаляю')
            return 1
        delete_verified(manifest)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
