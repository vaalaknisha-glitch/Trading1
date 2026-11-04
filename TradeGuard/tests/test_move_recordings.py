"""Owner 4.11.2026: the book recordings move to E:\\VivaBook; copy + check first, delete only checked originals."""
import gzip
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('move_recordings', Path(__file__).resolve().parents[1] / 'scripts' / 'move_recordings.py')
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def test_copy_check_and_delete(tmp_path):
    home, dest = tmp_path / 'vivaly', tmp_path / 'E'
    (home / 'book' / 'AUSDT').mkdir(parents=True)
    (home / 'deep_book' / 'BUSDT').mkdir(parents=True)
    (home / 'book' / 'AUSDT' / '2026-11-03.f32.gz').write_bytes(gzip.compress(b'old day'))
    (home / 'book' / 'AUSDT' / '2026-11-04.f32').write_bytes(b'today part')
    (home / 'deep_book' / 'BUSDT' / '2026-11-04.f32').write_bytes(b'deep')
    (home / 'book' / 'status.json').write_text('{}')
    dest.mkdir()
    (dest / 'book' / 'AUSDT').mkdir(parents=True)
    (dest / 'book' / 'AUSDT' / '2026-11-04.f32').write_bytes(b'new recorder')      # the restarted recorder's file
    done, manifest = mr.copy_all(dest, home, log=lambda *_: None)
    assert len(done) == 3 and all(d['ok'] for d in done)
    assert gzip.decompress((dest / 'book' / 'AUSDT' / '2026-11-04.f32.gz').read_bytes()) == b'today part'
    assert (dest / 'book' / 'AUSDT' / '2026-11-04.f32').read_bytes() == b'new recorder'      # untouched
    assert gzip.decompress((dest / 'book' / 'AUSDT' / '2026-11-03.f32.gz').read_bytes()) == b'old day'
    # a second run copies nothing again
    done2, _ = mr.copy_all(dest, home, log=lambda *_: None)
    assert len(list((dest / 'book' / 'AUSDT').glob('*.gz'))) == 2 and all(d['ok'] for d in done2)
    # a copy that went bad keeps its original
    (dest / 'deep_book' / 'BUSDT' / '2026-11-04.f32.gz').write_bytes(gzip.compress(b'broken'))
    gone, kept = mr.delete_verified(manifest, log=lambda *_: None)
    assert (gone, kept) == (2, 1) and (home / 'deep_book' / 'BUSDT' / '2026-11-04.f32').exists()
    assert (home / 'book' / 'status.json').exists() and not (home / 'book' / 'AUSDT' / '2026-11-04.f32').exists()


def test_missing_destination_is_refused(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        mr.copy_all(tmp_path / 'nope', tmp_path, log=lambda *_: None)
