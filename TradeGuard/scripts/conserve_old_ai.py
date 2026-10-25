"""Conserves the old scanner AI (owner's OK 26.10.2026): the new AI bot (backend/vivaly) replaces it.

Kept: models (action_learning, paper_exit, sequential_exit*, ...), the scanner's trades and settings (state.sqlite kv
and trades), live.sqlite. Archived first into data/old_ai_archive/: all scanner trades, short summaries of every table
and the small report files of sequential_entry. Then removed: data/multi_market/sequential_entry (raw training
attempts, ~14 GB) and the old training rows in state.sqlite (samples, decisions, policy episodes and states, exit
observations, events except real-trading and model events), and the file is compacted.

Run only with the scanner stopped (Conserve-Old-AI.bat stops it first, with its usual safety checks).
python scripts/conserve_old_ai.py [--dry-run]
"""
import gzip
import json
import shutil
import socket
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'multi_market'
DB = DATA / 'state.sqlite'
SEQ = DATA / 'sequential_entry'
OUT = ROOT / 'data' / 'old_ai_archive'
CLEAR = ('samples', 'decisions', 'policy_states', 'policy_episodes', 'exit_observations')
KEEP_EVENTS = "kind LIKE 'REAL%' OR kind LIKE 'LIVE%' OR kind LIKE '%MODEL%'"
SMALL = 1 << 20


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(ROOT / 'data' / 'control' / 'conserve_old_ai.log', 'a', encoding='utf8') as f:
        f.write(line + '\n')


def gb(path):
    if path.is_file():
        return path.stat().st_size / 2**30
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) / 2**30 if path.exists() else 0.0


def scanner_running():
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(('127.0.0.1', 8780)) == 0


def tables(db):
    return [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]


def archive(db):
    OUT.mkdir(parents=True, exist_ok=True)
    summary = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), state_sqlite_gb=round(gb(DB), 2),
                   sequential_entry_gb=round(gb(SEQ), 2), rows={})
    for t in tables(db):
        summary['rows'][t] = db.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
        log(f'{t}: {summary["rows"][t]} rows')
    n = 0
    with gzip.open(OUT / 'scanner_trades.jsonl.gz', 'wt', encoding='utf8') as f:
        for sym, opened, closed, body in db.execute('SELECT symbol, opened, closed, body FROM trades ORDER BY id'):
            f.write(json.dumps(dict(symbol=sym, opened=opened, closed=closed, body=json.loads(body)), ensure_ascii=False) + '\n')
            n += 1
    summary['trades_archived'] = n
    days = {}
    for closed, body in db.execute('SELECT closed, body FROM trades WHERE closed IS NOT NULL'):
        b = json.loads(body)
        d = days.setdefault(time.strftime('%Y-%m-%d', time.gmtime(closed)), dict(trades=0, pnl=0.0, wins=0))
        pnl = b.get('pnl', b.get('net_usdt', 0)) or 0
        d['trades'] += 1
        d['pnl'] = round(d['pnl'] + float(pnl), 4)
        d['wins'] += float(pnl) > 0
    summary['trades_by_day'] = days
    if 'events' in summary['rows']:
        summary['events_by_kind'] = dict(db.execute('SELECT kind, count(*) FROM events GROUP BY kind').fetchall())
    if 'samples' in summary['rows']:
        summary['samples_by_outcome'] = {str(k): v for k, v in db.execute('SELECT outcome, count(*) FROM samples GROUP BY outcome')}
    if 'policy_episodes' in summary['rows']:
        summary['policy_episodes'] = dict(zip(('count', 'first', 'last', 'reward_sum'), db.execute(
            'SELECT count(*), min(opened), max(closed), sum(reward) FROM policy_episodes').fetchone()))
    copied = 0
    if SEQ.exists():
        for p in SEQ.rglob('*'):
            if p.is_file() and p.suffix in ('.json', '.txt', '.md', '.csv') and p.stat().st_size <= SMALL:
                dest = OUT / 'sequential_entry' / p.relative_to(SEQ)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
                copied += 1
    summary['sequential_entry_reports_copied'] = copied
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')
    log(f'archive: {n} trades, {copied} sequential_entry reports -> {OUT}')


def main():
    dry = '--dry-run' in sys.argv
    (ROOT / 'data' / 'control').mkdir(parents=True, exist_ok=True)
    if scanner_running():
        log('The old scanner is still running (port 8780): nothing changed. Stop it first (Stop-Scanner.bat).')
        return 1
    if not DB.exists():
        log(f'{DB} not found: nothing changed.')
        return 1
    log(f'start{" (dry run)" if dry else ""}: state.sqlite {gb(DB):.1f} GB, sequential_entry {gb(SEQ):.1f} GB, '
        f'free {shutil.disk_usage(ROOT).free / 2**30:.0f} GB')
    db = sqlite3.connect(DB, timeout=60)
    db.execute('PRAGMA busy_timeout=60000')
    archive(db)
    if dry:
        log('dry run: nothing deleted')
        return 0
    for t in CLEAR:
        if t in tables(db):
            with db:
                db.execute(f'DELETE FROM "{t}"')
            log(f'{t}: cleared')
    if 'events' in tables(db):
        with db:
            db.execute(f'DELETE FROM events WHERE NOT ({KEEP_EVENTS})')
        log('events: kept only real-trading and model events')
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    log('compacting state.sqlite (VACUUM), this can take several minutes...')
    db.execute('VACUUM')
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()
    if SEQ.exists():
        shutil.rmtree(SEQ)
        log('sequential_entry: deleted')
    log(f'done: state.sqlite {gb(DB):.2f} GB, free {shutil.disk_usage(ROOT).free / 2**30:.0f} GB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
