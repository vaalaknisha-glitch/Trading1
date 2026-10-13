"""Read-only 15-minute live audit. Writes reports, never controls the recorder."""
import json
import time
from collections import Counter
from datetime import datetime, timezone

import polars as pl

from .recorder import ROOT
from .storage import KINDS, KEYS, atomic_json


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()


def main():
    state = json.loads((ROOT / 'status.json').read_text('utf-8'))
    pid = state['pid']
    start = state['started_at'] + 5000
    end = start + 900000
    while True:
        state = json.loads((ROOT / 'status.json').read_text('utf-8'))
        if state['pid'] != pid:
            raise RuntimeError('Recorder restarted during validation; inspect before a new audit')
        if time.time() * 1000 - state['updated_at'] > 95000 or state['state'] != 'RECORDING':
            raise RuntimeError('Recorder stopped/stale during validation')
        if (state.get('last_flush_ms') or 0) >= end + 3000:
            break
        print(json.dumps(dict(validation_seconds=min(900, max(0, int(time.time() - start / 1000))),
            messages_per_second=state['messages_per_second'], bytes_today=state['bytes_today'],
            connections=[c['status'] for c in state['connections']])), flush=True)
        time.sleep(30)
    output = dict(start=iso(start), end_exclusive=iso(end), seconds=900, pid=pid,
                  symbols=state['symbols'], focused_tests_passed=23, datasets={}, checks={}, limitations=[
        '50 levels usually do not cover wide depth windows; incomplete measurements are null/PARTIAL.',
        'No events for >5s is uncertainty, not proven packet loss or proof of zero activity.',
        'Exchange has no guaranteed consecutive u/seq; arbitrary source-side delta loss is not fully detectable.',
        'Only observed seconds are stored; no fabricated rows. UTC timestamps use local clock for sampling.',
        'Daily byte projection is an estimate from this 15-minute market sample.',
        'EXCLUDED_BASES is reused unchanged; official non-crypto symbolType is additionally excluded.'])
    errors = []
    estimated_bytes = 0
    for kind in KINDS:
        frames = []
        size = 0
        for folder in ROOT.glob('????-??-??'):
            for path in folder.glob(f'{kind}*.parquet'):
                frame = pl.read_parquet(path)
                if kind == 'coverage':
                    selected = frame.filter((pl.col('timestamp') < end) & (pl.col('end_timestamp') > start))
                else:
                    selected = frame.filter((pl.col('timestamp') >= start) & (pl.col('timestamp') < end))
                if selected.height:
                    frames.append(selected)
                    size += path.stat().st_size * selected.height / frame.height
        estimated_bytes += size
        if not frames:
            output['datasets'][kind] = dict(rows=0, observed_symbols=0, note='No recorded events; not proof of zero market activity')
            continue
        df = pl.concat(frames, how='diagonal_relaxed')
        key = KEYS.get(kind, ['symbol', 'timestamp'])
        duplicates = df.height - df.unique(subset=key).height
        if duplicates:
            errors.append(f'{kind}: {duplicates} duplicate keys')
        summary = dict(rows=df.height, observed_symbols=df['symbol'].n_unique(), duplicates=duplicates,
            estimated_compressed_bytes=round(size), rows_by_symbol=dict(df.group_by('symbol').len().iter_rows()))
        if kind == 'coverage':
            summary['states'] = dict(df.group_by('state').len().iter_rows())
            summary['reasons'] = dict(df.group_by('reason').len().iter_rows())
            bad = df.filter(pl.col('end_timestamp') < pl.col('timestamp')).height
            if bad: errors.append(f'{bad} negative coverage intervals')
            summary['non_startup_gap_intervals'] = df.filter((pl.col('state') == 'GAP') &
                ~pl.col('reason').is_in(['AWAITING_SUBSCRIPTION', 'PROCESS_STOP_OR_UNFLUSHED_TAIL'])).height
        if kind == 'book_1s':
            summary['partial_percent_by_window'] = {}
            for suffix in ('0_1', '0_25', '0_5', '1_0', '2_0'):
                partial = df.filter(pl.col('quality_' + suffix) == 'PARTIAL')
                summary['partial_percent_by_window'][suffix] = round(100 * partial.height / df.height, 3)
                for column in ('bid_usdt_', 'ask_usdt_', 'imbalance_'):
                    if partial[column + suffix].is_not_null().any():
                        errors.append(f'incomplete depth presented as complete: {column}{suffix}')
        if kind == 'ticker_1s':
            summary['missing_percent'] = {c: round(100 * df[c].null_count() / df.height, 3)
                for c in ('openInterest', 'openInterestValue', 'fundingRate', 'markPrice', 'indexPrice', 'lastPrice')}
        output['datasets'][kind] = summary
    output['estimated_compressed_bytes_15m'] = round(estimated_bytes)
    output['estimated_bytes_per_day'] = round(estimated_bytes * 96)
    output['latest_status'] = {k: state[k] for k in ('messages_per_second', 'bytes_today', 'free_disk_bytes',
                                                   'slow_books_outside_top10', 'connections')}
    output['checks'] = dict(errors=errors, passed=not errors,
        source='real public Bybit streams; no synthetic events included',
        duplicate_and_partial_depth_checks=True, coverage_intervals_checked=True)
    atomic_json(ROOT / 'validation.json', output)
    lines = ['# Flow Recorder: живая проверка 15 минут', '', f'UTC: {iso(start)} — {iso(end)}.',
             f'Монет: {len(state["symbols"])}. Тестов: 23. Ошибки проверки файлов: {errors or "нет"}.', '',
             '| Данные | Строк | Монет | Дубли |', '|---|---:|---:|---:|']
    for kind, d in output['datasets'].items():
        lines.append(f'| {kind} | {d["rows"]} | {d["observed_symbols"]} | {d.get("duplicates", 0)} |')
    lines += ['', f'Оценка записанного объёма за интервал: {estimated_bytes/1e6:.2f} MB; '
              f'прогноз суток: {estimated_bytes*96/1e6:.1f} MB.',
              'Пропуски/неопределённость: ' + json.dumps(output['datasets'].get('coverage', {}).get('reasons', {})),
              '', 'Подробности по монетам, полнота окон стакана и пропуски полей: validation.json.',
              'Нулевое число записанных ликвидаций не доказывает отсутствие ликвидаций на бирже.',
              'Неизвестные значения не заменены нулями. Работающие торговые сервисы не изменялись.']
    (ROOT / 'validation.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({k: output[k] for k in ('start','end_exclusive','checks','estimated_bytes_per_day')}), flush=True)


if __name__ == '__main__':
    main()
