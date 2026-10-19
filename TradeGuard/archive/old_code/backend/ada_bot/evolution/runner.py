"""Continuous deterministic evolution with transaction checkpoints and a sealed tail."""
import argparse
import hashlib
import html
import json
import signal
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..night_search import write, read, digest, stamp
from ..volume_learning import ROOT
from .features import prepare
from .space import SPACE, thresholds, propose, survivors, objectives
from .simulator import evaluate

HOME = ROOT/'evolution'


def describe_rules(groups):
    if not groups:
        return 'Нет условий'
    operators = {'GT': '>', 'LT': '<', 'CROSS_UP': 'пересекает вверх', 'CROSS_DOWN': 'пересекает вниз'}
    return ' ИЛИ '.join('('+' И '.join(a['feature'].removeprefix('f_')+' '+operators[a['op']]+' '+f'{a["value"]:.4g}' for a in group)+')' for group in groups)


def report(folder, state, phase, extra=None):
    parents = state.get('parents', [])
    best = max(parents, key=objectives) if parents else None
    value = dict(phase=phase, updated_utc=stamp(time.time()), evaluated=state.get('evaluated', 0),
        generation=state.get('generation', 0), archive_size=len(parents), leader=best,
        note='SEARCH: повторно используемая история, НЕ независимая проверка прибыльности', extra=extra)
    write(folder/'status.json', value)
    heading = {'PREPARING': 'Подготовка данных', 'SEARCH': 'Непрерывный поиск', 'PAUSED': 'Пауза',
        'FINISHING': 'Выбор заморожен, финальная проверка', 'FINISHED': 'Эксперимент завершён',
        'ERROR': 'Ошибка; проверьте журнал'}.get(phase, phase)
    text = '<meta charset="utf-8"><meta http-equiv="refresh" content="20"><title>TradeGuard — эволюция стратегий</title><style>body{background:#101720;color:#eee;font:16px system-ui;max-width:1100px;margin:30px auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192635;padding:15px}a{color:#72cfff}</style>'
    text += '<h1>'+heading+'</h1><p>Binance ADAUSDT · LONG · без обязательного срока закрытия</p>'
    text += f'<p>Проверено стратегий: <b>{value["evaluated"]}</b> · поколений: <b>{value["generation"]}</b> · сохранено в популяции: {len(parents)}</p>'
    text += '<p>Это автоматический подбор правил по результатам симуляции, а не гарантия прибыли. Финальные 20% истории не используются в эволюции.</p>'
    if (folder/'final.json').exists():
        text += '<h2>Финальный отчёт</h2><pre>'+html.escape(json.dumps(read(folder/'final.json'), ensure_ascii=False, indent=2))+'</pre>'
    if best:
        text += '<h2>Один из лидеров поиска</h2><p>entry: И внутри списка, ИЛИ между списками. exit — отдельные условия выхода. Пустой exit означает отсутствие выхода по признакам.</p>'
        text += '<p><b>Вход:</b> '+html.escape(describe_rules(best['genome']['entry']))+'</p>'
        text += '<p><b>Выход по признакам:</b> '+html.escape(describe_rules(best['genome']['exit']))+'</p>'
        text += '<table><tr><th>Период SEARCH</th><th>Сделки</th><th>Результат с открытой позицией, % номинала</th><th>Просадка, % номинала</th><th>Среднее удержание, ч</th></tr>'
        for i, metrics in enumerate(best['folds']):
            duration = f'{metrics["mean_hold_hours"]:.2f}' if metrics['mean_hold_hours'] is not None else '—'
            text += f'<tr><td>{i+1}</td><td>{metrics["closed_trades"]}</td><td>{metrics["marked_net_pct"]:.3f}</td><td>{metrics["mark_drawdown_pct"]:.3f}</td><td>{duration}</td></tr>'
        text += '</table><p>Проценты относятся к постоянному номиналу сделки, не к счёту с плечом.</p>'
        text += '<pre>'+html.escape(json.dumps(best, ensure_ascii=False, indent=2))+'</pre>'
    if extra: text += '<p>'+html.escape(str(extra))+'</p>'
    text += '<p>PAUSE_STRATEGY_SEARCH.bat — пауза. FINISH_STRATEGY_SEARCH.bat — заморозить выбор и проверить его. Обычная пауза не открывает финальную историю.</p>'
    (folder/'report.html').write_text(text, encoding='utf-8')
    print(f'{phase} | strategies={value["evaluated"]} generations={value["generation"]} | {extra or ""}', flush=True)


def connect(folder):
    db = sqlite3.connect(folder/'search.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS candidates (hash TEXT PRIMARY KEY, generation INTEGER, body TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL)')
    if not db.execute('SELECT 1 FROM state').fetchone():
        state = dict(next_index=0, evaluated=0, generation=0, parents=[])
        db.execute('INSERT INTO state VALUES (1,?)', (json.dumps(state),)); db.commit()
    return db


def get_state(db):
    return json.loads(db.execute('SELECT body FROM state WHERE id=1').fetchone()[0])


def commit(db, state, item=None):
    if item:
        db.execute('INSERT INTO candidates VALUES (?,?,?)', (item['hash'], state['generation'], json.dumps(item, allow_nan=False)))
        state['evaluated'] += 1
        if state['evaluated'] % SPACE['batch'] == 0:
            children = [json.loads(row[0]) for row in db.execute('SELECT body FROM candidates WHERE generation=?', (state['generation'],))]
            state['parents'] = survivors(state['parents']+children)
            state['generation'] += 1
    db.execute('UPDATE state SET body=? WHERE id=1', (json.dumps(state, allow_nan=False),))
    db.commit()


def freeze_and_finish(folder, db, data, manifest):
    state = get_state(db)
    children = [json.loads(row[0]) for row in db.execute('SELECT body FROM candidates WHERE generation=?', (state['generation'],))]
    candidates = survivors(state['parents']+children)
    frozen_path = folder/'frozen.json'
    if frozen_path.exists():
        frozen = read(frozen_path)
    else:
        eligible = [item for item in candidates if objectives(item)[0] and all(f['marked_net_pct'] > 0 for f in item['folds'])]
        chosen = max(eligible, key=objectives) if eligible else None
        frozen = dict(selected=chosen, reason='SELECTED' if chosen else 'NO_CANDIDATE',
                      frozen_at_utc=stamp(time.time()), evaluated=state['evaluated'])
        write(frozen_path, frozen)
    report(folder, state, 'FINISHING')
    final_path = folder/'final.json'
    if not final_path.exists():
        selected = frozen['selected']; final = dict(selection=frozen, holdout=None, full_year=None,
            limitations=[
                'SEARCH includes repeated adaptive reuse: not unbiased out-of-sample performance.',
                'This year has been researched before: sealed tail is not pristine for the whole project.',
                'Constant-notional returns, not a leveraged $20 account. Funding, lot rules and real historical spreads unavailable.',
                '1m OHLC with conservative stop priority; mark drawdown uses observed minute lows/closes, not tick sequence.',
                'Indicators are fixed definitions; rule thresholds/combinations and exit policies evolve, not all conceivable strategies.',
                'OI, liquidations, orderbook and BTC context are absent. No automatic live promotion.'])
        if selected:
            # The winner is frozen before reading any final-period trade outcome.
            first = int(len(data['times'])*.8)
            metrics, trades = evaluate(data, manifest['features'], selected['genome'], first, len(data['times']), True)
            final['holdout'] = metrics
            write(folder/'holdout_trades.json', trades)
            full, trades = evaluate(data, manifest['features'], selected['genome'], 0, len(data['times']), True)
            final['full_year'] = full  # descriptive only; includes discovery, no parameter changes follow
            write(folder/'full_year_trades.json', trades)
        final['verdict'] = ('CANDIDATE_FOR_NEW_FORWARD_PAPER_DATA' if final['holdout'] and final['holdout']['closed_trades'] >= 20
            and final['holdout']['marked_net_pct'] > 0 else 'NO_CONFIRMED_EDGE')
        write(final_path, final)
    report(folder, state, 'FINISHED')


def provenance():
    base = Path(__file__).resolve().parents[2]
    paths = list(Path(__file__).parent.glob('*.py'))
    paths += list((base/'indicators').glob('*.py'))
    paths += [base/'strategy_lab/opportunity/features.py', base/'strategy_lab/series.py',
              base/'structure/swings.py', base/'structure/models.py', base/'ada_bot/volume_learning.py']
    return {str(path.relative_to(base)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def run(folder, generations=None):
    folder.mkdir(parents=True, exist_ok=True)
    protocol = dict(space=SPACE, code_sha256=provenance())
    if (folder/'protocol.json').exists() and read(folder/'protocol.json') != protocol:
        raise ValueError('CODE_OR_PROTOCOL_CHANGED: existing experiment kept unchanged; use a separate folder')
    write(folder/'protocol.json', protocol)
    db = connect(folder)
    try:
        state = get_state(db)
        if (folder/'final.json').exists():
            report(folder, state, 'FINISHED'); return
        report(folder, state, 'PREPARING')
        data, manifest = prepare(folder, lambda note: report(folder, state, 'PREPARING', note))
        n = len(data['times']); end_search = int(n*.8)
        bounds = np.linspace(0, end_search, 5, dtype=int)
        ranges = dict(start=stamp(data['times'][0]), search_end=stamp(data['times'][end_search]),
            final_end_exclusive=stamp(data['minutes'][-1, 0]+60),
            quarters=[[stamp(data['times'][a]), stamp(data['times'][b])] for a, b in zip(bounds[:-1], bounds[1:])])
        write(folder/'ranges.json', ranges)
        levels_path = folder/'thresholds.json'
        if levels_path.exists(): levels = read(levels_path)
        else:
            # Numerical threshold candidates only use the first 60%, never the sealed tail.
            levels = thresholds(data['x'], manifest['features'], int(n*.6)); write(levels_path, levels)
        initial_generation = state['generation']
        with threadpool_limits(limits=1):
            while True:
                if (folder/'FINISH').exists() or (folder/'frozen.json').exists():
                    freeze_and_finish(folder, db, data, manifest); return
                if (folder/'PAUSE').exists() or (generations is not None and state['generation'] >= initial_generation+generations):
                    report(folder, state, 'PAUSED', 'Прогресс сохранён; финальная история не открывалась.'); return
                genome = propose(state['next_index'], levels, state['parents'])
                state['next_index'] += 1
                key = digest(genome)
                if db.execute('SELECT 1 FROM candidates WHERE hash=?', (key,)).fetchone():
                    commit(db, state); continue
                results = [evaluate(data, manifest['features'], genome, int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]
                item = dict(hash=key, genome=genome, folds=results)
                commit(db, state, item)
                report(folder, state, 'SEARCH')
    finally:
        db.close()


def main():
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='Continuous offline strategy evolution; never sends orders')
    parser.add_argument('--report', action='store_true'); parser.add_argument('--pause', action='store_true')
    parser.add_argument('--finish', action='store_true')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--generations', type=int, help='Optional development run; default searches until pause/finish')
    args = parser.parse_args()
    HOME.mkdir(parents=True, exist_ok=True); pointer = HOME/'current.json'
    if args.report or args.pause or args.finish:
        if not pointer.exists(): print('Поиск ещё не запускался.'); return
        folder = Path(read(pointer)['folder'])
        if args.report:
            import webbrowser
            webbrowser.open((folder/'report.html').as_uri())
        else:
            (folder/('FINISH' if args.finish else 'PAUSE')).touch()
            print('Запрос сохранён. Если процесс на паузе, запустите START_STRATEGY_SEARCH.bat.')
        return
    import msvcrt
    with (HOME/'run.lock').open('a+b') as lock:
        lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
        try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError: print('Поиск уже работает.'); return
        folder = args.folder or (Path(read(pointer)['folder']) if pointer.exists() else HOME/str(time.time_ns()))
        folder = folder.resolve(); folder.mkdir(parents=True, exist_ok=True)
        write(pointer, {'folder': str(folder)})
        (folder/'PAUSE').unlink(missing_ok=True)
        def pause(signum, frame):
            (folder/'PAUSE').touch(); print('Пауза после текущей стратегии…', flush=True)
        signal.signal(signal.SIGINT, pause)
        try: run(folder, args.generations)
        except Exception as error:
            write(folder/'error.json', {'type': type(error).__name__, 'message': str(error), 'at': stamp(time.time())})
            db = connect(folder); state = get_state(db); db.close()
            report(folder, state, 'ERROR', str(error))
            raise


if __name__ == '__main__': main()
