"""Bounded, restartable offline search. Never imports an exchange/order executor."""
import argparse
import hashlib
import html
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .volume_learning import ROOT, PROTOCOL as FEATURE_PROTOCOL, dataset, load, logit, targets

HOME = ROOT / 'night_search'
PROTOCOL = {
    'version': 'ADA_NIGHT_SEARCH_V1', 'seed': 101003,
    'features': 'all 168 existing causal volume/price features; closed 5m/15m/1h',
    'folds': [[.40, .48, .64], [.56, .64, .80]],
    'final_split': [.64, .80, 1.], 'purge_seconds': 21600,
    'horizons': [2, 4, 6], 'leaves': [7, 15, 31],
    'learning_rates': [.03, .08], 'l2': [1., 10.], 'iterations': 180,
    'entry_calibration_quantiles': [.50, .75, .90, .95],
    'stops_atr': [1., 1.5, 2., 3., 4., 6., 8.],
    'trail_atr': [0., 1.5, 3., 5.], 'trail_activation_r': [.5, 1., 2.],
    'flow_exit_after_minutes': [0, 30, 60, 120], 'policies_per_model': 48,
    'fee_each': .0005, 'slippage_each': .0002, 'spread': .0002,
    'selection': 'both search folds >=30 trades and positive net; rank worst-fold mean net return, then total net return',
    'test': 'ONE frozen winner, or NO_CANDIDATE; never select another from final results',
    'execution': '1m OHLC; pre-existing stop first, gap at open; closed-5m updates for next minute; one LONG at a time',
    'sizing': 'constant unit entry notional, unlevered research returns; NOT a $20/10x account simulation',
    'funding': 'NOT_INCLUDED', 'live_promotion': False,
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stamp(value):
    return datetime.fromtimestamp(float(value), timezone.utc).isoformat()


def models():
    out = [dict(hours=h, max_leaf_nodes=l, learning_rate=r, l2_regularization=z)
           for h, l, r, z in itertools.product(PROTOCOL['horizons'], PROTOCOL['leaves'],
                                              PROTOCOL['learning_rates'], PROTOCOL['l2'])]
    # Interleave horizons/complexities if the wall-clock budget expires early.
    order = np.random.default_rng(PROTOCOL['seed']).permutation(len(out))
    return [out[i] for i in order]


def policies():
    out = [dict(quantile=q, stop_atr=s, trail_atr=t, activation_r=r, flow_after=m)
           for q, s, t, r, m in itertools.product(PROTOCOL['entry_calibration_quantiles'],
               PROTOCOL['stops_atr'], PROTOCOL['trail_atr'], PROTOCOL['trail_activation_r'],
               PROTOCOL['flow_exit_after_minutes']) if t or r == .5]
    order = np.random.default_rng(PROTOCOL['seed'] + 1).permutation(len(out))
    return [out[i] for i in order[:PROTOCOL['policies_per_model']]]


def split(times, boundaries):
    a, b, c = [min(len(times), int(len(times) * v)) for v in boundaries]
    train = np.flatnonzero(times + 21600 < times[a])
    calibration = np.flatnonzero((times >= times[a]) & (times + 21600 < times[b]))
    evaluation = np.arange(b, c)
    if min(len(train), len(calibration), len(evaluation)) < 2:
        raise ValueError('INSUFFICIENT_CHRONOLOGICAL_DATA')
    return train, calibration, evaluation


def train(x, y, times, cfg, boundaries):
    fit, cal, evaluation = split(times, boundaries)
    settings = {k: v for k, v in cfg.items() if k != 'hours'}
    if len(np.unique(y[fit])) != 2 or len(np.unique(y[cal])) != 2:
        raise ValueError('SINGLE_CLASS_TRAIN_OR_CALIBRATION')
    model = HistGradientBoostingClassifier(**settings, max_iter=PROTOCOL['iterations'],
        min_samples_leaf=200, early_stopping=False, random_state=PROTOCOL['seed']).fit(x[fit], y[fit])
    raw = model.predict_proba(x[cal])[:, 1]
    calibrator = LogisticRegression(C=1, random_state=PROTOCOL['seed']).fit(logit(raw), y[cal])
    calibrated = calibrator.predict_proba(logit(raw))[:, 1]
    thresholds = {str(q): float(np.quantile(calibrated, q)) for q in PROTOCOL['entry_calibration_quantiles']}
    return {'model': model, 'calibrator': calibrator, 'thresholds': thresholds}, evaluation


def predict(bundle, x):
    return bundle['calibrator'].predict_proba(logit(bundle['model'].predict_proba(x)[:, 1]))[:, 1]


def simulate(minutes, times, atr, flow, rvol, probability, threshold, policy, hours):
    """Constant-notional sequential LONGs. No future bar affects entry or management.

    Stops effective at minute open take priority over favorable intraminute movement.
    No target touches or trailing changes are inferred within an unfinished 5m bar.
    """
    entry_factor = (1 + PROTOCOL['spread']/2) * (1 + PROTOCOL['slippage_each'])
    exit_factor = (1 - PROTOCOL['spread']/2) * (1 - PROTOCOL['slippage_each'])
    fee = PROTOCOL['fee_each']
    candidates = np.flatnonzero((probability >= threshold) & np.isfinite(atr) & (atr > 0))
    trades = []
    next_free = -1
    for signal in candidates:
        entered = int(np.searchsorted(minutes[:, 0], times[signal]))
        if entered < next_free or entered >= len(minutes) or minutes[entered, 0] != times[signal]:
            continue
        # Do not let an outcome cross this fold's endpoint; use full maximum horizon.
        if entered + hours * 60 >= len(minutes):
            continue
        entry = float(minutes[entered, 1] * entry_factor)
        risk = float(atr[signal] * policy['stop_atr'])
        stop = entry - risk
        if not 0 < stop < entry:
            continue
        peak = entry
        mfe = mae = 0.
        cursor = signal
        last = entered + hours * 60
        reason = 'TIME'
        for j in range(entered, last + 1):
            now, opened, high, low, close = minutes[j, :5]
            # Only completed snapshots can tighten the stop before this minute starts.
            while cursor + 1 < len(times) and times[cursor + 1] <= now:
                cursor += 1
            if j > entered and now == times[cursor]:
                if policy['flow_after'] and now - times[signal] >= policy['flow_after'] * 60:
                    if flow[cursor] < 0 and rvol[cursor] < 1:
                        reason = 'FLOW_FADE'
                if policy['trail_atr'] and peak - entry >= risk * policy['activation_r'] and np.isfinite(atr[cursor]):
                    # Closing price from the preceding minute was known at this open.
                    stop = max(stop, min(minutes[j-1, 4], peak - policy['trail_atr'] * atr[cursor]))
            if opened <= stop:
                price, reason = opened, 'STOP_GAP'
            elif reason == 'FLOW_FADE' or j == last:
                price = opened
            elif low <= stop:
                price, reason = stop, 'STOP'
            else:
                peak = max(peak, high)
                mfe = max(mfe, high / entry - 1)
                mae = max(mae, 1 - low / entry)
                continue
            exit_price = float(price * exit_factor)
            ratio = exit_price / entry
            net = ratio - 1 - fee * (1 + ratio)
            mae = max(mae, 1 - exit_price / entry)
            trades.append({'entry_time': float(times[signal]), 'exit_time': float(now),
                'entry': entry, 'exit': exit_price, 'net_return': float(net),
                'net_r': float(net / (risk/entry)), 'mfe': float(mfe), 'mae': float(mae), 'reason': reason})
            # No immediate re-entry from the same 5m signal after an intrabar stop.
            next_free = max(j + 1, entered + 5)
            break
    return metrics(trades), trades


def metrics(trades):
    values = np.array([t['net_return'] for t in trades])
    wins = values[values > 0].sum()
    losses = -values[values < 0].sum()
    curve = np.r_[0., np.cumsum(values)]
    drawdown = float(np.max(np.maximum.accumulate(curve) - curve))
    months = {}
    for t in trades:
        month = stamp(t['exit_time'])[:7]
        months[month] = months.get(month, 0.) + t['net_return'] * 100
    return {'trades': len(trades), 'wins': int((values > 0).sum()),
        'win_rate': float((values > 0).mean()) if len(values) else None,
        'sum_net_return_pct': float(values.sum() * 100),
        'mean_net_bps': float(values.mean() * 10000) if len(values) else None,
        'profit_factor': float(wins/losses) if losses else None,
        'closed_trade_drawdown_pct': drawdown * 100,
        'mean_mfe_pct': float(np.mean([t['mfe'] for t in trades])*100) if trades else None,
        'mean_mae_pct': float(np.mean([t['mae'] for t in trades])*100) if trades else None,
        'monthly_sum_net_return_pct': months}


def rank(item):
    folds = item['folds']
    valid = all(f['trades'] >= 30 and f['sum_net_return_pct'] > 0 for f in folds)
    return (valid, min(f['mean_net_bps'] if f['mean_net_bps'] is not None else -1e9 for f in folds),
            sum(f['sum_net_return_pct'] for f in folds))


def page(folder, status, report=None):
    body = '<h1>TradeGuard · ночное исследование</h1><p>Локальный поиск на истории Binance ADAUSDT. Реальные заявки не отправляются.</p>'
    phases = {'STARTING': 'Запуск', 'PREPARING': 'Подготовка данных', 'TRAINING_SEARCH': 'Обучение кандидатов',
        'SEARCH': 'Проверка входов и выходов', 'FINAL_TRAINING': 'Обучение выбранной модели',
        'FINAL_EVALUATION': 'Финальная проверка', 'COMPLETE': 'Завершено', 'PAUSED': 'Пауза',
        'TIME_LIMIT': 'Лимит времени', 'ERROR': 'Ошибка'}
    body += '<h2>' + phases.get(status['phase'], status['phase']) + '</h2>'
    if 'model' in status:
        body += f'<p>Модель {status["model"]} из {status["models"]}'
        if 'policy' in status:
            body += f' · вариант выхода {status["policy"]} из {status["policies_per_model"]}'
        body += '</p>'
    if (folder/'budget.json').exists():
        budget = read(folder/'budget.json')
        body += f'<p>Использовано {budget["used_seconds"]/60:.1f} мин из {budget["limit_seconds"]/3600:.1f} ч.</p>'
    if report:
        outcome = ('Есть исторический кандидат. Требуется проверка на новых данных.'
                   if report['verdict'] == 'HISTORICAL_CANDIDATE_REQUIRES_FORWARD_CHECK'
                   else 'Убедительный кандидат не подтверждён. Включать модель в торговлю по этому результату оснований нет.')
        body += '<h2>' + outcome + '</h2>'
        result = report['test']
        if result:
            for label, field, multiplier in [('Сделок', 'trades', 1), ('Побед, %', 'win_rate', 100),
                    ('Средний результат сделки, б.п.', 'mean_net_bps', 1),
                    ('Сумма доходностей от постоянного номинала, %', 'sum_net_return_pct', 1),
                    ('Profit factor', 'profit_factor', 1), ('Просадка по закрытым сделкам, %', 'closed_trade_drawdown_pct', 1)]:
                value = result[field]
                body += '<p>' + label + ': <b>' + (f'{value*multiplier:.3f}' if value is not None else '—') + '</b></p>'
        body += '<p>Funding не включён. Это не расчёт доходности счёта $20 с плечом 10x. История уже использовалась ранее.</p>'
    body += '<h2>Состояние</h2><pre>' + html.escape(json.dumps(status, ensure_ascii=False, indent=2)) + '</pre>'
    if report:
        body += '<h2>Результат</h2><pre>' + html.escape(json.dumps(report, ensure_ascii=False, indent=2)) + '</pre>'
    body += '<p>Файл STOP рядом с отчётом приостанавливает поиск. Батник запуска возобновляет сохранённую работу.</p>'
    text = '<meta charset="utf-8"><meta http-equiv="refresh" content="15"><title>TradeGuard — ночной поиск</title><style>body{background:#101720;color:#e5edf5;font:16px system-ui;max-width:1000px;margin:30px auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192635;padding:18px}</style>' + body
    (folder / 'report.html').write_text(text, encoding='utf-8')


def status(folder, phase, **kwargs):
    value = {'phase': phase, 'updated_utc': stamp(time.time()), **kwargs}
    write(folder / 'status.json', value)
    page(folder, value)
    print(f'{phase}: {kwargs}', flush=True)


def stopped(folder, deadline):
    return time.time() >= deadline or (folder / 'STOP').exists()


def prepare(folder):
    status(folder, 'PREPARING', note='Чтение существующего кеша, без скачивания')
    minutes, source_hash = load(ROOT / 'binance_backtests/cache')
    bars, times, x, names = dataset(minutes)
    if len(names) != 168 or any(not name.startswith('f_') for name in names):
        raise ValueError('UNEXPECTED_FEATURE_SCHEMA')
    selected = np.flatnonzero((times >= minutes[0, 0] + 3 * 86400) & (times <= minutes[-1, 0] + 60 - 21600))
    y = {h: targets(bars, h)[0][selected] for h in PROTOCOL['horizons']}
    closes = bars['close'].to_numpy()[selected]
    xx = x[selected]
    atr = xx[:, names.index('f_5m_atr_fraction')] * closes
    flow = xx[:, names.index('f_5m_flow_balance_3')]
    rvol = xx[:, names.index('f_5m_rvol_12')]
    code_hash = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                 for name in ('night_search.py', 'volume_learning.py')}
    manifest = {'source_sha256': source_hash, 'code_sha256': code_hash, 'features': names,
        'protocol_sha256': digest(PROTOCOL), 'feature_protocol_sha256': digest(FEATURE_PROTOCOL),
        'rows': len(selected), 'start': stamp(times[selected[0]]), 'end': stamp(times[selected[-1]])}
    path = folder / 'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('DATA_OR_CODE_CHANGED: resume refused; preserve old experiment')
    write(path, manifest)
    return minutes, times[selected], xx, y, atr, flow, rvol, names


def replay(data, ids, probabilities, threshold, policy, hours):
    minutes, times, _, _, atr, flow, rvol, _ = data
    start, end = times[ids[0]], times[ids[-1]] + 300
    part = minutes[(minutes[:, 0] >= start) & (minutes[:, 0] < end)]
    return simulate(part, times[ids], atr[ids], flow[ids], rvol[ids], probabilities, threshold, policy, hours)


def worker(folder, search_deadline):
    if (folder / 'summary.json').exists():
        return
    if (folder / 'protocol.json').exists() and read(folder / 'protocol.json') != PROTOCOL:
        raise ValueError('PROTOCOL_CHANGED')
    write(folder / 'protocol.json', PROTOCOL)
    data = prepare(folder)
    _, times, x, labels, _, _, _, names = data
    candidates = models()
    choices = policies()
    ranges = {}
    for label, boundaries in [('fold1', PROTOCOL['folds'][0]), ('fold2', PROTOCOL['folds'][1]), ('final', PROTOCOL['final_split'])]:
        ranges[label] = {part: [stamp(times[ix[0]]), stamp(times[ix[-1]])]
                         for part, ix in zip(('train', 'calibration', 'evaluation'), split(times, boundaries))}
    write(folder / 'ranges.json', ranges)
    with threadpool_limits(limits=1):
        if not (folder / 'selection.json').exists():
            for model_id, cfg in enumerate(candidates):
                if stopped(folder, search_deadline):
                    break
                directory = folder / f'model_{model_id:03d}'
                directory.mkdir(exist_ok=True)
                if all((directory / f'policy_{i:03d}.json').exists() for i in range(len(choices))):
                    continue
                predictions = []
                for fold, boundaries in enumerate(PROTOCOL['folds']):
                    if stopped(folder, search_deadline):
                        break
                    path = directory / f'fold_{fold}.joblib'
                    _, _, ids = split(times, boundaries)
                    if path.exists():
                        bundle = joblib.load(path)
                    else:
                        status(folder, 'TRAINING_SEARCH', model=model_id+1, models=len(candidates), fold=fold+1)
                        bundle, ids = train(x, labels[cfg['hours']], times, cfg, boundaries)
                        joblib.dump(bundle, path.with_suffix('.tmp'))
                        os.replace(path.with_suffix('.tmp'), path)
                    predictions.append((bundle, ids, predict(bundle, x[ids])))
                if len(predictions) != 2:
                    break
                for policy_id, policy in enumerate(choices):
                    path = directory / f'policy_{policy_id:03d}.json'
                    if path.exists():
                        continue
                    if stopped(folder, search_deadline):
                        break
                    results = [replay(data, ids, probability, bundle['thresholds'][str(policy['quantile'])],
                                      policy, cfg['hours'])[0] for bundle, ids, probability in predictions]
                    write(path, {'model_id': model_id, 'policy_id': policy_id, 'model': cfg, 'policy': policy, 'folds': results})
                    status(folder, 'SEARCH', model=model_id+1, models=len(candidates), policy=policy_id+1,
                           policies_per_model=len(choices), note='Результаты финального периода ещё не открывались')
            if (folder / 'STOP').exists():
                status(folder, 'PAUSED', note='Сохранено. Запустите батник снова для продолжения.')
                return
            completed = [read(p) for p in sorted(folder.glob('model_*/policy_*.json'))]
            winner = max(completed, key=rank) if completed else None
            selection = {'evaluated': len(completed), 'planned': len(candidates)*len(choices),
                'winner': winner if winner and rank(winner)[0] else None,
                'reason': 'SEARCH_CRITERIA_MET' if winner and rank(winner)[0] else 'NO_CANDIDATE',
                'frozen_at_utc': stamp(time.time())}
            # Selection is durable BEFORE any final-period prediction/outcome evaluation.
            write(folder / 'selection.json', selection)
        selection = read(folder / 'selection.json')
        report = {'selection': selection, 'ranges': ranges, 'test': None,
            'limitations': [
                'This final historical period was already examined in earlier research; fresh forward paper data is still required.',
                'Many candidates were searched: favorable results can be chance; no automatic deployment.',
                '1m OHLC approximation, assumed spread/slippage; no queue, real depth or liquidation simulation.',
                'Funding not included; all entries/exits are charged taker 0.05% each side.',
                'Constant-notional unlevered returns; sums are NOT compounded account returns or a $20/10x simulation.',
                'Drawdown metric uses closed trades, not intratrade account equity.',
                'Overlapping feature/label observations are not independent; traded positions are sequential.',
                'Search may cover only part of the frozen candidate list within the time budget.'],
            'live_changed': False}
        winner = selection['winner']
        if winner:
            if (folder / 'STOP').exists():
                status(folder, 'PAUSED', note='Выбор сохранён; финальная проверка продолжится после запуска.')
                return
            status(folder, 'FINAL_TRAINING', note='Параметры заморожены. Подготовка единственной финальной проверки.')
            path = folder / 'selected_model.joblib'
            _, _, ids = split(times, PROTOCOL['final_split'])
            if path.exists():
                bundle = joblib.load(path)
            else:
                bundle, ids = train(x, labels[winner['model']['hours']], times, winner['model'], PROTOCOL['final_split'])
                bundle['features'] = names
                joblib.dump(bundle, path.with_suffix('.tmp'))
                os.replace(path.with_suffix('.tmp'), path)
            write(folder / 'freeze.json', {'selection_sha256': digest(selection),
                'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            result_path = folder / 'final_evaluation.json'
            if result_path.exists():
                result = read(result_path)
            else:
                status(folder, 'FINAL_EVALUATION', note='Одна финальная проверка; параметры больше не меняются.')
                probability = predict(bundle, x[ids])
                result, trades = replay(data, ids, probability, bundle['thresholds'][str(winner['policy']['quantile'])],
                                        winner['policy'], winner['model']['hours'])
                write(folder / 'final_trades.json', trades)
                write(result_path, result)
            report['test'] = result
        result = report['test']
        report['verdict'] = ('HISTORICAL_CANDIDATE_REQUIRES_FORWARD_CHECK' if result and result['trades'] >= 30
                             and result['sum_net_return_pct'] > 0 else 'NO_CONFIRMED_EDGE')
        write(folder / 'summary.json', report)
        status(folder, 'COMPLETE', verdict=report['verdict'], evaluated=selection['evaluated'])
        page(folder, read(folder / 'status.json'), report)


def supervise(hours, folder=None):
    if not 0 < hours <= 8:
        raise ValueError('Budget must be >0 and <=8 hours')
    HOME.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (HOME / 'run.lock').open('a+b') as lock:
        lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print('Ночной поиск уже запущен. Откройте отчёт.', flush=True)
            return
        pointer = HOME / 'current.json'
        folder = folder or (Path(read(pointer)['folder']) if pointer.exists() else HOME / str(time.time_ns()))
        folder.mkdir(parents=True, exist_ok=True)
        write(pointer, {'folder': str(folder)})
        if (folder / 'summary.json').exists():
            print(f'Этот эксперимент завершён. Отчёт: {folder / "report.html"}', flush=True)
            return
        budget_path = folder / 'budget.json'
        budget = read(budget_path) if budget_path.exists() else {'limit_seconds': hours*3600, 'used_seconds': 0.}
        remaining = max(0., budget['limit_seconds'] - budget['used_seconds'])
        if remaining <= 1:
            print('Бюджет исчерпан. Сохранённые результаты не перезапускаются.', flush=True)
            return
        (folder / 'STOP').unlink(missing_ok=True)
        reserve = min(600., remaining * .15)
        deadline = time.time() + remaining - reserve
        started = time.monotonic()
        used = budget['used_seconds']
        status(folder, 'STARTING', remaining_minutes=round(remaining/60, 1), report=str(folder/'report.html'))
        with (folder / 'run.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-u', '-m', 'backend.ada_bot.night_search', '--worker',
                str(folder), '--deadline', str(deadline)], stdout=log, stderr=log)
            try:
                while child.poll() is None:
                    elapsed = time.monotonic() - started
                    budget['used_seconds'] = used + elapsed
                    write(budget_path, budget)
                    if elapsed >= remaining:
                        child.terminate(); child.wait(timeout=15)
                        status(folder, 'TIME_LIMIT', note='Лимит времени. Сохранённые результаты доступны; итог может быть неполным.')
                        break
                    time.sleep(1)
            except KeyboardInterrupt:
                (folder / 'STOP').touch()
                print('Остановка после текущей операции…', flush=True)
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    child.terminate(); child.wait(timeout=15)
                status(folder, 'PAUSED', note='Сохранённые этапы будут продолжены при следующем запуске.')
            finally:
                if child.poll() is None:
                    child.terminate(); child.wait(timeout=15)
                budget['used_seconds'] = used + time.monotonic()-started
                write(budget_path, budget)
        if child.returncode and read(folder/'status.json')['phase'] not in ('TIME_LIMIT', 'PAUSED'):
            status(folder, 'ERROR', note='Проверьте run.log. Завершённые этапы сохранены.')
        print(f'Отчёт: {folder / "report.html"}', flush=True)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='Offline checkpointed night search; no exchange keys/orders')
    parser.add_argument('--hours', type=float, default=8)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--stop', action='store_true')
    args = parser.parse_args()
    if args.report or args.stop:
        pointer = HOME/'current.json'
        if not pointer.exists():
            print('Поиск ещё не запускался.'); return
        folder = Path(read(pointer)['folder'])
        if args.stop:
            (folder/'STOP').touch()
        else:
            import webbrowser
            webbrowser.open((folder/'report.html').as_uri())
        return
    if args.worker:
        # Ctrl+C is handled by the supervisor through STOP, allowing atomic checkpoints.
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        worker(args.worker, args.deadline)
    else:
        supervise(args.hours)


if __name__ == '__main__':
    main()
