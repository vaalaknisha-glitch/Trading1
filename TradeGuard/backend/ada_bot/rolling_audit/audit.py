"""Reproduce saved V1 results and quantify V2 corrections without retuning."""
import json
from pathlib import Path
import numpy as np
from ..volume_learning import ROOT
from ..night_search import write, read
from ..evolution.simulator import evaluate as v1
from .simulator import evaluate as v2

HOME = ROOT/'rolling_audit'


def source():
    folder = Path(read(ROOT/'evolution/current.json')['folder'])
    with np.load(folder/'prepared.npz') as npz:
        data = {k: npz[k] for k in npz.files}
    return folder, data, read(folder/'features.json')


def audit():
    folder, data, manifest = source()
    saved = read(folder/'final.json'); genome = saved['selection']['selected']['genome']
    report = {'strategy_hash': saved['selection']['selected']['hash'], 'parameters_changed': False,
        'source_experiment': str(folder), 'comparisons': {}, 'findings': [
        'V1 could report a later intraminute stop after opening beyond an already active target; V2 handles target-at-open first.',
        'V1 drawdown sampled lows/closes only and omitted favorable high peaks; V2 reports the explicit open-low-high-close path.',
        'V1 placed intrabar fills at the opening timestamp; V2 uses declared +20s/+40s path timestamps, including cooldown.',
        'V1 MFE omitted the known favorable exit fill; V2 includes it.',
        'V1 position fees and marked open-position arithmetic match independent fixtures.',
        'Closed HTF joins, confirmed swings and prefix causality remain covered by focused tests.'],
        'limitations': ['V2 is still an OHLC execution approximation, not tick reconstruction.',
                       'Funding, actual historical spread/depth and leveraged-account liquidation are not modeled.',
                       'Comparing the already disclosed final period is an execution audit, not a new untouched validation.']}
    for label, first in [('holdout', int(len(data['times'])*.8)), ('full_year', 0)]:
        original, trades1 = v1(data, manifest['features'], genome, first, len(data['times']), True)
        for metric in ('closed_trades', 'closed_net_pct', 'mark_drawdown_pct'):
            if abs(original[metric]-saved[label][metric]) > 1e-8:
                raise ValueError('V1_REPRODUCTION_FAILED_'+metric)
        revised, trades2 = v2(data, manifest['features'], genome, first, len(data['times']), True)
        revised.pop('equity_path')
        report['comparisons'][label] = dict(v1=original, v2=revised,
            v1_reproduced=True, net_delta_pct=revised['marked_net_pct']-original['marked_net_pct'])
        write(HOME/(label+'_v2_trades.json'), trades2)
    write(HOME/'audit.json', report)
    lines = ['# Аудит исполнения ADA', '', 'Параметры выбранной стратегии не изменялись. Старый симулятор и HBAR не изменены.', '',
             '|Период|V1 Net %|V2 Net %|V1 просадка %|V2 просадка %|', '|---|---:|---:|---:|---:|']
    for key, value in report['comparisons'].items():
        a,b=value['v1'],value['v2']
        lines.append(f"|{key}|{a['marked_net_pct']:.4f}|{b['marked_net_pct']:.4f}|{a['mark_drawdown_pct']:.4f}|{b['mark_drawdown_pct']:.4f}|")
    lines += ['', 'Единицы — постоянный номинал позиции, не доходность счёта. V2 использует условный путь open → low → high → close. Funding не включён.',
        '', 'Исправлены: приоритет цели при гэпе выше неё; учёт внутриминутных максимумов в просадке; временные метки исполнения и cooldown; известное движение до цены выхода в MFE.',
        '', 'V1 воспроизведён по сохранённым результатам. Новый forward-эксперимент должен использовать V2 и свежий поиск каждого окна.']
    (HOME/'AUDIT_RU.md').write_text('\n'.join(lines), encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps({k: {'net_delta_pct':v['net_delta_pct'], 'v1_reproduced':v['v1_reproduced']} for k,v in audit()['comparisons'].items()}))
