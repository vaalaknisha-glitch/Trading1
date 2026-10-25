"""Итог exit_hist.py: ИИ-выход (обучен на всём прошлом) и модель бота 498dbdc против правила, вне выборки."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path('/home/claude/exit_hist')
HERE = Path(__file__).resolve().parent
CLIP = 10.0


def load():
    ep = pd.concat([pd.read_csv(p) for p in sorted((OUT / 'episodes').glob('*.csv.gz'))], ignore_index=True)
    au = [pd.read_csv(p) for p in sorted((OUT / 'audit').glob('*.csv.gz'))]
    au = pd.concat([a for a in au if len(a)], ignore_index=True) if au else None
    ep['month'] = pd.to_datetime(ep.t, unit='s', utc=True).dt.strftime('%Y-%m')
    if au is not None:
        ep = ep.merge(au[['sym', 't', 'side', 'cand_r', 'cand_reason', 'cand_actions']], on=['sym', 't', 'side'], how='left')
    for c in ('rule_r', 'teacher_r', 'cand_r'):
        if c in ep:
            ep[c] = ep[c].clip(-CLIP, CLIP)
    ep['pct'] = 2 * ep.atr_frac * 100   # 1 R в % цены (стоп 2 ATR)
    return ep


def stats(df, col):
    d = df[col] - df.rule_r
    g = d.groupby(df.t).sum()                     # кластер = момент входа (все монеты и стороны)
    n = len(d)
    se = np.sqrt((g ** 2).sum()) / n if n else np.nan
    day = d.groupby(df.t // 86400).sum()
    top = d.groupby(df.sym).sum().sort_values(ascending=False)
    rest = d[~df.sym.isin(top.index[:3])]
    by_m = d.groupby(df.month).mean()
    half = df.t < df.t.median()
    return dict(n=n, diff_r=d.mean(), se=se, t=d.mean() / se if se else np.nan,
                diff_pct=(d * df.pct).mean(), rule_r=df.rule_r.mean(), other_r=df[col].mean(),
                h1=d[half].mean(), h2=d[~half].mean(), no_top3=rest.mean(),
                months_pos=int((by_m > 0).sum()), months=len(by_m),
                y2025=d[df.month < '2026'].mean(), y2026=d[df.month >= '2026'].mean(),
                days_t=day.mean() / (day.std(ddof=1) / np.sqrt(len(day))) if len(day) > 1 else np.nan)


def main():
    ep = load()
    res = {}
    test = ep[ep.month >= '2025-04']
    if 'cand_r' in ep:
        c = test.dropna(subset=['cand_r'])
        res['candidate_vs_rule'] = stats(c, 'cand_r')
        res['candidate_by_month'] = (c.cand_r - c.rule_r).groupby(c.month).mean().round(4).to_dict()
        acts = {}
        for s in c.cand_actions:
            for k, v in json.loads(s).items():
                acts[k] = acts.get(k, 0) + v
        res['candidate_actions'] = acts
        res['candidate_reasons'] = c.cand_reason.value_counts().to_dict()
    res['teacher_vs_rule_all'] = stats(ep, 'teacher_r')
    res['teacher_vs_rule_to_2026_08'] = stats(ep[ep.month <= '2026-08'], 'teacher_r')
    res['teacher_vs_rule_test'] = stats(test, 'teacher_r')
    res['teacher_by_month'] = (ep.teacher_r - ep.rule_r).groupby(ep.month).mean().round(4).to_dict()
    res['episodes'] = len(ep)
    res['coins'] = int(ep.sym.nunique())
    (HERE / 'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    for k, v in res.items():
        print(k, json.dumps(v, ensure_ascii=False, default=lambda x: round(float(x), 4)))


if __name__ == '__main__':
    main()
