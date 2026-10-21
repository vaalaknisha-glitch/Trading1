"""Таблицы для scanner_xsection_summary.md из scanner_xsection_results.json."""
import json
import sys

import numpy as np

r = json.load(open(sys.argv[1]))
B = r["baskets"]
scores = sorted({k.split("|")[0] for k in B})

print("## IC вне выборки (средняя ранговая корреляция счёта с будущей относительной доходностью, t по дням)")
print("| счёт | 1 ч | 4 ч | 24 ч |\n|---|---|---|---|")
for s in scores:
    i = r["ic_oos"][s]
    print(f"| {s} | " + " | ".join(f"{i[h]['mean']:+.4f} (t {i[h]['t_daily']:+.1f})" for h in ("1h", "4h", "24h")) + " |")

print("\n## Корзины k=5, равные веса: %/год после издержек (t) | до издержек")
Hs = [1, 4, 24, 72, 168]
print("| счёт | " + " | ".join(f"H {h} ч" for h in Hs) + " |\n|---" * (len(Hs) + 1) + "|")
for s in scores:
    cells = []
    for h in Hs:
        k = f"{s}|H{h}|k5|eq"
        if k in B:
            g = r["baskets_no_cost"][k]
            cells.append(f"{B[k]['pct_year']:+.0f} % (t {B[k]['t']:+.1f}) / {g['pct_year']:+.0f} %")
        else:
            cells.append("—")
    print(f"| {s} | " + " | ".join(cells) + " |")

print("\n## Чувствительность: доля положительных вариантов сетки (k 3/5/8 × веса × H) и медиана %/год")
print("| счёт | вариантов | в плюсе | медиана %/год | лучший вариант |\n|---|---|---|---|---|")
for s in scores:
    ks = [k for k in B if k.startswith(s + "|")]
    v = np.array([B[k]["pct_year"] for k in ks])
    best = max(ks, key=lambda k: B[k]["pct_year"])
    print(f"| {s} | {len(v)} | {(v > 0).sum()} | {np.median(v):+.0f} | {best.split('|', 1)[1]}: {B[best]['pct_year']:+.0f} % t {B[best]['t']:+.1f} |")

print("\n## Лучшие 12 корзин (по %/год) — проверки на подгонку")
print("| вариант | %/день | %/год | Шарп | t | макс. просадка | по годам | мес. в плюсе | без 5 лучших дней | без топ-3 монет | оборот/день |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for k in sorted(B, key=lambda k: -B[k]["pct_year"])[:12]:
    b = B[k]
    yrs = ", ".join(f"{y}: {v:+.0f}" for y, v in b["by_year_pct"].items())
    print(f"| {k} | {b['pct_day']:+.3f} | {b['pct_year']:+.0f} | {b['sharpe']:.2f} | {b['t']:+.1f} | {b['max_dd_pct']:.0f} % | {yrs} | "
          f"{b['months_pos']} | {b['pct_year_wo_best5days']:+.0f} | {b['pct_year_wo_top3_coins']:+.0f} | {b['turnover_per_day']} |")

print("\n## Сделка сканера (2 ATR, 2R, 6 ч, задержка 1 бар) на крайних децилях счёта")
print("| счёт | лонг верх 10 %: сделок, R, % цены, t, мес.+, 2025/2026, без топ-3 | шорт низ 10 %: то же |\n|---|---|---|")
for s, v in r["scanner_deciles"].items():
    if s == "no_selection":
        continue
    cells = []
    for side in ("long_top10", "short_bot10"):
        x = v[side]
        cells.append(f"{x['n']}, {x['mean_R']:+.3f} R, {x['mean_pct']:+.3f} %, t {x['t_daily']:+.1f}, {x['months_pos']}, "
                     f"{x['by_year_pct']['2025']:+.3f}/{x['by_year_pct']['2026']:+.3f}, {x['mean_pct_wo_top3_coins']:+.3f}")
    print(f"| {s} | " + " | ".join(cells) + " |")
ns = r["scanner_deciles"]["no_selection"]
print(f"| без отбора | все лонги {ns['all_long']['n']}, {ns['all_long']['mean_R']:+.3f} R, {ns['all_long']['mean_pct']:+.3f} % | "
      f"все шорты {ns['all_short']['n']}, {ns['all_short']['mean_R']:+.3f} R, {ns['all_short']['mean_pct']:+.3f} % |")
