"""Сводная таблица из scanner_ai_history_results.json (геометрия × метод → n, R, %, t, годы).
Запуск: python scanner_ai_report.py [results.json]"""
import json
import sys
from pathlib import Path

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("scanner_ai_history_results.json")
r = json.loads(p.read_text())
print(f"Точек решения {r['rows']}, монет {r['coins']}, месяцы {r['months']}, тест вне выборки {r['test_months']}\n")
print("| геометрия | метод | n | R (проект) | R (сканер) | % цены | медиана % | t день/нед | 2025 R | 2026 R | мес.+ | R без 3 монет | доля топ-1% |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for g, v in r["geometries"].items():
    if g.endswith("_fix"):
        continue
    rows = [("безусловно (тест)", v["unconditional_test_months"])]
    for m in ("full_pred_gt_0", "full_top10pct", "small25_pred_gt_0", "small25_top10pct"):
        if m in v:
            rows.append((m, v[m]["all"]))
    for name, s in rows:
        if s.get("n", 0) < 5:
            print(f"| {g} | {name} | {s.get('n')} | | | | | | | | | | |")
            continue
        y = s["by_year"]
        print(f"| {g} | {name} | {s['n']} | {s['mean_r']:+.3f} | {s['mean_r_scanner_cost']:+.3f} | {s['mean_pct']:+.3f} | "
              f"{s['median_pct']:+.3f} | {s['t_daily']:+.1f}/{s['t_weekly']:+.1f} | {y.get('2025', {}).get('mean_r', float('nan')):+.3f} | "
              f"{y.get('2026', {}).get('mean_r', float('nan')):+.3f} | {s['months_positive']} | {s['mean_r_without_top3_coins']:+.3f} | "
              f"{s['share_profit_top1pct_trades']} |")
print("\nМинимальный стоп и выход без трейлинга (модель full, прогноз > 0; R по правилам проекта, % цены):")
print("| геометрия | все | стоп≥1.0% | стоп≥1.2% | стоп≥1.5% | лонги | шорты | тот же вход, без трейлинга | квинтили прогноза |")
print("|---|---|---|---|---|---|---|---|---|")
for g, v in r["geometries"].items():
    if g.endswith("_fix") or "full_pred_gt_0" not in v:
        continue
    m = v["full_pred_gt_0"]
    f = lambda s: f"{s.get('n')}: {s.get('mean_r', float('nan')):+.3f} R / {s.get('mean_pct', float('nan')):+.3f}% t{s.get('t_daily', 0):+.1f}" if s.get("n", 0) >= 5 else str(s.get("n"))
    print(f"| {g} | {f(m['all'])} | {f(m['min_stop_1.0pct'])} | {f(m['min_stop_1.2pct'])} | {f(m['min_stop_1.5pct'])} | "
          f"{f(m['long_only'])} | {f(m['short_only'])} | {f(m['same_entries_fixed_exit'])} | {m['by_pred_quintile_mean_r']} |")
print("\nБезусловно (все месяцы): трейлинг против чистого стопа+цели, и минимальный стоп")
print("| геометрия | с трейлингом | без трейлинга | стоп≥1.0% | стоп≥1.2% | стоп≥1.5% |")
print("|---|---|---|---|---|---|")
for g, v in r["geometries"].items():
    if g.endswith("_fix"):
        continue
    a, b = v["unconditional_all_months"], r["geometries"][g + "_fix"]["unconditional_all_months"]
    f = lambda s: f"{s['mean_r']:+.3f} R / {s['mean_pct']:+.3f}%"
    print(f"| {g} | {f(a['all'])} | {f(b['all'])} | {f(a['min_stop_1.0pct'])} | {f(a['min_stop_1.2pct'])} | {f(a['min_stop_1.5pct'])} |")
