"""Static HTML report (Russian) for the rotation PAPER ledger. No external resources."""
from __future__ import annotations

from datetime import datetime, timezone
import html
import math
from pathlib import Path

from .ledger import Ledger, day_date

CSS = """
:root{--bg:#f7f6f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a65;--line:#e4e2dc;--pos:#1a7f4b;--neg:#b42318;--acc:#2f5bd3;--btc:#c27c0e}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#ecebe6;--mute:#a3a29b;--line:#33322f;--pos:#4cc38a;--neg:#f07a6e;--acc:#7c9cff;--btc:#e3a34a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 48px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 10px}
.sub{color:var(--mute);font-size:13px}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:18px}@media (max-width:700px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.card .k{color:var(--mute);font-size:12px}
.card .v{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}.pos{color:var(--pos)}.neg{color:var(--neg)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child,th.l,td.l{text-align:left}details summary{cursor:pointer;color:var(--acc);font-size:13px;margin:10px 0 0}th{color:var(--mute);font-weight:500}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:760px){.two{grid-template-columns:1fr}}.legend{font-size:12px;color:var(--mute);margin-top:6px}.sw{display:inline-block;width:10px;height:3px;vertical-align:middle;margin:0 4px 0 12px}
.note{font-size:13px;color:var(--mute)}.note li{margin:3px 0}
"""


def _fmt(x: float, d: int = 2, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    out = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return out.replace(",", " ").replace(".", ",").replace("-", "−")


def _d(iso: str) -> str:
    """2026-10-16 -> 16.10.2026"""
    y, m, d = str(iso)[:10].split("-")
    return f"{d}.{m}.{y}"


def _px(x: float) -> str:
    """Price with as many decimals as it needs (BTC 82 190.10, PEPE 0.004537)."""
    if not x:
        return "—"
    a = abs(x)
    return _fmt(x, 2 if a >= 100 else 4 if a >= 1 else 6 if a >= 0.01 else 8)


def _cls(x: float) -> str:
    return "pos" if x > 0 else ("neg" if x < 0 else "")


def _chart(dates: list[str], eq: list[float], btc: list[float]) -> str:
    if len(eq) < 2:
        return '<p class="note">График появится после второго обработанного дня.</p>'
    W, H, P = 1000, 260, 36
    series = [eq] + ([btc] if btc and all(v is not None for v in btc) else [])
    lo = min(min(s) for s in series); hi = max(max(s) for s in series)
    if hi - lo < 1e-9:
        hi, lo = hi + 1, lo - 1
    n = len(eq)
    def xy(i, v):
        return P + i * (W - 2 * P) / (n - 1), H - P - (v - lo) * (H - 2 * P) / (hi - lo)
    def path(s):
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in (xy(i, v) for i, v in enumerate(s)))
    grid = ""
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        _, y = xy(0, v)
        grid += f'<line x1="{P}" x2="{W-P}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--line)"/><text x="{P-6}" y="{y+4:.1f}" font-size="11" fill="var(--mute)" text-anchor="end">{v:.0f}</text>'
    labels = "".join(f'<text x="{xy(i,lo)[0]:.1f}" y="{H-12}" font-size="11" fill="var(--mute)" text-anchor="middle">{_d(dates[i])[:5]}</text>'
                     for i in sorted({0, n // 2, n - 1}))
    out = f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Капитал">{grid}{labels}'
    if len(series) > 1:
        out += f'<path d="{path(btc)}" fill="none" stroke="var(--btc)" stroke-width="1.5" stroke-dasharray="4 3"/>'
    out += f'<path d="{path(eq)}" fill="none" stroke="var(--acc)" stroke-width="2.2"/></svg>'
    out += '<div class="legend"><span class="sw" style="background:var(--acc)"></span>Ротация (PAPER)'
    if len(series) > 1:
        out += '<span class="sw" style="background:var(--btc)"></span>BTC, тот же стартовый капитал'
    return out + "</div>"


COMPACT_ABOUT = """<h2>Что это</h2><ul class='note'>
<li>Компактная ротация для небольшого депозита: 20 самых ликвидных монет, лонг 8 самых сильных и шорт 8 самых слабых по средней доходности за 7/14/30 дней, размер обратно волатильности.</li>
<li>Перебалансировка раз в неделю, общий объём позиций = 2 × капитал (плечо 2x). Сделки меньше 5 USDT не делаются (как минимальный ордер Bybit).</li>
<li>Бэктест 12.2023–10.2026 при плече 2x: от +18 до +38 %/год в зависимости от дня недели перебалансировки, просадки до −28…−37 %. Ошибка выжившего — реальный результат ожидаем ниже. Плечо 2x удваивает и прибыль, и просадки.</li>
<li>Исполнение по цене закрытия дня; издержки 0.07 % / 0.12 % за сторону; funding фактический. Ордеров нет.</li>
</ul>"""


def build_report(ledger: Ledger, out: Path, title: str = "Ротация — PAPER", about: str | None = None) -> Path:
    days = ledger.days()
    cap0 = float(ledger.meta("initial_capital", "1000"))
    now = datetime.now().strftime("%d.%m.%Y %H:%M") + " (время компьютера)"
    body = [f"<h1>{html.escape(title)}</h1><div class='sub'>Виртуальный портфель. Реальных ордеров нет. Обновлено {now}.</div>"]
    if not days:
        body.append("<p>Пока нет обработанных дней.</p>")
    else:
        eq = [d["equity"] for d in days]
        dates = [d["date"] for d in days]
        btc_raw = [d["btc_close"] for d in days]
        btc = [cap0 * b / btc_raw[0] for b in btc_raw] if btc_raw[0] else []
        peak, mdd = -1e18, 0.0
        for v in eq:
            peak = max(peak, v); mdd = min(mdd, v / peak - 1)
        ret = eq[-1] / cap0 - 1
        btc_ret = (btc_raw[-1] / btc_raw[0] - 1) if btc_raw[0] else float("nan")
        fees = sum(d["costs"] for d in days); fund = sum(d["funding_pnl"] for d in days)
        last = days[-1]
        catchup = sum(1 for d in days if d["mode"] != "LIVE")
        cards = [("Капитал, USDT", _fmt(eq[-1]), ""), ("Результат", _fmt(ret * 100, 2, True) + " %", _cls(ret)),
                 ("BTC за период", _fmt(btc_ret * 100, 2, True) + " %", _cls(btc_ret)),
                 ("Макс. просадка", _fmt(mdd * 100, 2) + " %", "neg" if mdd < 0 else ""),
                 ("За последний день", _fmt(last["equity"] - last["equity_before"], 2, True), _cls(last["equity"] - last["equity_before"])),
                 ("Комиссии, всего", _fmt(-fees, 2), "neg" if fees else ""), ("Funding, всего", _fmt(fund, 2, True), _cls(fund)),
                 ("Дней", f"{len(days)}", "")]
        body.append("<div class='cards'>" + "".join(
            f"<div class='card'><div class='k'>{k}</div><div class='v {c}'>{v}</div></div>" for k, v, c in cards) + "</div>")
        body.append(f"<h2>Капитал</h2><div class='panel'>{_chart(dates, eq, btc)}</div>")
        pos = ledger.positions(last["day"])
        def ptable(rows, label):
            tot = sum(abs(r["qty"] * r["price"]) for r in rows)
            t = f"<table><tr><th>{label}</th><th>Объём, USDT</th><th>Доля капитала</th></tr>"
            for r in sorted(rows, key=lambda r: -abs(r["qty"] * r["price"])):
                n = r["qty"] * r["price"]
                t += f"<tr><td>{r['symbol']}</td><td>{_fmt(abs(n))}</td><td>{_fmt(abs(n) / last['equity'] * 100, 1)} %</td></tr>"
            return t + f"<tr><th>Итого</th><th>{_fmt(tot)}</th><th>{_fmt(tot / last['equity'] * 100, 1)} %</th></tr></table>"
        longs = [r for r in pos if r["qty"] > 0]; shorts = [r for r in pos if r["qty"] < 0]
        body.append(f"<h2>Позиции на закрытие {_d(last['date'])}</h2><div class='two'><div class='panel'>{ptable(longs, 'ЛОНГ')}</div>"
                    f"<div class='panel'>{ptable(shorts, 'ШОРТ')}</div></div>")
        tr = ledger.trades(60)
        names = {"OPEN": "открытие", "CLOSE": "закрытие", "RESIZE": "изменение", "FLIP": "разворот", "NO_PRICE_CLOSE": "закрыта без цены"}
        head = "<table><tr><th>Дата</th><th class='l'>Монета</th><th class='l'>Действие</th><th class='l'>Сторона</th><th>Объём, USDT</th><th>Цена</th><th>Комиссия</th><th>Цена в момент запуска</th></tr>"
        rows = []
        for r in tr:
            side = "покупка" if r["qty"] > 0 else "продажа"
            obs = _px(r["observed_price"]) if r["observed_price"] else "—"
            rows.append(f"<tr><td>{_d(day_date(r['day']))}</td><td class='l'>{r['symbol']}</td><td class='l'>{names.get(r['reason'], r['reason'])}</td><td class='l'>{side}</td>"
                        f"<td>{_fmt(abs(r['notional']))}</td><td>{_px(r['price'])}</td><td>{_fmt(r['cost'], 3)}</td><td>{obs}</td></tr>")
        more = (f"<details><summary>Показать ещё {len(rows) - 15}</summary>{head}{''.join(rows[15:])}</table></details>" if len(rows) > 15 else "")
        body.append(f"<h2>Последние сделки</h2><div class='panel'>{head}{''.join(rows[:15])}</table>{more}</div>")
        t = "<table><tr><th>Дата</th><th>Капитал</th><th>Цена позиций</th><th>Funding</th><th>Комиссии</th><th>Итог дня</th><th>Брутто-экспозиция</th><th>Нетто</th><th>Режим</th></tr>"
        for d in reversed(days[-60:]):
            dd = d["equity"] - d["equity_before"]
            t += (f"<tr><td>{_d(d['date'])}</td><td>{_fmt(d['equity'])}</td><td class='{_cls(d['price_pnl'])}'>{_fmt(d['price_pnl'], 2, True)}</td>"
                  f"<td class='{_cls(d['funding_pnl'])}'>{_fmt(d['funding_pnl'], 2, True)}</td><td>{_fmt(-d['costs'], 2)}</td>"
                  f"<td class='{_cls(dd)}'>{_fmt(dd, 2, True)}</td><td>{_fmt(d['gross'] * 100, 0)} %</td><td>{_fmt(d['net'] * 100, 0)} %</td>"
                  f"<td>{'вовремя' if d['mode'] == 'LIVE' else 'догоняющий'}</td></tr>")
        body.append(f"<h2>По дням</h2><div class='panel'>{t}</table></div>")
        if catchup:
            body.append(f"<p class='note'>Дней, обработанных задним числом (ПК был выключен): {catchup}. Для них нет «цены в момент запуска».</p>")
    body.append(about if about else """<h2>Что это</h2><ul class='note'>
<li>Еженедельная ротация: лонг 20 % монет с лучшей доходностью за 7/14/30 дней, шорт 20 % худших; размер обратно волатильности за 30 дней; 7 частей портфеля, каждый день обновляется одна.</li>
<li>Исполнение моделируется по цене дневного закрытия (00:00 UTC). Комиссия + проскальзывание: 0.07 % (BTC/ETH/SOL/XRP/DOGE) и 0.12 % (остальные) за сторону. Funding учитывается по фактическим выплатам Bybit.</li>
<li>Столбец «Цена в момент запуска» показывает, насколько реальная цена отличалась от цены закрытия, — это проверка реалистичности исполнения.</li>
<li>Бэктест 12.2023–10.2026 показал около +21 %/год с просадкой до −18 %, но на выборке с ошибкой выжившего; реальный результат ожидаем ниже. Короткий период PAPER ничего не доказывает: смотреть минимум 2–3 месяца.</li>
</ul>""")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"<!doctype html><html lang='ru'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<title>Ротация PAPER</title><style>{CSS}</style></head><body><main>{''.join(body)}</main></body></html>", encoding="utf-8")
    return out
