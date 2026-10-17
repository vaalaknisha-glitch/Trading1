"""Static Russian HTML report for the capitulation bot (two brains, separate virtual accounts)."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import html
import json
from pathlib import Path

from .config import BotConfig
from .ledger import Ledger

CSS = """
:root{--bg:#f7f6f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a65;--line:#e4e2dc;--pos:#1a7f4b;--neg:#b42318;--rule:#2f5bd3;--ai:#8a4fd3}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#ecebe6;--mute:#a3a29b;--line:#33322f;--pos:#4cc38a;--neg:#f07a6e;--rule:#7c9cff;--ai:#c39bff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1150px;margin:0 auto;padding:24px 16px 48px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:30px 0 10px}
.sub,.note{color:var(--mute);font-size:13px}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:760px){.two{grid-template-columns:1fr}}
.brain{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;border-top:4px solid var(--rule)}.brain.ai{border-top-color:var(--ai)}
.brain h3{margin:0 0 8px;font-size:15px}.kv{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.kv div{font-size:12px;color:var(--mute)}
.kv b{display:block;font-size:18px;color:var(--ink);font-variant-numeric:tabular-nums}.pos{color:var(--pos)!important}.neg{color:var(--neg)!important}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child,td.l,th.l{text-align:left}th{color:var(--mute);font-weight:500}.tag{font-size:11px;padding:1px 6px;border-radius:8px;color:#fff}
.tag.RULE{background:var(--rule)}.tag.AI{background:var(--ai)}.ok{color:var(--pos)}.bad{color:var(--neg)}
"""


def _t(ms) -> str:
    return datetime.fromtimestamp(ms / 1000).strftime("%d.%m %H:%M") if ms else "—"


def _p(x, d=2, sign=True) -> str:
    if x is None or x != x:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _c(x) -> str:
    return "pos" if x and x > 0 else ("neg" if x and x < 0 else "")


def build(ledger: Ledger, cfg: BotConfig, out: Path) -> Path:
    db = ledger.db
    now = datetime.now().strftime("%d.%m.%Y %H:%M")
    last = db.execute("SELECT * FROM cycles ORDER BY ms DESC LIMIT 1").fetchone()
    started = ledger.meta("started_ms")
    body = [f"<h1>Капитуляция + ИИ — виртуальная торговля</h1><div class='sub'>Обновлено {now} (время компьютера). "
            f"Реальных ордеров нет. Данные: Binance, публичные.</div>"]
    if last:
        age = (datetime.now(timezone.utc).timestamp() * 1000 - last["ms"]) / 60000
        state = "<span class='ok'>работает</span>" if age < 15 else f"<span class='bad'>нет циклов {age:.0f} мин</span>"
        body.append(f"<p class='sub'>Состояние: {state}. Последний цикл {_t(last['ms'])}: монет с данными {last['symbols_ok']}/"
                    f"{len(cfg.symbols)}, кандидатов {last['candidates']}, {last['seconds']:.1f} с. Запущен {_t(started)}.</p>")
    cards = []
    for brain, cap, title, cls in [("RULE", cfg.rule_capital, "🟢 Правило «капитуляция» — основной", ""),
                                   ("AI", cfg.ai_capital, "🔵 ИИ на широких сигналах — в тени", "ai")]:
        tr = db.execute("SELECT * FROM trades WHERE brain=? AND closed_ms IS NOT NULL", (brain,)).fetchall()
        eq = ledger.equity(brain, cap)
        n = len(tr); wins = sum(1 for t in tr if t["ret"] > 0)
        avg = sum(t["ret"] for t in tr) / n * 100 if n else None
        opn = len(ledger.open_trades(brain))
        cards.append(f"<div class='brain {cls}'><h3>{title}</h3><div class='kv'>"
                     f"<div>Капитал, USDT<b>{eq:.2f}</b></div><div>Результат<b class='{_c(eq-cap)}'>{_p((eq/cap-1)*100)} %</b></div>"
                     f"<div>Сделок закрыто<b>{n}</b></div><div>Прибыльных<b>{(wins/n*100 if n else 0):.0f} %</b></div>"
                     f"<div>Средняя сделка<b class='{_c(avg)}'>{_p(avg)} %</b></div><div>Открыто сейчас<b>{opn}</b></div></div></div>")
    body.append("<div class='two'>" + "".join(cards) + "</div>")
    op = ledger.open_trades()
    rows = "".join(f"<tr><td><span class='tag {t['brain']}'>{'Правило' if t['brain']=='RULE' else 'ИИ'}</span></td><td class='l'>{t['symbol']}</td>"
                   f"<td>{'лонг' if t['side']>0 else 'шорт'}</td><td>{_t(t['opened_ms'])}</td><td>{t['entry']:.6g}</td>"
                   f"<td>{t['notional']:.2f}</td><td>{_t(t['due_ms'])}</td></tr>" for t in op)
    body.append("<h2>Открытые позиции</h2><div class='panel'>" + (
        f"<table><tr><th>Мозг</th><th class='l'>Монета</th><th>Сторона</th><th>Вход</th><th>Цена входа</th><th>Объём, USDT</th><th>Закрытие</th></tr>{rows}</table>"
        if op else "<p class='note'>Нет открытых позиций.</p>") + "</div>")
    tr = db.execute("SELECT t.*, s.r1h, s.book_thin FROM trades t LEFT JOIN signals s ON s.id=t.signal_id "
                    "WHERE t.closed_ms IS NOT NULL ORDER BY t.closed_ms DESC LIMIT 100").fetchall()
    rows = "".join(f"<tr><td><span class='tag {t['brain']}'>{'Правило' if t['brain']=='RULE' else 'ИИ'}</span></td><td class='l'>{t['symbol']}</td>"
                   f"<td>{'лонг' if t['side']>0 else 'шорт'}</td><td>{_t(t['opened_ms'])}</td><td>{_p((t['r1h'] or float('nan'))*100,1)} %</td>"
                   f"<td>{t['entry']:.6g}</td><td>{t['exit']:.6g}</td><td class='{_c(t['ret'])}'>{_p(t['ret']*100)} %</td>"
                   f"<td class='{_c(t['pnl'])}'>{_p(t['pnl'])}</td><td>{'вовремя' if t['note']=='OK' else 'с опозданием'}</td></tr>" for t in tr)
    body.append("<h2>Закрытые сделки</h2><div class='panel'>" + (
        f"<table><tr><th>Мозг</th><th class='l'>Монета</th><th>Сторона</th><th>Вход</th><th>Движение за час</th><th>Цена входа</th><th>Цена выхода</th>"
        f"<th>Итог</th><th>USDT</th><th>Закрыта</th></tr>{rows}</table>" if tr else "<p class='note'>Пока нет закрытых сделок. По истории правило срабатывает примерно раз в 2–5 дней, чаще в дни обвалов.</p>") + "</div>")
    sg = db.execute("SELECT * FROM signals ORDER BY id DESC LIMIT 40").fetchall()
    names = {"NO_SIGNAL": "—", "OPEN_LONG": "лонг", "OPEN_SHORT": "шорт", "SKIP_MAX_OPEN": "пропуск: лимит позиций",
             "SKIP_ALREADY_OPEN": "уже в позиции", "SKIP_NO_PRICE": "нет цены",
             "SKIP_COOLDOWN": "пауза: монета уже проверялась в этот час"}
    rows = "".join(f"<tr><td class='l'>{_t(s['bar_ms']+300000)}</td><td class='l'>{s['symbol']}</td><td>{_p((s['r1h'] or float('nan'))*100,1)} %</td>"
                   f"<td>{_p(s['vol_ratio'],1,False)}×</td><td>{_p(s['book_thin'],4,False)}</td><td>{'да' if s['rule'] else 'нет'}</td>"
                   f"<td>{_p((s['ai_pred'] if s['ai_pred'] is not None else float('nan'))*100,2)} %</td>"
                   f"<td>{names.get(s['rule_action'], s['rule_action'])}</td><td>{names.get(s['ai_action'], s['ai_action'])}</td></tr>" for s in sg)
    body.append("<h2>Последние сигналы</h2><div class='panel'>" + (
        f"<table><tr><th class='l'>Время</th><th class='l'>Монета</th><th>За час</th><th>Объём к норме</th><th>Стакан/объём</th><th>Правило</th>"
        f"<th>Прогноз ИИ на 4ч</th><th>Правило: действие</th><th>ИИ: действие</th></tr>{rows}</table>" if sg else "<p class='note'>Сигналов ещё не было.</p>") + "</div>")
    body.append(f"""<h2>Как это работает</h2><ul class='note'>
<li>Каждые 5 минут бот берёт свежие свечи 31 монеты Binance. Кандидат — движение от 3 % за час или объём в 3 раза выше нормы.</li>
<li><b>Правило</b>: падение ≥ 5 % за час и стакан ±1 % меньше {cfg.book_thin_threshold*100:.2f} % от объёма за час → лонг на 4 часа, {cfg.rule_size*100:.0f} % капитала, не больше {cfg.rule_max_open} позиций.</li>
<li><b>ИИ</b>: модель по 25 признакам потока (OI, лонги/шорты, давление покупок, стакан, funding, BTC) прогнозирует доходность на 4 часа; торгует, если прогноз больше {cfg.ai_k:.0f}× издержек; {cfg.ai_size*100:.0f} % капитала, до {cfg.ai_max_open} позиций. На истории экзамен не прошёл — работает в тени.</li>
<li>Вход по лучшей цене стакана в момент сигнала, выход через 4 часа по лучшей цене; комиссия {cfg.fee*100:.3f} % и проскальзывание {cfg.extra_slippage*100:.2f} % за сторону.</li>
<li>Оценивать не раньше чем через 20–30 закрытых сделок правила. История: +1.5…2.7 % на сделку, 60–66 % прибыльных, худшая −16 %.</li></ul>""")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("<!doctype html><html lang='ru'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<meta http-equiv='refresh' content='60'><title>Капитуляция + ИИ</title><style>{CSS}</style></head><body><main>{''.join(body)}</main></body></html>",
                   encoding="utf-8")
    return out
