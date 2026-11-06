"""Closed REAL trades to the owner's Telegram group: a picture (1m candles with entry/exit marks) + a text caption.

Runs inside the panel process as one background thread. It only READS live.sqlite (read-only) and never talks to
the live trading code, so a slow or failing Telegram can not touch real trading: errors are only logged.

Where things live (all outside git):
  .secrets/telegram_token.dpapi  bot token, encrypted with Windows DPAPI for the current user (like the Binance key)
  data/telegram/settings.json    chat id/title, on/off, «only %» mode, daily summary on/off
  data/telegram/state.json       id of the last trade already handled, last error, last daily summary day
  data/telegram/telegram.log     what was sent or why not
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import html
import io
import json
from pathlib import Path
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
TOKEN_FILE = ROOT / ".secrets" / "telegram_token.dpapi"
DIR = ROOT / "data" / "telegram"
LIVE_DB = ROOT / "data" / "vivaly" / "real.sqlite"   # real trades of the new AI bot (since 26.10.2026)
SOURCE = "vivaly"
API = "https://api.telegram.org/bot{token}/{method}"
KLINES = "https://fapi.binance.com/fapi/v1/klines"
FORWARD_URL = "http://127.0.0.1:8800/api/forward"   # the AI's forward check (vivaly/forward.py)
FORWARD_EVERY_S = 300
POLL_S = 20
WAIT_PNL_S = 600   # the bot fills in fees a little later when they were paid in BNB; wait up to 10 min for the final PNL
AFTER_EXIT_S = 180  # post 3 min after the close, so the picture also shows where the price went after the exit
DAILY_AFTER_S = 900  # daily summary 15 min after midnight MSK: trades closed at 23:59 have their final PNL by then
MSK = timezone(timedelta(hours=3))
MAX_ATTEMPTS = 8   # retries 20 s, 40 s, 80 s ... (~1.5 h in all), then the trade is skipped (logged) so it can not block the next ones
REASONS = {"STOP": "Стоп", "TRAIL_STOP": "Подтянутый стоп", "TARGET": "Цель", "LEARNED_EXIT": "Выход ИИ",
           "TIME_60": "60 минут", "TAKE_BE": "Тейк в безубыток", "MIN5": "5-я минута", "LOCK": "Стоп +0,07 %", "TIME_240": "240 минут", "SPIKE": "Рывок", "EXCHANGE_EXIT": "Стоп на бирже", "MANUAL_CLOSE": "Закрыта кнопкой", "MODEL_CHANGE": "Смена модели", "EXCHANGE_CLOSE": "Закрыта не ботом",
           "PROTECTION_FAILURE": "Стоп не подтверждён", "AI_EXIT": "Выход ИИ", "BREAKEVEN": "Безубыток", "TRAIL": "Трейлинг",
           "TAKE": "Тейк", "TIME": "Лимит времени",
           "REMOVED": "Стратегия удалена",
           "ZONE_BREAK": "Пробой зоны", "BE_8H": "8 ч: безубыток", "ZERO_8H": "8 ч: выход в +0,05 %",   # owner 6.11 «Уровни v5т»
           "TIME_43200": "30 дней"}   # owner 5.11 20:45 PC: «Шорт пампа» / «Шорт буря» closed at market


def reason_text(code):
    """Close reason in words; a strategy timer of any length (TIME_30 «Шпильки», owner 3.11)."""
    if code in REASONS:
        return REASONS[code]
    if code and code.startswith("TIME_") and code[5:].isdigit():
        return f"{code[5:]} минут"
    if code and code.startswith("CHECK_") and code[6:].isdigit():   # owner 4.11: a rule's check at minute N closed it in minus
        return f"{code[6:]}-я минута: в минусе"
    return code or "—"


_lock = threading.RLock()


# ---------- storage ----------

def _protect(data: bytes) -> bytes:
    from backend.vivaly import keystore
    if not keystore.available():
        raise OSError("DPAPI is only available on Windows")
    return keystore._call("CryptProtectData", data)  # same DPAPI scheme as the Binance key


def _unprotect(blob: bytes) -> bytes:
    from backend.vivaly import keystore
    if not keystore.available():
        raise OSError("DPAPI is only available on Windows")
    return keystore._call("CryptUnprotectData", blob)


def _token() -> str | None:
    if not TOKEN_FILE.exists():
        return None
    return _unprotect(TOKEN_FILE.read_bytes()).decode()


def _read(name: str) -> dict:
    try:
        return json.loads((DIR / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(name: str, obj: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = DIR / (name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(DIR / name)


def log(line: str) -> None:
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        with (DIR / "telegram.log").open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
    except OSError:
        pass


def _max_id() -> int:
    db = _ro()
    if db is None:
        return 0
    try:
        return db.execute("SELECT COALESCE(MAX(id),0) FROM trades").fetchone()[0]
    finally:
        db.close()


def _ro() -> sqlite3.Connection | None:
    if not LIVE_DB.exists():
        return None
    return sqlite3.connect(f"{LIVE_DB.resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def status() -> dict:
    """For the panel. The token itself is never returned."""
    s, st = _read("settings.json"), _read("state.json")
    return {"token_saved": TOKEN_FILE.exists(), "chat_id": s.get("chat_id"), "chat_title": s.get("chat_title"),
            "enabled": bool(s.get("enabled")), "pct_only": bool(s.get("pct_only")), "daily": s.get("daily", True),
            "sent": st.get("sent", 0), "last_sent_at": st.get("last_sent_at"), "last_error": st.get("last_error")}


def save(token: str | None, chat_id, chat_title: str | None, enabled: bool, pct_only: bool, daily: bool = True) -> dict:
    with _lock:
        token = (token or "").strip()
        if token:
            me = call(token, "getMe")  # a wrong token fails here instead of silently later
            TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = TOKEN_FILE.with_suffix(".tmp")
            tmp.write_bytes(_protect(token.encode()))
            tmp.replace(TOKEN_FILE)
            log(f"token saved for @{me.get('username')}")
        chat_id = str(chat_id).strip() if chat_id not in (None, "") else None
        if enabled and not (chat_id and TOKEN_FILE.exists()):
            raise ValueError("Сначала нужен токен бота и группа")
        old = _read("settings.json")
        _write("settings.json", {"chat_id": chat_id, "chat_title": chat_title if chat_id else None,
                                 "enabled": bool(enabled), "pct_only": bool(pct_only), "daily": bool(daily)})
        if enabled and not old.get("enabled"):
            # switching on starts from now: old trades are not posted (the test button shows the latest one)
            st = _read("state.json")
            st.update(last_id=_max_id(), source=SOURCE, attempts={}, last_error=None, daily_done=_day_done())
            st.pop("retry_at", None)
            _write("state.json", st)
            log(f"enabled for chat {chat_id}, starting after trade id {st['last_id']}")
        elif not enabled and old.get("enabled"):
            log("disabled")
        return status()


def forget() -> dict:
    with _lock:
        TOKEN_FILE.unlink(missing_ok=True)
        s = _read("settings.json")
        s["enabled"] = False
        _write("settings.json", s)
        log("token deleted, sending off")
        return status()


# ---------- Telegram ----------

def call(token: str, method: str, fields: dict | None = None, photo: bytes | None = None, timeout: float = 30):
    url = API.format(token=token, method=method)
    if photo is None:
        data = urllib.parse.urlencode(fields or {}).encode()
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
    else:
        b = uuid.uuid4().hex
        parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                 for k, v in (fields or {}).items()]
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="photo"; filename="trade.png"\r\n'
                     f'Content-Type: image/png\r\n\r\n'.encode() + photo + b"\r\n")
        data = b"".join(parts) + f"--{b}--\r\n".encode()
        headers = {"Content-Type": f"multipart/form-data; boundary={b}"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=timeout) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except ValueError:
            raise OSError(f"Telegram HTTP {e.code}") from None
    except urllib.error.URLError as e:
        raise OSError(f"нет связи с Telegram ({e.reason})") from None
    if not body.get("ok"):
        new = (body.get("parameters") or {}).get("migrate_to_chat_id")
        if new and fields and "chat_id" in fields:
            # Telegram turns a small group into a supergroup (new id) e.g. when admins are set: follow it once
            s = _read("settings.json")
            if s.get("chat_id") == str(fields["chat_id"]):
                s["chat_id"] = str(new)
                _write("settings.json", s)
                log(f"group moved to supergroup {new}, settings updated")
            return call(token, method, {**fields, "chat_id": str(new)}, photo, timeout)
        raise OSError(f"Telegram: {body.get('description') or 'ошибка'}")
    return body["result"]


def find_chats(token: str | None = None) -> list[dict]:
    """Groups the bot has seen in the last 24 h (it was added there, or someone wrote there)."""
    token = (token or "").strip() or _token()
    if not token:
        raise ValueError("Нет токена бота")
    chats = {}
    for u in call(token, "getUpdates", {"allowed_updates": json.dumps(["message", "my_chat_member", "channel_post"])}):
        for k in ("message", "my_chat_member", "channel_post"):
            c = (u.get(k) or {}).get("chat")
            if c and c.get("type") in ("group", "supergroup", "channel"):
                chats[str(c["id"])] = {"id": str(c["id"]), "title": c.get("title") or str(c["id"]), "type": c["type"]}
    return list(chats.values())


# ---------- trade -> text + picture ----------

def exit_price(t: dict) -> float | None:
    ex = [f for f in t.get("fills") or [] if f.get("orderId") != t.get("entry_order_id")]
    qty = sum(float(f["qty"]) for f in ex)
    return t.get("exit") if not qty else sum(float(f["price"]) * float(f["qty"]) for f in ex) / qty


def num(v: float, d: int = 2, plus: bool = False) -> str:
    s = f"{v:+,.{d}f}" if plus else f"{v:,.{d}f}"
    return s.replace(",", " ").replace(".", ",")


def price(v: float | None) -> str:
    if v is None:
        return "—"
    a = abs(v)
    d = 2 if a >= 100 else 4 if a >= 10 else 6 if a >= 1 else 8  # small coins need all digits (0,01326688)
    s = f"{v:.{d}f}".rstrip("0").rstrip(".") if d > 2 else f"{v:.2f}"
    return s.replace(".", ",")


def held(seconds: float) -> str:
    s = max(0, round(seconds))
    h, m = s // 3600, s % 3600 // 60
    return f"{h}ч {m}м" if h else f"{m}м"


def facts(t: dict) -> dict:
    lev = float(t.get("leverage") or (t.get("limits") or {}).get("leverage") or 0)
    notional = float(t["qty"]) * float(t["entry"])
    margin = float(t["margin"]) if t.get("margin") else notional / lev if lev > 0 else None
    pnl = t.get("pnl")
    x = exit_price(t)
    d = -1 if t.get("side") == "SHORT" else 1
    return {"symbol": str(t["symbol"]), "coin": str(t["symbol"]).removesuffix("USDT"), "side": t.get("side"),
            "lev": lev, "notional": notional, "margin": margin, "pnl": pnl,
            "roe": pnl / margin * 100 if pnl is not None and margin else None,
            "entry": float(t["entry"]), "exit": x, "move": d * (x / float(t["entry"]) - 1) * 100 if x else None,
            "opened": float(t["opened"]), "closed": float(t.get("closed") or time.time()),
            "reason": reason_text(t.get("reason"))}


def caption(t: dict, pct_only: bool, test: bool = False) -> str:
    f = facts(t)
    e = html.escape
    tm = lambda s: datetime.fromtimestamp(s).strftime("%d.%m %H:%M")
    win = f["pnl"] is not None and f["pnl"] >= 0
    lines = [("🧪 <i>Тест: так будет выглядеть сделка</i>\n" if test else "")
             + f"{'🟢' if win else '🔴'} <b>{e(f['coin'])} · {'Лонг' if f['side'] == 'LONG' else 'Шорт'}"
             + (f" · {f['lev']:g}x" if f["lev"] else "") + "</b>",
             f"PNL: <b>{num(f['roe'], 2, True) + ' %' if f['roe'] is not None else '—'}</b> от маржи"]
    if not pct_only:
        lines.append(f"Итог: <b>{num(f['pnl'], 2, True) + ' USDT' if f['pnl'] is not None else '—'}</b> после комиссий")
        if f["margin"]:
            lines.append(f"Маржа / объём: {num(f['margin'])} / {num(f['notional'])} USDT")
    lines += [f"Вход: {price(f['entry'])} · {tm(f['opened'])}",
              f"Выход: {price(f['exit'])} · {tm(f['closed'])}"
              + (f" (цена {num(f['move'], 2, True)} %)" if f["move"] is not None else ""),
              f"Держали: {held(f['closed'] - f['opened'])}",
              f"Закрытие: {e(f['reason'])}"]
    if t.get("adopted"):  # owner 29.10: a position on the bot's key without a record, taken over by the bot
        lines.append("Подхвачена ботом: была на Binance без записи бота")
    lines.append(f"#{e(f['coin'])}")
    return "\n".join(lines)


def window(opened: float, closed: float) -> tuple[str, int, float, float]:
    """Candle interval and time range: the whole trade, 30 min…2 h before it (3× the trade, so a 5-minute trade
    is not lost in a long history) and the few minutes after the exit; at most ~600 candles."""
    dur = max(0.0, closed - opened)
    start, end = opened - max(30 * 60, min(3 * dur, 2 * 3600)), closed + AFTER_EXIT_S
    for name, sec in (("1m", 60), ("5m", 300), ("15m", 900), ("1h", 3600)):
        if (end - start) / sec <= 600:
            break
    return name, sec, start, end + sec


def candles(symbol: str, interval: str, start: float, end: float) -> list[tuple]:
    q = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "startTime": int(start * 1000),
                                "endTime": int(end * 1000), "limit": 1500})
    with urllib.request.urlopen(f"{KLINES}?{q}", timeout=15) as r:
        return [(k[0] / 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4])) for k in json.loads(r.read())]


def picture(t: dict, rows: list[tuple], step: int, pct_only: bool) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    bg, grid, mute, ink, up, down, green, orange = ("#1e1f22", "#2c3a46", "#9aa4b1", "#f2f3f5",
                                                    "#61d2b9", "#f28b95", "#5ee0a8", "#f7b267")
    f = facts(t)
    fig = Figure(figsize=(10, 6.25), dpi=120, facecolor=bg)  # 1200×750, big fonts: Telegram shows it small
    ax = fig.add_axes((0.035, 0.11, 0.85, 0.64), facecolor=bg)
    if rows:
        xs = [r[0] + step / 2 for r in rows]
        cols = [up if r[4] >= r[1] else down for r in rows]
        tiny = (max(r[2] for r in rows) - min(r[3] for r in rows)) * 0.002 or 1e-12  # flat candle stays visible
        ax.vlines(xs, [r[3] for r in rows], [r[2] for r in rows], colors=cols, linewidth=1)
        ax.bar(xs, [max(abs(r[4] - r[1]), tiny) for r in rows], step * 0.65,
               bottom=[min(r[1], r[4]) for r in rows], color=cols, linewidth=0)
    for x, y, col, lbl in ((f["opened"], f["entry"], green, "Вход"), (f["closed"], f["exit"], orange, "Выход")):
        if y is None:
            continue
        ax.axvline(x, color=col, linestyle=(0, (4, 4)), linewidth=1, alpha=0.8)
        ax.axhline(y, color=col, linestyle=(0, (1, 3)), linewidth=1, alpha=0.6)
        ax.scatter([x], [y], s=160, color=col, edgecolor=bg, linewidth=2, zorder=5)
        ax.annotate(lbl, (x, y), xytext=(0, 14 if lbl == "Вход" else -22), textcoords="offset points", ha="center",
                    color=col, fontsize=13, fontweight="bold", zorder=6)
    ax.yaxis.tick_right()
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: price(v)))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: datetime.fromtimestamp(v).strftime("%d.%m %H:%M")))
    ax.tick_params(colors=mute, labelsize=12, length=0)
    ax.grid(axis="y", color=grid, linewidth=1)
    for s in ax.spines.values():
        s.set_visible(False)
    if rows:
        ax.set_xlim(rows[0][0], max(rows[-1][0] + step, f["closed"]) + step * 2)
    win = f["pnl"] is not None and f["pnl"] >= 0
    pnl_col = green if win else down
    side = "LONG" if f["side"] == "LONG" else "SHORT"
    fig.text(0.035, 0.915, f"{f['symbol']} · {side}" + (f" · {f['lev']:g}x" if f["lev"] else ""),
             color=ink, fontsize=24, fontweight="bold", va="center")
    big = (num(f["roe"], 2, True) + " %") if f["roe"] is not None else "—"
    fig.text(0.965, 0.915, big, color=pnl_col, fontsize=34, fontweight="bold", ha="right", va="center")
    sub = (f"Итог {num(f['pnl'], 2, True)} USDT · " if not pct_only and f["pnl"] is not None else "") + "PNL от маржи"
    fig.text(0.965, 0.835, sub, color=mute, fontsize=14, ha="right", va="center")
    fig.text(0.035, 0.835, f"держали {held(f['closed'] - f['opened'])}  ·  {f['reason']}", color=mute, fontsize=15,
             va="center")
    fig.text(0.035, 0.035, f"Вход {price(f['entry'])}  →  Выход {price(f['exit'])}", color=ink, fontsize=13)
    fig.text(0.965, 0.035, f"свечи 1 мин · Binance · Vivaly T-Bot" if step == 60 else
             f"свечи {step // 60} мин · Binance · Vivaly T-Bot", color=mute, fontsize=12, ha="right")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg)
    return buf.getvalue()


def send_trade(token: str, chat_id: str, t: dict, pct_only: bool, test: bool = False) -> None:
    text = caption(t, pct_only, test)
    try:
        f = facts(t)
        interval, step, start, end = window(f["opened"], f["closed"])
        png = picture(t, candles(f["symbol"], interval, start, end), step, pct_only)
    except Exception as e:  # no chart is better than no message
        log(f"{t.get('symbol')}: chart failed ({type(e).__name__}: {e}), sending text only")
        call(token, "sendMessage", {"chat_id": chat_id, "text": text, "parse_mode": "HTML"})
        return
    call(token, "sendPhoto", {"chat_id": chat_id, "caption": text, "parse_mode": "HTML"}, photo=png, timeout=60)


def send_test() -> str:
    s = _read("settings.json")
    token = _token()
    if not (token and s.get("chat_id")):
        raise ValueError("Сначала сохраните токен бота и выберите группу")
    db = _ro()
    row = None
    if db is not None:
        try:
            row = db.execute("SELECT body FROM trades WHERE closed IS NOT NULL ORDER BY id DESC LIMIT 1").fetchone()
        finally:
            db.close()
    if row is None:
        call(token, "sendMessage", {"chat_id": s["chat_id"], "text": "🧪 Тест: Vivaly T-Bot подключён к группе. "
                                    "Реальных сделок пока нет."})
        return "Отправлено тестовое сообщение (реальных сделок ещё нет)"
    t = json.loads(row[0])
    send_trade(token, s["chat_id"], t, bool(s.get("pct_only")), test=True)
    log(f"test sent: {t.get('symbol')}")
    return f"Отправлена последняя сделка ({t.get('symbol')}) с пометкой «Тест»"


# ---------- look of the bot and the group (button «Оформить бота и группу») ----------

BOT_NAME = "Vivaly T-Bot"
BOT_SHORT = "Реальные сделки торгового бота Vivaly T-Bot: график, PNL %, причина закрытия."
BOT_ABOUT = ("Vivaly T-Bot — торговый бот на фьючерсах Binance USDT-M.\n\n"
             "Сюда приходит каждая закрытая реальная сделка: график с точками входа и выхода, PNL % от маржи, "
             "плечо, время в сделке и причина закрытия.\n\n"
             "Это дневник бота, а не торговые сигналы и не финансовый совет.")
GROUP_TITLE = "Vivaly T-Bot · сделки"
GROUP_ABOUT = ("Дневник реальной торговли бота Vivaly T-Bot (Binance USDT-M). Каждая закрытая сделка: график, "
               "PNL % от маржи, плечо, причина закрытия. Не сигналы и не финансовый совет.")
WELCOME = ("<b>📈 Vivaly T-Bot · дневник сделок</b>\n\n"
           "Здесь бот сам публикует каждую закрытую <b>реальную</b> сделку:\n"
           "• график свечей 1 мин с точками входа 🟢 и выхода 🟠\n"
           "• PNL % от маржи (как ROE на Binance) и плечо\n"
           "• сколько держали и почему закрыл: стоп, цель, выход ИИ или вручную\n\n"
           "🟢 — сделка в плюс, 🔴 — в минус. Поиск по монете: #BTC, #ETH и т. д.\n\n"
           "<i>Это дневник бота, а не сигналы и не финансовый совет.</i>")


def avatar() -> bytes:
    """640×640 picture for the bot and the group: the Vivaly T-Bot robot, fits Telegram's round crop."""
    return (Path(__file__).with_name("brand") / "telegram-avatar.png").read_bytes()


def decorate() -> list[str]:
    """Name/description of the bot, description + photo of the group, pinned welcome post. Each step on its own:
    a step the bot has no right for (not an admin) is reported and the rest still runs."""
    s = _read("settings.json")
    token = _token()
    if not (token and s.get("chat_id")):
        raise ValueError("Сначала сохраните токен бота и выберите группу")
    chat = s["chat_id"]
    out = []

    def step(title, fn):
        try:
            fn()
            out.append(f"✓ {title}")
        except Exception as e:
            out.append(f"✗ {title}: {e}")
        log(f"decorate: {out[-1]}")

    step("имя бота", lambda: call(token, "setMyName", {"name": BOT_NAME}))
    step("описание бота", lambda: (call(token, "setMyShortDescription", {"short_description": BOT_SHORT}),
                                   call(token, "setMyDescription", {"description": BOT_ABOUT})))
    def title():
        call(token, "setChatTitle", {"chat_id": chat, "title": GROUP_TITLE})
        st = _read("settings.json")
        st["chat_title"] = GROUP_TITLE
        _write("settings.json", st)

    step("название группы", title)
    step("описание группы", lambda: call(token, "setChatDescription", {"chat_id": chat, "description": GROUP_ABOUT}))
    step("фото группы", lambda: call(token, "setChatPhoto", {"chat_id": chat}, photo=avatar(), timeout=60))

    def welcome():
        st = _read("state.json")
        if st.get("welcome_chat") == chat and st.get("welcome_id"):
            try:  # already posted: just refresh the text
                call(token, "editMessageText", {"chat_id": chat, "message_id": st["welcome_id"], "text": WELCOME,
                                                "parse_mode": "HTML"})
                return
            except OSError as e:
                if "not modified" in str(e):
                    return
        m = call(token, "sendMessage", {"chat_id": chat, "text": WELCOME, "parse_mode": "HTML"})
        st = _read("state.json")
        st.update(welcome_chat=_read("settings.json").get("chat_id"), welcome_id=m["message_id"])  # id may have moved
        _write("state.json", st)
        call(token, "pinChatMessage", {"chat_id": chat, "message_id": m["message_id"], "disable_notification": "true"})

    step("закреплённое приветствие", welcome)
    return out


def _last_trade() -> dict | None:
    db = _ro()
    if db is None:
        return None
    try:
        row = db.execute("SELECT body FROM trades WHERE closed IS NOT NULL ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        db.close()
    return json.loads(row[0]) if row else None


def clean_group() -> str:
    """Owner's button: delete everything in the group (tests, «X joined», old posts) except the pinned welcome,
    then post the latest real trade again as a normal post. Message ids in a group go 1, 2, 3…, so the bot asks
    to delete every id up to a fresh one; ids it can not delete are skipped by Telegram."""
    s = _read("settings.json")
    token = _token()
    if not (token and s.get("chat_id")):
        raise ValueError("Сначала сохраните токен бота и выберите группу")
    probe = call(token, "sendMessage", {"chat_id": s["chat_id"], "text": "🧹 Чистим группу…"})
    chat = _read("settings.json")["chat_id"]  # call() follows a group that became a supergroup
    st = _read("state.json")
    keep = {st.get("welcome_id")} if st.get("welcome_chat") == chat else set()
    ids = [i for i in range(max(1, probe["message_id"] - 5000), probe["message_id"] + 1) if i not in keep]
    gone = 0
    for k in range(0, len(ids), 100):
        part = ids[k:k + 100]
        try:
            call(token, "deleteMessages", {"chat_id": chat, "message_ids": json.dumps(part)})
            gone += len(part)
            continue
        except OSError as e:
            if "rights" in str(e):
                raise OSError("у бота нет права «Удаление сообщений» в группе") from None
        # Telegram refuses the whole batch when one message can not be deleted (e.g. the service message about
        # the group becoming a supergroup): go one by one and skip those
        for i in part:
            try:
                call(token, "deleteMessage", {"chat_id": chat, "message_id": i})
                gone += 1
            except OSError:
                pass
    log(f"group cleaned up to message {probe['message_id']}: {gone} deleted, kept {sorted(keep)}")
    t = _last_trade()
    if t is None:
        return "Группа очищена. Реальных сделок пока нет"
    send_trade(token, chat, t, bool(s.get("pct_only")))
    log(f"latest trade reposted: {t.get('symbol')}")
    return f"Группа очищена, оставлено приветствие и последняя сделка ({t.get('symbol')})"


# ---------- daily summary ----------

def _day_done(now: float | None = None) -> str:
    """The last MSK day whose summary is due by now (yesterday after 00:15 MSK, else the day before)."""
    return (datetime.fromtimestamp((now or time.time()) - DAILY_AFTER_S, MSK) - timedelta(days=1)).strftime("%Y-%m-%d")


def daily_text(day: str, pct_only: bool) -> str:
    """Short summary of real trades closed from 00:00 to 24:00 MSK of `day` (YYYY-MM-DD)."""
    start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=MSK).timestamp()
    db = _ro()
    rows = []
    if db is not None:
        try:
            rows = db.execute("SELECT body FROM trades WHERE closed >= ? AND closed < ? ORDER BY closed",
                              (start, start + 86400)).fetchall()
        finally:
            db.close()
    fs = [facts(json.loads(b)) for (b,) in rows]
    head = f"📊 <b>Итоги дня {datetime.fromtimestamp(start, MSK):%d.%m}</b> (00:00–24:00 МСК)"
    if not fs:
        return head + "\nСделок не было"
    done = [f for f in fs if f["pnl"] is not None]
    win = [f for f in done if f["pnl"] >= 0]
    pnl = sum(f["pnl"] for f in done)
    margin = sum(f["margin"] for f in done if f["margin"])
    longs = sum(f["side"] == "LONG" for f in fs)
    lines = [head,
             f"Сделок: <b>{len(fs)}</b> · 🟢 {len(win)} / 🔴 {len(done) - len(win)}"
             + (f" · в плюс {round(len(win) / len(done) * 100)} %" if done else ""),
             f"Лонг / шорт: {longs} / {len(fs) - longs}"]
    if not pct_only:
        lines.append(f"Итог: <b>{num(pnl, 2, True)} USDT</b> после комиссий")
    with_roe = [f for f in done if f["roe"] is not None]
    if with_roe:
        lines.append(f"PNL: <b>{num(sum(f['roe'] for f in with_roe), 2, True)} %</b> от маржи (сумма по сделкам)")
        if margin:
            lines.append(f"В среднем на сделку: {num(pnl / margin * 100, 2, True)} % от маржи")
        best = max(with_roe, key=lambda f: f["roe"])
        worst = min(with_roe, key=lambda f: f["roe"])
        lines.append(f"Лучшая: {html.escape(best['coin'])} {num(best['roe'], 2, True)} %")
        if len(with_roe) > 1:
            lines.append(f"Худшая: {html.escape(worst['coin'])} {num(worst['roe'], 2, True)} %")
    if len(done) < len(fs):
        lines.append(f"Без итога (комиссии ещё не пришли): {len(fs) - len(done)}")
    return "\n".join(lines)


def send_daily(day: str | None = None) -> str:
    """Panel button «Сводка за вчера», and the nightly post. Posts the summary of `day` (default: yesterday MSK)."""
    s = _read("settings.json")
    token = _token()
    if not (token and s.get("chat_id")):
        raise ValueError("Сначала сохраните токен бота и выберите группу")
    day = day or (datetime.now(MSK) - timedelta(days=1)).strftime("%Y-%m-%d")
    call(token, "sendMessage", {"chat_id": s["chat_id"], "text": daily_text(day, bool(s.get("pct_only"))),
                                "parse_mode": "HTML"})
    log(f"daily summary sent for {day}")
    return f"Сводка за {day[8:10]}.{day[5:7]} отправлена"


def _daily_tick(s: dict, st: dict) -> None:
    if not s.get("daily", True):
        return
    due = _day_done()
    if st.get("daily_done") is None:  # first run after the update: start with the next midnight
        st["daily_done"] = due
        _write("state.json", st)
        return
    if st["daily_done"] >= due or time.time() < st.get("daily_retry_at", 0):
        return
    try:
        send_daily(due)
        st["daily_done"] = due
        st.pop("daily_retry_at", None)
    except Exception as e:
        log(f"daily summary {due} failed: {type(e).__name__}: {e}")
        st["daily_retry_at"] = time.time() + 600
    _write("state.json", st)


# ---------- forward check of the AI ----------

def _forward_tick(s: dict, st: dict) -> None:
    """Post once when the AI's forward check turns to a warning, and once when it recovers. Nothing is stopped:
    the owner decides about real trading (26.10 decision)."""
    if time.time() - st.get("forward_at", 0) < FORWARD_EVERY_S:
        return
    st["forward_at"] = time.time()
    try:
        with urllib.request.urlopen(FORWARD_URL, timeout=5) as r:
            f = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return                      # the bot is down or restarting: the health check reports that
    alert = bool(f.get("alert"))
    if alert == bool(st.get("forward_alert")):
        return
    w = (f.get("windows") or {}).get("24") or {}
    text = ("⚠️ <b>ИИ в минусе на новых часах</b>\nПроверка вперёд за сутки: "
            f"{num(w.get('mean') or 0, 3, True)} % на сделку после комиссий, сделок {w.get('trades')}, "
            f"лонг/шорт {w.get('long')}/{w.get('short')}.\nБот продолжает работать, решение по реалу за вами."
            if alert else
            "✅ <b>ИИ снова в норме на новых часах</b>\nПроверка вперёд за сутки: "
            f"{num(w.get('mean') or 0, 3, True)} % на сделку, сделок {w.get('trades')}.")
    try:
        call(_token(), "sendMessage", {"chat_id": s["chat_id"], "text": text, "parse_mode": "HTML"})
    except Exception as e:
        log(f"forward alert failed: {type(e).__name__}: {e}")
        return
    st["forward_alert"] = alert
    log(f"forward alert sent: alert={alert}")


# ---------- background sender ----------

def tick() -> None:
    s, st = _read("settings.json"), _read("state.json")
    if not s.get("enabled") or not s.get("chat_id") or not TOKEN_FILE.exists():
        return
    if st.get("last_id") is None or st.get("source") != SOURCE:
        # first run, or the trades moved to another database: start after its newest trade
        st.update(last_id=_max_id(), source=SOURCE, attempts={})
        _write("state.json", st)
        return
    _daily_tick(s, st)
    _forward_tick(s, st)
    _write("state.json", st)
    db = _ro()
    if db is None:
        return
    try:
        rows = db.execute("SELECT id, body FROM trades WHERE id > ? ORDER BY id LIMIT 5", (st["last_id"],)).fetchall()
    finally:
        db.close()
    if time.time() < st.get("retry_at", 0):
        return
    token = _token()
    attempts = st.setdefault("attempts", {})
    for id, body in rows:
        t = json.loads(body)
        age = time.time() - float(t.get("closed") or 0)
        if age < AFTER_EXIT_S or (t.get("pnl") is None and age < WAIT_PNL_S):
            break  # candles after the exit / final PNL not there yet; keep the order of trades
        try:
            send_trade(token, s["chat_id"], t, bool(s.get("pct_only")))
            st.update(last_id=id, last_sent_at=time.time(), sent=st.get("sent", 0) + 1, last_error=None)
            attempts.pop(str(id), None)
            st.pop("retry_at", None)
            log(f"sent trade {id} {t.get('symbol')} pnl={t.get('pnl')}")
        except Exception as e:
            n = attempts[str(id)] = attempts.get(str(id), 0) + 1
            st["last_error"] = f"{datetime.now():%d.%m %H:%M} {t.get('symbol')}: {e}"
            log(f"trade {id} {t.get('symbol')} attempt {n} failed: {type(e).__name__}: {e}")
            st["retry_at"] = time.time() + POLL_S * 2 ** (n - 1)
            if n >= MAX_ATTEMPTS:
                st["last_id"] = id
                attempts.pop(str(id), None)
                st.pop("retry_at", None)
                log(f"trade {id} skipped after {n} attempts")
            break
        finally:
            _write("state.json", st)


def _loop() -> None:
    while True:
        try:
            tick()
        except Exception as e:  # never let the thread die; the panel keeps working either way
            log(f"loop error: {type(e).__name__}: {e}")
        time.sleep(POLL_S)


def start() -> None:
    threading.Thread(target=_loop, name="telegram-trades", daemon=True).start()
