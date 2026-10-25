"""python -m backend.panel {open|serve}

One local page for all PAPER bots: summary, scanner, capitulation, rotation, service.
Also posts closed real trades to the owner's Telegram group when that is switched on (telegram_trades.py)
and plays a sound on the PC when a trade opens or closes (sound_alerts.py).
It only READS the bots' reports and databases (SQLite in read-only mode) and the scanner API.
The only things it can change: drop a restart flag for scripts/restart_helper.py (button + confirmation)
and its own Telegram and sound settings.

open  — start the panel in the background if it is not running and open it as a separate window (Edge app mode).
serve — run the panel server in the foreground on http://127.0.0.1:8790.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser

from backend.capitulation.config import BotConfig
from backend.panel import scanner_trades, sound_alerts, telegram_trades

PORT = 8790
URL = f"http://127.0.0.1:{PORT}/"
SCANNER = "http://127.0.0.1:8780"
SCANNER_ORIGINS = (SCANNER, "http://localhost:8780")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CTRL = DATA / "control"
REPORTS = {  # whitelist: url -> file
    "/report/capitulation": DATA / "capitulation" / "report.html",
    "/report/rotation/paper": DATA / "rotation" / "paper_report.html",
    "/report/rotation/compact30": DATA / "rotation" / "compact30_report.html",
}
REPORT_SORT = Path(__file__).with_name("report_sort.js")
LIVE_DB = DATA / "multi_market" / "live.sqlite"
RESTART = {"capitulation": "capitulation.restart", "scanner": "multi_market.restart"}


def _ro(path: Path) -> sqlite3.Connection | None:
    if not path.exists():
        return None
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    return db


def _age(ms: float | None) -> float | None:
    return None if not ms else round(time.time() - ms / 1000)


def scanner() -> dict:
    try:
        with urllib.request.urlopen(SCANNER + "/api/status", timeout=4) as r:
            s = json.loads(r.read())
    except Exception as e:
        return {"ok": False, "error": f"сканер не отвечает ({type(e).__name__})"}
    p = s.get("paper") or {}
    markets = s.get("markets") or []
    cfg = s.get("settings") or {}
    return {"ok": s.get("state") not in ("ERROR", "STOPPED"), "state": s.get("state"), "error": s.get("error"),
            "settings": {k: cfg.get(k) for k in ("capital", "risk_usdt", "max_notional", "max_positions", "initial_atr",
                                                  "reward_r", "max_hold_hours", "fee", "watch_count")},
            "capital": (s.get("settings") or {}).get("capital", 1000), "equity": p.get("equity"),
            "realized": p.get("realized_pnl"), "today": p.get("daily_pnl"), "closed": p.get("closed_count"),
            "open": len(p.get("positions") or []), "paper_on": p.get("enabled"),
            "markets": len(markets), "live": sum(m.get("quote_quality") == "LIVE" for m in markets)}


def capitulation() -> dict:
    try:
        db = _ro(DATA / "capitulation" / "bot.sqlite")
        if db is None:
            return {"ok": False, "error": "нет базы бота"}
        with db:
            brains = {}
            cfg = BotConfig()
            for key, brain, cap in (("rule", "RULE", cfg.rule_capital), ("ai", "AI", cfg.ai_capital)):
                r = db.execute("SELECT COUNT(*) n, COALESCE(SUM(pnl),0) pnl, COALESCE(SUM(pnl>0),0) win, "
                               "AVG(ret) avg FROM trades WHERE brain=? AND closed_ms IS NOT NULL", (brain,)).fetchone()
                o = db.execute("SELECT COUNT(*) FROM trades WHERE brain=? AND closed_ms IS NULL", (brain,)).fetchone()[0]
                brains[key] = {"closed": r["n"], "pnl": r["pnl"], "win": r["win"], "avg_ret": r["avg"],
                                 "open": o, "equity": cap + r["pnl"], "capital": cap}
            c = db.execute("SELECT ms, error FROM cycles ORDER BY ms DESC LIMIT 1").fetchone()
        age = _age(c["ms"]) if c else None
        err = (c["error"] or (f"бот молчит {age // 60} мин — похоже, остановлен" if age >= 900 else None)) if c \
            else "ещё не было ни одного цикла"
        return {"ok": err is None, "last_cycle_age": age, "error": err, **brains}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def rotation(name: str) -> dict:
    try:
        db = _ro(DATA / "rotation" / f"{name}.sqlite")
        if db is None:
            return {"ok": False, "error": "портфель ещё не создан"}
        with db:
            cap = float((db.execute("SELECT v FROM meta WHERE k='initial_capital'").fetchone() or ["1000"])[0])
            d = db.execute("SELECT date, equity, processed_at FROM days ORDER BY day DESC LIMIT 1").fetchone()
            n = db.execute("SELECT COUNT(*) FROM days").fetchone()[0]
        if not d:
            return {"ok": True, "capital": cap, "equity": cap, "days": 0, "date": None}
        done = datetime.fromisoformat(d["processed_at"])
        age_h = (datetime.now(timezone.utc) - done).total_seconds() / 3600
        return {"ok": age_h < 36, "capital": cap, "equity": d["equity"], "days": n, "date": d["date"],
                "error": None if age_h < 36 else f"не обновлялся {age_h:.0f} ч"}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def real_trades() -> dict:
    """All closed real trades of the bot (live.sqlite, read-only), newest first; fills folded into the exit price."""
    db = _ro(LIVE_DB)
    if db is None:
        return {"trades": []}
    out = []
    try:
        for row in db.execute("SELECT body FROM trades ORDER BY id DESC"):
            t = json.loads(row[0])
            fills = t.pop("fills", None) or []
            ex = [f for f in fills if f.get("orderId") != t.get("entry_order_id")]
            qty = sum(float(f["qty"]) for f in ex)
            t["exit"] = sum(float(f["price"]) * float(f["qty"]) for f in ex) / qty if qty else None
            t["entry_values_r"] = scanner_trades._entry_values(t)
            for k in ("decision", "exit_decision"):
                t.pop(k, None)
            out.append(t)
    finally:
        db.close()
    return {"trades": out}


def restart_log(lines: int = 200, tail: int = 64 * 1024) -> list[str]:
    """Newest lines first; reads only the last `tail` bytes (the log only grows)."""
    p = CTRL / "restart.log"
    try:
        with p.open("rb") as f:
            f.seek(0, os.SEEK_END)
            start = max(0, f.tell() - tail)
            f.seek(start)
            data = f.read()
    except OSError:
        return []
    if start:
        data = data.partition(b"\n")[2]  # drop the cut first line
    return data.decode("utf-8", errors="replace").splitlines()[-lines:][::-1]


def summary() -> dict:
    return {"now": datetime.now().strftime("%d.%m %H:%M:%S"), "scanner": scanner(), "capitulation": capitulation(),
            "rotation": {n: rotation(n) for n in ("paper", "compact30")},
            "restart_log": restart_log(), "helper": (CTRL / "restart.log").exists()}


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows SO_REUSEADDR would let a second panel bind the same port


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        if self.headers.get("Origin") in SCANNER_ORIGINS and self.path.startswith(("/api/scanner-trades", "/api/real-trades")):
            self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])  # scanner page reads its stats
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _local(self) -> bool:
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self._local():
            return self._json({"error": "local only"}, 400)
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, (Path(__file__).with_name("panel.html")).read_bytes(), "text/html; charset=utf-8")
        if path == "/api/summary":
            return self._json(summary())
        if path == "/api/telegram/avatar.png":  # to save and set as the bot's photo in @BotFather
            return self._send(200, telegram_trades.avatar(), "image/png")
        if path == "/api/telegram":
            return self._json(telegram_trades.status())
        if path == "/api/sound":
            return self._json(sound_alerts.status())
        if path == "/api/real-trades":
            try:
                return self._json(real_trades())
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        if path == "/api/scanner-trades":
            q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
            try:
                num = lambda k, d, lo, hi: min(hi, max(lo, float(q.get(k, d))))
                return self._json(scanner_trades.report(
                    mode="scanner" if q.get("mode") == "scanner" else "sim",
                    deposit=num("deposit", 20, 1, 1e6), margin=num("margin", 20, 0.1, 1e6) if q.get("margin") else None,
                    leverage=num("leverage", 10, 1, 100), fee=num("fee", 0.055, 0, 1),
                    fee_maker=num("fee_maker", 0.02, 0, 1) if q.get("fee_maker") else None, mmr=num("mmr", 0.5, 0, 5),
                    since=num("since", 0, 0, 1e10), clean_only=q.get("clean") == "1"))
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        if path in REPORTS:
            f = REPORTS[path]
            if f.exists():  # + click-to-sort on every table of the report (display only)
                body, js = f.read_bytes(), b"<script>" + REPORT_SORT.read_bytes() + b"</script>"
                body = body.replace(b"</body>", js + b"</body>", 1) if b"</body>" in body else body + js
                return self._send(200, body, "text/html; charset=utf-8")
            return self._send(200, "<p style='font:16px sans-serif;padding:24px'>Отчёт ещё не создан.</p>".encode(),
                              "text/html; charset=utf-8")
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._local() or self.headers.get("Origin") not in (URL.rstrip("/"), f"http://localhost:{PORT}"):
            return self._json({"error": "same origin required"}, 403)
        if self.path.startswith("/api/telegram/"):
            return self._telegram(self.path.removeprefix("/api/telegram/"))
        if self.path.startswith("/api/sound/upload"):
            return self._sound_upload()
        if self.path.startswith("/api/sound/"):
            return self._sound(self.path.removeprefix("/api/sound/"))
        name = self.path.removeprefix("/api/restart/")
        if name not in RESTART:
            return self._json({"error": "unknown"}, 404)
        CTRL.mkdir(parents=True, exist_ok=True)
        (CTRL / RESTART[name]).write_text(datetime.now().isoformat(), encoding="utf-8")
        self._json({"ok": True, "message": "Запрос отправлен, перезапуск в течение ~15–30 секунд."})

    def _telegram(self, action: str) -> None:
        """Telegram settings from the Служебное tab. Errors go back as a message; nothing here touches trading."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if 0 < n < 10000 else {}
            if action == "save":
                return self._json(telegram_trades.save(body.get("token"), body.get("chat_id"), body.get("chat_title"),
                                                      bool(body.get("enabled")), bool(body.get("pct_only")),
                                                      bool(body.get("daily", True))))
            if action == "chats":
                return self._json({"chats": telegram_trades.find_chats(body.get("token"))})
            if action == "test":
                return self._json({"message": telegram_trades.send_test()})
            if action == "daily":
                return self._json({"message": telegram_trades.send_daily()})
            if action == "clean":
                return self._json({"message": telegram_trades.clean_group()})
            if action == "decorate":
                return self._json({"steps": telegram_trades.decorate()})
            if action == "forget":
                return self._json(telegram_trades.forget())
            return self._json({"error": "unknown"}, 404)
        except Exception as e:
            telegram_trades.log(f"panel {action}: {type(e).__name__}: {e}")
            return self._json({"error": str(e) or type(e).__name__}, 400)


    def _sound(self, action: str) -> None:
        """Sound settings from the Служебное tab: save, or play a sound now to try it."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if 0 < n < 10000 else {}
            if action == "save":
                return self._json(sound_alerts.save(body))
            if action == "test":
                sound_alerts.play(body.get("sound") if body.get("sound") in sound_alerts.sounds() else "bell",
                                  float(body.get("volume", 70)), int(body.get("repeat", 1)))
                return self._json({"ok": True})
            if action == "delete":
                return self._json(sound_alerts.delete(str(body.get("sound") or "")))
            return self._json({"error": "unknown"}, 404)
        except Exception as e:
            return self._json({"error": str(e) or type(e).__name__}, 400)

    def _sound_upload(self) -> None:
        """Own sound file: raw bytes in the body, file name in ?name=."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= sound_alerts.MAX_UPLOAD:
                raise ValueError("файл пустой или больше 5 МБ")
            name = dict(urllib.parse.parse_qsl(self.path.partition("?")[2])).get("name", "")
            return self._json(sound_alerts.upload(name, self.rfile.read(n)))
        except Exception as e:
            return self._json({"error": str(e) or type(e).__name__}, 400)


def running() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=1):
            return True
    except OSError:
        return False


def open_window() -> None:
    if not running():
        exe = Path(sys.executable)
        pyw = exe.with_name("pythonw.exe")
        flags = 0x00000008 | 0x08000000 if os.name == "nt" else 0  # DETACHED_PROCESS | CREATE_NO_WINDOW
        subprocess.Popen([str(pyw if pyw.exists() else exe), "-m", "backend.panel", "serve"], cwd=ROOT,
                         creationflags=flags, close_fds=True)
        for _ in range(30):
            if running():
                break
            time.sleep(0.3)
    edge = shutil.which("msedge") or next((p for p in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe") if Path(p).exists()), None)
    if edge:
        subprocess.Popen([edge, f"--app={URL}", "--window-size=1500,950"])
    else:
        webbrowser.open(URL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["open", "serve"], nargs="?", default="open")
    a = ap.parse_args()
    if a.cmd == "serve":
        server = Server(("127.0.0.1", PORT), Handler)  # binds first: a second panel fails here, before the sender starts
        telegram_trades.start()
        sound_alerts.start()
        server.serve_forever()
    else:
        open_window()


if __name__ == "__main__":
    main()
