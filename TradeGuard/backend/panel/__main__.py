"""python -m backend.panel {open|serve}

One local page: summary, scanner (the new AI, PAPER), real trading, «Сильные ходы» (analytics, read only), service.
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
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
import webbrowser

from backend.panel import sound_alerts, telegram_trades

PORT = 8790
URL = f"http://127.0.0.1:{PORT}/"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CTRL = DATA / "control"
RESTART = {"vivaly": "vivaly.restart"}
BRAND_DIR = Path(__file__).with_name("brand")  # Vivaly T-Bot logo, style: docs/BRAND.md
BRAND = {"favicon.ico": "image/x-icon", "icon.svg": "image/svg+xml", "icon-512.png": "image/png"}
# «Сильные ходы» (owner 29.11): the page is silnyj_hod.html next to this file, its data is written every minute by
# scripts/silnyj_hod_live.py (a separate process on the PC; the panel only reads the file)
SH_DIR = Path(os.environ.get("VIVALY_SILNYJ_HOD") or r"E:\VivaBook\silnyj_hod")
SH_PAGE = Path(__file__).with_name("silnyj_hod.html")


def _age(ms: float | None) -> float | None:
    return None if not ms else round(time.time() - ms / 1000)


def health() -> dict:
    """Watchdog report (scripts/restart_helper.py writes it every 2 minutes)."""
    try:
        return json.loads((CTRL / "health.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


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
    # real trading lives in the new AI (port 8800, /api/real): the page reads it directly
    return {"now": datetime.now().strftime("%d.%m %H:%M:%S"),
            "health": health(), "telegram": telegram_trades.status(), "sound": sound_alerts.status(),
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
        if path == "/favicon.ico" or path.startswith("/brand/"):  # logo and window/taskbar icon
            name = "favicon.ico" if path == "/favicon.ico" else path.removeprefix("/brand/")
            if name in BRAND:
                return self._send(200, (BRAND_DIR / name).read_bytes(), BRAND[name])
        if path in ("/sh", "/sh/"):
            return self._send(200, SH_PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/sh/dannye.js":       # missing file -> the page says the script has not written data yet
            try:
                return self._send(200, (SH_DIR / "dannye.js").read_bytes(), "application/javascript; charset=utf-8")
            except OSError:
                return self._send(404, b"", "application/javascript; charset=utf-8")
        if path == "/api/summary":
            return self._json(summary())
        if path == "/api/telegram/avatar.png":  # to save and set as the bot's photo in @BotFather
            return self._send(200, telegram_trades.avatar(), "image/png")
        if path == "/api/telegram":
            return self._json(telegram_trades.status())
        if path == "/api/sound":
            return self._json(sound_alerts.status())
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
