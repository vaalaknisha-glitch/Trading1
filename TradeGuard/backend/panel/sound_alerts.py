"""Sound on the PC when a trade opens or closes (Binance itself gives no sound on the bot's entries).

Runs inside the panel process as one background thread and plays through the Windows speakers (winsound), so it works
even when the panel window is minimized or closed and needs no click in a browser. It only READS the bots' databases
(SQLite read-only), never talks to the trading code and can not change anything in trading.

What it watches (new rows only, by id):
  real  entry  data/multi_market/live.sqlite   events kind REAL_ENTRY (the entry order filled)
  real  close  data/multi_market/live.sqlite   trades (closed real trade written)
  paper entry  data/multi_market/state.sqlite  events kind PAPER_OPEN
  paper close  data/multi_market/state.sqlite  trades

Where things live (outside git):
  data/sound/settings.json  on/off, volume, repeats, sound per event
  data/sound/state.json     last ids already handled (so a panel restart neither repeats old sounds nor loses new ones)
"""
from __future__ import annotations

from datetime import datetime
import io
import json
import math
from pathlib import Path
import queue
import sqlite3
import struct
import threading
import time
import wave

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "sound"
LIVE_DB = ROOT / "data" / "multi_market" / "live.sqlite"
PAPER_DB = ROOT / "data" / "multi_market" / "state.sqlite"
POLL_S = 3
STALE_S = 600  # after a long panel downtime old events are skipped silently instead of beeping for them now
RATE = 22050
SOUNDS = {"bell": "Колокольчик", "chime": "Дзинь-дзинь", "coin": "Монетка", "up": "Три ноты вверх",
          "down": "Три ноты вниз", "beeps": "Три писка", "alarm": "Тревога (громко)", "gong": "Гонг"}
EVENTS = {"real_entry": "Реальная сделка открыта", "real_exit": "Реальная сделка закрыта",
          "paper_entry": "Виртуальная сделка сканера открыта", "paper_exit": "Виртуальная сделка сканера закрыта"}
DEFAULTS = {"enabled": True, "volume": 70, "repeat": 2,
            "events": {"real_entry": {"on": True, "sound": "bell"}, "real_exit": {"on": True, "sound": "coin"},
                       "paper_entry": {"on": False, "sound": "chime"}, "paper_exit": {"on": False, "sound": "beeps"}}}
_lock = threading.RLock()
_play: queue.Queue = queue.Queue(maxsize=8)
_recent: list[dict] = []  # last signals, newest first, shown in the panel
_error: str | None = None


# ---------- sounds ----------

def _tone(freq: float, dur: float, decay: float = 4.0, partials=((1, 1.0),), attack: float = 0.005) -> list[float]:
    out = []
    for i in range(int(RATE * dur)):
        t = i / RATE
        env = min(1.0, t / attack) * math.exp(-decay * t)
        out.append(env * sum(a * math.sin(2 * math.pi * freq * k * t) for k, a in partials))
    return out


def _silence(dur: float) -> list[float]:
    return [0.0] * int(RATE * dur)


def _mix(*parts: tuple[float, list[float]]) -> list[float]:
    """(start seconds, samples) pieces laid over each other."""
    n = max(int(RATE * s) + len(x) for s, x in parts)
    out = [0.0] * n
    for s, x in parts:
        o = int(RATE * s)
        for i, v in enumerate(x):
            out[o + i] += v
    return out


BELL = ((1, 1.0), (2.76, 0.45), (5.4, 0.2))


def _samples(name: str) -> list[float]:
    if name == "bell":
        return _tone(880, 1.4, 3.0, BELL)
    if name == "chime":
        return _mix((0, _tone(1047, 1.0, 4.0, BELL)), (0.22, _tone(1319, 1.2, 3.5, BELL)))
    if name == "coin":
        return _tone(988, 0.09, 0) + _tone(1319, 0.6, 6.0, ((1, 1.0), (2, 0.2)))
    if name == "up":
        return _mix((0, _tone(523, 0.5, 6, BELL)), (0.15, _tone(659, 0.5, 6, BELL)), (0.3, _tone(784, 0.9, 4, BELL)))
    if name == "down":
        return _mix((0, _tone(784, 0.5, 6, BELL)), (0.15, _tone(659, 0.5, 6, BELL)), (0.3, _tone(523, 0.9, 4, BELL)))
    if name == "beeps":
        b = _tone(1000, 0.12, 0, ((1, 1.0), (3, 0.15)))
        return b + _silence(0.08) + b + _silence(0.08) + b
    if name == "alarm":
        sq = ((1, 1.0), (3, 0.33), (5, 0.2))
        return sum((_tone(f, 0.18, 0, sq) for _ in range(3) for f in (650, 980)), [])
    if name == "gong":
        return _tone(196, 2.5, 1.6, ((1, 1.0), (2.01, 0.5), (2.98, 0.3), (4.1, 0.15)))
    raise ValueError(f"нет такого звука: {name}")


def wav(name: str, volume: float, repeat: int = 1) -> bytes:
    x = _samples(name)
    peak = max(abs(v) for v in x) or 1.0
    gain = 0.9 * (max(0.0, min(100.0, volume)) / 100) ** 1.6 * 32767 / peak  # perceptual: 50 sounds about half as loud
    fade = int(RATE * 0.01)
    one = [x[i] * gain * min(1.0, (len(x) - i) / fade) for i in range(len(x))]  # no click at the end
    gap = [0.0] * int(RATE * 0.35)
    allx = (one + gap) * (max(1, min(3, repeat)) - 1) + one
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(struct.pack(f"<{len(allx)}h", *(int(v) for v in allx)))
    return buf.getvalue()


def _player() -> None:
    global _error
    while True:
        data = _play.get()
        try:
            import winsound
            winsound.PlaySound(data, winsound.SND_MEMORY)  # SND_MEMORY can not be async, hence this thread
            _error = None
        except ImportError:
            _error = "звук работает только на Windows"
        except Exception as e:
            _error = f"{type(e).__name__}: {e}"


def play(name: str, volume: float, repeat: int = 1) -> None:
    try:
        _play.put_nowait(wav(name, volume, repeat))
    except queue.Full:  # many events at once: the ones already queued are enough
        pass


# ---------- storage ----------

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


def settings() -> dict:
    s = _read("settings.json")
    out = {**DEFAULTS, **{k: s[k] for k in ("enabled", "volume", "repeat") if k in s}}
    out["events"] = {k: {**v, **(s.get("events") or {}).get(k, {})} for k, v in DEFAULTS["events"].items()}
    return out


def save(body: dict) -> dict:
    ev = body.get("events") or {}
    s = {"enabled": bool(body.get("enabled")), "volume": max(0, min(100, int(float(body.get("volume", 70))))),
         "repeat": max(1, min(3, int(body.get("repeat", 1)))),
         "events": {k: {"on": bool((ev.get(k) or {}).get("on")),
                        "sound": (ev.get(k) or {}).get("sound") if (ev.get(k) or {}).get("sound") in SOUNDS else d["sound"]}
                    for k, d in DEFAULTS["events"].items()}}
    with _lock:
        _write("settings.json", s)
    return status()


def status() -> dict:
    return {**settings(), "sounds": SOUNDS, "names": EVENTS, "recent": _recent[:10], "play_error": _error}


# ---------- watcher ----------

def _ro(path: Path) -> sqlite3.Connection | None:
    if not path.exists():
        return None
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def _new(path: Path, sql_max: str, sql_new: str, last: int | None) -> tuple[int | None, list[tuple]]:
    """(newest id, rows newer than `last`); the first time only remembers the newest id."""
    db = _ro(path)
    if db is None:
        return last, []
    try:
        if last is None:
            return db.execute(sql_max).fetchone()[0], []
        rows = db.execute(sql_new, (last,)).fetchall()
        return (rows[-1][0] if rows else last), rows
    finally:
        db.close()


SOURCES = {  # state key -> (db, newest id, new rows, event, time field in the body)
    "real_event": (LIVE_DB, "SELECT COALESCE(MAX(id),0) FROM events",
                   "SELECT id, kind, body FROM events WHERE id > ? ORDER BY id LIMIT 200", "real_entry", "opened"),
    "real_trade": (LIVE_DB, "SELECT COALESCE(MAX(id),0) FROM trades",
                   "SELECT id, 'TRADE', body FROM trades WHERE id > ? ORDER BY id LIMIT 50", "real_exit", "closed"),
    "paper_event": (PAPER_DB, "SELECT COALESCE(MAX(id),0) FROM events",
                    "SELECT id, kind, body FROM events WHERE id > ? ORDER BY id LIMIT 500", "paper_entry", "opened"),
    "paper_trade": (PAPER_DB, "SELECT COALESCE(MAX(id),0) FROM trades",
                    "SELECT id, 'TRADE', body FROM trades WHERE id > ? ORDER BY id LIMIT 50", "paper_exit", "closed"),
}
KINDS = {"real_entry": "REAL_ENTRY", "paper_entry": "PAPER_OPEN", "real_exit": "TRADE", "paper_exit": "TRADE"}


def _text(event: str, t: dict) -> str:
    side = {"LONG": "лонг", "SHORT": "шорт"}.get(t.get("side"), t.get("side") or "")
    txt = f"{EVENTS[event]}: {t.get('symbol', '?')} {side}".strip()
    if event.endswith("exit") and t.get("pnl") is not None:
        txt += f", {t['pnl']:+.2f} USDT"
    return txt


def tick() -> None:
    s, st = settings(), _read("state.json")
    changed = False
    for key, (path, sql_max, sql_new, event, tfield) in SOURCES.items():
        cfg = s["events"][event]
        if not (s["enabled"] and cfg["on"]):
            if key in st:  # switched off: forget the position, start from "now" when switched on again
                st.pop(key)
                changed = True
            continue
        last, rows = _new(path, sql_max, sql_new, st.get(key))
        if last != st.get(key):
            st[key] = last
            changed = True
        fired = False
        for _id, kind, body in rows:
            if kind != KINDS[event]:
                continue
            try:
                t = json.loads(body)
            except ValueError:
                t = {}
            if time.time() - float(t.get(tfield) or time.time()) > STALE_S:
                continue
            _recent.insert(0, {"at": datetime.now().strftime("%d.%m %H:%M:%S"), "text": _text(event, t)})
            del _recent[20:]
            if not fired:  # one sound per event type per check, even if several trades came at once
                play(cfg["sound"], s["volume"], s["repeat"])
                fired = True
    if changed:
        _write("state.json", st)


def _loop() -> None:
    global _error
    threading.Thread(target=_player, name="sound-player", daemon=True).start()
    while True:
        try:
            tick()
        except Exception as e:  # never let the thread die; the panel keeps working either way
            _error = f"{type(e).__name__}: {e}"
        time.sleep(POLL_S)


def start() -> None:
    threading.Thread(target=_loop, name="sound-alerts", daemon=True).start()
