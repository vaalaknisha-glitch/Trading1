"""Sound on the PC when a trade opens or closes (Binance itself gives no sound on the bot's entries).

Runs inside the panel process as one background thread and plays through the Windows speakers (winsound), so it works
even when the panel window is minimized or closed and needs no click in a browser. It only READS the bots' databases
(SQLite read-only), never talks to the trading code and can not change anything in trading.

What it watches (new rows only, by id):
  real  entry  data/vivaly/real.sqlite    events kind REAL_ENTRY (the entry order filled)
  real  close  data/vivaly/real.sqlite    trades (closed real trade written)
  paper entry  data/vivaly/vivaly.sqlite  events kind OPEN (accounts A and B of the new AI)
  paper close  data/vivaly/vivaly.sqlite  trades
  forward      http://127.0.0.1:8800/api/forward  once a minute; one sound when the AI's forward check turns «в минусе»
(new AI bot since 26.10.2026; the old scanner's live.sqlite / state.sqlite are no longer watched)

Where things live (outside git):
  data/sound/settings.json  on/off, volume, repeats, sound per event
  data/sound/custom/        own sounds uploaded from the panel (.wav/.mp3; WAV plays via winsound, MP3 via Windows MCI)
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
import urllib.request
import wave

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "sound"
LIVE_DB = ROOT / "data" / "vivaly" / "real.sqlite"
PAPER_DB = ROOT / "data" / "vivaly" / "vivaly.sqlite"
POLL_S = 3
FORWARD_URL = "http://127.0.0.1:8800/api/forward"
FORWARD_EVERY_S = 60
STALE_S = 600  # after a long panel downtime old events are skipped silently instead of beeping for them now
RATE = 22050
SOUNDS = {"bell": "Колокольчик", "chime": "Дзинь-дзинь", "coin": "Монетка", "up": "Три ноты вверх",
          "down": "Три ноты вниз", "beeps": "Три писка", "alarm": "Тревога (громко)", "gong": "Гонг"}
EVENTS = {"real_entry": "Реальная сделка открыта", "real_exit": "Реальная сделка закрыта",
          "paper_entry": "Виртуальная сделка прежнего сканера открыта", "paper_exit": "Виртуальная сделка прежнего сканера закрыта",
          "forward_bad": "ИИ в минусе на новых часах (проверка вперёд)"}
DEFAULTS = {"enabled": True, "volume": 70, "repeat": 2,
            "events": {"real_entry": {"on": True, "sound": "bell"}, "real_exit": {"on": True, "sound": "coin"},
                       "paper_entry": {"on": False, "sound": "chime"}, "paper_exit": {"on": False, "sound": "beeps"},
                       "forward_bad": {"on": True, "sound": "alarm"}}}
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


def _wav_bytes(frames: bytes, channels: int, width: int, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


def _gain(volume: float) -> float:
    return (max(0.0, min(100.0, volume)) / 100) ** 1.6  # perceptual: 50 sounds about half as loud


def wav(name: str, volume: float, repeat: int = 1) -> bytes:
    """A built-in sound as WAV bytes."""
    x = _samples(name)
    peak = max(abs(v) for v in x) or 1.0
    gain = 0.9 * _gain(volume) * 32767 / peak
    fade = int(RATE * 0.01)
    one = [x[i] * gain * min(1.0, (len(x) - i) / fade) for i in range(len(x))]  # no click at the end
    gap = [0.0] * int(RATE * 0.35)
    allx = (one + gap) * (max(1, min(3, repeat)) - 1) + one
    return _wav_bytes(struct.pack(f"<{len(allx)}h", *(int(v) for v in allx)), 1, 2, RATE)


# ---------- own sounds (files the owner uploaded) ----------

CUSTOM = DIR / "custom"
MAX_UPLOAD = 5 * 1024 * 1024
MAX_PLAY_S = 10  # a long song is cut, so one signal can not block the next ones


def sounds() -> dict:
    """Built-in sounds + uploaded files ("file:<name>")."""
    own = {}
    if CUSTOM.is_dir():
        for f in sorted(CUSTOM.iterdir()):
            if f.suffix.lower() in (".wav", ".mp3"):
                own["file:" + f.name] = "Свой: " + f.stem
    return {**SOUNDS, **own}


def _custom(name: str) -> Path | None:
    if not name.startswith("file:"):
        return None
    f = CUSTOM / Path(name[5:]).name  # name only: no way out of the folder
    return f if f.is_file() else None


def upload(filename: str, data: bytes) -> dict:
    stem = "".join(c for c in Path(filename or "").stem if c.isalnum() or c in " -_.").strip(" .")[:40] or "звук"
    ext = Path(filename or "").suffix.lower()
    if ext not in (".wav", ".mp3"):
        raise ValueError("нужен файл .wav или .mp3")
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError("файл пустой или больше 5 МБ")
    if ext == ".wav" and not (data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        raise ValueError("это не WAV-файл")
    if ext == ".mp3" and not (data[:3] == b"ID3" or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0)):
        raise ValueError("это не MP3-файл")
    CUSTOM.mkdir(parents=True, exist_ok=True)
    tmp = CUSTOM / (stem + ext + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(CUSTOM / (stem + ext))
    return {**status(), "added": "file:" + stem + ext}


def delete(name: str) -> dict:
    f = _custom(name)
    if f is None:
        raise ValueError("такого своего звука нет")
    f.unlink()
    with _lock:  # events that used it go back to their default sound
        st = settings()
        for k, e in st["events"].items():
            if e["sound"] == name:
                e["sound"] = DEFAULTS["events"][k]["sound"]
        _write("settings.json", st)
    return status()


def _scaled_wav(f: Path, volume: float, repeat: int) -> bytes | None:
    """An uploaded WAV at the chosen volume, or None when it is not plain 8/16-bit PCM (then MCI plays it)."""
    try:
        with wave.open(str(f), "rb") as w:
            ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            frames = w.readframes(min(w.getnframes(), rate * MAX_PLAY_S))
    except (wave.Error, EOFError, OSError):
        return None
    g = _gain(volume)
    if width == 2:
        n = len(frames) // 2
        frames = struct.pack(f"<{n}h", *(int(v * g) for v in struct.unpack(f"<{n}h", frames[:n * 2])))
    elif width == 1:
        frames = bytes(int((b - 128) * g) + 128 for b in frames)
    else:
        return None
    gap = bytes(width * ch * int(rate * 0.35)) if width == 2 else bytes([128]) * (ch * int(rate * 0.35))
    reps = max(1, min(3, repeat))
    return _wav_bytes((frames + gap) * (reps - 1) + frames, ch, width, rate)


def _mci(f: Path, volume: float, repeat: int) -> None:
    """MP3 (or an unusual WAV) through the Windows media player API, with volume."""
    import ctypes
    winmm = ctypes.windll.winmm

    def cmd(c: str) -> None:
        err = winmm.mciSendStringW(c, None, 0, None)
        if err:
            buf = ctypes.create_unicode_buffer(256)
            winmm.mciGetErrorStringW(err, buf, 256)
            raise OSError(f"MCI: {buf.value or err}")

    alias = "vivalysnd"
    winmm.mciSendStringW(f"close {alias}", None, 0, None)  # in case an earlier play was cut off
    cmd(f'open "{f}" type mpegvideo alias {alias}')
    try:
        cmd(f"set {alias} time format milliseconds")
        cmd(f"setaudio {alias} volume to {int(_gain(volume) * 1000)}")
        for i in range(max(1, min(3, repeat))):
            if i:
                time.sleep(0.35)
            cmd(f"play {alias} from 0 to {MAX_PLAY_S * 1000} wait")
    finally:
        winmm.mciSendStringW(f"close {alias}", None, 0, None)


def _render_and_play(name: str, volume: float, repeat: int) -> None:
    import winsound
    f = _custom(name)
    if f is None:
        data = wav(name if name in SOUNDS else "bell", volume, repeat)  # a deleted own sound falls back to the bell
    else:
        data = _scaled_wav(f, volume, repeat) if f.suffix.lower() == ".wav" else None
        if data is None:
            return _mci(f, volume, repeat)
    winsound.PlaySound(data, winsound.SND_MEMORY)  # SND_MEMORY can not be async, hence the player thread


def _player() -> None:
    global _error
    while True:
        job = _play.get()
        try:
            _render_and_play(*job)
            _error = None
        except ImportError:
            _error = "звук работает только на Windows"
        except Exception as e:
            _error = f"{type(e).__name__}: {e}"


def play(name: str, volume: float, repeat: int = 1) -> None:
    try:
        _play.put_nowait((name, volume, repeat))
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
    ev, own = body.get("events") or {}, sounds()
    s = {"enabled": bool(body.get("enabled")), "volume": max(0, min(100, int(float(body.get("volume", 70))))),
         "repeat": max(1, min(3, int(body.get("repeat", 1)))),
         "events": {k: {"on": bool((ev.get(k) or {}).get("on")),
                        "sound": (ev.get(k) or {}).get("sound") if (ev.get(k) or {}).get("sound") in own else d["sound"]}
                    for k, d in DEFAULTS["events"].items()}}
    with _lock:
        _write("settings.json", s)
    return status()


def status() -> dict:
    return {**settings(), "sounds": sounds(), "names": EVENTS, "recent": _recent[:10], "play_error": _error}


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
    "v_real_event": (LIVE_DB, "SELECT COALESCE(MAX(id),0) FROM events",
                   "SELECT id, kind, body FROM events WHERE id > ? ORDER BY id LIMIT 200", "real_entry", "opened"),
    "v_real_trade": (LIVE_DB, "SELECT COALESCE(MAX(id),0) FROM trades",
                   "SELECT id, 'TRADE', body FROM trades WHERE id > ? ORDER BY id LIMIT 50", "real_exit", "closed"),
    "v_paper_event": (PAPER_DB, "SELECT COALESCE(MAX(id),0) FROM events",
                    "SELECT id, kind, body FROM events WHERE id > ? ORDER BY id LIMIT 500", "paper_entry", "opened"),
    "v_paper_trade": (PAPER_DB, "SELECT COALESCE(MAX(id),0) FROM trades",
                    "SELECT id, 'TRADE', body FROM trades WHERE id > ? ORDER BY id LIMIT 50", "paper_exit", "closed"),
}
KINDS = {"real_entry": "REAL_ENTRY", "paper_entry": "OPEN", "real_exit": "TRADE", "paper_exit": "TRADE"}


def _text(event: str, t: dict) -> str:
    side = {"LONG": "лонг", "SHORT": "шорт"}.get(t.get("side"), t.get("side") or "")
    txt = f"{EVENTS[event]}: {t.get('symbol', '?')} {side}".strip()
    if event.endswith("exit") and t.get("pnl") is not None:
        txt += f", {t['pnl']:+.2f} USDT"
    return txt


_forward_at = 0.0


def _forward(s: dict, st: dict) -> bool:
    """One sound when the new AI's forward check (vivaly/forward.py) turns to a warning; True if `st` changed."""
    global _forward_at
    if time.time() - _forward_at < FORWARD_EVERY_S:
        return False
    _forward_at = time.time()
    try:
        with urllib.request.urlopen(FORWARD_URL, timeout=5) as r:
            f = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return False  # the bot is down or restarting: the health check reports that
    alert = bool(f.get("alert"))
    if alert == bool(st.get("forward_alert")):
        return False
    st["forward_alert"] = alert
    cfg = s["events"]["forward_bad"]
    if alert and s["enabled"] and cfg["on"]:
        w = (f.get("windows") or {}).get("24") or {}
        _recent.insert(0, {"at": datetime.now().strftime("%d.%m %H:%M:%S"),
                           "text": f"{EVENTS['forward_bad']}: {w.get('mean')} % на сделку за сутки, {w.get('trades')} сделок"})
        del _recent[20:]
        play(cfg["sound"], s["volume"], s["repeat"])
    return True


def tick() -> None:
    s, st = settings(), _read("state.json")
    changed = _forward(s, st)
    for key, (path, sql_max, sql_new, event, tfield) in SOURCES.items():  # trades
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
