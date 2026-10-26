import json
import math
import sqlite3

import pytest

from backend.panel import telegram_trades as tg

REAL_CALL = tg.call


def _trade(i, pnl=1.07, closed=1000.0):
    return {"symbol": "ALTUSDT", "side": "LONG", "qty": "7118", "entry": 0.013104, "opened": closed - 327, "closed": closed,
            "entry_order_id": 1, "reason": "LEARNED_EXIT", "pnl": pnl, "limits": {"leverage": 5},
            "fills": [{"orderId": 1, "price": "0.013104", "qty": "7118"}, {"orderId": 2, "price": "0.01326688", "qty": "7118"}]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(tg, "DIR", tmp_path / "telegram")
    monkeypatch.setattr(tg, "TOKEN_FILE", tmp_path / ".secrets" / "telegram_token.dpapi")
    monkeypatch.setattr(tg, "LIVE_DB", tmp_path / "live.sqlite")
    monkeypatch.setattr(tg, "_protect", lambda b: b[::-1])
    monkeypatch.setattr(tg, "_unprotect", lambda b: b[::-1])
    sent, calls = [], []

    def call(token, method, fields=None, photo=None, timeout=30):
        calls.append((token, method, fields))
        if method == "getMe":
            return {"username": "test_bot"}
        sent.append((method, fields))
        return {}

    monkeypatch.setattr(tg, "call", call)
    monkeypatch.setattr(tg, "candles", lambda *a: [(600.0 + 60 * k, 1.0, 1.1, 0.9, 1.05) for k in range(5)])
    db = sqlite3.connect(tmp_path / "live.sqlite")
    db.execute("CREATE TABLE trades(id INTEGER PRIMARY KEY AUTOINCREMENT,symbol TEXT,opened REAL,closed REAL,body TEXT)")
    db.commit()

    def add(t):
        db.execute("INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)", (t["symbol"], t["opened"], t["closed"], json.dumps(t)))
        db.commit()

    return {"sent": sent, "calls": calls, "add": add}


def test_caption_roe_and_pct_only():
    t = _trade(1)
    f = tg.facts(t)
    margin = 7118 * 0.013104 / 5
    assert math.isclose(f["roe"], 1.07 / margin * 100) and math.isclose(f["exit"], 0.01326688)
    full, pct = tg.caption(t, False), tg.caption(t, True)
    assert "USDT" in full and "Маржа" in full and "Выход ИИ" in full and "5x" in full
    assert "USDT" not in pct and "Маржа" not in pct and "+5,74 %" in pct  # 1.07 / 18.65


def test_enable_starts_from_now_and_sends_only_new_trades(env):
    env["add"](_trade(1))
    tg.save("123:abc", "-1001", "My group", True, False)
    assert tg.status()["token_saved"] and "123:abc" not in json.dumps(tg.status())
    tg.tick()
    assert env["sent"] == []  # old trade is not posted
    env["add"](_trade(2))
    tg.tick()
    assert [m for m, _ in env["sent"]] == ["sendPhoto"] and env["sent"][0][1]["chat_id"] == "-1001"
    tg.tick()
    assert len(env["sent"]) == 1 and tg.status()["sent"] == 1


def test_waits_for_final_pnl_then_retries_with_backoff(env, monkeypatch):
    tg.save("123:abc", "-1001", None, True, True)
    now = 10_000.0
    monkeypatch.setattr(tg.time, "time", lambda: now)
    env["add"](_trade(1, pnl=None, closed=now - 10))
    tg.tick()
    assert env["sent"] == []  # fees still being filled in
    now += tg.WAIT_PNL_S
    monkeypatch.setattr(tg, "send_trade", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    tg.tick()
    st = tg._read("state.json")
    assert st["attempts"] == {"1": 1} and "down" in tg.status()["last_error"]
    tg.tick()
    assert tg._read("state.json")["attempts"] == {"1": 1}  # waiting before the retry


def test_disabled_or_unconfigured_does_nothing(env):
    env["add"](_trade(1))
    with pytest.raises(ValueError):
        tg.save(None, None, None, True, False)
    tg.tick()
    assert env["sent"] == []


def test_picture_renders_png():
    t = _trade(1)
    rows = [(600.0 + 60 * k, 0.0131, 0.0133, 0.0130, 0.0132) for k in range(10)]
    png = tg.picture(t, rows, 60, True)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_window_picks_interval():
    assert tg.window(0, 600)[0] == "1m"
    assert tg.window(0, 6 * 3600)[0] == "1m"
    assert tg.window(0, 24 * 3600)[0] == "5m"


def test_decorate_keeps_going_and_pins_welcome_once(env, monkeypatch):
    tg.save("123:abc", "-1001", "My group", False, False)
    sent = []

    def call(token, method, fields=None, photo=None, timeout=30):
        sent.append(method)
        if method == "setChatPhoto":
            raise OSError("Telegram: not enough rights to change chat photo")
        return {"message_id": 77} if method == "sendMessage" else True

    monkeypatch.setattr(tg, "call", call)
    steps = tg.decorate()
    assert any(x.startswith("✗ фото группы") for x in steps) and steps[-1] == "✓ закреплённое приветствие"
    assert sent.count("sendMessage") == 1 and "pinChatMessage" in sent
    sent.clear()
    tg.decorate()
    assert "sendMessage" not in sent and "editMessageText" in sent  # second press edits, no duplicate post


def test_avatar_is_png():
    assert tg.avatar()[:4] == b"\x89PNG"



def test_call_follows_group_upgraded_to_supergroup(env, monkeypatch):
    tg.save(None, "-546", None, False, False)
    seen = []

    class R:
        def __init__(self, body):
            self.body = body

        def read(self):
            return json.dumps(self.body).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=30):
        chat = dict(tg.urllib.parse.parse_qsl(req.data.decode()))["chat_id"]
        seen.append(chat)
        if chat == "-546":
            return R({"ok": False, "description": "group chat was upgraded", "parameters": {"migrate_to_chat_id": -100777}})
        return R({"ok": True, "result": {"message_id": 1}})

    monkeypatch.setattr(tg.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(tg, "call", REAL_CALL)
    assert tg.call("t", "sendMessage", {"chat_id": "-546", "text": "x"}) == {"message_id": 1}
    assert seen == ["-546", "-100777"] and tg.status()["chat_id"] == "-100777"


def test_clean_group_keeps_welcome_and_reposts_last_trade(env, monkeypatch):
    env["add"](_trade(1))
    tg.save("123:abc", "-1001", None, False, False)
    tg._write("state.json", {"welcome_chat": "-1001", "welcome_id": 6})
    deleted, posted = [], []

    def call(token, method, fields=None, photo=None, timeout=30):
        if method == "sendMessage":
            return {"message_id": 250}
        if method == "deleteMessages":
            deleted.extend(json.loads(fields["message_ids"]))
        return True

    monkeypatch.setattr(tg, "call", call)
    monkeypatch.setattr(tg, "send_trade", lambda token, chat, t, pct, test=False: posted.append((chat, test)))
    msg = tg.clean_group()
    assert 6 not in deleted and set(deleted) == set(range(1, 251)) - {6}
    assert posted == [("-1001", False)] and "ALTUSDT" in msg


def test_clean_group_skips_messages_telegram_refuses(env, monkeypatch):
    tg.save("123:abc", "-1001", None, False, False)
    deleted = []

    def call(token, method, fields=None, photo=None, timeout=30):
        if method == "sendMessage":
            return {"message_id": 5}
        if method == "deleteMessages":
            raise OSError("Telegram: Bad Request: message can't be deleted")
        if method == "deleteMessage":
            if fields["message_id"] == 1:
                raise OSError("Telegram: Bad Request: message can't be deleted")
            deleted.append(fields["message_id"])
        return True

    monkeypatch.setattr(tg, "call", call)
    assert "очищена" in tg.clean_group()
    assert deleted == [2, 3, 4, 5]


def test_daily_summary_counts_msk_day_and_posts_once(env, monkeypatch):
    day = tg.datetime(2026, 10, 22, tzinfo=tg.MSK).timestamp()
    env["add"](_trade(1, pnl=1.07, closed=day + 3600))
    env["add"](_trade(2, pnl=-2.0, closed=day + 7200))
    env["add"](_trade(3, pnl=5.0, closed=day - 60))  # 21.10 23:59 MSK: not this day
    text = tg.daily_text("2026-10-22", False)
    assert "Итоги дня 22.10" in text and "Сделок: <b>2</b>" in text and "🟢 1 / 🔴 1" in text
    assert "-0,93 USDT" in text and "Лучшая: ALT +5,74 %" in text
    assert "USDT" not in tg.daily_text("2026-10-22", True)
    assert "Сделок не было" in tg.daily_text("2026-10-20", False)

    tg.save("123:abc", "-1001", None, True, False)
    now = day + 86400 + 60  # 23.10 00:01 MSK: the 22.10 summary is not due yet
    monkeypatch.setattr(tg.time, "time", lambda: now)
    st = tg._read("state.json")
    st["daily_done"] = "2026-10-21"
    tg._write("state.json", st)
    tg.tick()
    assert not [f for m, f in env["sent"] if m == "sendMessage"]
    now = day + 86400 + tg.DAILY_AFTER_S + 1
    tg.tick()
    tg.tick()
    daily = [f for m, f in env["sent"] if m == "sendMessage"]
    assert len(daily) == 1 and "Итоги дня 22.10" in daily[0]["text"]
    assert tg._read("state.json")["daily_done"] == "2026-10-22"


def test_new_ai_trade_and_switch_of_database(env):
    t = {"symbol": "ABCUSDT", "side": "SHORT", "qty": "2.0", "entry": 100.0, "opened": 500.0, "closed": 1000.0,
         "entry_order_id": 7, "reason": "AI_EXIT", "pnl": 1.5, "margin": 10, "leverage": 20, "exit": 99.0,
         "fills": [{"orderId": 7, "price": "100", "qty": "2.0"}, {"orderId": 8, "price": "99", "qty": "2.0"}]}
    f = tg.facts(t)
    assert f["lev"] == 20 and f["margin"] == 10 and math.isclose(f["roe"], 15) and math.isclose(f["move"], 1.0)
    assert "Выход ИИ" in tg.caption(t, False)
    env["add"](_trade(1))
    tg.save("123:abc", "-1001", None, True, False)
    st = tg._read("state.json")
    st.update(last_id=999, source="live")  # state left by the old scanner database
    tg._write("state.json", st)
    tg.tick()
    assert tg._read("state.json")["last_id"] == 1 and tg._read("state.json")["source"] == tg.SOURCE


def test_brand_files_exist():
    from backend.panel import __main__ as panel
    for name in panel.BRAND:
        assert (panel.BRAND_DIR / name).stat().st_size > 0
    assert (panel.BRAND_DIR / "vivaly-tbot.ico").read_bytes()[:4] == b"\x00\x00\x01\x00"


def test_forward_alert_posts_once_on_each_change(env, monkeypatch):
    """The AI's forward check: one message when it turns bad, one when it recovers, nothing while it stays the same."""
    tg.save("123:abc", "-1001", "My group", True, False)
    state = {"alert": False}
    monkeypatch.setattr(tg, "urlopen_forward", None, raising=False)

    class Fake:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.body).encode()

    def urlopen(url, timeout=5):
        assert url == tg.FORWARD_URL
        return Fake({"alert": state["alert"], "recipe": "d14",
                     "windows": {"24": {"mean": -0.21, "trades": 55, "long": 40, "short": 15}}})

    monkeypatch.setattr(tg.urllib.request, "urlopen", urlopen)
    tg.tick()                      # first run only remembers the newest trade id
    tg.tick()
    assert env["sent"] == []       # check is fine: nothing posted
    state["alert"] = True
    monkeypatch.setattr(tg, "FORWARD_EVERY_S", 0)
    tg.tick()
    assert [m for m, _ in env["sent"]] == ["sendMessage"] and "в минусе" in env["sent"][0][1]["text"]
    tg.tick()
    assert len(env["sent"]) == 1   # still bad: no second message
    state["alert"] = False
    tg.tick()
    assert len(env["sent"]) == 2 and "в норме" in env["sent"][1][1]["text"]


def test_forward_alert_silent_when_the_bot_does_not_answer(env, monkeypatch):
    tg.save("123:abc", "-1001", "My group", True, False)
    monkeypatch.setattr(tg, "FORWARD_EVERY_S", 0)

    def boom(url, timeout=5):
        raise OSError("connection refused")

    monkeypatch.setattr(tg.urllib.request, "urlopen", boom)
    tg.tick()
    tg.tick()
    assert env["sent"] == []


def test_sound_plays_once_when_the_forward_check_turns_bad(tmp_path, monkeypatch):
    from backend.panel import sound_alerts as sa
    monkeypatch.setattr(sa, "DIR", tmp_path / "sound")
    monkeypatch.setattr(sa, "LIVE_DB", tmp_path / "none1.sqlite")
    monkeypatch.setattr(sa, "PAPER_DB", tmp_path / "none2.sqlite")
    monkeypatch.setattr(sa, "FORWARD_EVERY_S", 0)
    played = []
    monkeypatch.setattr(sa, "play", lambda *a: played.append(a))
    state = {"alert": False}

    class Fake:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"alert": state["alert"], "windows": {"24": {"mean": -0.3, "trades": 44}}}).encode()

    monkeypatch.setattr(sa.urllib.request, "urlopen", lambda url, timeout=5: Fake())
    sa.tick()
    assert played == []
    state["alert"] = True
    sa.tick()
    assert len(played) == 1 and played[0][0] == "alarm"
    sa.tick()
    assert len(played) == 1                       # still bad: no second sound
    assert "ИИ в минусе" in sa.status()["recent"][0]["text"]
