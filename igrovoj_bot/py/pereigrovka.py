import time
# -*- coding: utf-8 -*-
"""Переигровка сделок экзамена игрового бота по тикам (Иван 02.12.2026 05:05 ПК, задание Управления).
Решения бота не меняются: переоценивается только ИСПОЛНЕНИЕ тех же действий.
  - тики: aggTrades Binance USDT-M (data.binance.vision, дневные zip) -> tiki\\<МОНЕТА>\\<день>.npz (t мс, p, m = покупатель-мейкер);
  - спред: секундная запись стакана book\\<МОНЕТА>\\<день>*.f32[.gz] (запись 200 байт: t, mid, bid_bps[10], ...ask_bps[10] с байта 96);
  - рыночный вход/выход: первая сделка НАШЕЙ стороны не раньше 1 с после начала минуты; столбец А = плюс половина спреда
    этой секунды (строже), столбец Б = без добавки; комиссия тейкера; модельное проскальзывание 0,025 % заменено живой ценой;
  - лимит: если через 1 с после начала минуты лучшая встречная цена уже за лимитом -> исполнение тейкером по ней;
    иначе исполнен, только если тик прошёл СТРОГО сквозь цену; не прошёл -> сделки не было («расходится»);
  - ликвидация: по тикам от момента входа, с точным временем;
  - фандинг: из history\\funding (в прогоне z0 был 0: файлы кончались 31.10, ноябрь дописан 02.12).
Запуск: python pereigrovka.py --vyhod <папка прогона> [--sledit] [--plecho 10]
Пишет в папку прогона: tiki_sdelki.csv (каждая сделка: минутки против тиков, разница, причина), tiki_dni.csv (сводка дня).
"""
import argparse, os, sys, io, time, gzip, glob, zipfile, hashlib, csv, datetime as dt, urllib.request, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
UTC = dt.timezone.utc
TAKER, MAKER, MARZHA = 0.001, 0.0005, 50.0


def sek(s):  # "2026-11-11 05:36" -> секунды UTC
    return int(dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=UTC).timestamp())


def den_s(t):
    return dt.datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d")


def log(*a):
    print(dt.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


# ---------- тики ----------
def skachat(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 + 3 * k)
        except Exception:
            time.sleep(2 + 3 * k)
    raise RuntimeError("не скачалось: " + url)


def tiki_fajl(root, sym, den):
    return os.path.join(root, sym, den + ".npz")


def kachat_tiki(root, sym, den):
    """True = есть файл, False = Binance не опубликовал день."""
    f = tiki_fajl(root, sym, den)
    if os.path.exists(f):
        return True
    if os.path.exists(f + ".net"):
        if time.time() - os.path.getmtime(f + ".net") < 3 * 3600:
            return False
    os.makedirs(os.path.dirname(f), exist_ok=True)
    url = "%s/%s/%s-aggTrades-%s.zip" % (BASE, sym, sym, den)
    b = skachat(url)
    if b is None:
        open(f + ".net", "w").write("404")
        return False
    cs = skachat(url + ".CHECKSUM")
    if cs is not None and hashlib.sha256(b).hexdigest() != cs.decode().split()[0]:
        raise RuntimeError("контрольная сумма не сошлась: " + url)
    zf = zipfile.ZipFile(io.BytesIO(b))
    raw = zf.read(zf.namelist()[0])
    import pyarrow as pa, pyarrow.csv as pacsv
    cols = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
    has_hdr = raw[:12] == b"agg_trade_id"
    tb = pacsv.read_csv(io.BytesIO(raw), read_options=pacsv.ReadOptions(column_names=None if has_hdr else cols, use_threads=False),
                        convert_options=pacsv.ConvertOptions(column_types={"price": pa.float64(), "transact_time": pa.int64(), "is_buyer_maker": pa.bool_()},
                                                             include_columns=["price", "transact_time", "is_buyer_maker"]))
    t = tb.column("transact_time").to_numpy().astype(np.int64)
    if len(t) and t.max() > 1e14:
        t //= 1000  # микросекунды
    p = tb.column("price").to_numpy().astype(np.float64)
    m = tb.column("is_buyer_maker").to_numpy(zero_copy_only=False).astype(bool)
    o = np.argsort(t, kind="stable")
    np.savez_compressed(f + ".tmp.npz", t=t[o], p=p[o], m=m[o])
    os.replace(f + ".tmp.npz", f)
    return True


class Tiki:
    def __init__(self, root):
        self.root, self.k = root, {}

    def den(self, sym, den):
        key = (sym, den)
        if key not in self.k:
            f = tiki_fajl(self.root, sym, den)
            if os.path.exists(f):
                z = np.load(f)
                self.k[key] = (z["t"], z["p"], z["m"])
            else:
                self.k[key] = None
        return self.k[key]

    def okno(self, sym, t0_ms, t1_ms):
        """тики [t0, t1) (может пересекать полночь)"""
        ch = []
        d = (t0_ms // 86400000) * 86400
        while d * 1000 < t1_ms:
            x = self.den(sym, den_s(d))
            if x is None:
                return None
            t, p, m = x
            a, b = np.searchsorted(t, t0_ms, "left"), np.searchsorted(t, t1_ms, "left")
            ch.append((t[a:b], p[a:b], m[a:b]))
            d += 86400
        if len(ch) == 1:
            return ch[0]
        return tuple(np.concatenate([c[i] for c in ch]) for i in range(3))


# ---------- стакан: лучшие цены по секундам ----------
class Kniga:
    def __init__(self, root):
        self.root, self.k = root, {}

    def den(self, sym, den):
        key = (sym, den)
        if key not in self.k:
            fl = sorted(p for p in glob.glob(os.path.join(self.root, sym, den + "*")) if ".f32" in os.path.basename(p))
            ch = []
            for p in fl:
                try:
                    b = gzip.open(p, "rb").read() if p.endswith(".gz") else open(p, "rb").read()
                except Exception:
                    continue
                n = len(b) // 200
                a = np.frombuffer(b[: n * 200], dtype=np.dtype([("t", "<f8"), ("mid", "<f8"), ("lv", "<f4", 40), ("x", "V24")]))
                ch.append((a["t"].copy(), a["mid"].copy(), a["lv"][:, 0].astype(np.float64), a["lv"][:, 20].astype(np.float64)))
            if ch:
                t, mid, bb, ab = (np.concatenate([c[i] for c in ch]) for i in range(4))
                ok = (t > 1.7e9) & (t < 2e9) & np.isfinite(mid) & (mid > 0) & np.isfinite(bb) & np.isfinite(ab) & (bb <= 0) & (ab >= 0)
                t, mid, bb, ab = t[ok], mid[ok], bb[ok], ab[ok]
                o = np.argsort(t, kind="stable")
                t, bid, ask = t[o], (mid * (1 + bb / 1e4))[o], (mid * (1 + ab / 1e4))[o]
                hs = (ask - bid) / (ask + bid)
                self.k[key] = (t, bid, ask, float(np.median(hs)) if len(hs) else 0.0)
            else:
                self.k[key] = None
            if len(self.k) > 6:
                self.k.pop(next(iter(self.k)))
        return self.k[key]

    def v_sekundu(self, sym, t_s):
        """(bid, ask, половина спреда долей, источник) на момент t_s (последняя запись не старше 5 с)"""
        x = self.den(sym, den_s(int(t_s)))
        if x is None or len(x[0]) == 0:
            return None, None, None, "нет стакана"
        t, bid, ask, med = x
        i = np.searchsorted(t, t_s + 0.999, "right") - 1
        if i >= 0 and t_s - t[i] <= 5.0:
            return bid[i], ask[i], (ask[i] - bid[i]) / (ask[i] + bid[i]), "стакан"
        return None, None, med, "медиана дня"


# ---------- фандинг ----------
class Funding:
    def __init__(self, root):
        self.root, self.k = root, {}

    def summa(self, sym, t_vhod, t_vyhod):
        """сумма ставок в минутах [t_vhod, t_vyhod) — как в игре: начисляется, если позиция открыта после шага этой минуты"""
        if sym not in self.k:
            f = os.path.join(self.root, sym + ".csv")
            v = []
            if os.path.exists(f):
                for ln in open(f).read().splitlines()[1:]:
                    p = ln.split(",")
                    try:
                        v.append((int(p[0]) // 1000 // 60 * 60, float(p[1])))
                    except Exception:
                        pass
            self.k[sym] = v
        return sum(r for t, r in self.k[sym] if t_vhod <= t < t_vyhod)


# ---------- переигровка одной сделки ----------
def pervyj(t, p, m, a_ms, b_ms, agressor_pokupatel=None):
    """первая сделка в [a, b); agressor_pokupatel True = рыночная покупка (m == False)"""
    a, b = np.searchsorted(t, a_ms, "left"), np.searchsorted(t, b_ms, "left")
    if agressor_pokupatel is not None:
        idx = np.nonzero(m[a:b] != agressor_pokupatel)[0]
        if len(idx):
            return t[a + idx[0]], p[a + idx[0]], True
    if b > a:
        return t[a], p[a], False
    return None, None, False


def skvoz(t, p, a_ms, b_ms, st, cena):
    """первый тик в [a, b), прошедший строго сквозь лимит: покупка (st=+1) — цена ниже лимита, продажа — выше"""
    a, b = np.searchsorted(t, a_ms, "left"), np.searchsorted(t, b_ms, "left")
    idx = np.nonzero((p[a:b] - cena) * st < 0)[0]
    return (t[a + idx[0]] if len(idx) else None)


def sdelka(r, tk, kn, fu, plecho):
    """r = строка sdelki.csv. Возвращает словарь с тиковой оценкой."""
    sym, st = r["moneta"], int(r["storona"])
    tv, tx = sek(r["t_vhod"]), sek(r["t_vyhod"])
    cv, cx, lim, poz = float(r["cena_vhod"]), float(r["cena_vyhod"]), r["vhod_limit"] == "1", float(r["poziciya"])
    pr = r["prichina"]
    porog = 1.0 / plecho - 0.005
    out = dict(vhod_tik_a="", vhod_tik_b="", vyhod_tik_a="", vyhod_tik_b="", t_vhod_tik="", t_vyhod_tik="", chistyj_tik_a="", chistyj_tik_b="",
               raznica_a="", funding_tik="", polspreda_vhod_bp="", polspreda_vyhod_bp="", status="", prichina_rash="")
    w = tk.okno(sym, tv * 1000, (tx + 60) * 1000)
    if w is None:
        out["status"] = "нет тиков"
        return out
    t, p, m = w
    prich = []
    # --- вход ---
    te = tv * 1000 + 1000
    bid, ask, hs, ist = kn.v_sekundu(sym, tv + 1)
    hs = hs or 0.0
    out["polspreda_vhod_bp"] = "%.3f" % (hs * 1e4)
    kom_v = TAKER
    if not lim:
        tt, pp, nasha = pervyj(t, p, m, te, te + 59000, st > 0)
        if pp is None:
            out["status"] = "нет тиков"; return out
        pa_, pb_ = pp * (1 + st * hs), pp
        t_in = tt
        prich.append("вход по рынку: живая цена вместо открытия минуты + 0,025 %")
    else:
        vstrech = ask if st > 0 else bid
        if vstrech is not None and (vstrech - cv) * st < 0:
            pa_ = pb_ = vstrech; t_in = te
            prich.append("лимит входа уже за рынком через 1 с: тейкер")
        else:
            tt = skvoz(t, p, te, (tv + 60) * 1000, st, cv)
            if tt is None:
                out["status"] = "расходится"; out["prichina_rash"] = "лимит входа на тиках не исполнился (после 1-й секунды цена не прошла сквозь): сделки не было"
                out["chistyj_tik_a"] = out["chistyj_tik_b"] = "0.0000"; out["raznica_a"] = "%.4f" % (0.0 - float(r["chistyj"]))
                return out
            pa_ = pb_ = cv; t_in = tt; kom_v = MAKER
    # --- выход ---
    status = "совпадает"
    liq_cena = lambda pin: pin * (1 - st * porog)

    def likv(pin, a_ms, b_ms):
        a, b = np.searchsorted(t, a_ms, "right"), np.searchsorted(t, b_ms, "left")
        idx = np.nonzero((p[a:b] - liq_cena(pin)) * st <= 0)[0]
        return t[a + idx[0]] if len(idx) else None

    def konec_minuty(tmin):  # закрытие по рынку в конце минуты (для «расходится»)
        a, b = np.searchsorted(t, tmin * 1000, "left"), np.searchsorted(t, (tmin + 60) * 1000, "left")
        b_, a_, h2, _ = kn.v_sekundu(sym, tmin + 59)
        pl = p[b - 1] if b > a else cx
        return pl * (1 - st * (h2 or 0.0)), pl

    kom_x, t_out, likvid = TAKER, None, False
    if pr == "Bot":
        tb_ = tx * 1000 + 1000
        b2, a2, hs2, _ = kn.v_sekundu(sym, tx + 1)
        hs2 = hs2 or 0.0
        out["polspreda_vyhod_bp"] = "%.3f" % (hs2 * 1e4)
        tt, pp, _n = pervyj(t, p, m, tb_, tb_ + 59000, st < 0)
        if pp is None:
            out["status"] = "нет тиков"; return out
        xa, xb, t_out = pp * (1 - st * hs2), pp, tt
    elif pr == "Limit":
        tb_ = max(tx * 1000 + 1000, t_in + 1)
        b2, a2, hs2, _ = kn.v_sekundu(sym, tx + 1)
        vstrech = b2 if st > 0 else a2  # продаём лонг в бид, откупаем шорт в аск
        if vstrech is not None and (vstrech - cx) * (-st) < 0 and tb_ == tx * 1000 + 1000:
            xa = xb = vstrech; t_out = tb_
            prich.append("лимит выхода уже за рынком через 1 с: тейкер")
        else:
            tt = skvoz(t, p, tb_, (tx + 60) * 1000, -st, cx)
            if tt is None:
                xa, xb = konec_minuty(tx); t_out = (tx + 60) * 1000 - 1
                status = "расходится"; prich.append("лимит выхода на тиках не исполнился: закрыто по рынку в конце минуты, дальше игра расходится")
            else:
                xa = xb = cx; t_out = tt; kom_x = MAKER
    elif pr == "Likvidaciya":
        xa = xb = None; t_out = (tx + 60) * 1000
    else:  # KonecIgry, Smert: цена модели
        xa = xb = cx; t_out = (tx + 60) * 1000 - 1
        kom_x = TAKER if pr == "KonecIgry" else 0.0
    # --- ликвидация по тикам от входа до выхода ---
    rez = {}
    for imya, pin, pout in (("a", pa_, xa), ("b", pb_, xb)):
        tl = likv(pin, t_in, t_out if pr != "Likvidaciya" else (tx + 60) * 1000)
        if tl is not None:
            val, kom = -MARZHA, poz * kom_v
            if imya == "a":
                likvid = True; out["t_vyhod_tik"] = dt.datetime.fromtimestamp(tl / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S")
                if pr != "Likvidaciya":
                    status = "расходится"; prich.append("по тикам ликвидация раньше выхода бота")
            pout_ = liq_cena(pin)
        else:
            if pout is None:  # модель ликвидировала, тики нет
                pa2, pb2 = konec_minuty(tx)
                pout = pa2 if imya == "a" else pb2
                if imya == "a":
                    status = "расходится"; prich.append("ликвидации по тикам нет (в минутках задел экстремум до входа): закрыто по рынку в конце минуты")
            val = st * poz * (pout / pin - 1)
            kom = poz * kom_v + poz * pout / pin * kom_x
            pout_ = pout
        rez[imya] = (pin, pout_, val, kom)
    # в игре фандинг минуты выхода начисляется только если позиция дожила до конца шага (конец игры, смерть)
    f_sum = fu.summa(sym, tv, tx + (60 if pr in ("KonecIgry", "Smert") else 0))
    fund = -st * poz * f_sum
    shtraf = float(r["shtraf"])
    ca = rez["a"][2] - rez["a"][3] + fund - shtraf
    cb = rez["b"][2] - rez["b"][3] + fund - shtraf
    out.update(vhod_tik_a="%.8g" % rez["a"][0], vhod_tik_b="%.8g" % rez["b"][0], vyhod_tik_a="%.8g" % rez["a"][1], vyhod_tik_b="%.8g" % rez["b"][1],
               t_vhod_tik=dt.datetime.fromtimestamp(t_in / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S"),
               chistyj_tik_a="%.4f" % ca, chistyj_tik_b="%.4f" % cb, raznica_a="%.4f" % (ca - float(r["chistyj"])), funding_tik="%.4f" % fund,
               status=status, prichina_rash="; ".join(prich))
    if not out["t_vyhod_tik"] and t_out is not None:
        out["t_vyhod_tik"] = dt.datetime.fromtimestamp(t_out / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S")
    return out


DOP = ["vhod_tik_a", "vhod_tik_b", "vyhod_tik_a", "vyhod_tik_b", "t_vhod_tik", "t_vyhod_tik", "polspreda_vhod_bp", "polspreda_vyhod_bp",
       "funding_tik", "chistyj_tik_a", "chistyj_tik_b", "raznica_a", "status", "prichina_rash"]


def den_gotov(vyhod, den, monety):
    """сделки дня (обе игры) и строки dni.csv; None, если день ещё не дописан"""
    f_dni = os.path.join(vyhod, "dni.csv")
    vse = list(csv.DictReader(open(f_dni, encoding="utf-8")))
    dni = [r for r in vse if r["den"] == den]
    if len(dni) < 2 * len(monety):
        return None
    # режимов бывает больше двух (sluch_knopki, kuski240): день готов, когда начат следующий день или файл не меняется 3 минуты
    if not any(r["den"] > den for r in vse) and time.time() - os.path.getmtime(f_dni) < 180:
        return None
    sd = [r for r in csv.DictReader(open(os.path.join(vyhod, "sdelki.csv"), encoding="utf-8")) if r["den"] == den]
    return dni, sd


def obrabotat(a, den, monety, tk, kn, fu):
    g = den_gotov(a.vyhod, den, monety)
    if g is None:
        return False
    dni, sd = g
    nuzhny = sorted(set((r["moneta"], den_s(d)) for r in sd for d in range(sek(r["t_vhod"]) // 86400 * 86400, sek(r["t_vyhod"]) + 60, 86400)))
    net = []
    with ThreadPoolExecutor(a.potokov) as ex:
        for (sym, d), ok in zip(nuzhny, ex.map(lambda x: kachat_tiki(a.tiki, *x), nuzhny)):
            if not ok:
                net.append(sym + " " + d)
    if net:
        log("день", den, ": Binance ещё не опубликовал тики:", len(net), "файлов, например", net[:3])
    f_sd = os.path.join(a.vyhod, "tiki_sdelki.csv")
    novyj = not os.path.exists(f_sd)
    polya = list(sd[0].keys()) + DOP if sd else None
    svod = {}
    with open(f_sd, "a", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=polya) if polya else None
        if wr and novyj:
            wr.writeheader()
        for r in sd:
            try:
                o = sdelka(r, tk, kn, fu, a.plecho)
            except Exception as e:
                o = dict((k, "") for k in DOP); o["status"] = "ошибка"; o["prichina_rash"] = repr(e)[:200]
            r2 = dict(r); r2.update(o); wr.writerow(r2)
            s = svod.setdefault(r["rezhim"], dict(n=0, min_=0.0, a=0.0, b=0.0, nt=0, rash=0, net=0, osh=0, fund=0.0))
            s["n"] += 1
            if o["status"] in ("нет тиков", "ошибка"):
                s["net" if o["status"] == "нет тиков" else "osh"] += 1
                continue
            s["nt"] += 1; s["min_"] += float(r["chistyj"]); s["a"] += float(o["chistyj_tik_a"]); s["b"] += float(o["chistyj_tik_b"])
            s["fund"] += float(o["funding_tik"] or 0)
            if o["status"] == "расходится":
                s["rash"] += 1
    f_dn = os.path.join(a.vyhod, "tiki_dni.csv")
    novyj = not os.path.exists(f_dn)
    with open(f_dn, "a", encoding="utf-8", newline="") as f:
        if novyj:
            f.write("den,rezhim,monet,itog_minutki_na_monetu,itog_tiki_a_na_monetu,itog_tiki_b_na_monetu,sdelok,pereocenено,rashoditsya,net_tikov,oshibok,"
                    "summa_sdelok_minutki,summa_sdelok_tiki_a,summa_sdelok_tiki_b,funding_tiki\n".replace("pereocenено", "pereoceneno"))
        for rezhim in sorted(set(r["rezhim"] for r in dni)):
            dd = [r for r in dni if r["rezhim"] == rezhim]
            k = len(dd)
            itog = sum(float(r["itog"]) for r in dd) / k
            s = svod.get(rezhim, dict(n=0, min_=0.0, a=0.0, b=0.0, nt=0, rash=0, net=0, osh=0, fund=0.0))
            f.write("%s,%s,%d,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f\n" % (den, rezhim, k, itog, itog + (s["a"] - s["min_"]) / k, itog + (s["b"] - s["min_"]) / k,
                    s["n"], s["nt"], s["rash"], s["net"], s["osh"], s["min_"], s["a"], s["b"], s["fund"]))
            log("день %s %s: минутки %+.2f $/монету, тики А %+.2f, тики Б %+.2f; сделок %d, расходится %d, нет тиков %d, ошибок %d" % (
                den, rezhim, itog, itog + (s["a"] - s["min_"]) / k, itog + (s["b"] - s["min_"]) / k, s["n"], s["rash"], s["net"], s["osh"]))
    tk.k.clear()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vyhod", required=True)
    ap.add_argument("--koren", default=r"E:\VivaBook")
    ap.add_argument("--tiki", default=r"E:\VivaBook\research\igrovoj_bot\tiki")
    ap.add_argument("--monety", default=r"E:\VivaBook\research\igrovoj_bot\log\spisok_igry.txt")
    ap.add_argument("--plecho", type=float, default=10.0)
    ap.add_argument("--potokov", type=int, default=4)
    ap.add_argument("--sledit", action="store_true")
    ap.add_argument("--dni", default="2026-11-11:2026-12-01")
    a = ap.parse_args()
    monety = [x.strip() for x in open(a.monety) if x.strip()]
    d0, d1 = [dt.datetime.strptime(x, "%Y-%m-%d").replace(tzinfo=UTC) for x in a.dni.split(":")]
    dni = [(d0 + dt.timedelta(days=i)).strftime("%Y-%m-%d") for i in range((d1 - d0).days + 1)]
    tk, kn, fu = Tiki(a.tiki), Kniga(os.path.join(a.koren, "book")), Funding(os.path.join(a.koren, "history", "funding"))
    f_dn = os.path.join(a.vyhod, "tiki_dni.csv")
    while True:
        gotovo = set()
        if os.path.exists(f_dn):
            gotovo = set(r["den"] for r in csv.DictReader(open(f_dn, encoding="utf-8")))
        ostalos = [d for d in dni if d not in gotovo]
        sdelano = False
        for d in ostalos:
            if not os.path.exists(os.path.join(a.vyhod, "dni.csv")):
                break
            if obrabotat(a, d, monety, tk, kn, fu):
                sdelano = True
            else:
                break
        if not ostalos:
            log("все дни переиграны"); break
        if not a.sledit:
            break
        if not sdelano:
            time.sleep(60)


if __name__ == "__main__":
    main()
