"""Скачивание сделок кошельков Hyperliquid (24.10.2026, просьба Ивана: «чужие сделки — можно ли на них учиться?»).

Запускается на Windows кнопкой Fetch-Hyperliquid.bat (в песочнице Claude нет доступа к hyperliquid.xyz).
Только стандартная библиотека Python. Можно прерывать и запускать снова: готовые кошельки пропускаются.

1. Таблица лидеров (все кошельки с их PnL/объёмом) → raw/leaderboard.json.
2. Пул кошельков: 250 лучших по PnL за всё время + 100 случайных (чтобы отбор «лучших» делать честно,
   по первой половине их истории, а проверять на второй) — только с объёмом ≥ 1 млн USD и счётом ≥ 10 тыс.
3. По каждому: история счёта (portfolio) и до 10 000 последних сделок (fills2; больше API не отдаёт).
   Папка fills/ — первая версия 24.10 с ошибкой листания (только первые 2000 сделок), не используется.
"""
from __future__ import annotations

import csv
import gzip
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = 'https://api.hyperliquid.xyz/info'
LB = 'https://stats-data.hyperliquid.xyz/Mainnet/leaderboard'
OUT = Path(__file__).resolve().parent / 'raw'
TOP, RANDOM_N, MIN_VLM, MIN_ACC = 250, 100, 1e6, 1e4
FIELDS = ['time', 'coin', 'side', 'px', 'sz', 'dir', 'startPosition', 'closedPnl', 'fee', 'feeToken', 'crossed', 'oid', 'tid', 'hash']
PAUSE = 5.0


def post(body, tries=8):
    data = json.dumps(body).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(API, data=data, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            wait = 30 * (k + 1) if e.code == 429 else 10
            print(f'  ответ {e.code}, жду {wait} с', flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f'  сеть: {e}, жду 15 с', flush=True)
            time.sleep(15)
    raise RuntimeError('API не отвечает')


def leaderboard():
    p = OUT / 'leaderboard.json'
    if not p.exists():
        print('Скачиваю таблицу лидеров…', flush=True)
        with urllib.request.urlopen(LB, timeout=120) as r:
            p.write_bytes(r.read())
    return json.loads(p.read_text(encoding='utf8'))


def pick(lb):
    p = OUT / 'wallets.csv'
    if p.exists():
        return [r['address'] for r in csv.DictReader(p.open(encoding='utf8'))]
    rows = []
    for r in lb.get('leaderboardRows', []):
        w = dict(r.get('windowPerformances', []))
        at = w.get('allTime', {})
        try:
            pnl, vlm, acc = float(at.get('pnl', 0)), float(at.get('vlm', 0)), float(r.get('accountValue', 0))
        except (TypeError, ValueError):
            continue
        if vlm >= MIN_VLM and acc >= MIN_ACC:
            rows.append(dict(address=r['ethAddress'], pnl_all=pnl, vlm_all=vlm, account=acc,
                             pnl_month=float(w.get('month', {}).get('pnl', 0) or 0)))
    rows.sort(key=lambda x: -x['pnl_all'])
    top = rows[:TOP]
    rest = rows[TOP:]
    random.Random(24).shuffle(rest)
    for x in top:
        x['group'] = 'top'
    rnd = rest[:RANDOM_N]
    for x in rnd:
        x['group'] = 'random'
    sel = top + rnd
    with p.open('w', newline='', encoding='utf8') as f:
        wr = csv.DictWriter(f, fieldnames=list(sel[0]))
        wr.writeheader()
        wr.writerows(sel)
    print(f'Кошельков в таблице: {len(lb.get("leaderboardRows", []))}, подходят: {len(rows)}, беру {len(sel)}', flush=True)
    return [x['address'] for x in sel]


def pick_more(lb, n=500):
    """Доп. случайная выборка (24.10, вечер): без кошельков из wallets.csv — для честной проверки «повторяется ли успех»."""
    p = OUT / 'wallets_more.csv'
    if p.exists():
        return [r['address'] for r in csv.DictReader(p.open(encoding='utf8'))]
    have = {r['address'] for r in csv.DictReader((OUT / 'wallets.csv').open(encoding='utf8'))}
    rows = []
    for r in lb.get('leaderboardRows', []):
        at = dict(r.get('windowPerformances', [])).get('allTime', {})
        try:
            vlm, acc = float(at.get('vlm', 0)), float(r.get('accountValue', 0))
        except (TypeError, ValueError):
            continue
        if vlm >= MIN_VLM and acc >= MIN_ACC and r['ethAddress'] not in have:
            rows.append(dict(address=r['ethAddress'], pnl_all=float(at.get('pnl', 0) or 0), vlm_all=vlm, account=acc, group='random2'))
    rows.sort(key=lambda x: x['address'])
    random.Random(25).shuffle(rows)
    sel = rows[:n]
    with p.open('w', newline='', encoding='utf8') as f:
        wr = csv.DictWriter(f, fieldnames=list(sel[0]))
        wr.writeheader()
        wr.writerows(sel)
    print(f'Дополнительно беру {len(sel)} случайных кошельков из {len(rows)}', flush=True)
    return [x['address'] for x in sel]


def fills(addr):
    # API отдаёт не больше 2000 сделок за ответ, по возрастанию времени начиная со startTime,
    # и только из 10 000 последних — листаем вперёд от самой ранней доступной.
    out, start = {}, 0
    while True:
        batch = post({'type': 'userFillsByTime', 'user': addr, 'startTime': start, 'aggregateByTime': True})
        time.sleep(PAUSE)
        n0 = len(out)
        for f in batch or []:
            out[(f.get('tid'), f.get('oid'), f.get('time'))] = f
        if not batch or len(out) == n0 or len(batch) < 2000 or len(out) >= 10000:
            break
        start = max(f['time'] for f in batch)
    return sorted(out.values(), key=lambda f: f['time'])


def main():
    (OUT / 'fills2').mkdir(parents=True, exist_ok=True)
    (OUT / 'portfolio').mkdir(parents=True, exist_ok=True)
    more = 'more' in sys.argv[1:]
    wallets = pick_more(leaderboard()) if more else pick(leaderboard())
    t0 = time.time()
    for i, a in enumerate(wallets, 1):
        fp = OUT / 'fills2' / f'{a}.csv.gz'
        pp = OUT / 'portfolio' / f'{a}.json'
        if fp.exists() and (more or pp.exists()):
            continue
        if not more and not pp.exists():
            pp.write_text(json.dumps(post({'type': 'portfolio', 'user': a})), encoding='utf8')
            time.sleep(PAUSE)
        if not fp.exists():
            fl = fills(a)
            tmp = fp.with_suffix('.tmp')
            with gzip.open(tmp, 'wt', newline='', encoding='utf8') as f:
                wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
                wr.writeheader()
                wr.writerows(fl)
            tmp.replace(fp)
        print(f'{i}/{len(wallets)} {a[:10]}…  {(time.time() - t0) / 60:.0f} мин', flush=True)
    print('\nГОТОВО. Можно закрыть окно и написать Claude «скачалось».', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print('ОШИБКА:', e, file=sys.stderr)
        raise
