"""Секундный стакан Bybit (data/flow_keep, 17–30.10.2026) вокруг сигналов правила «Контр-пробой» (владелец 1.11.2026).

Запуск на ПК: Analyze-Book-Seconds.bat (venv TradeGuard). Ничего не меняет, только читает данные и пишет отчёт сюда же:
  signals.csv   — сигналы правила за эти дни на монетах, которые писал поток Bybit, с признаками секунд до входа и итогом
  curves.csv    — средние кривые по секундам (−600…+3600 с) для сделок в плюс и в минус
  otchet.md     — таблица: какие признаки секунд до входа связаны с итогом сделки
  curves.png    — те же кривые картинкой (если есть matplotlib)

Что считается. Для каждого сигнала (взрывная минута закрылась за уровнем прошлых суток) момент входа = закрытие сигнальной
минуты. Из секундного стакана и сделок Bybit берутся окна до входа: последние 10 с, 60 с, 300 с, 1800 с. Признаки
«в нашу сторону» (знак сделки: лонг +1, шорт −1): перекос стакана ±0,5 % и ±1 % (bid − ask)/(bid + ask), доля покупок
по рынку, чистый поток в USDT к обороту получаса, изменение перекоса за последнюю минуту против 5 минут, глубина стакана
сейчас к получасу назад, спред, ход цены за последние 10 и 60 с, ликвидации за 60 и 300 с. Итог: net — итог сделки правила
(стоп 5 %, 60 мин, после комиссий, как в боте) и fwd60 — чистый ход цены Bybit за 60 мин после входа в сторону сделки.
Связь: корреляция Спирмена, средний итог у верхней и нижней половины по признаку. Сигналов мало (~90), поэтому
смотреть на знак и устойчивость, а не на точные цифры."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TG = ROOT / 'TradeGuard'
sys.path.insert(0, str(TG))
os.environ.setdefault('VIVALY_HOME', str(TG / 'data' / 'vivaly'))
HERE = Path(__file__).resolve().parent
FLOW = TG / 'data' / 'flow_keep'
FIRST, LAST = '2026-10-17', '2026-10-30'
PRE = 1800
POST = 3600
WINDOWS = (10, 60, 300, 1800)


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def signals():
    """Сигналы правила на минутных данных бота за FIRST…LAST на монетах списка (как в contra_check 1.11)."""
    from backend.vivaly.bars import BarStore
    from backend.vivaly.config import Settings, HOME
    from backend.vivaly import contra, universe
    st = BarStore(HOME / 'bars')
    s = Settings()
    syms = sorted(p.name for p in st.root.iterdir() if p.is_dir())
    start = int(time.mktime(time.strptime(FIRST, '%Y-%m-%d'))) - time.timezone
    end = int(time.mktime(time.strptime(LAST, '%Y-%m-%d'))) - time.timezone + 86400
    try:
        hist = universe.load()
        mem = universe.members(hist, start // 86400, end // 86400)
    except Exception as exc:          # без истории списка — все монеты
        log(f'список монет по дням недоступен ({exc}), беру все монеты')
        mem = None
    rows = contra.build_rows(st, syms, start, end, s, log=log, members=mem)
    log(f'сигналов правила {len(rows["t"])}, с итогом {int(np.isfinite(rows["net"]).sum())}')
    return rows


def flow_days():
    return sorted(p.name for p in FLOW.iterdir() if p.is_dir() and p.name[:4] == '2026')


def read_kind(day, kind, symbols):
    """Все файлы вида kind за день (целый parquet или части) по нужным монетам, одним polars DataFrame."""
    import polars as pl
    files = sorted(list((FLOW / day).glob(f'{kind}.parquet')) + list((FLOW / day).glob(f'{kind}.part-*.parquet')))
    if not files:
        return None
    frames = []
    for f in files:
        try:
            frames.append(pl.scan_parquet(f).filter(pl.col('symbol').is_in(list(symbols))).collect())
        except Exception as exc:
            log(f'{day}/{f.name}: {exc}')
    frames = [x for x in frames if x.height]
    if not frames:
        return None
    return pl.concat(frames, how='diagonal_relaxed').sort(['symbol', 'timestamp'])


def series(df, symbol, t0, t1, cols):
    """Секундные ряды монеты на [t0, t1] с заполнением пропусков последним значением: dict(col -> np.array len t1-t0+1)."""
    import polars as pl
    sub = df.filter((pl.col('symbol') == symbol) & (pl.col('timestamp') >= t0 * 1000) & (pl.col('timestamp') <= t1 * 1000))
    n = t1 - t0 + 1
    out = {c: np.full(n, np.nan) for c in cols}
    if not sub.height:
        return out, 0
    idx = ((sub['timestamp'].to_numpy() // 1000) - t0).astype(int)
    for c in cols:
        if c in sub.columns:
            v = sub[c].to_numpy().astype(float)
            out[c][idx] = v
    return out, sub.height


def ffill(a):
    a = a.copy()
    last = np.nan
    for i in range(len(a)):
        if np.isnan(a[i]):
            a[i] = last
        else:
            last = a[i]
    return a


def nanmean(a):
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def features(book, trades, liq, k, side):
    """Признаки по секундам до входа (индекс k = секунда входа в массивах), знак — в сторону сделки."""
    f = {}
    mid = ffill((book['best_bid'] + book['best_ask']) / 2)
    imb05, imb10 = ffill(book['imbalance_0_5']), ffill(book['imbalance_1_0'])
    bid05, ask05 = ffill(book['bid_usdt_0_5']), ffill(book['ask_usdt_0_5'])
    spread = ffill(book['spread_bp'])
    buy, sell = np.nan_to_num(trades['buy_usdt']), np.nan_to_num(trades['sell_usdt'])
    lq_long, lq_short = np.nan_to_num(liq['long_usdt']), np.nan_to_num(liq['short_usdt'])
    for w in WINDOWS:
        a, b = max(0, k - w), k
        f[f'imb05_{w}s'] = side * nanmean(imb05[a:b])
        f[f'imb10_{w}s'] = side * nanmean(imb10[a:b])
        tot = buy[a:b].sum() + sell[a:b].sum()
        f[f'flow_share_{w}s'] = side * ((buy[a:b].sum() - sell[a:b].sum()) / tot) if tot > 0 else np.nan
        f[f'liq_against_{w}s'] = (lq_short[a:b].sum() if side > 0 else lq_long[a:b].sum())   # ликвидации «наших» (лонги при лонге)
        f[f'liq_for_{w}s'] = (lq_long[a:b].sum() if side > 0 else lq_short[a:b].sum())
    half = buy[max(0, k - 1800):k].sum() + sell[max(0, k - 1800):k].sum()
    f['flow_net_60s_to_30m'] = side * (buy[k - 60:k].sum() - sell[k - 60:k].sum()) / half if half > 0 else np.nan
    f['imb05_change_60_vs_300'] = side * (nanmean(imb05[k - 60:k]) - nanmean(imb05[k - 300:k - 60]))
    depth_now = nanmean(bid05[k - 10:k] + ask05[k - 10:k])
    depth_then = nanmean(bid05[max(0, k - 1800):k - 1790] + ask05[max(0, k - 1800):k - 1790])
    f['depth_now_to_30m'] = depth_now / depth_then if depth_then and depth_then > 0 else np.nan
    f['depth_side_ratio_10s'] = side * np.log(nanmean(bid05[k - 10:k]) / nanmean(ask05[k - 10:k])) if nanmean(ask05[k - 10:k]) > 0 and nanmean(bid05[k - 10:k]) > 0 else np.nan
    f['spread_bp_10s'] = nanmean(spread[k - 10:k])
    f['spread_10s_to_30m'] = nanmean(spread[k - 10:k]) / nanmean(spread[max(0, k - 1800):k]) if nanmean(spread[max(0, k - 1800):k]) > 0 else np.nan
    for w in (10, 60):
        f[f'move_{w}s_pct'] = side * (mid[k] / mid[k - w] - 1) * 100 if mid[k - w] > 0 and np.isfinite(mid[k]) else np.nan
    f['move_300s_pct'] = side * (mid[k] / mid[k - 300] - 1) * 100 if mid[k - 300] > 0 and np.isfinite(mid[k]) else np.nan
    # итог по Bybit: чистый ход за 60 мин в сторону сделки (без комиссий)
    f['fwd60_pct'] = side * (mid[min(len(mid) - 1, k + 3600)] / mid[k] - 1) * 100 if mid[k] > 0 and np.isfinite(mid[min(len(mid) - 1, k + 3600)]) else np.nan
    f['fwd5_pct'] = side * (mid[min(len(mid) - 1, k + 300)] / mid[k] - 1) * 100 if mid[k] > 0 and np.isfinite(mid[min(len(mid) - 1, k + 300)]) else np.nan
    return f, mid, imb05, buy, sell


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return np.nan, int(ok.sum())
    from scipy.stats import spearmanr
    return float(spearmanr(x[ok], y[ok]).correlation), int(ok.sum())


def halves(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return np.nan, np.nan
    med = np.median(x[ok])
    hi, lo = y[ok][x[ok] > med], y[ok][x[ok] <= med]
    return (float(hi.mean()) if len(hi) else np.nan), (float(lo.mean()) if len(lo) else np.nan)


def main():
    t_start = time.time()
    rows = signals()
    days = flow_days()
    log(f'дней потока Bybit: {len(days)} ({days[0]}…{days[-1]})')
    # монеты потока
    bybit = set()
    for d in days:
        p = TG / 'data' / 'flow' / 'universe' / f'{d}.json'
        if p.exists():
            try:
                bybit |= set(json.loads(p.read_text(encoding='utf8')).get('symbols', []))
            except ValueError:
                pass
    sig_t, sig_s, sig_side, sig_net = rows['t'], rows['symbol'], rows['side'], rows['net']
    keep = [i for i in range(len(sig_t)) if (not bybit or sig_s[i] in bybit)]
    log(f'сигналов на монетах потока: {len(keep)} из {len(sig_t)} (монет потока {len(bybit) or "?"})')
    by_day = {}
    for i in keep:
        by_day.setdefault(time.strftime('%Y-%m-%d', time.gmtime(sig_t[i] + 60)), []).append(i)
    out, curves = [], dict(win=[], loss=[])
    book_cols = ['best_bid', 'best_ask', 'spread_bp', 'imbalance_0_5', 'imbalance_1_0', 'bid_usdt_0_5', 'ask_usdt_0_5']
    for day in sorted(by_day):
        if day not in days:
            continue
        ids = by_day[day]
        syms = sorted({sig_s[i] for i in ids})
        log(f'{day}: сигналов {len(ids)}, монет {len(syms)} — читаю стакан')
        book = read_kind(day, 'book_1s', syms)
        trades = read_kind(day, 'trades_1s', syms)
        liq = read_kind(day, 'liquidations', syms)
        if book is None:
            log(f'{day}: стакана нет')
            continue
        # предыдущий/следующий день для окон через полночь не берём: окно просто обрезается данными дня
        import polars as pl
        if liq is not None and liq.height:
            liq = liq.with_columns((pl.col('timestamp') // 1000 * 1000).alias('timestamp'))
            lq = liq.group_by(['symbol', 'timestamp']).agg([
                pl.when(pl.col('side').str.to_uppercase().str.contains('LONG') | pl.col('side').str.to_uppercase().str.contains('SELL')).then(pl.col('notional')).otherwise(0.0).sum().alias('long_usdt'),
                pl.when(pl.col('side').str.to_uppercase().str.contains('SHORT') | pl.col('side').str.to_uppercase().str.contains('BUY')).then(pl.col('notional')).otherwise(0.0).sum().alias('short_usdt')]).sort(['symbol', 'timestamp'])
        else:
            lq = None
        for i in ids:
            entry = int(sig_t[i]) + 60                     # вход на закрытии сигнальной минуты
            t0, t1 = entry - PRE, entry + POST
            b, nb = series(book, sig_s[i], t0, t1, book_cols)
            if nb < 600:
                log(f'  {sig_s[i]} {time.strftime("%H:%M", time.gmtime(entry))}: мало секунд стакана ({nb}), пропуск')
                continue
            tr, _ = series(trades, sig_s[i], t0, t1, ['buy_usdt', 'sell_usdt']) if trades is not None else ({'buy_usdt': np.full(t1 - t0 + 1, np.nan), 'sell_usdt': np.full(t1 - t0 + 1, np.nan)}, 0)
            lqs, _ = series(lq, sig_s[i], t0, t1, ['long_usdt', 'short_usdt']) if lq is not None else ({'long_usdt': np.full(t1 - t0 + 1, np.nan), 'short_usdt': np.full(t1 - t0 + 1, np.nan)}, 0)
            f, mid, imb, buy, sell = features(b, tr, lqs, PRE, float(sig_side[i]))
            f.update(symbol=sig_s[i], t_entry=entry, time_pc=time.strftime('%d.%m %H:%M', time.localtime(entry)),
                     side='LONG' if sig_side[i] > 0 else 'SHORT', net=float(sig_net[i]), seconds=nb)
            out.append(f)
            if np.isfinite(sig_net[i]) and np.isfinite(mid[PRE]) and mid[PRE] > 0:
                k0 = PRE - 600
                curve = dict(price=sig_side[i] * (mid[k0:] / mid[PRE] - 1) * 100, imb=sig_side[i] * imb[k0:],
                             flow=sig_side[i] * np.cumsum(buy[k0:] - sell[k0:]) / max(1.0, (buy[:PRE].sum() + sell[:PRE].sum())))
                curves['win' if sig_net[i] > 0 else 'loss'].append(curve)
    if not out:
        log('нет сигналов с данными стакана — отчёт не нужен')
        return
    import csv
    keys = list(out[0].keys())
    with (HERE / 'signals.csv').open('w', newline='', encoding='utf8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    net = np.array([r['net'] for r in out], float)
    fwd = np.array([r['fwd60_pct'] for r in out], float)
    feats = [k for k in keys if k not in ('symbol', 't_entry', 'time_pc', 'side', 'net', 'seconds', 'fwd60_pct', 'fwd5_pct')]
    lines = ['# Секундный стакан Bybit до входа «Контр-пробоя» — 17–30.10.2026', '',
             f'Сигналов с данными: {len(out)} (в плюс {int((net > 0).sum())}, в минус {int((net <= 0).sum())}, без итога {int((~np.isfinite(net)).sum())}); '
             f'средний итог {np.nanmean(net):+.2f} % (бот: стоп 5 %, 60 мин, после комиссий), ход цены Bybit за 60 мин в сторону сделки {np.nanmean(fwd):+.2f} %.', '',
             'Признаки считаются «в сторону сделки» (у шорта знак перевёрнут): плюс = стакан/поток/цена за нас. '
             'r — корреляция Спирмена с итогом; «верх/низ» — средний итог у половины сигналов с признаком выше/ниже медианы. '
             'При ~90 сигналах разница верх−низ меньше ~0,5 % — шум.', '',
             '| Признак | n | r с итогом | верх | низ | r с ходом 60 мин | верх | низ |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    table = []
    for k in feats:
        x = np.array([r[k] for r in out], float)
        r1, n1 = spearman(x, net)
        h1, l1 = halves(x, net)
        r2, _ = spearman(x, fwd)
        h2, l2 = halves(x, fwd)
        table.append((k, n1, r1, h1, l1, r2, h2, l2))
    table.sort(key=lambda z: -abs(z[2]) if np.isfinite(z[2]) else 0)
    for k, n1, r1, h1, l1, r2, h2, l2 in table:
        fmt = lambda v: '—' if not np.isfinite(v) else f'{v:+.2f}'
        lines.append(f'| {k} | {n1} | {fmt(r1)} | {fmt(h1)} | {fmt(l1)} | {fmt(r2)} | {fmt(h2)} | {fmt(l2)} |')
    # кривые
    def mean_curve(lst, key):
        if not lst:
            return None
        m = np.full((len(lst), 600 + POST + 1), np.nan)
        for j, c in enumerate(lst):
            v = c[key]
            m[j, :len(v)] = v
        return np.nanmean(m, axis=0)
    with (HERE / 'curves.csv').open('w', newline='', encoding='utf8') as fh:
        w = csv.writer(fh)
        w.writerow(['sec', 'price_win', 'price_loss', 'imb_win', 'imb_loss', 'flow_win', 'flow_loss'])
        cols = [mean_curve(curves[g], key) for key in ('price', 'imb', 'flow') for g in ('win', 'loss')]
        for j in range(600 + POST + 1):
            w.writerow([j - 600] + [('' if c is None or not np.isfinite(c[j]) else round(float(c[j]), 5)) for c in cols])
    lines += ['', f'Кривые (curves.csv, curves.png): среднее по секундам от −600 до +3600 с: цена в сторону сделки, перекос стакана ±0,5 %, '
              f'накопленный поток по рынку к обороту получаса — отдельно для сделок в плюс ({len(curves["win"])}) и в минус ({len(curves["loss"])}).']
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        sec = np.arange(-600, POST + 1)
        for row_i, (key, title) in enumerate((('price', 'цена в сторону сделки, %'), ('imb', 'перекос стакана ±0,5 % (за нас > 0)'), ('flow', 'накопленный поток по рынку, доли оборота получаса'))):
            for g, color in (('win', 'green'), ('loss', 'red')):
                c = mean_curve(curves[g], key)
                if c is not None:
                    ax[row_i].plot(sec, c, color=color, label=f'{"в плюс" if g == "win" else "в минус"} ({len(curves[g])})')
            ax[row_i].axvline(0, color='k', lw=0.5)
            ax[row_i].set_title(title)
            ax[row_i].legend()
        ax[-1].set_xlabel('секунд от входа')
        fig.tight_layout()
        fig.savefig(HERE / 'curves.png', dpi=110)
    except Exception as exc:
        lines.append(f'(картинка не построена: {exc})')
    lines += ['', f'Время расчёта {time.time() - t_start:.0f} с. Файлы: signals.csv (все сигналы и признаки), curves.csv.']
    (HERE / 'otchet.md').write_text('\n'.join(lines), encoding='utf8')
    log('готово: otchet.md, signals.csv, curves.csv')
    print('\n'.join(lines[:25]))


if __name__ == '__main__':
    main()
