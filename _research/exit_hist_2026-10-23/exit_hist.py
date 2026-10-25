"""ИИ-выход сканера на большой истории (23.10.2026, просьба владельца: «можно ли ускорить/улучшить обучение ИИ-выхода»).

Вопрос: если учить ИИ-выход не на ~3 свежих днях (как бот), а на 222 монетах за 2025–2026, становится ли он лучше
правила без ИИ (стоп 2 ATR, цель 2R, на +1R б/у и трейлинг 2 ATR, 6 ч)? И как на этой истории выглядит
нынешняя модель бота 498dbdc (она ведёт реал после PR #55)?

Логика сделки, действий (KEEP/PROTECT/EXTEND/RIDE/CLOSE), вектора состояния и модели — код бота
(sequential_exit.rollouts, exit_learning.minute_step/state_vector, action_learning.fit_head), прогон шагами
по всем сделкам монеты сразу (сверка с rollouts — команда parity).
Метка: «действие сейчас, дальше правило» минус «закрыть сейчас» (одно улучшение поверх правила; бот берёт
продолжение учителем). Входы: каждые 4 ч в обе стороны на монетах топ-40 месяца (как аудит бота: каждые 2 ч).

  python exit_hist.py parity SYM
  python exit_hist.py labels  [workers]   # признаки, правило, учитель 498dbdc, метки (по монетам, возобновляемо)
  python exit_hist.py train               # помесячный walk-forward: модель на всём прошлом (отступ 1 сутки)
  python exit_hist.py audit   [workers]   # ИИ-кандидат месяца ведёт сделки тестового месяца
  python exit_hist.py report
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TG = HERE.parents[1] / 'TradeGuard'
sys.path.insert(0, str(TG))
sys.path.insert(0, str(HERE.parent))
from scanner_ai_history import load_minutes, contiguous_chunks, WARMUP_DAYS  # noqa: E402

HIST = Path('/home/claude/scanner_hist')
OUT = Path('/home/claude/exit_hist')
TEACHER = OUT / 'teacher.joblib'
ENTRY_EVERY = 4 * 3600
STATES_PER_EPISODE = 3
TEST_MONTHS = [str(p) for p in pd.period_range('2025-04', '2026-09', freq='M')]
CLIP_R = 10.0


def settings():
    from backend.multi_market.config import Settings
    return Settings()


def universe():
    u = pd.read_csv(HIST / 'universe.csv')
    return u.groupby('sym')['month'].apply(sorted).to_dict()


class Market:
    """MarketPath without per-minute dicts: ATR and the closed 5m feature row by minute index."""
    def __init__(self, m, times, x, names):
        from backend.multi_market.sequential_exit import MarketPath
        self.path = MarketPath(m[:, :6], times, x, names)
        self.m, self.times, self.x, self.names = m, times, x, names
        k = self.path.known
        fc = self.path.feature_close
        ok = (k >= 0)
        kk = np.where(ok, k, 0)
        ok &= fc[kk] >= 0
        ok &= (m[:, 0] - times[kk]) < 300
        atr = x[kk, names.index('f_5m_atr_fraction')] * m[np.maximum(fc[kk], 0), 4]
        ok &= np.isfinite(atr) & (atr > 0)
        self.ok, self.k, self.atr = ok, kk, atr

    def entries(self, months, c):
        """Entry indices like episode(): closed 5m time, open of the next minute, tradable, full valid horizon."""
        H = int(c.max_hold_hours * 60)
        mon = pd.to_datetime(self.times, unit='s', utc=True).strftime('%Y-%m')
        cand = np.flatnonzero((self.times % ENTRY_EVERY == 0) & np.isin(mon, months) &
                              (self.times >= self.m[0, 0] + WARMUP_DAYS * 86400))
        bad = np.concatenate([[0], np.cumsum(~self.ok)])
        out = []
        for i in cand:
            s = int(np.searchsorted(self.m[:, 0], self.times[i]))
            if s + H > len(self.m) or self.m[s, 0] != self.times[i] or bad[s + H] - bad[s]:
                continue
            price, atr = float(self.m[s, 1]), float(self.atr[s])
            if atr / price < 2 * (c.fee + c.slippage) or c.initial_atr * atr / price > c.max_stop_pct:
                continue
            out.append((int(i), s))
        return out


def run_policy(mk, starts, policy, c, *, collect=False, positions=None, first=None):
    """Lockstep copy of sequential_exit.rollouts for many independent positions (same order of checks)."""
    from backend.multi_market.dynamic_exit import apply_action, target_hit
    from backend.multi_market.experience import close_r, new_episode
    from backend.multi_market.exit_learning import minute_step
    m = mk.m
    if positions is None:
        positions = []
        for s, side in starts:
            positions.append(new_episode('H', side, float(m[s, 1]), float(m[s, 1]), float(mk.atr[s]), float(m[s, 0]), c, {}))
        starts = [s for s, _ in starts]
    first = first or [None] * len(positions)
    n = len(positions)
    res = [None] * n
    states = [[] for _ in range(n)]
    acts = [dict() for _ in range(n)]
    alive = list(range(n))
    step = 0
    while alive:
        req = []
        for i in alive:
            p = positions[i]
            j = starts[i] + step
            row = m[j]
            now, price = float(row[0]), float(row[1])
            atr = float(mk.atr[j])
            reason = ('STOP' if p['d'] * (price - p['stop']) <= 0 else
                      'TARGET' if target_hit(p, price) else
                      'TIME' if now >= p['opened'] + p['config']['max_hold_hours'] * 3600 else None)
            if reason:
                res[i] = (close_r(p, price), reason)
                continue
            if now % 300 == 0 and now - p['opened'] >= 300:
                if collect:
                    states[i].append((j, dict(p)))
                if step == 0 and first[i] is not None:
                    a = first[i]
                    acts[i][a] = acts[i].get(a, 0) + 1
                    if a == 'CLOSE':
                        res[i] = (close_r(p, price), 'LEARNED_EXIT')
                    else:
                        apply_action(p, a, price, atr)
                elif policy is not None:
                    req.append(i)
        if req:
            j0 = [starts[i] + step for i in req]
            feats = mk.x[mk.k[j0]].astype(float)
            extra = np.asarray([_extra(positions[i], float(m[j, 1]), float(m[j, 0]), float(mk.atr[j]))
                                for i, j in zip(req, j0)], dtype=float)
            X = np.hstack([feats, extra])
            chosen = policy(X)
            for i, j, a in zip(req, j0, chosen):
                acts[i][a] = acts[i].get(a, 0) + 1
                if a == 'CLOSE':
                    res[i] = (close_r(positions[i], float(m[j, 1])), 'LEARNED_EXIT')
                else:
                    apply_action(positions[i], a, float(m[j, 1]), float(mk.atr[j]))
        nxt = []
        for i in alive:
            if res[i] is None:
                j = starts[i] + step
                r = minute_step(positions[i], m[j], float(mk.atr[j]))
                if r:
                    res[i] = r
                else:
                    nxt.append(i)
        alive = nxt
        step += 1
    return res, states, acts


def _extra(p, price, now, atr):
    from backend.multi_market.experience import close_r
    target = p.get('target')
    return [p['d'], (now - p['opened']) / (p['config']['max_hold_hours'] * 3600), close_r(p, price),
            p['d'] * (p['best'] - p['entry']) / p['risk'], p['d'] * (price - p['stop']) / p['risk'], atr / p['atr'],
            None if target is None else p['d'] * (target - price) / p['risk'], float(target is None),
            p.get('dynamic_trail_atr', 0.)]


def model_policy(bundle):
    from backend.multi_market.dynamic_exit import ACTIONS
    keys = list(bundle['models'])
    assert set(keys) == set(ACTIONS[:-1])

    def decide(X):
        v = np.column_stack([bundle['models'][a].predict(X) for a in keys] + [np.zeros(len(X))])
        if not np.isfinite(v).all():
            raise ValueError('Nonfinite policy values')
        names = keys + ['CLOSE']
        return [names[int(i)] for i in v.argmax(axis=1)]
    return decide


def markets(sym, months):
    from backend.ada_bot.evolution.features import build
    need = set()
    for mo in months:
        p = pd.Period(mo, 'M')
        need |= {str(p - 1), mo, str(p + 1)}
    a = load_minutes(HIST, sym, sorted(need))
    if a is None:
        return
    for m in contiguous_chunks(a):
        times, x, names, _ = build(m)
        yield Market(m, times, np.asarray(x, dtype=float), list(names))


def labels_job(sym):
    out = OUT / 'labels' / f'{sym}.npz'
    if out.exists():
        return f'{sym} skip'
    from backend.multi_market.dynamic_exit import ACTIONS
    from backend.multi_market.experience import close_r
    t0 = time.time()
    c = settings()
    months = universe()[sym]
    teacher = model_policy(joblib.load(TEACHER))
    rng = np.random.default_rng(abs(hash(sym)) % 2**32)
    ep, X, Y, OP, EN = [], [], [], [], []
    for mk in markets(sym, months):
        ent = mk.entries(months, c)
        if not ent:
            continue
        starts = [(s, side) for _, s in ent for side in ('LONG', 'SHORT')]
        rule, states, _ = run_policy(mk, starts, None, c, collect=True)
        tres, _, tacts = run_policy(mk, starts, teacher, c)
        # labels: a few states per episode, each action forced now, then the rule
        lab_pos, lab_start, lab_meta = [], [], []
        for e, ((s, side), st) in enumerate(zip(starts, states)):
            if not st:
                continue
            pick = rng.choice(len(st), size=min(STATES_PER_EPISODE, len(st)), replace=False)
            for q in sorted(pick):
                j, p = st[q]
                lab_meta.append((e, j, p))
        for e, j, p in lab_meta:
            for a in ACTIONS[:-1]:
                lab_pos.append(json.loads(json.dumps(p)))
                lab_start.append(j)
        if lab_meta:
            firsts = [a for _ in lab_meta for a in ACTIONS[:-1]]
            br, _, _ = run_policy(mk, lab_start, None, c, positions=lab_pos, first=firsts)
            for q, (e, j, p) in enumerate(lab_meta):
                price = float(mk.m[j, 1])
                imm = close_r(p, price)
                y = [br[q * 4 + h][0] - imm for h in range(4)]
                X.append(np.concatenate([mk.x[mk.k[j]].astype(float),
                                         np.asarray(_extra(p, price, float(mk.m[j, 0]), float(mk.atr[j])), dtype=float)]))
                Y.append(y)
                OP.append(p['opened'])
                EN.append(p['opened'] + c.max_hold_hours * 3600)
        for e, (s, side) in enumerate(starts):
            ep.append((float(mk.m[s, 0]), side, rule[e][0], rule[e][1], tres[e][0], tres[e][1],
                       float(mk.atr[s] / mk.m[s, 1]), json.dumps(tacts[e])))
    if not ep:
        np.savez(out, empty=True)
        return f'{sym} empty'
    df = pd.DataFrame(ep, columns=['t', 'side', 'rule_r', 'rule_reason', 'teacher_r', 'teacher_reason', 'atr_frac', 'teacher_actions'])
    df.insert(0, 'sym', sym)
    df.to_csv(OUT / 'episodes' / f'{sym}.csv.gz', index=False)
    np.savez(out, x=np.asarray(X, dtype=np.float32), y=np.asarray(Y, dtype=np.float32),
             opened=np.asarray(OP), end=np.asarray(EN))
    return f'{sym} {len(df)} сделок {len(X)} состояний {time.time() - t0:.0f} с'


def stage_labels(workers):
    for d in ('labels', 'episodes', 'models', 'audit'):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    syms = sorted(universe())
    with Pool(workers) as pool, open(OUT / 'labels.log', 'a') as log:
        for k, msg in enumerate(pool.imap_unordered(labels_job, syms), 1):
            print(f'{k} / {len(syms)} {msg}', file=log, flush=True)


def stage_train():
    import backend.multi_market.action_learning as learning
    from backend.multi_market.dynamic_exit import ACTIONS
    learning.TRAIN_THREADS = 4
    parts = [np.load(p) for p in sorted((OUT / 'labels').glob('*.npz'))]
    parts = [z for z in parts if 'x' in z.files and len(z['x'])]
    x = np.concatenate([z['x'] for z in parts])
    y = np.concatenate([z['y'] for z in parts])
    opened = np.concatenate([z['opened'] for z in parts])
    ends = np.concatenate([z['end'] for z in parts])
    names = list(joblib.load(TEACHER)['names'])
    log = open(OUT / 'train.log', 'a')
    for mo in TEST_MONTHS:
        path = OUT / 'models' / f'{mo}.joblib'
        if path.exists():
            continue
        start = pd.Timestamp(mo + '-01', tz='UTC').timestamp()
        keep = ends < start - 86400
        xs, ys, os_, es = x[keep], y[keep], opened[keep], ends[keep]
        unique = np.unique(os_)
        cut = float(unique[int(len(unique) * .7)])
        models, metrics = {}, {}
        t0 = time.time()
        for j, a in enumerate(ACTIONS[:-1]):
            models[a], metrics[a] = learning.fit_head(xs, ys[:, j], os_, es, cut)
        joblib.dump(dict(models=models, names=names, meta=dict(month=mo, rows=int(keep.sum()), metrics=metrics)), path)
        print(mo, int(keep.sum()), f'{time.time() - t0:.0f} с',
              {a: round(m['mse'] / m['constant_mse'], 4) for a, m in metrics.items()}, file=log, flush=True)


def audit_job(sym):
    out = OUT / 'audit' / f'{sym}.csv.gz'
    if out.exists():
        return f'{sym} skip'
    c = settings()
    months = [mo for mo in universe()[sym] if mo in TEST_MONTHS]
    if not months:
        return f'{sym} нет тестовых месяцев'
    rows = []
    for mk in markets(sym, months):
        mon = pd.to_datetime(mk.times, unit='s', utc=True).strftime('%Y-%m')
        for mo in months:
            ent = mk.entries([mo], c)
            if not ent:
                continue
            starts = [(s, side) for _, s in ent for side in ('LONG', 'SHORT')]
            pol = model_policy(joblib.load(OUT / 'models' / f'{mo}.joblib'))
            res, _, acts = run_policy(mk, starts, pol, c)
            for (s, side), r, a in zip(starts, res, acts):
                rows.append((sym, float(mk.m[s, 0]), side, mo, r[0], r[1], json.dumps(a)))
    pd.DataFrame(rows, columns=['sym', 't', 'side', 'month', 'cand_r', 'cand_reason', 'cand_actions']).to_csv(out, index=False)
    return f'{sym} {len(rows)}'


def stage_audit(workers):
    syms = sorted(universe())
    with Pool(workers) as pool, open(OUT / 'audit.log', 'a') as log:
        for k, msg in enumerate(pool.imap_unordered(audit_job, syms), 1):
            print(f'{k} / {len(syms)} {msg}', file=log, flush=True)


def parity(sym):
    """Lockstep run_policy == bot's sequential_exit.rollouts (rule, teacher, forced first actions)."""
    from backend.multi_market.dynamic_exit import ACTIONS
    from backend.multi_market.experience import new_episode
    from backend.multi_market.sequential_exit import rollouts, BatchedPolicy
    from backend.multi_market.sequential_exit_training import RulePolicy
    c = settings()
    months = universe()[sym][:1]
    bundle = joblib.load(TEACHER)
    mk = next(markets(sym, months))
    ent = mk.entries(months, c)[:40]
    starts = [(s, side) for _, s in ent for side in ('LONG', 'SHORT')]
    worst = 0.
    for pol_bot, pol_mine in ((RulePolicy(), None), (BatchedPolicy(bundle), model_policy(bundle))):
        mine, states, _ = run_policy(mk, starts, pol_mine, c, collect=True)
        for e, (s, side) in enumerate(starts):
            p = new_episode('H', side, float(mk.m[s, 1]), float(mk.m[s, 1]), float(mk.atr[s]), float(mk.m[s, 0]), c, {})
            bot = rollouts(mk.path, [p], s, pol_bot)[0]
            worst = max(worst, abs(bot['reward'] - mine[e][0]))
            if e < 6 and states[e]:
                j, q = states[e][len(states[e]) // 2]
                br = rollouts(mk.path, [q] * 4, j, RulePolicy(), first_actions=list(ACTIONS[:-1]))
                me, _, _ = run_policy(mk, [j] * 4, None, c, positions=[json.loads(json.dumps(q)) for _ in range(4)],
                                      first=list(ACTIONS[:-1]))
                worst = max(worst, max(abs(b['reward'] - r[0]) for b, r in zip(br, me)))
    print(sym, len(starts), 'макс. расхождение R', worst)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'parity':
        parity(sys.argv[2])
    elif cmd == 'labels':
        stage_labels(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == 'train':
        stage_train()
    elif cmd == 'audit':
        stage_audit(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
