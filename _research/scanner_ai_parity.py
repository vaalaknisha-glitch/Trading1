"""Сверка векторной симуляции scanner_ai_history.simulate с action_learning.history_episode (должна совпасть до 0.0 R).
Запуск: python scanner_ai_parity.py <root с m1/SYM/*.npy> SYM 2025-01,2025-02,2025-03"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "TradeGuard"))
import scanner_ai_history as S
from backend.multi_market.action_learning import history_episode
from backend.multi_market.config import Settings
from backend.ada_bot.evolution.features import build

m = S.contiguous_chunks(S.load_minutes(Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")))[0]
times, x, names, _ = build(m)
idx = np.flatnonzero((times % 1800 == 0) & (times >= m[0, 0] + 9 * 86400))[:400:7]
start = ((times[idx] - m[0, 0]) // 60).astype(int)
known = np.searchsorted(times, m[:, 0] + 60, side="right") - 1
c5 = names.index("f_5m_atr_fraction")
fr = S.atr_per_minute(m, known, x[:, c5])
for k, tr, rw, h in [(2, 2, 2, 6), (3, 2, 2, 6), (2, 2, 1e9, 12)]:
    c = Settings(initial_atr=k, trail_atr=tr, reward_r=min(rw, 1e6), max_hold_hours=h)
    atr0 = x[idx, c5] * m[start - 1, 4]
    for d in (1, -1):
        fill, ex, rsn, op0, risk = S.simulate(m, start, d, atr0, fr, k, tr, rw, h)
        mine = S.close_r(fill, op0 * (1 + d * S.SLIP), d, risk)
        ref = [history_episode(m, times, x, names, i, "LONG" if d == 1 else "SHORT", c) for i in idx]
        ref = np.array([r["reward"] if r else np.nan for r in ref])
        print(f"стоп {k} ATR, {h} ч, сторона {d}: макс. расхождение {np.nanmax(np.abs(mine - ref)):.2e} R на {len(idx)} сделках")
