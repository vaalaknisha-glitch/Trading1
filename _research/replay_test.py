"""Replay the live engine over historical 5m data with a fake Binance client and compare RULE trades
with the research event list (hybrid.py)."""
import sys, numpy as np, pandas as pd, tempfile, joblib
from pathlib import Path
sys.path.insert(0, "/home/claude/cap")
from backend.capitulation.config import BotConfig
from backend.capitulation.engine import Bot
from backend.capitulation.ledger import Ledger
BAR = 300_000
SYMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["BTCUSDT", "WLDUSDT", "ZECUSDT", "TIAUSDT", "ARBUSDT", "SUIUSDT"]
START, END = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2024-06-01", tz="UTC"), pd.Timestamp(sys.argv[3] if len(sys.argv) > 3 else "2024-06-25", tz="UTC")
D = {}
for s in set(SYMS) | {"BTCUSDT"}:
    d = pd.read_csv(f"/home/claude/fl/all/{s}.csv.gz", index_col=0); d.index = pd.to_datetime(d.index, unit="ms", utc=True)
    D[s] = d.asfreq("5min")

class Fake:
    weight_used = 0
    def __init__(self): self.now = None
    def map(self, fn, items): return [fn(x) for x in items]
    def _bars(self, s, end_ms, limit, now_ms):
        d = D[s]; ms = d.index.as_unit("ns").asi8 // 10**6
        sel = (ms + BAR <= now_ms) & (ms <= (end_ms if end_ms is not None else 1e18))
        x = d[sel].tail(limit).dropna(subset=["close"])
        t = x.index.as_unit("ns").asi8 // 10**6
        return np.column_stack([t, x.open, x.high, x.low, x.close, x.qvol * 0, x.qvol, x.trades, x.taker_buy_q]).astype(float)
    def klines(self, s, limit=3, end_ms=None, now_ms=None): return self._bars(s, end_ms, limit, now_ms or self.now)
    def history(self, s, bars, now_ms=None): return self._bars(s, None, bars, now_ms or self.now)
    def _row(self, s):
        d = D[s]; i = d.index.searchsorted(pd.Timestamp(self.now - BAR, unit="ms", tz="UTC"), side="right") - 1
        return d.iloc[i]
    def depth(self, s):
        r = self._row(s); mid = r.close
        bm1, bp1, bm5, bp5 = abs(r.book_m1), abs(r.book_p1), abs(r.book_m5), abs(r.book_p5)
        bids = np.array([[mid * 0.9999, bm1 / (mid * 0.9999)], [mid * 0.97, max(bm5 - bm1, 0) / (mid * 0.97)]])
        asks = np.array([[mid * 1.0001, bp1 / (mid * 1.0001)], [mid * 1.03, max(bp5 - bp1, 0) / (mid * 1.03)]])
        return bids, asks
    def book_ticker(self, s):
        r = self._row(s); return r.close * 0.9999, r.close * 1.0001
    def funding(self, s): return self._row(s).funding
    def metrics(self, s, bars=301):
        d = D[s]; end = pd.Timestamp(self.now - BAR, unit="ms", tz="UTC")
        x = d.loc[end - pd.Timedelta(minutes=5 * 300):end]
        return {int(t.value // 10**6): dict(oi=r.oi, oi_value=r.oi_value, ls_acc=r.ls_acc, top_pos=r.top_pos, taker_ratio=r.taker_ratio)
                for t, r in x.iterrows()}

cfg = BotConfig(symbols=tuple(SYMS), data_dir=Path(tempfile.mkdtemp()))
led = Ledger(cfg.data_dir / "t.sqlite")
fake = Fake()
bot = Bot(cfg, fake, led, joblib.load(cfg.model_path))
t = START
fake.now = int(t.value // 10**6) + 8000; bot.warmup(fake.now)
while t < END:
    t += pd.Timedelta(minutes=5); fake.now = int(t.value // 10**6) + 8000
    bot.cycle(fake.now)
tr = pd.read_sql("SELECT * FROM trades", led.db)
sg = pd.read_sql("SELECT * FROM signals", led.db)
print(f"cycles done; signals {len(sg)}, trades RULE {sum(tr.brain=='RULE')}, AI {sum(tr.brain=='AI')} (long {sum((tr.brain=='AI')&(tr.side>0))}, short {sum((tr.brain=='AI')&(tr.side<0))})")
# research rule events in the same window (frozen threshold)
T = pd.read_pickle("/home/claude/fl/hybrid_T.pkl")
res = T[T.sym.isin(SYMS) & (T.t >= START) & (T.t < END) & (T.r1h <= -0.05) & (T.book_thin_1 <= cfg.book_thin_threshold)]
live = tr[tr.brain == "RULE"].copy(); live["bar"] = pd.to_datetime(live.opened_ms - 8000 - BAR, unit="ms", utc=True)
print("research rule events (frozen thr):", sorted((r.sym, str(r.t)) for _, r in res.iterrows()))
print("live-engine RULE trades:          ", sorted((r.symbol, str(r.bar)) for _, r in live.iterrows()))
closed = tr[tr.closed_ms.notna()]
print("closed trades mean ret by brain:", closed.groupby("brain").ret.mean().round(4).to_dict())
# compare live RULE trade returns to research 4h forward return (minus costs) for matching events
m = live.merge(res.assign(bar=res.t)[["sym", "bar", "fwd"]], left_on=["symbol", "bar"], right_on=["sym", "bar"], how="inner")
if len(m): print("ret (engine) vs fwd (research):", list(zip(m.symbol, m.ret.round(4), m.fwd.round(4))))
from backend.capitulation.report import build
out = build(led, cfg, Path("/home/claude/cap/report_demo.html")); print("report", out)
