"""Causal experimental policy and durable paper accounting; no trained edge claimed."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_DOWN

from backend.indicators.engine import IndicatorEngine


@dataclass(frozen=True)
class Config:
    capital: float = 20.0
    max_notional: float = 18.0
    risk_usdt: float = 0.50
    daily_loss: float = 10.0
    fee_rate: float = 0.00055  # Simulation assumption, not the user's actual fee tier.
    slippage_bps: float = 2.0
    max_spread_bps: float = 15.0
    cooldown_seconds: int = 900
    soft_exit_seconds: int = 7200
    max_hold_seconds: int = 21600
    policy: str = 'ADA_LONG_EXPERIMENT_V1'

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def down(value, step):
    return float((Decimal(str(value)) / Decimal(str(step))).to_integral_value(rounding=ROUND_DOWN) * Decimal(str(step)))


class Policy:
    """Incremental indicators; only contiguous, closed candles can affect decisions."""
    def __init__(self):
        self.engines = {tf: IndicatorEngine(retain=4) for tf in ('5', '15')}
        self.last = {}
        self.lows = []

    def feed(self, tf, candles, now):
        for c in sorted(candles, key=lambda x: x.timestamp):
            ts = c.timestamp.timestamp()
            if ts + int(tf)*60 > now or not c.confirmed:
                continue
            if c.symbol != 'ADAUSDT' or c.interval != tf:
                raise ValueError('WRONG_MARKET')
            if ts <= self.last.get(tf, -1):
                continue
            if tf in self.last and ts != self.last[tf] + int(tf)*60:
                raise ValueError('CANDLE_GAP')
            self.engines[tf].update(c)
            self.last[tf] = ts
            if tf == '5':
                self.lows = (self.lows + [c.low])[-6:]

    def decision(self, now):
        if any(tf not in self.last or not 0 <= now-(self.last[tf]+int(tf)*60) < int(tf)*60+15 for tf in ('5','15')):
            return {'ready': False, 'reason': 'STALE_OR_MISSING_CANDLES'}
        if any(e.snapshots[-1].bars_processed < 200 for e in self.engines.values()):
            return {'ready': False, 'reason': 'WARMUP'}
        a, b = list(self.engines['5'].snapshots)[-2:]
        h = self.engines['15'].snapshots[-1]
        values = [b.volatility.atr, b.trend.ema_20, b.trend.ema_50,
                  h.trend.ema_20, h.trend.ema_50, a.momentum.rsi, b.momentum.rsi,
                  a.momentum.macd_histogram, b.momentum.macd_histogram, b.volume.relative_volume]
        if any(v is None or not math.isfinite(v) for v in values) or values[0] <= 0:
            return {'ready': False, 'reason': 'MISSING_FEATURES'}
        atr = b.volatility.atr
        # Hypothesis, not thresholds inferred from the retrospectively selected rally troughs.
        checks = {
            'trend_15m': h.trend.ema_20 > h.trend.ema_50 and h.close > h.trend.ema_20,
            'ema_reclaim_5m': a.close <= a.trend.ema_20 and b.close > b.trend.ema_20,
            'momentum_recovery': b.momentum.rsi > a.momentum.rsi and b.momentum.macd_histogram > a.momentum.macd_histogram,
            'participation': b.volume.relative_volume >= 1,
            'not_extended': 0 <= (b.close-b.trend.ema_20)/atr <= 1,
        }
        return {'ready': True, 'enter': all(checks.values()), 'checks': checks,
                'bar': self.last['5']+300, 'close': b.close, 'atr': atr,
                'initial_stop': min(min(self.lows)-0.2*atr, b.close-1.5*atr),
                'weak': b.close < b.trend.ema_20 and b.momentum.macd_histogram < a.momentum.macd_histogram,
                'features': {'rsi': b.momentum.rsi, 'rsi_delta': b.momentum.rsi-a.momentum.rsi,
                             'macd_histogram': b.momentum.macd_histogram,
                             'histogram_delta': b.momentum.macd_histogram-a.momentum.macd_histogram,
                             'atr': atr, 'relative_volume': b.volume.relative_volume,
                             'ema20': b.trend.ema_20, 'ema50': b.trend.ema_50,
                             'ema20_15m': h.trend.ema_20, 'ema50_15m': h.trend.ema_50}}


class Paper:
    def __init__(self, path, cfg=Config()):
        self.cfg = cfg
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, body TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts REAL, kind TEXT, body TEXT)')
        row = self.db.execute('SELECT body FROM state WHERE id=1').fetchone()
        self.state = json.loads(row[0]) if row else {'fingerprint': cfg.fingerprint, 'cash': cfg.capital,
            'position': None, 'last_bar': None, 'last_exit': 0, 'daily_losses': {}, 'halt': None,
            'last_tick': None, 'trades': 0, 'wins': 0, 'net_pnl': 0.0, 'funding': 'NOT_INCLUDED'}
        if self.state['fingerprint'] != cfg.fingerprint:
            raise ValueError('CONFIG_CHANGED: use a new experiment database')

    def record(self, now, kind, body):
        self.db.execute('INSERT INTO events(ts,kind,body) VALUES(?,?,?)', (now, kind, json.dumps(body, allow_nan=False)))

    def save(self):
        self.db.execute('INSERT OR REPLACE INTO state VALUES(1,?)', (json.dumps(self.state, allow_nan=False),))
        self.db.commit()

    def tick(self, now, bid, ask, decision, lot, *, paused=False):
        if not all(math.isfinite(x) and x > 0 for x in (now, bid, ask)) or ask < bid:
            raise ValueError('INVALID_QUOTE')
        s, c = self.state, self.cfg
        day = int(now//86400)
        d = str(day)
        if s['last_tick'] and now < s['last_tick']:
            raise ValueError('CLOCK_REVERSED')
        if s['last_tick'] and now-s['last_tick'] > 30 and s['position']:
            # No interpolation of missed stops / excursions through a downtime interval.
            s['position']['quality'] = 'GAPPED'
        s['last_tick'] = now
        p = s['position']
        is_new = decision.get('ready') and s['last_bar'] != decision['bar']
        if p:
            p['peak'] = max(p['peak'], bid)
            p['trough'] = min(p['trough'], bid)
            net = (bid-p['entry'])*p['qty'] - p['entry_fee'] - bid*p['qty']*c.fee_rate
            reason = 'STOP' if bid <= p['stop'] else None
            if now-p['opened'] >= c.max_hold_seconds: reason = reason or 'TIME_6H'
            if s['daily_losses'].get(d, 0) + max(0, -net) >= c.daily_loss: reason = reason or 'DAILY_LIMIT'
            if is_new and now-p['opened'] >= c.soft_exit_seconds and decision.get('weak'): reason = reason or 'MOMENTUM_FADE'
            if reason:
                price = bid*(1-c.slippage_bps/10000)
                exit_fee = price*p['qty']*c.fee_rate
                pnl = (price-p['entry'])*p['qty']-p['entry_fee']-exit_fee
                s['cash'] += (price-p['entry'])*p['qty']-exit_fee
                s['daily_losses'][d] = s['daily_losses'].get(d,0)+max(0,-pnl)
                s['trades'] += 1; s['wins'] += int(pnl>0); s['net_pnl'] += pnl
                self.record(now, 'CLOSE', {**p,'exit':price,'exit_fee':exit_fee,'pnl':pnl,'reason':reason,
                    'mfe_r':(p['peak']-p['entry'])/p['risk_distance'],
                    'mae_r':(p['entry']-p['trough'])/p['risk_distance']})
                s['position'] = None; s['last_exit'] = now
            elif is_new and bid-p['entry'] >= p['risk_distance']:
                # Trail activated after +1R; weakening participation tightens the distance.
                multiple = 1.5 if decision['features']['relative_volume'] < 1 else 2.0
                new_stop = down(min(bid-lot['tick'], p['peak']-multiple*decision['atr']), lot['tick'])
                if new_stop > p['stop']:
                    p['stop'] = new_stop
                    self.record(now, 'TRAIL', {'stop':new_stop,'multiple':multiple})
        if is_new:
            s['last_bar'] = decision['bar']
            self.record(now, 'DECISION', decision)
            spread = (ask-bid)/ask*10000
            if (not s['position'] and not paused and not s['halt'] and decision['enter']
                and now-s['last_exit'] >= c.cooldown_seconds and 0 <= now-decision['bar'] <= 30
                and s['daily_losses'].get(d,0) < c.daily_loss and spread <= c.max_spread_bps):
                entry = ask*(1+c.slippage_bps/10000)
                stop = down(decision['initial_stop'], lot['tick'])
                risk = entry-stop
                budget = min(c.risk_usdt, c.daily_loss-s['daily_losses'].get(d,0))
                per_unit = risk+(entry+stop)*c.fee_rate+stop*c.slippage_bps/10000
                if stop <= 0 or risk <= 0: return self.save()
                qty = down(min(budget/per_unit, c.max_notional/entry,
                               max(0,s['cash'])/(entry*(1+c.fee_rate)), lot['max_qty']), lot['step'])
                if qty >= lot['min_qty'] and qty*entry >= lot['min_notional']:
                    fee = qty*entry*c.fee_rate
                    s['cash'] -= fee
                    s['position'] = {'opened':now,'entry':entry,'qty':qty,'stop':stop,'initial_stop':stop,
                        'risk_distance':risk,'entry_fee':fee,'peak':entry,'trough':entry,'quality':'OBSERVED',
                        'features':decision['features']}
                    self.record(now,'OPEN',s['position'])
                else: self.record(now,'SKIP',{'reason':'BELOW_EXCHANGE_MINIMUM'})
        self.save()

    def summary(self, bid=None):
        p = self.state['position']
        unrealized = ((bid-p['entry'])*p['qty']-bid*p['qty']*self.cfg.fee_rate) if p and bid else None
        gapped = self.db.execute("SELECT COUNT(*) FROM events WHERE kind='CLOSE' AND json_extract(body,'$.quality')='GAPPED'").fetchone()[0]
        return {**self.state,'mode':'PAPER','policy_status':'EXPERIMENTAL_UNVALIDATED','gapped_trades':gapped,
                'config':asdict(self.cfg), 'unrealized_after_exit_fee':unrealized,
                'equity_estimate':self.state['cash']+(unrealized or 0) if not p or bid else None,
                'recent_events':[{'timestamp':r[0],'kind':r[1],**json.loads(r[2])} for r in
                    self.db.execute("SELECT ts,kind,body FROM events WHERE kind!='DECISION' ORDER BY id DESC LIMIT 15")]}
