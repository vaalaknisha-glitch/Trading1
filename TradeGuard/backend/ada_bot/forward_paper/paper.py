"""Durable quote-observed PAPER state. No exchange order client or credentials."""
import json
import math
import sqlite3
from ..night_search import digest

HASH = '7feca359a70e54b6acdc2c842c96362a391ef91c44ba6f3880bc208e85097dfc'
FEE = .0005
SLIP = .0002


class Paper:
    def __init__(self, path, genome, now):
        if digest(genome) != HASH:
            raise ValueError('FROZEN_GENOME_MISMATCH')
        self.genome = genome
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS trades (id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS decisions (timestamp REAL PRIMARY KEY, value TEXT NOT NULL)')
        row = self.db.execute('SELECT value FROM state WHERE id=1').fetchone()
        self.state = json.loads(row[0]) if row else dict(strategy_hash=HASH, started_at=now,
            position=None, next_allowed=now, last_bar=0, last_quote=None, closed_net=0.,
            closed_trades=0, wins=0, observation_gaps=0, continuity='LIVE')
        if self.state['strategy_hash'] != HASH:
            raise ValueError('STATE_STRATEGY_MISMATCH')
        # Startup/restart never acts on a historical or partially observed signal.
        self.armed_after = now
        if row:
            self.gap()
        self.save()

    def save(self):
        self.db.execute('INSERT OR REPLACE INTO state VALUES (1,?)',
                        (json.dumps(self.state, allow_nan=False),))
        self.db.commit()

    def gap(self):
        if self.state['continuity'] != 'GAPPED':
            self.state['observation_gaps'] += 1
        self.state['continuity'] = 'GAPPED'
        if self.state['position']:
            self.state['position']['observation_gap'] = True

    def tick(self, now, bid, ask, quote_time, snapshot=None, entry=False, leave=False, paused=False):
        s, g = self.state, self.genome
        if not all(math.isfinite(v) for v in (now, bid, ask, quote_time)) or not 0 < bid <= ask or not -2 <= now-quote_time <= 10:
            self.gap()
            self.save()
            return False
        last = s['last_quote']
        discontinuous = last is not None and (now-last > 15 or now < last)
        if discontinuous:
            self.gap()
        s['last_quote'] = now
        mid = (bid+ask)/2
        new_bar = snapshot is not None and snapshot['timestamp'] > s['last_bar']
        fresh = new_bar and self.armed_after < snapshot['timestamp'] <= now and now-snapshot['timestamp'] <= 20 and not discontinuous
        p = s['position']
        reason = None
        if new_bar:
            s['last_bar'] = snapshot['timestamp']
            self.db.execute('INSERT OR IGNORE INTO decisions VALUES (?,?)', (snapshot['timestamp'], json.dumps(
                dict(snapshot=snapshot, entry=entry, exit=leave, actionable=fresh and not paused), allow_nan=False)))
        if p and fresh:
            atr = snapshot.get('f_5m_atr_fraction')
            atr = atr*snapshot['close'] if atr is not None else None
            distance = snapshot.get('f_5m_confirmed_low_distance_atr')
            support = snapshot['close']-distance*atr if distance is not None and atr is not None else None
            stop = p['stop']
            if p['peak']-p['entry'] >= p['risk']*g['activation_r'] and support is not None:
                stop = max(stop, support-.2*atr)
            if p['peak']-p['entry'] >= p['risk']*g['breakeven_r']:
                # Frozen research BE reference, not a guarantee against a wider live spread.
                stop = max(stop, p['entry']*(1+FEE)/((1-.0001)*(1-SLIP)*(1-FEE)))
            p['stop'] = max(p['stop'], min(stop, snapshot['close']))
            if leave:
                reason = 'RULE_EXIT'
        if p:
            if now-p['opened'] >= g['max_minutes']*60:
                reason = reason or 'TIME'
            # Existing protective levels take precedence over discretionary exits.
            if mid <= p['stop']:
                reason = 'STOP'
            elif mid >= p['target']:
                reason = 'TARGET'
            if reason:
                raw = min(bid, p['target']) if reason == 'TARGET' else bid
                price = raw*(1-SLIP)
                ratio = price/p['entry']
                net = ratio-1-FEE*(1+ratio)
                record = dict(**p, exit_time=now, exit=price, reason=reason,
                              net_return=net, duration_hours=(now-p['opened'])/3600)
                self.db.execute('INSERT INTO trades(value) VALUES (?)', (json.dumps(record, allow_nan=False),))
                s['closed_net'] += net
                s['closed_trades'] += 1
                s['wins'] += int(net > 0)
                s['position'] = None
                s['next_allowed'] = now+g['cooldown_minutes']*60
            else:
                p['peak'] = max(p['peak'], mid)
                p['mfe'] = max(p['mfe'], mid/p['entry']-1)
                p['mae'] = max(p['mae'], 1-mid/p['entry'])
        elif fresh and entry and not paused and now >= s['next_allowed']:
            atr = snapshot.get('f_5m_atr_fraction')
            distance = snapshot.get('f_5m_confirmed_low_distance_atr')
            if atr is not None and distance is not None and atr > 0:
                atr *= snapshot['close']
                support = snapshot['close']-distance*atr
                price = ask*(1+SLIP)
                stop = min(support-.2*atr, price-g['stop_atr']*atr)
                if 0 < stop < price:
                    s['position'] = dict(entry=price, opened=now, signal_time=snapshot['timestamp'],
                        stop=stop, risk=price-stop, target=price*(1+g['target_value']/100),
                        peak=mid, mfe=0., mae=0., observation_gap=False)
        self.save()
        return True

    def status(self, bid=None):
        s = dict(self.state)
        p = s['position']
        marked = None
        if p and bid is not None:
            r = bid*(1-SLIP)/p['entry']
            marked = r-1-FEE*(1+r)
        s['open_net_pct'] = marked*100 if marked is not None else None
        s['closed_net_pct'] = s['closed_net']*100
        s['win_rate'] = s['wins']/s['closed_trades'] if s['closed_trades'] else None
        s['recent_trades'] = [json.loads(r[0]) for r in self.db.execute('SELECT value FROM trades ORDER BY id DESC LIMIT 50')]
        return s
