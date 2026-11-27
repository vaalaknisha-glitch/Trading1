"""Paper accounts of the new AI (owner 25.10): no deposit limit, fixed margin x leverage per trade, up to 10 trades,
one trade per coin, 15 min pause on a coin after any closed trade (owner 27.10, no loss pause), no entry when the AI stop is beyond liquidation.
Costs: taker fee both sides, slippage, funding at 00/08/16 UTC."""
import json
import sqlite3
import threading
import time
from .config import HOME, Account, Settings, liquidation_distance
from . import ladder


def stop_reason(p):
    """Why the stop closed a trade: moved by the trailing exit AI, at break-even, or the initial stop. Owner 1.11 (ladder.py):
    LOCK for the ladder's +0.07 % step."""
    return 'TRAIL' if p.get('trailed') else 'LOCK' if p.get('rung') == 2 else 'BREAKEVEN' if p['be_on'] else 'STOP'


def laddered(p):
    """Owner 1.11 plan stage 1b: the take and the protection ladder (ladder.py) apply to «Скальп 15» trades."""
    return (p.get('decision') or {}).get('target') == 'scalp15'


class Store:
    def __init__(self, path=None):
        HOME.mkdir(parents=True, exist_ok=True)
        self.path = path or HOME / 'vivaly.sqlite'
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.lock = threading.RLock()
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT, symbol TEXT,
            opened REAL, closed REAL, pnl REAL, body TEXT);
        CREATE INDEX IF NOT EXISTS trades_account ON trades(account, closed);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, kind TEXT, body TEXT);
        ''')
        self.db.commit()

    def get(self, key, default=None):
        with self.lock:
            row = self.db.execute('SELECT v FROM kv WHERE k=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key, value):
        with self.lock, self.db:
            self.db.execute('INSERT OR REPLACE INTO kv VALUES (?,?)', (key, json.dumps(value, default=float)))

    def event(self, kind, body):
        with self.lock, self.db:
            self.db.execute('INSERT INTO events(t,kind,body) VALUES (?,?,?)', (time.time(), kind, json.dumps(body, default=float)))

    def add_trade(self, trade):
        with self.lock, self.db:
            self.db.execute('INSERT INTO trades(account,symbol,opened,closed,pnl,body) VALUES (?,?,?,?,?,?)',
                            (trade['account'], trade['symbol'], trade['opened'], trade['closed'], trade['pnl'],
                             json.dumps(trade, default=float)))

    def trades(self, account=None, limit=200, since=None, opened_since=None):
        sql = 'SELECT body FROM trades WHERE 1=1'
        args = []
        if opened_since:                 # owner 1.11: only trades opened under the plan's rules (Paper.since)
            sql += " AND json_extract(body,'$.opened')>=?"
            args.append(opened_since)
        if account:
            sql += ' AND account=?'
            args.append(account)
        if since:
            sql += ' AND closed>=?'
            args.append(since)
        sql += ' ORDER BY id DESC LIMIT ?'
        args.append(limit)
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute(sql, args)]

    def summary(self, account, since=0, opened_since=0):
        """opened_since (owner 1.11): only trades opened from then on (the plan's fresh start of the «Скальп 15» accounts)."""
        with self.lock:
            n, pnl, wins, fees, funding = self.db.execute(
                "SELECT count(*), COALESCE(sum(pnl),0), COALESCE(sum(pnl>0),0), COALESCE(sum(json_extract(body,'$.fees')),0),"
                " COALESCE(sum(json_extract(body,'$.funding')),0) FROM trades WHERE account=? AND closed>=?"
                " AND COALESCE(json_extract(body,'$.opened'),0)>=?",
                (account, since, opened_since or 0)).fetchone()
        return dict(trades=n, pnl=round(pnl, 4), wins=wins, fees=round(fees, 4), funding=round(funding, 4))


class Paper:
    def __init__(self, store: Store, settings: Settings):
        self.store, self.settings = store, settings
        # owner 19.11 (config.CONSERVED): with the entry AI conserved its accounts (A / B of 25.10, S / O / F / B versions) are
        # not opened at all — the panel starts empty for the new strategies; their trades stay in the base
        self.accounts = {a.name: a for a in settings.accounts} if settings.live('scalp') else {}
        if settings.scalp() and settings.live('scalp'):
            for a in settings.scalp_accounts():               # owner 28.10: every «Скальп 15» version on its own account
                self.accounts[a.name] = a
        if settings.wick_on():                                 # owner 3.11: paper account W of «Шпильки» (wick.py)
            a = settings.wick_account()
            self.accounts[a.name] = a
        if settings.cascade_on():                              # owner 4.11 00:43 PC: paper account L of «Каскадный лонг»
            a = settings.cascade_account()
            self.accounts[a.name] = a
        if settings.funding_on():                              # owner 5.11 «Шорт после фандинга»: paper account G
            a = settings.funding_account()
            self.accounts[a.name] = a
        if settings.urovni_on():                               # owner 6.11 «Уровни v5т»: paper account V
            a = settings.urovni_account()
            self.accounts[a.name] = a
        if settings.urovni_st_on():                            # owner 6.11 16:35 PC «Уровни v5т + стакан»: paper account X
            a = settings.urovni_st_account()
            self.accounts[a.name] = a
        if settings.urovni_dv_on():                            # owner 8.11 «V+» (Уровни v5т + дивергенция): paper account U
            a = settings.urovni_dv_account()
            self.accounts[a.name] = a
        if settings.urovni_wz_on():                            # owner 8.11 15:11 PC «V широкие зоны»: paper account P
            a = settings.urovni_wz_account()
            self.accounts[a.name] = a
        if settings.urovni_sr_on():                            # owner 8.11 «Шорт от уровня после роста»: paper account J
            a = settings.urovni_sr_account()
            self.accounts[a.name] = a
        if settings.treug_on():                                # owner 20.11 «Треугольник v61»: paper account T6 (v35's TR removed)
            a = settings.treug_account()
            self.accounts[a.name] = a
        if settings.kanal_on():                                # owner 21.11 «Канал: модель 20 %»: paper account KN
            a = settings.kanal_account()
            self.accounts[a.name] = a
        if settings.stakan3_on():                              # owner 22.11 «Стакан v3: 104 монеты»: paper account S3
            a = settings.stakan3_account()
            self.accounts[a.name] = a
        if settings.podz_on():                                 # owner 25.11 «Поджатие (ProScalping)»: paper account PZ
            a = settings.podz_account()
            self.accounts[a.name] = a
        if settings.lozhnyj_on():                              # owner 25.11 «Ложный перелом»: paper accounts LP, LP2
            for a in settings.lozhnyj_accounts():
                self.accounts[a.name] = a
        if settings.ns29_on():                                 # owner 27.11 «Нейросеть НС-29»: paper account NS29
            a = settings.ns29_account()
            self.accounts[a.name] = a
        if settings.ema_on():                                  # owner 7.11 «Шорт над EMA100 4ч»: paper account E (back 11.11)
            a = settings.ema_account()
            self.accounts[a.name] = a
        if settings.stakan_on():                               # owner 8.11 22:50 PC «Лесенка по стакану»: paper account C
            a = settings.stakan_account()
            self.accounts[a.name] = a
            for a in settings.stakan_variant_accounts():       # owner 10.11 19:42 PC: C2 (first approach), C3 (wall intact)
                self.accounts[a.name] = a
        if settings.fade_on():                                 # owner 10.11 «Возврат после съедания стены»: paper account R
            a = settings.fade_account()
            self.accounts[a.name] = a
        if settings.contra():                                  # owner 1.11: paper accounts K and K2 of «Контр-пробой»
            self.accounts = {a.name: a for a in settings.contra_accounts()}
        self.positions = store.get('positions', {name: {} for name in self.accounts})
        for name, book in self.positions.items():         # owner 29.10: B7 / B14 switched off keep their open trades
            if book and name not in self.accounts and settings.scalp() and name[:1] == 'B' and name[1:].isdigit():
                self.accounts[name] = Account(name=name, margin=round(settings.scalp_book_deposit * settings.scalp_deposit_share, 4),
                                              leverage=settings.scalp_leverage, max_positions=settings.scalp_positions)
        # owner 1.11: the open trades of the accounts of the other mode (the AI's with «Контр-пробой», K / K2 with the AI) are not
        # booked any more; their journals stay in the base
        dropped = {k: sorted(v) for k, v in self.positions.items() if k not in self.accounts and v}
        if dropped:
            store.event('PAPER_DROPPED', dropped)
        self.positions = {k: self.positions.get(k, {}) for k in self.accounts}
        for name in self.accounts:
            self.positions.setdefault(name, {})
        self.pauses = store.get('pauses', {})
        self.saved = 0.0
        self.misses = None          # owner 1.11 stage 1c: limits.Misses, set by the engine
        # owner 1.11: profit is reinvested from the first start of this code on (older trades of the account do not count)
        self.reinvest_since = store.get('reinvest_since')
        # owner 2.11 («1 к 3»): a new Settings.scalp_plan starts the accounts again (older trades stay in the base as history)
        plan = store.get('reinvest_plan')
        if settings.scalp() and settings.scalp_reinvest and (self.reinvest_since is None or plan != settings.scalp_plan):
            if self.reinvest_since is not None:
                store.event('PLAN_START', dict(plan=settings.scalp_plan, was=plan, since=self.reinvest_since))
            self.reinvest_since = time.time()
            store.set('reinvest_since', self.reinvest_since)
            store.set('reinvest_plan', settings.scalp_plan)

    def margin(self, account):
        """Margin of the next trade of an account: the fixed one, or (owner 1.11, Settings.scalp_reinvest) the «Скальп 15»
        deposit plus every result of the account's trades closed since reinvest_since, at least 1 USDT."""
        a, s = self.accounts[account], self.settings
        if not (s.scalp() and s.scalp_reinvest and self.reinvest_since) or self.fixed(account):
            return a.margin
        return max(1.0, round(a.margin + self.store.summary(account, opened_since=self.reinvest_since)['pnl'], 4))

    def deposit(self, account):
        """The account's deposit for the summary: «Шпильки» (W, owner 3.11) = wick_deposit + every result since the plan's
        start; the other accounts = the margin of their next trade (one trade =
        the whole deposit)."""
        start = self.start(account)
        if start is not None:
            pnl = self.store.summary(account, opened_since=self.reinvest_since)['pnl'] if self.reinvest_since else 0.0
            return max(1.0, round(start + pnl, 4))
        return self.margin(account)

    def start(self, account):
        """Starting deposit of an account that splits its deposit into shares: «Шпильки» (W) and «Каскадный лонг» (L, owner 4.11 00:43 PC); None for the accounts where one trade = the whole deposit."""
        return None      # owner 10.11 23:35 PC: W and L too are rules_positions x the same margin (Settings.rule_account)

    def stake(self, account, decision):
        """Margin of a new trade. «Шпильки» (W, owner 3.11 15:20 PC): decision['share_pct'] % of the W deposit, never more
        than the deposit not held by open trades and orders. Other accounts: margin()."""
        share = (decision or {}).get('share_pct')
        if self.start(account) is None or not share:
            return self.margin(account)
        dep = self.deposit(account)
        held = sum(p.get('margin', 0) for p in self.positions[account].values())
        return round(min(dep * share / 100, dep - held), 4)

    # owner 10.11 23:35 PC: every rule account — the same margin each trade, no deposit, no reinvest, fresh from rules_since
    FIXED = ('W', 'L', 'G', 'V', 'X', 'U', 'P', 'J', 'C', 'C2', 'C3', 'R', 'E', 'T6', 'KN', 'S3', 'PZ', 'LP', 'LP2', 'NS29')

    def fixed(self, account):
        """True for the accounts whose margin never changes: A/B/K of the old AI and every rule account (FIXED)."""
        return account[:1] in ('A', 'B', 'K') or account in self.FIXED

    def since(self, account):
        """Owner 1.11: the fresh start of a «Скальп 15» account under the plan (its statistics and reinvest count from
        here; older trades stay in the base as history), None for the other accounts. Owner 10.11 15:28 PC: account C
        started fresh from Settings.stakan_since; owner 10.11 23:35 PC: every rule account from Settings.rules_since."""
        if account in self.FIXED:        # owner 10.11 23:35 PC: every rule account from rules_since
            return self.settings.rules_since or None
        if self.settings.scalp() and self.settings.scalp_reinvest and self.reinvest_since and not self.fixed(account):
            return self.reinvest_since
        return None

    def old_rules(self, account, p):
        """A trade opened before the fresh start (old rules: 10 x 50 USDT, 5x): closed once at market (PLAN_RESET)."""
        since = self.since(account)
        return bool(since and p.get('opened', since) < since and not p.get('pending'))

    def save(self, force=True):
        if force or time.time() - self.saved > 10:
            self.store.set('positions', self.positions)
            self.store.set('pauses', self.pauses)
            self.saved = time.time()

    def paused(self, account, symbol, now):
        return self.pauses.get(f'{account}:{symbol}', 0) > now

    def can_open(self, account, symbol, stop_pct, now, leverage=None):
        """leverage: a trade's own (owner 25.11 «Поджатие»: decision['leverage'], lower than the account's), else the account's."""
        a = self.accounts[account]
        lev = leverage or a.leverage
        book = self.positions[account]
        if symbol in book:
            return 'already open'
        if len(book) >= a.max_positions:
            return 'max positions'
        if self.paused(account, symbol, now):
            return 'coin pause after a close'
        liq = liquidation_distance(lev, self.settings.maintenance_margin) if lev > 1 else 1.0
        if stop_pct / 100 + self.settings.round_trip_cost() >= liq:
            return 'stop beyond liquidation'
        return None

    def open(self, account, symbol, side, bid, ask, stop_pct, now, decision):
        lev = (decision or {}).get('leverage') or self.accounts[account].leverage
        if self.can_open(account, symbol, stop_pct, now, lev) or not 0 < bid <= ask:
            return None
        s, a = self.settings, self.accounts[account]
        d = 1 if side == 'LONG' else -1
        entry = (ask if d == 1 else bid) * (1 + d * s.slippage)
        margin = self.stake(account, decision)
        if margin < 1.0:             # owner 3.11 «Шпильки»: the whole deposit is in open trades
            return None
        qty = margin * lev / entry
        dist = stop_pct / 100
        p = dict(account=account, symbol=symbol, side=side, entry=entry, qty=qty, margin=margin, leverage=lev,
                 opened=now, stop=entry * (1 - d * dist), initial_stop=entry * (1 - d * dist), stop_pct=stop_pct,
                 be_trigger=entry * (1 + d * s.be_dist(dist)), be_stop=entry * (1 + d * s.round_trip_cost()), be_on=False,
                 liquidation=entry * (1 - d * liquidation_distance(lev, s.maintenance_margin)) if lev > 1 else None,
                 best=(bid + ask) / 2, worst=entry, entry_fee=entry * qty * s.taker_fee, funding=0.0, last_quote=now,
                 decision=decision, unrealized=-entry * qty * s.taker_fee, fair_entry=(bid + ask) / 2)
        dec = decision or {}
        if laddered(p) and (s.scalp_limit_entry or dec.get('limit_price')) and not dec.get('market'):    # a rule may enter at market (decision['market'])
            # owner 1.11 stage 1c: a limit at the best price of our side, living scalp_limit_entry_s; maker fee, no slippage
            # owner 3.11 «Шпильки»: the rule brings its own price far below the bid and its own lifetime
            limit = float(dec['limit_price']) if dec.get('limit_price') else bid if d == 1 else ask
            qty = margin * lev / limit
            p.update(entry=limit, qty=qty, stop=limit * (1 - d * dist), initial_stop=limit * (1 - d * dist),
                     be_trigger=limit * (1 + d * s.be_dist(dist)), be_stop=limit * (1 + d * s.round_trip_cost()),
                     liquidation=limit * (1 - d * liquidation_distance(lev, s.maintenance_margin)) if lev > 1 else None,
                     worst=limit, best=limit, entry_fee=limit * qty * s.maker_fee, unrealized=-limit * qty * s.maker_fee,
                     fee_in=s.maker_fee, pending=True, limit=limit, placed=now,
                     expires=now + (dec.get('limit_s') or s.scalp_limit_entry_s))
            if self.misses is not None:
                self.misses.placed(f'{account}:{symbol}:{now}', account, symbol, side, bid, ask, stop_pct, now)
        if laddered(p):
            ladder.setup(p, s)
        self.positions[account][symbol] = p
        self.save()
        self.store.event('LIMIT_PLACED' if p.get('pending') else 'OPEN', p)
        return p

    def tick(self, symbol, bid, ask, now):
        """Quote update: stop, the ladder (its own break-even), marks. Returns closed trades."""
        closed = []
        for account, book in self.positions.items():
            p = book.get(symbol)
            if not p or not 0 < bid <= ask:
                continue
            d = 1 if p['side'] == 'LONG' else -1
            price = bid if d == 1 else ask
            p['last_quote'] = now
            if p.get('pending'):               # owner 1.11 stage 1c: the limit entry waits
                self.pending(account, symbol, p, bid, ask, now)
                continue
            if d * (price - p['stop']) <= 0:
                closed.append(self.close(account, symbol, price, stop_reason(p), now))
                continue
            self.mark(p, price)
            if laddered(p):                  # owner 1.11: take, then break-even / +0.07 % / trailing (ladder.py)
                reason, level = ladder.update(p, price, self.settings, now)
                if reason and self.settings.scalp_limit_take:      # owner 1.11 stage 1c: the resting take filled
                    closed.append(self.close(account, symbol, p['take_price'], reason, now, slip=False, maker=True))
                    continue
                if reason:
                    closed.append(self.close(account, symbol, price, reason, now))
                    continue
                if level is not None:
                    p['stop'], p['be_on'] = level, True
                    p['trailed'] = p.get('rung') == 3
                    self.store.event('LADDER', dict(account=account, symbol=symbol, t=now, stop=level, rung=p.get('rung')))
                    self.save()
            # owner 19.11: no break-even on top of the strategy's own exit any more (the «always on» protection is removed)
        self.save(force=False)
        return closed

    def mark(self, p, price):
        d = 1 if p['side'] == 'LONG' else -1
        p['best'] = max(p['best'], price) if d == 1 else min(p['best'], price)
        p['worst'] = min(p['worst'], price) if d == 1 else max(p['worst'], price)
        p['price'] = price
        p['unrealized'] = d * (price - p['entry']) * p['qty'] - (price + p['entry']) * p['qty'] * self.settings.taker_fee + p['funding']
        if p.get('part_gross') is not None:          # owner 19.11: a part closed earlier (Paper.partial)
            p['unrealized'] += p['part_gross'] - p.get('part_fees', 0.0)

    def bar(self, symbol, t, o, h, l, now):
        """Closed minute candle: catches a stop or liquidation its wick crossed between the quotes (owner 28.10: like the
        exchange, which sees every trade; until then only while quotes were missing > 15 s). The minute the trade was
        opened in counts only after the opening (its wick may be older)."""
        closed = []
        for account, book in self.positions.items():
            p = book.get(symbol)
            if not p or p.get('pending') or t < p['opened']:
                continue
            d = 1 if p['side'] == 'LONG' else -1
            adverse = l if d == 1 else h
            if p['liquidation'] is not None and d * (adverse - p['liquidation']) <= 0 and d * (o - p['stop']) <= 0 \
                    and d * (p['liquidation'] - p['stop']) <= 0:
                closed.append(self.close(account, symbol, p['liquidation'], 'LIQUIDATION', now, slip=False))
            elif d * (adverse - p['stop']) <= 0:
                fill = o if d * (o - p['stop']) <= 0 else p['stop']
                closed.append(self.close(account, symbol, fill, stop_reason(p), now))
        return closed

    def funding(self, symbol, rate, mark, now):
        """Funding settlement: longs pay a positive rate, shorts receive it."""
        for account, book in self.positions.items():
            p = book.get(symbol)
            if p and not p.get('pending') and p['opened'] < now:
                d = 1 if p['side'] == 'LONG' else -1
                pay = d * rate * p['qty'] * mark
                p['funding'] -= pay
                self.store.event('FUNDING', dict(account=account, symbol=symbol, t=now, rate=rate, paid=pay))
        self.save()

    def partial(self, account, symbol, price, frac, reason, now, maker=True):
        """Owner 19.11 «Треугольник v35 / p72»: a part (frac) of an open trade closes at price (a resting limit: maker fee, no
        slippage), the rest stays open. One trade row: the part's result is added to the trade when it closes."""
        p = self.positions.get(account, {}).get(symbol)
        if not p or p.get('pending') or not 0 < frac < 1:
            return None
        s = self.settings
        d = 1 if p['side'] == 'LONG' else -1
        q = p['qty'] * frac
        fee = p['entry'] * q * p.get('fee_in', s.taker_fee) + price * q * (s.maker_fee if maker else s.taker_fee)
        gross = d * (price - p['entry']) * q
        p['qty'] -= q
        p['part_gross'] = p.get('part_gross', 0.0) + gross
        p['part_fees'] = p.get('part_fees', 0.0) + fee
        p.setdefault('parts', []).append(dict(t=now, price=price, qty=q, gross=gross, fees=fee, reason=reason))
        self.store.event('PARTIAL', dict(account=account, symbol=symbol, side=p['side'], t=now, price=price, qty=q,
                                         gross=gross, fees=fee, reason=reason))
        self.save()
        return p

    def close(self, account, symbol, price, reason, now, slip=True, pause=True, maker=False):
        p = self.positions[account].pop(symbol)
        s = self.settings
        d = 1 if p['side'] == 'LONG' else -1
        exit_price = price * (1 - d * s.slippage) if slip else price
        # owner 1.11 stage 1c: a limit entry / limit take pays the maker fee
        fees = p['entry'] * p['qty'] * p.get('fee_in', s.taker_fee) + exit_price * p['qty'] * (s.maker_fee if maker else s.taker_fee)
        gross = d * (exit_price - p['entry']) * p['qty']
        fees += p.get('part_fees', 0.0)          # owner 19.11: a part closed earlier (Paper.partial)
        gross += p.get('part_gross', 0.0)
        pnl = gross - fees + p['funding']
        if reason == 'LIQUIDATION':
            pnl = max(pnl, -p['margin'] - fees)
        trade = dict(p, closed=now, exit=exit_price, reason=reason, gross=gross, fees=fees, pnl=pnl,
                     pnl_pct_margin=100 * pnl / p['margin'], move_pct=100 * d * (exit_price / p['entry'] - 1))
        self.store.add_trade(trade)
        if s.pause_after_close_s and pause:
            self.pauses[f'{account}:{symbol}'] = now + s.pause_after_close_s
        self.save()
        return trade

    def close_all(self, prices, now, reason='MANUAL_CLOSE', only=None, pause=True):
        """Close every paper position at the given price (symbol -> (bid, ask)), e.g. the owner's «закрыть старые сделки».
        only(position) -> bool limits it to some positions. Coins without a price are left open. Returns the closed trades."""
        closed = []
        for account, book in self.positions.items():
            for symbol, p in list(book.items()):
                if p.get('pending') and (not only or only(p)):     # a waiting limit entry: just withdrawn
                    book.pop(symbol)
                    self.save()
                    continue
                q = prices.get(symbol)
                if not q or not 0 < q[0] <= q[1] or (only and not only(p)):
                    continue
                closed.append(self.close(account, symbol, q[0] if p['side'] == 'LONG' else q[1], reason, now, pause=pause))
        return closed

    def withdraw(self, account, symbol, now, reason, **info):
        """Owner 5.11 «Шпильки + фильтр»: a waiting limit entry withdrawn by a rule (not a miss: limits.Misses forgets it)."""
        p = self.positions.get(account, {}).get(symbol)
        if not p or not p.get('pending'):
            return None
        self.positions[account].pop(symbol)
        if self.misses is not None:
            if self.misses.shadows.pop(f"{account}:{symbol}:{p['placed']}", None) is not None:
                self.misses.save()
        self.store.event('LIMIT_WITHDRAWN', dict(account=account, symbol=symbol, side=p['side'], limit=p['limit'],
                                                  placed=p['placed'], t=now, reason=reason, decision=p.get('decision'), **info))
        self.save()
        return p

    def pending(self, account, symbol, p, bid, ask, now):
        """Owner 1.11 stage 1c: a waiting limit entry is filled once the price trades at or past it (a long's limit at the bid:
        the ask comes down to it or the bid goes below it), else withdrawn at its expiry (a miss, limits.Misses)."""
        d = 1 if p['side'] == 'LONG' else -1
        lim = p['limit']
        # owner 6.11 «Уровни v5т»: like its check, the limit fills only once the price traded decision['fill_through'] past it
        thr = float((p.get('decision') or {}).get('fill_through') or 0)
        if thr:
            hit = bid <= lim * (1 - thr) if d == 1 else ask >= lim * (1 + thr)
        else:
            hit = (bid < lim or ask <= lim) if d == 1 else (ask > lim or bid >= lim)
        key = f"{account}:{symbol}:{p['placed']}"
        if hit and now < p['placed'] + self.settings.paper_limit_delay_s:   # owner 6.11: not at Binance yet (as real)
            return
        if hit:
            p.update(pending=False, opened=now, best=lim, worst=lim, fair_entry=lim)
            self.store.event('OPEN', p)
            if self.misses is not None:
                self.misses.filled(key)
            self.save()
        elif now >= p['expires']:
            self.positions[account].pop(symbol)
            self.store.event('LIMIT_MISS', dict(account=account, symbol=symbol, side=p['side'], limit=lim, placed=p['placed'],
                                                 bid=bid, ask=ask, decision=p.get('decision')))
            if self.misses is not None:
                self.misses.missed(key)
            self.save()

    def open_symbols(self):
        return {sym for book in self.positions.values() for sym in book}
