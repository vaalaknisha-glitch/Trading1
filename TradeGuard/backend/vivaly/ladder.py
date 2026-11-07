"""Owner 1.11 plan «путь к $1500», stage 1b: take and protection ladder of a «Скальп 15» trade, paper and real alike.

The coin's step is its usual 15-minute move: step = stop_pct / scalp_stop_atr15 (the stop is scalp_stop_atr15 x ATR15).
- Take: max(scalp_take_min_pct, scalp_take_steps x step) % of the price from the entry, closed when the price (bid of a
  long, ask of a short) reaches it (stage 1b at market, reason TAKE; limit orders come with stage 1c).
- Ladder, only when the take is above the minimum (owner 1.11 21:41 PC: then there is NO take, so the trailing can run;
  before, the take at scalp_take_steps closed every such trade before the +0.07 % and trailing rungs, which lie further
  out): from +scalp_take_min_pct the stop goes to break-even
  +scalp_be_net_pct % after costs; scalp_lock_steps further, to +scalp_lock_net_pct %; from there it trails
  scalp_trail_steps behind the best price. A stop only ever moves tighter.
- Minute 5 (scalp_min5_min, engine.exits_scalp): deeper than scalp_min5_deep_pct % after costs -> closed (MIN5);
  below 0 -> the take moves to break-even +scalp_be_net_pct % (TAKE_BE); the exit AI keeps deciding.
Net % after costs counts the exit's fee and slippage and the entry's fee (the entry price already holds its slippage).
Stage 1c (owner 1.11): a limit entry pays the maker fee (p['fee_in']); with scalp_limit_take the take is a resting limit
order: maker fee, no slippage, filled once the price trades past it (paper; on Binance the order itself)."""
from __future__ import annotations

EPS = 1e-9


def exit_cost(s, p=None, maker=False):
    """Fraction of the price a trade still pays after its entry fill: the entry's fee (p['fee_in'], taker when unknown)
    and the exit's: maker without slippage for a limit take, else taker plus slippage."""
    fee_in = (p or {}).get('fee_in', s.taker_fee)
    return fee_in + (s.maker_fee if maker else s.taker_fee + s.slippage)


def net_price(p, net_pct, s, maker=False):
    """Price at which the trade closes with net_pct % of the price after costs."""
    d = 1 if p['side'] == 'LONG' else -1
    return p['entry'] * (1 + d * (exit_cost(s, p, maker) + net_pct / 100))


def net_pct(p, price, s):
    d = 1 if p['side'] == 'LONG' else -1
    return (d * (price / p['entry'] - 1) - exit_cost(s, p)) * 100


def take_price(p, s):
    """Where the take stands now: the take, or break-even + scalp_be_net_pct after minute 5 went below 0 (take_be)."""
    d = 1 if p['side'] == 'LONG' else -1
    if p.get('take_be'):
        return net_price(p, s.scalp_be_net_pct, s, maker=s.scalp_limit_take)
    return p['entry'] * (1 + d * p['take_pct'] / 100)


def take_reason(p):
    """Reason of a filled take: TAKE, TAKE_BE (minute-5 break-even take) or ZERO_8H (owner 6.11 «Уровни v5т»: after 8 h
    a trade not yet +0.15 % rests its exit at the entry +0.05 %)."""
    return 'ZERO_8H' if p.get('u_zero') else 'TAKE_BE' if p.get('take_be') else 'TAKE'


def has_take(p):
    """Does the trade have a take? The minimum take (no ladder) always; a ladder trade only after minute 5 moved its take
    to break-even (take_be). Owner 1.11 21:41 PC: a ladder trade's own take is off, the trailing stop takes the profit."""
    return p.get('take_pct') is not None and (not p.get('ladder') or bool(p.get('take_be')))


def setup(p, s):
    """Take and ladder of a trade, once (kept in the position, so a restart keeps them). None when the take is off."""
    if 'take_pct' in p:
        return p
    if (p.get('decision') or {}).get('no_take'):      # owner 4.11 00:43 PC «Каскадный лонг»: only its stop and its timer
        p.update(take_pct=None, ladder=False, rung=0)
        return p
    if (p.get('decision') or {}).get('trail_pct'):     # a «Нож» trade still open when it was removed (3.11): no take, trailing
        p.update(take_pct=None, ladder=False, rung=0)
        return p
    fixed = (p.get('decision') or {}).get('fixed_take_pct')
    if fixed and p.get('entry'):                       # owner 5.11 «Шпильки на крупных монетах»: take +x % of the fill,
        p.update(take_pct=round(float(fixed), 4), ladder=False, rung=0)   # whatever its (emergency) stop
        return p
    if (s.scalp_take_min_pct is None and not s.scalp_rr and not (p.get('decision') or {}).get('rr')) or not p.get('stop_pct') or not p.get('entry'):
        p['take_pct'] = None
        return p
    step = float(p['stop_pct']) / s.scalp_stop_atr15
    rr = (p.get('decision') or {}).get('rr') or s.scalp_rr     # a rule may bring its own
    if rr:                               # owner 2.11 «1 к 3»: the take at scalp_rr x the stop, no ladder
        p.update(step_pct=round(step, 4), take_pct=round(rr * float(p['stop_pct']), 4), ladder=False, rung=0)
        return p
    take = max(s.scalp_take_min_pct, s.scalp_take_steps * step)
    p.update(step_pct=round(step, 4), take_pct=round(take, 4), ladder=take > s.scalp_take_min_pct + EPS, rung=0)
    return p


TRAIL_EVERY_S = 15     # trailing moves of the stop at most every 15 s (Binance gets no stream of stop changes; paper alike)


def update(p, price, s, now):
    """One quote (bid of a long, ask of a short) of an open trade at time now: returns (close_reason or None, new stop
    or None); a new stop also sets p['rung'] (1 break-even, 2 +0.07 %, 3 trailing). p['best'] must be marked already."""
    setup(p, s)
    if (p.get('decision') or {}).get('trail_pct') and not p.get('closing'):
        return trail_update(p, price, now)
    if p.get('take_pct') is None or p.get('closing'):
        return None, None
    d = 1 if p['side'] == 'LONG' else -1
    entry = p['entry']
    tp = p['take_price'] = take_price(p, s)
    # owner 7.11 «Шорт над EMA100 4ч»: like its check, the take fills only once the price traded decision['take_through'] past it
    thr = float((p.get('decision') or {}).get('take_through') or 0)
    tq = tp * (1 + d * thr)
    if has_take(p) and (d * (price - tq) > 0 if s.scalp_limit_take or thr else d * (price - tq) >= 0):   # a limit fills once past it
        return take_reason(p), None
    if not p.get('ladder'):
        return None, None
    best = max(d * (p['best'] / entry - 1), d * (price / entry - 1)) * 100
    first = s.scalp_take_min_pct
    second = first + s.scalp_lock_steps * p['step_pct']
    level, rung = None, 0
    if best >= first - EPS:
        level, rung = net_price(p, s.scalp_be_net_pct, s), 1
    if best >= second - EPS:
        level, rung = net_price(p, s.scalp_lock_net_pct, s), 2
        trail = entry * (1 + d * (best - s.scalp_trail_steps * p['step_pct']) / 100)
        if d * (trail - level) > 0:
            level, rung = trail, 3
    if level is None or d * (level - p['stop']) <= abs(entry) * EPS:
        return None, None
    if rung == 3 and p.get('rung') == 3 and now - p.get('ladder_t', 0) < TRAIL_EVERY_S:
        return None, None
    p['rung'], p['ladder_t'] = max(p.get('rung', 0), rung), now
    return None, level


def trail_update(p, price, now):
    """Only for a «Нож» trade still open when «Нож» was removed (owner 3.11): once the trade is decision['trail_pct'] % of
    the price in profit, the stop follows the best price at that distance; it only ever moves tighter."""
    d = 1 if p['side'] == 'LONG' else -1
    dist = float(p['decision']['trail_pct']) / 100
    best = max(p['best'], price) if d == 1 else min(p['best'], price)
    if d * (best / p['entry'] - 1) < dist - EPS:
        return None, None
    level = best * (1 - d * dist)
    if d * (level - p['stop']) <= abs(p['entry']) * EPS:
        return None, None
    every = p['decision'].get('trail_every_s') or TRAIL_EVERY_S
    if p.get('rung') == 3 and now - p.get('ladder_t', 0) < every:
        return None, None
    p['rung'], p['ladder_t'] = 3, now
    return None, level
