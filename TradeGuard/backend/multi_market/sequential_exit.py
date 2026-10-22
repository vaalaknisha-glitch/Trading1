"""Causal exit rollouts: one action now, frozen policy at every later closed 5m.

Historical minute OHLC is an execution approximation, not a quote replay. Future
prices are used only for labels. These functions never touch live state or models.
"""
import copy
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .dynamic_exit import ACTIONS, apply_action, target_hit
from .experience import close_r, new_episode
from .exit_learning import minute_step, state_vector


class IncompletePath(ValueError):
    pass


class UnsupportedDecision(ValueError):
    pass


def check_tradable(price, atr, config):
    """Labels only from entries the scanner itself could open (service.py entry filters).
    With ATR near 0 the stop sits at the entry price and one trade's result reached millions of R."""
    if atr / price < 2 * (config.fee + config.slippage):
        raise IncompletePath('ATR below modelled costs')
    if config.initial_atr * atr / price > config.max_stop_pct:
        raise IncompletePath('Stop beyond max_stop_pct')


@dataclass
class MarketPath:
    minutes: np.ndarray
    times: np.ndarray
    x: np.ndarray
    names: list

    def __post_init__(self):
        if len(self.minutes) == 0 or len(self.times) == 0:
            raise IncompletePath('Empty market data')
        if np.any(np.diff(self.minutes[:, 0]) <= 0) or np.any(np.diff(self.times) <= 0):
            raise IncompletePath('Unordered market data')
        if self.x.shape != (len(self.times), len(self.names)) or np.any(self.times % 300):
            raise ValueError('Closed 5m feature schema mismatch')
        self.known = np.searchsorted(self.times, self.minutes[:, 0], side='right') - 1
        self.feature_close = np.searchsorted(self.minutes[:, 0], self.times) - 1
        self.atr_column = self.names.index('f_5m_atr_fraction')
        self._contexts = {}

    def context(self, j):
        k = int(self.known[j])
        if k < 0 or self.feature_close[k] < 0:
            raise IncompletePath('No closed feature history')
        if self.minutes[j, 0] - self.times[k] >= 300:
            raise IncompletePath('Missing closed feature candle')
        if k not in self._contexts:
            a = float(self.x[k, self.atr_column] * self.minutes[self.feature_close[k], 4])
            if not np.isfinite(a) or a <= 0:
                raise IncompletePath('ATR unavailable')
            self._contexts[k] = (dict(zip(self.names, self.x[k].tolist())), a, float(self.times[k]))
        f, a, t = self._contexts[k]
        return dict(f), a, t

    def horizon(self, p, start):
        expiry = p['opened'] + p['config']['max_hold_hours'] * 3600
        now = float(self.minutes[start, 0])
        if now < p['opened'] or expiry <= now or expiry % 60:
            raise IncompletePath('Invalid or expired horizon')
        end = int(np.searchsorted(self.minutes[:, 0], expiry))
        expected = np.arange(now, expiry, 60)
        if not np.array_equal(self.minutes[start:end, 0], expected):
            raise IncompletePath('Incomplete or gapped minute horizon')
        prices = self.minutes[start:end, 1:5]
        if not np.isfinite(prices).all() or np.any(prices <= 0):
            raise IncompletePath('Missing or invalid OHLC prices')
        return end


class BatchedPolicy:
    """Same state vector, missingness, action ordering and argmax as ExitPolicy."""
    def __init__(self, bundle):
        self.bundle = bundle

    def decide_many(self, features, positions, price, now, atr):
        if not positions:
            return []
        if any(p.get('quality') != 'OBSERVED_QUOTES' for p in positions):
            raise UnsupportedDecision('Unobserved position state')
        x = np.asarray([state_vector(features, self.bundle['names'], p, price, now, atr)
                        for p in positions], dtype=float)
        keys = list(self.bundle['models'])
        if set(keys) != set(ACTIONS[:-1]):
            raise UnsupportedDecision('Incomplete policy heads')
        with threadpool_limits(limits=2):
            values = np.column_stack([self.bundle['models'][a].predict(x) for a in keys]
                                     + [np.zeros(len(x))])
        if not np.isfinite(values).all():
            raise UnsupportedDecision('Nonfinite policy values')
        keys.append('CLOSE')
        return [dict(action=keys[int(i)]) for i in values.argmax(axis=1)]


def decisions(policy, f, positions, price, now, atr):
    if hasattr(policy, 'decide_many'):
        result = policy.decide_many(f, positions, price, now, atr)
    else:
        result = [policy.decide(f, p, price, now, atr, research=True) for p in positions]
    if len(result) != len(positions) or any(not r or r.get('action') not in ACTIONS for r in result):
        raise UnsupportedDecision('Policy decision unavailable')
    return result


def rollouts(market, positions, start, policy, *, first_actions=None, collect=False):
    """Batch branches of one original entry, with independent state per branch."""
    # deepcopy(list) preserves aliases when the caller passes [position] * N.
    # Every counterfactual must own a genuinely independent position state.
    ps = [copy.deepcopy(p) for p in positions]
    ends = [market.horizon(p, start) for p in ps]
    forced = first_actions or [None] * len(ps)
    if len(forced) != len(ps):
        raise ValueError('Branch count mismatch')
    results = [None] * len(ps)
    states = [[] for _ in ps]
    actions = [{} for _ in ps]

    def finish(i, reward, reason, closed):
        results[i] = dict(reward=float(reward), reason=reason, closed=float(closed),
                          states=states[i], actions=actions[i])

    for j in range(start, max(ends)):
        row = market.minutes[j]
        now, price = map(float, row[:2])
        f, atr, feature_t = market.context(j)
        requested = []
        for i, p in enumerate(ps):
            if results[i] is not None:
                continue
            if p.get('quality') != 'OBSERVED_QUOTES':
                raise UnsupportedDecision('Unobserved position state')
            # Old barriers at the open outrank even a forced action.
            reason = ('STOP' if p['d'] * (price - p['stop']) <= 0 else
                      'TARGET' if target_hit(p, price) else
                      'TIME' if now >= p['opened'] + p['config']['max_hold_hours'] * 3600 else None)
            if reason:
                finish(i, close_r(p, price), reason, now)
                continue
            eligible = now % 300 == 0 and now - p['opened'] >= 300
            if j == start and forced[i] is not None and not eligible:
                raise ValueError('Forced action outside a closed 5m decision')
            if eligible:
                if collect:
                    states[i].append(dict(t=now, feature_t=feature_t, index=j,
                                          x=state_vector(f, market.names, p, price, now, atr),
                                          position=copy.deepcopy(p)))
                if j == start and forced[i] is not None:
                    action = forced[i]
                    if action not in ACTIONS:
                        raise ValueError('Unknown forced action')
                    actions[i][action] = actions[i].get(action, 0) + 1
                    if action == 'CLOSE':
                        finish(i, close_r(p, price), 'LEARNED_EXIT', now)
                    else:
                        apply_action(p, action, price, atr)
                else:
                    requested.append(i)
        selected = decisions(policy, f, [ps[i] for i in requested], price, now, atr) if requested else []
        for i, decision in zip(requested, selected):
            action = decision['action']
            actions[i][action] = actions[i].get(action, 0) + 1
            if action == 'CLOSE':
                finish(i, close_r(ps[i], price), 'LEARNED_EXIT', now)
            else:
                apply_action(ps[i], action, price, atr)
        for i, p in enumerate(ps):
            if results[i] is None:
                result = minute_step(p, row, atr)
                if result:
                    finish(i, result[0], result[1], now + 60)
        if all(r is not None for r in results):
            return results
    raise IncompletePath('Unresolved terminal outcome')


def rollout(market, p, start, policy, *, first_action=None, collect=False):
    return rollouts(market, [p], start, policy, first_actions=[first_action], collect=collect)[0]


def episode(market, index, side, config, policy, *, symbol='HISTORY', collect=False):
    now = float(market.times[index])
    start = int(np.searchsorted(market.minutes[:, 0], now))
    f, atr, _ = market.context(start)
    price = float(market.minutes[start, 1])
    check_tradable(price, atr, config)
    p = new_episode(symbol, side, price, price, atr, now, config, f)
    return rollout(market, p, start, policy, collect=collect)


def episode_labels(market, index, side, config, policy, *, symbol='HISTORY'):
    observed = episode(market, index, side, config, policy, symbol=symbol, collect=True)
    opened = float(market.times[index])
    end = opened + config.max_hold_hours * 3600
    labels = []
    for state in observed.pop('states'):
        p, start = state['position'], state['index']
        price = float(market.minutes[start, 1])
        immediate = close_r(p, price)
        branches = rollouts(market, [p] * len(ACTIONS), start, policy, first_actions=ACTIONS)
        y = [b['reward'] - immediate for b in branches]
        assert y[-1] == 0.
        labels.append(dict(t=state['t'], feature_t=state['feature_t'], x=state['x'], y=y[:-1],
                           opened=opened, end=end))
    return dict(result=observed, states=labels, opened=opened, end=end)
