"""Minimal immutable confirmed-level provider, no inferred pivots."""
from datetime import datetime
from typing import Literal
from pydantic import Field, field_validator, model_validator
from backend.market.models import utc_datetime
from ..models import Model, Source


class ConfirmedLevel(Model):
    id: str
    kind: Literal['SUPPORT', 'RESISTANCE']
    price: float = Field(gt=0)
    formed_at: datetime
    confirmed_at: datetime

    @field_validator('formed_at', 'confirmed_at', mode='before')
    @classmethod
    def utc(cls, value):
        return utc_datetime(value)

    @model_validator(mode='after')
    def ordered(self):
        if self.confirmed_at < self.formed_at:
            raise ValueError('Confirmation precedes formation')
        return self


class ConfirmedLevels:
    def __init__(self, levels=()):
        self.levels = tuple(sorted(levels, key=lambda x: (x.confirmed_at, x.id)))

    def latest(self, direction, at):
        kind = 'SUPPORT' if direction == 'LONG' else 'RESISTANCE'
        eligible = [x for x in self.levels if x.kind == kind and x.confirmed_at <= at]
        return eligible[-1].price if eligible else None

    def opposing(self, direction, entry, at):
        side = 1 if direction == 'LONG' else -1
        kind = 'RESISTANCE' if direction == 'LONG' else 'SUPPORT'
        eligible = [x.price for x in self.levels if x.kind == kind and x.confirmed_at <= at and side*(x.price-entry) > 0]
        return min(eligible, key=lambda p: abs(p-entry)) if eligible else None


class Evidence:
    def __init__(self, cache, levels=None):
        self.cache = cache
        self.levels = levels or ConfirmedLevels()

    def atr(self, tf, at):
        return self.cache.value(Source(indicator='ATR', timeframe=tf), at)

    def ema(self, tf, period, at):
        return self.cache.value(Source(indicator='EMA', timeframe=tf, parameters={'period': period}), at)
