"""Descriptive trend from at least two confirmed highs AND lows."""
from .models import Swing, TrendState


def classify(swing: Swing, previous: Swing | None) -> Swing:
    label=None
    if previous is not None:
        if swing.side=='HIGH': label='HH' if swing.price>previous.price else 'LH' if swing.price<previous.price else 'EQH'
        else: label='HL' if swing.price>previous.price else 'LL' if swing.price<previous.price else 'EQL'
    return swing.model_copy(update={'classification':label})


def structural_trend(swings: list[Swing]) -> TrendState:
    highs=[s for s in swings if s.side=='HIGH'][-3:]
    lows=[s for s in swings if s.side=='LOW'][-3:]
    if len(highs)<2 or len(lows)<2:return TrendState.UNDEFINED
    rising=highs[-1].price>highs[-2].price and lows[-1].price>lows[-2].price
    falling=highs[-1].price<highs[-2].price and lows[-1].price<lows[-2].price
    if rising:
        strong=len(highs)==len(lows)==3 and highs[0].price<highs[1].price and lows[0].price<lows[1].price
        return TrendState.STRONG_BULLISH if strong else TrendState.BULLISH
    if falling:
        strong=len(highs)==len(lows)==3 and highs[0].price>highs[1].price and lows[0].price>lows[1].price
        return TrendState.STRONG_BEARISH if strong else TrendState.BEARISH
    return TrendState.RANGE
