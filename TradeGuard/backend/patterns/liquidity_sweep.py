from .common import event_candidate
def detect(ctx):
    return [event_candidate(ctx,'LIQUIDITY_SWEEP',e,needs_structure=True) for e in ctx.events('LIQUIDITY_SWEEP')[-2:]]
