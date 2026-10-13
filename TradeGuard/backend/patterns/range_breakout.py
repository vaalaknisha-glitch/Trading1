from .common import event_candidate
def detect(ctx):
    return [event_candidate(ctx,'RANGE_BREAKOUT',e) for e in ctx.events('RANGE_BREAK')[-2:] if e.level is not None and ctx.holds(e.level,e.direction)]
