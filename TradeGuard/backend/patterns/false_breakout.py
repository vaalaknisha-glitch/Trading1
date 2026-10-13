from .common import event_candidate,opposite
def detect(ctx):
    return [event_candidate(ctx,'FALSE_BREAKOUT',e,opposite(e.direction),True) for e in ctx.events('FALSE_BREAKOUT')[-2:]]
