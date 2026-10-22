from backend.multi_market.dynamic_exit import apply_action,trail,protect_profit


def position(side='LONG'):
    d=1 if side=='LONG' else -1
    return dict(side=side,entry=100.,stop=100-d*2.,initial_stop=100-d*2.,best=100.,target=100+d*4.)


def test_rule_trails_two_atr_from_one_r():
    p=position();trail(p,101.,1.);protect_profit(p,101.,1.,2.,2.,.0005)
    assert p['stop']==98.  # below +1R nothing moves
    p['best']=103.;protect_profit(p,103.,1.,2.,2.,.0005)
    assert p['stop']==101.


def test_ai_trail_keeps_breakeven_from_one_r():
    for side,d in (('LONG',1),('SHORT',-1)):
        p=position(side);apply_action(p,'RIDE',100+d*1.,1.)  # 3 ATR trail, target removed
        p['best']=100+d*2.2;trail(p,100+d*2.2,1.)
        assert p['stop']==100-d*.8  # the AI trail alone would still sit in the loss zone
        protect_profit(p,100+d*2.2,1.,2.,2.,.0005)
        assert p['stop']==100*(1+d*.001)  # breakeven with both fees
        p['best']=100+d*5.;trail(p,100+d*5.,1.);protect_profit(p,100+d*5.,1.,2.,2.,.0005)
        assert p['stop']==100+d*2.  # the AI trail is tighter now and wins
