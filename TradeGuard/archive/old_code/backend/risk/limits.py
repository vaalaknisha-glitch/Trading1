def check(profile,session,sizing,plan,behavior):
    blocks=[]
    if session.daily_loss_pct is not None and session.daily_loss_pct>=profile.max_daily_loss_pct:blocks.append('DAILY_LOSS_LIMIT')
    if session.trades_today>=profile.max_trades_per_day:blocks.append('MAX_TRADES_EXCEEDED')
    if session.consecutive_losses>=profile.max_consecutive_losses:blocks.append('MAX_CONSECUTIVE_LOSSES')
    if session.cooldown_until:blocks.append('COOLDOWN_ACTIVE')
    if sizing:
        if sizing.risk_pct>profile.risk_per_trade_pct:blocks.append('RISK_TOO_LARGE')
        if session.daily_risk_pct is None:blocks.append('EQUITY_UNAVAILABLE')
        elif session.daily_risk_pct+sizing.risk_pct>profile.max_daily_risk_pct:blocks.append('DAILY_RISK_LIMIT')
        if sizing.planned_rr<profile.minimum_reward_risk:blocks.append('MINIMUM_RR_VIOLATED')
    if plan.countertrend and not profile.allow_countertrend_trades:blocks.append('COUNTERTREND_NOT_ALLOWED')
    if behavior.state=='CRITICAL':blocks.append('TRADER_RISK_CRITICAL')
    return blocks
