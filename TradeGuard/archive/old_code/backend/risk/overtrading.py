from .models import BehaviorResult

def detect(session,profile,config):
    evidence=[];score=0
    if session.trades_today>=profile.max_trades_per_day:evidence.append('MAX_TRADES_PER_DAY');score+=50
    if session.trades_per_hour>=config.max_trades_per_hour:evidence.append('HIGH_HOURLY_FREQUENCY');score+=35
    if session.minutes_since_last_trade is not None and session.minutes_since_last_trade<config.rapid_trade_minutes:evidence.append('SHORT_INTERVAL_BETWEEN_ENTRIES');score+=15
    return BehaviorResult(score=min(100,score),state='OVERTRADING' if score>=50 else 'ELEVATED' if score else 'NORMAL',evidence=tuple(evidence),measurements={'trades_per_hour':session.trades_per_hour,'trade_number_today':session.trades_today+1,'minutes_since_last_trade':session.minutes_since_last_trade,'frequency_after_losses':session.frequency_after_losses,'frequency_after_wins':session.frequency_after_wins})
