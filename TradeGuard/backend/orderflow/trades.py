"""Normalize every execution in a WS batch; sequence is not a unique trade ID."""
from .models import Trade


def normalize_trades(message):
    output = []
    for row in message.get('data', []):
        side = {'Buy': 'BUY', 'Sell': 'SELL'}[row['S']]
        price, size = float(row['p']), float(row['v'])
        output.append(Trade(symbol=row['s'], timestamp=row['T'], price=price, size=size,
                            notional=price*size, taker_side=side, trade_id=str(row['i']), sequence=row.get('seq')))
    return sorted(output, key=lambda t: (t.timestamp, t.trade_id))
