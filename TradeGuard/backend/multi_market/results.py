"""Read-only PAPER accounting over all persisted closed trades, never the UI tail."""
from collections import defaultdict
import json
import math
import time

ENTRY_MODES = ('EXPLORATION', 'LEARNED_ENTRY', 'UNKNOWN')


def entry_mode_metrics(rows):
    # Only the persisted entry decision identifies the route. A learned exit,
    # direction prediction or subsequent model promotion cannot relabel a trade.
    groups = {mode: [] for mode in ENTRY_MODES}
    for row in rows:
        groups[row[6] if row[6] in ENTRY_MODES else 'UNKNOWN'].append(row)
    return [dict(entry_mode=mode, **metrics(groups[mode])) for mode in ENTRY_MODES]


def finite(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def metrics(rows):
    pnls = [finite(r[3]) for r in rows]
    fees = [finite(r[4]) for r in rows]
    known = [v for v in pnls if v is not None]
    known_fees = [v for v in fees if v is not None]
    observed = [r for r in rows if r[5] == 'OBSERVED_QUOTES']
    observed_pnl = [finite(r[3]) for r in observed]
    net = math.fsum(known) if len(known) == len(rows) else None
    wins = sum(v > 0 for v in known)
    return dict(trades=len(rows), wins=wins, losses=sum(v < 0 for v in known),
        breakeven=sum(v == 0 for v in known),
        win_rate=wins/len(rows) if rows and len(known) == len(rows) else None,
        net_pnl=net, fees=math.fsum(known_fees) if len(known_fees) == len(rows) else None,
        average_pnl=net/len(rows) if rows and net is not None else None,
        observed_trades=len(observed), gapped_trades=sum(r[5] == 'GAPPED' for r in rows),
        unknown_quality_trades=sum(r[5] not in ('OBSERVED_QUOTES', 'GAPPED') for r in rows),
        observed_net_pnl=math.fsum(observed_pnl) if observed and all(v is not None for v in observed_pnl) else None,
        first_closed=min((r[2] for r in rows), default=None),
        last_closed=max((r[2] for r in rows), default=None),
        missing_pnl=len(rows)-len(known), missing_fees=len(rows)-len(known_fees))


def paper_results(db, *, symbol=None, limit=50, offset=0, snapshot_id=None, asof=None):
    if not 1 <= limit <= 100 or offset < 0 or (snapshot_id is not None and snapshot_id < 0):
        raise ValueError('Invalid history page')
    symbol = symbol.strip().upper() if symbol and symbol.strip() else None
    asof = time.time() if asof is None else float(asof)
    if not math.isfinite(asof):
        raise ValueError('Invalid report timestamp')
    # Extract only accounting fields; do not load model predictions for the whole ledger.
    rows = db.execute("""SELECT id,symbol,closed,
        CASE WHEN json_type(body,'$.pnl') IN ('integer','real') THEN json_extract(body,'$.pnl') END,
        CASE WHEN json_type(body,'$.fees') IN ('integer','real') THEN json_extract(body,'$.fees') END,
        json_extract(body,'$.quality'),
        CASE json_extract(body,'$.decision.mode')
            WHEN 'EXPLORATION' THEN 'EXPLORATION'
            WHEN 'LEARNED_ENTRY' THEN 'LEARNED_ENTRY'
            ELSE 'UNKNOWN' END
        FROM trades WHERE closed IS NOT NULL AND closed<=? ORDER BY id""", (asof,)).fetchall()
    groups = defaultdict(list)
    for row in rows:
        groups[row[1]].append(row)
    current_max = rows[-1][0] if rows else 0
    anchor = current_max if snapshot_id is None else min(snapshot_id, current_max)
    page_count = sum(r[0] <= anchor and (symbol is None or r[1] == symbol) for r in rows)
    page = db.execute('''SELECT id,body FROM trades WHERE closed IS NOT NULL AND id<=? AND closed<=?
        AND (? IS NULL OR symbol=?) ORDER BY id DESC LIMIT ? OFFSET ?''',
        (anchor, asof, symbol, symbol, limit, offset)).fetchall()
    recent = [row for row in rows if row[2] >= asof-86400]
    return dict(generated_at=asof, totals=metrics(rows),
        entry_mode_source='STORED_DECISION_MODE', by_entry_mode=entry_mode_metrics(rows),
        last_24h=dict(since=asof-86400,until=asof,totals=metrics(recent),by_entry_mode=entry_mode_metrics(recent)),
        by_symbol=[dict(symbol=s, **metrics(group)) for s, group in sorted(groups.items())],
        history=dict(symbol=symbol,total=page_count,limit=limit,offset=offset,snapshot_id=anchor,
            trades=[dict(json.loads(body), id=trade_id) for trade_id, body in page]))
