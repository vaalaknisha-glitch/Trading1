"""Read-only inventory; retained event-time rows are not complete as-of snapshots."""
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

SOURCES={'oi':('oi:%',), 'funding':('funding:%',), 'ratio':('ratio:%',),
         'trades_delta_cvd':('trade','delta'), 'liquidations':('liquidation','liq_bucket'),
         'orderbook':(), 'walls':()}


def audit(path, symbol, start, end):
    result={}
    path=Path(path)
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) if path.exists() else None
    try:
        if db:db.execute('BEGIN')
        for source,kinds in SOURCES.items():
            rows=[]
            if db and kinds:
                rows=db.execute('SELECT kind,COUNT(*),MIN(ts),MAX(ts),COUNT(DISTINCT CAST(ts/86400 AS INT)) FROM evidence WHERE symbol=? AND ts>=? AND ts<=? AND ('+
                    ' OR '.join('kind LIKE ?' for _ in kinds)+') GROUP BY kind',
                    (symbol,start.timestamp(),end.timestamp(),*kinds)).fetchall()
            result[source]={'classification':'PARTIAL_POINT_IN_TIME' if rows else 'UNAVAILABLE',
                'used_in_replay':False,'rows':sum(r[1] for r in rows),
                'series':[dict(kind=r[0],rows=r[1],first=datetime.fromtimestamp(r[2],timezone.utc).isoformat(),
                    last=datetime.fromtimestamp(r[3],timezone.utc).isoformat(),days_with_rows=r[4]) for r in rows],
                'reason':('Event timestamps exist, but no immutable known-at snapshot/complete observation coverage; not promoted to LIVE evidence.' if rows else
                          'No persisted book snapshots/deltas/wall history.' if not kinds else 'No retained observations in requested window.')}
            result[source]['days_with_rows']=db.execute(
                'SELECT COUNT(DISTINCT CAST(ts/86400 AS INT)) FROM evidence WHERE symbol=? AND ts>=? AND ts<=? AND ('+
                ' OR '.join('kind LIKE ?' for _ in kinds)+')',(symbol,start.timestamp(),end.timestamp(),*kinds)).fetchone()[0] if rows else 0
    finally:
        if db:db.close()
    return result
