"""Safe REST checks: query-api, optionally wallet/positions. No trading actions."""
import asyncio
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.bybit_private.service import AccountService


if __name__=='__main__':
    service=AccountService()
    if '--data' in sys.argv:
        asyncio.run(service.refresh())
        print('Account:',service.status.status)
        print('Read only:','VERIFIED' if service.status.read_only_verified else 'NOT VERIFIED')
        print('Equity:',service.summary.total_equity_usd)
        print('Open USDT positions:',len(service.positions.positions) if service.positions.status=='LIVE' else 'UNAVAILABLE')
        for p in service.positions.positions:
            print(p.symbol,p.side,p.size,p.avg_entry_price,p.mark_price,p.unrealized_pnl)
        if service.status.error_code:print(service.status.error_code,service.status.error_message)
        result=service.status
    else:
        result=asyncio.run(service.check())
        print(result.model_dump_json(indent=2))
    sys.exit(0 if result.status in {'LIVE','DISABLED'} else 1)
