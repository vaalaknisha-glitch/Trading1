"""Validate the running local Phase 5 API against actual public observations."""
import json
from datetime import datetime,timezone
from pathlib import Path
import httpx


def run():
    samples=[]
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=120) as client:
        for symbol in ['BTCUSDT','ETHUSDT','LSKUSDT']:
            response=client.get(f'/markets/{symbol}/decision',params={'setup_interval':'15','entry_interval':'5'})
            response.raise_for_status();d=response.json()
            response=client.get(f'/markets/{symbol}/patterns',params={'setup_interval':'15','entry_interval':'5'})
            response.raise_for_status();patterns=response.json()
            assert d['symbol']==symbol and isinstance(patterns,list)
            assert len(d['groups'])==10
            for key in ['market_score','setup_score','entry_score','reversal_watch_score','reversal_confirmation_score']:
                assert d[key] is None or 0<=d[key]<=100
            assert all(key in d for key in ['evidence_for','evidence_against','waiting_for'])
            for group in d['groups']:
                if not group['available']:assert group['value'] is None
            if 'orderbook' in d['data_quality']['disabled']:assert d['entry_score'] is None and d['opportunity_state']=='NO_ENTRY'
            if d['data_quality']['disabled'].get('order_flow')=='GAPPED':
                assert any(g['code']=='CVD_GAPPED' for g in d['hard_gates'])
                assert not next(g for g in d['groups'] if g['group']=='ORDER_FLOW')['available']
            assert all(p['direction'] in ['BULLISH','BEARISH','NEUTRAL'] for p in patterns)
            samples.append(d)
            print(json.dumps({'symbol':symbol,'opportunity':d['opportunity_state'],'market':d['market_score'],'setup':d['setup_score'],'entry':d['entry_score'],'quality':d['data_quality'],'gates':[g['code'] for g in d['hard_gates']],'patterns':len(patterns)}),flush=True)
    report={'status':'PASS','checked_at':datetime.now(timezone.utc).isoformat(),'samples':samples}
    Path('docs/phase5-live.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':run()
