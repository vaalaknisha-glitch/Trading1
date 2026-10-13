import json
import pytest
from backend.multi_market.config import Settings
from backend.multi_market.store import Store
from backend.multi_market.paper import Paper
from backend.multi_market.binance_live import Live


@pytest.mark.parametrize('enabled',[False,True])
def test_paper_can_continue_after_daily_loss_without_zeroing_risk(tmp_path,enabled):
    store=Store(tmp_path/'paper.sqlite');now=200000
    with store.db:store.db.execute('INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',
        ('OLD',now-10,now,json.dumps({'pnl':-50})))
    config=Settings(paper_daily_loss_enabled=enabled)
    paper=Paper(store,config)
    assert paper.open('X','LONG',100,100,1,now,{}) is (not enabled)
    if not enabled:
        p=paper.positions['X']
        assert p['qty']>0 and p['qty']*(2+2*p['entry']*(config.fee+config.slippage))==pytest.approx(config.risk_usdt)
        assert paper.pnl_today(now)==-50
        assert paper.status(now)['daily_loss_limit'] is None
    store.db.close()

def test_paper_default_does_not_disable_real_daily_limit(tmp_path):
    config=Settings();assert not config.paper_daily_loss_enabled
    real=Live(config,tmp_path/'real.sqlite')
    assert real.daily_limit==10 and real.risk==1 and not real.armed
    real.store.db.close()
