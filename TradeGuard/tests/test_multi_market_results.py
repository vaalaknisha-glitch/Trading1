from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.multi_market import service
from backend.multi_market.results import paper_results
from backend.multi_market.store import Store, dump


@pytest.fixture
def store(tmp_path):
    s=Store(tmp_path/'state.sqlite')
    yield s
    s.db.close()


def trade(store,symbol='A',pnl=1.,fees=.1,quality='OBSERVED_QUOTES',closed=20.,mode=None):
    body=dict(symbol=symbol,side='LONG',opened=10.,closed=closed,pnl=pnl,fees=fees,quality=quality)
    if mode is not None:body['decision']={'mode':mode}
    with store.db:
        store.db.execute('INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',
            (symbol,10.,closed,dump(body)))


def test_totals_use_all_history_and_fees_are_not_subtracted_twice(store):
    for _ in range(120):trade(store)
    trade(store,'B',-2.,.2,'GAPPED',30.)
    trade(store,'B',0.,0.,closed=40.)
    report=paper_results(store.db)
    assert len(store.trades())==100
    assert report['totals']['trades']==122
    assert len(report['history']['trades'])==50
    assert report['totals']['net_pnl']==pytest.approx(118.)
    assert report['totals']['fees']==pytest.approx(12.2)
    assert report['totals']['win_rate']==pytest.approx(120/122)
    a,b=report['by_symbol']
    assert a['net_pnl']==120 and a['trades']==120
    assert b['wins']==0 and b['losses']==1 and b['breakeven']==1
    assert b['gapped_trades']==1 and b['observed_trades']==1
    assert b['observed_net_pnl']==0
    assert report['totals']['first_closed']==20 and report['totals']['last_closed']==40
    assert sum(r['net_pnl'] for r in report['by_symbol'])==report['totals']['net_pnl']


def test_history_filter_does_not_shrink_all_time_summary(store):
    trade(store,'A');trade(store,'B',-2)
    report=paper_results(store.db,symbol=' a ')
    assert report['history']['total']==1 and report['history']['symbol']=='A'
    assert report['history']['trades'][0]['symbol']=='A'
    assert report['totals']['trades']==2 and len(report['by_symbol'])==2
    assert paper_results(store.db,symbol="' OR 1=1 --")['history']['total']==0


def test_pagination_anchor_avoids_duplicates_when_new_trade_closes(store):
    for _ in range(5):trade(store)
    first=paper_results(store.db,limit=2)
    assert [t['id'] for t in first['history']['trades']]==[5,4]
    trade(store)
    second=paper_results(store.db,limit=2,offset=2,snapshot_id=first['history']['snapshot_id'])
    third=paper_results(store.db,limit=2,offset=4,snapshot_id=first['history']['snapshot_id'])
    assert [t['id'] for t in second['history']['trades']]==[3,2]
    assert [t['id'] for t in third['history']['trades']]==[1]
    assert second['history']['total']==5 and second['totals']['trades']==6
    assert paper_results(store.db,limit=2)['history']['trades'][0]['id']==6


@pytest.mark.parametrize('value',[None,'missing',float('inf')])
def test_missing_money_and_quality_are_not_zero(store,value):
    trade(store,pnl=value,fees=value,quality=None)
    result=paper_results(store.db)['totals']
    assert result['net_pnl'] is None and result['fees'] is None
    assert result['average_pnl'] is None and result['win_rate'] is None
    assert result['missing_pnl']==result['missing_fees']==1
    assert result['unknown_quality_trades']==1
    assert result['observed_net_pnl'] is None
    assert result['wins']==result['losses']==result['breakeven']==0


def test_empty_and_unclosed_records_are_not_trades(store):
    trade(store,closed=None)
    r=paper_results(store.db)
    assert r['totals']['trades']==0 and r['totals']['net_pnl']==0
    assert r['totals']['win_rate'] is None and r['totals']['average_pnl'] is None
    assert r['totals']['first_closed'] is None
    assert r['by_symbol']==[] and r['history']['trades']==[]


def test_results_are_read_only_and_do_not_include_real_ledger(store):
    trade(store)
    store.set('real_trades',[{'symbol':'B','pnl':10000}])
    before=store.db.total_changes
    assert paper_results(store.db)['totals']['net_pnl']==1
    assert store.db.total_changes==before


def test_api_is_read_only_with_bounded_pagination(store,monkeypatch):
    trade(store)
    monkeypatch.setattr(service,'service',SimpleNamespace(store=store))
    client=TestClient(service.app)  # no lifespan: no feeds/training/trading processes
    assert client.get('/api/paper/results').json()['totals']['trades']==1
    for query in ('limit=0','limit=101','offset=-1','snapshot_id=-1','symbol='+'A'*41):
        assert client.get('/api/paper/results?'+query).status_code==422
    changes=store.db.total_changes
    # Existing POST /api/paper/{enabled} rejects "results" as an invalid boolean.
    assert client.post('/api/paper/results',headers={'origin':'http://127.0.0.1:8780'}).status_code==422
    assert store.db.total_changes==changes


def test_entry_groups_reconcile_over_all_history_and_keep_unknown_separate(store):
    for _ in range(120):trade(store,mode='EXPLORATION')
    trade(store,pnl=-2.,fees=.2,quality='GAPPED',mode='LEARNED_ENTRY')
    trade(store,pnl=0.,fees=0.,mode='LEARNED_ENTRY')
    trade(store,pnl=3.)
    trade(store,pnl=-4.,mode='FUTURE_MODE')
    report=paper_results(store.db,limit=1,symbol='ABSENT')
    research,learned,unknown=report['by_entry_mode']
    assert research['trades']==120 and research['net_pnl']==120
    assert learned['trades']==2 and learned['net_pnl']==-2
    assert learned['gapped_trades']==1 and learned['observed_net_pnl']==0
    assert unknown['trades']==2 and unknown['net_pnl']==-1
    for key in ('trades','wins','losses','breakeven','net_pnl','fees'):
        assert sum(g[key] for g in report['by_entry_mode'])==pytest.approx(report['totals'][key])
    assert report['history']['total']==0 # History filter never changes these groups.


def test_last_24h_groups_use_close_time_with_inclusive_boundary_and_no_future(store):
    trade(store,closed=99999,mode='EXPLORATION')
    trade(store,closed=100000,mode='EXPLORATION')
    trade(store,closed=186400,mode='LEARNED_ENTRY')
    trade(store,closed=186401,mode='LEARNED_ENTRY')
    report=paper_results(store.db,asof=186400)
    assert report['totals']['trades']==3
    assert report['last_24h']['since']==100000
    assert report['last_24h']['totals']['trades']==2
    assert [r['trades'] for r in report['last_24h']['by_entry_mode']]==[1,1,0]
    assert len(report['history']['trades'])==3


def test_missing_financials_are_unavailable_only_in_affected_group(store):
    trade(store,pnl=None,fees=None,mode='EXPLORATION')
    trade(store,pnl=2,fees=.3,mode='LEARNED_ENTRY')
    r=paper_results(store.db)
    assert r['totals']['net_pnl'] is None
    assert r['by_entry_mode'][0]['net_pnl'] is None
    assert r['by_entry_mode'][0]['win_rate'] is None
    assert r['by_entry_mode'][1]['net_pnl']==2
    assert r['by_entry_mode'][1]['fees']==.3
    assert r['by_entry_mode'][2]['trades']==0
    assert r['by_entry_mode'][2]['win_rate'] is None


def test_exit_reason_or_model_metadata_never_infers_entry_route(store):
    body=dict(pnl=1,fees=.1,quality='OBSERVED_QUOTES',reason='LEARNED_EXIT',
              decision={'long':.9,'model_created_action':123},entry_mode='LEARNED_ENTRY')
    with store.db:store.db.execute('INSERT INTO trades(symbol,opened,closed,body) VALUES (?,?,?,?)',('A',1,20,dump(body)))
    report=paper_results(store.db)
    assert [r['trades'] for r in report['by_entry_mode']]==[0,0,1]


def test_group_api_and_last_24h_are_read_only(store,monkeypatch):
    trade(store,mode='LEARNED_ENTRY')
    monkeypatch.setattr(service,'service',SimpleNamespace(store=store))
    before=store.db.total_changes
    response=TestClient(service.app).get('/api/paper/results')
    assert response.status_code==200
    assert response.json()['by_entry_mode'][1]['trades']==1
    assert 'last_24h' in response.json()
    assert store.db.total_changes==before


