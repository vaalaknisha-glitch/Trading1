import json
import sqlite3

import numpy as np
import polars as pl
import pytest

from backend.multi_market.extended_features import Observation,build,EXTRA_NAMES
from backend.multi_market.extended_dataset import Dataset,live_observation

T=1_800_000_000.
CORE={'f_5m_atr_fraction':.01,'f_5m_return_atr_3':2.,'f_5m_rsi':50.}


def observation(context=None,**kw):
    args=dict(symbol='TESTUSDT',candle_closed_at=T,available_at=T+10,price=100.,core=CORE.copy(),context=context or {})
    args.update(kw)
    return Observation(**args)


def test_missing_is_not_zero_and_schema_deterministic():
    a=build(observation());b=build(observation())
    assert a==b
    assert list(a.values)==EXTRA_NAMES
    assert all(v is None for v in a.values.values())
    assert a.entry_not_before==T+60


@pytest.mark.parametrize('change',[dict(available_at=None),dict(available_at=T-1),dict(available_at=T+91),dict(core={'o_mfe':5}),dict(price=float('nan'))])
def test_invalid_core_rejected(change):
    with pytest.raises(ValueError):build(observation(**change))


def test_oi_time_and_receipt_guard():
    derivatives=dict(observed_at=T,oi=dict(quality='REST_OBSERVED',received_at=T+11,
        data=dict(time=T,openInterest='123')))
    assert build(observation({'derivatives':derivatives})).values['e_oi_units'] is None
    derivatives['oi']['received_at']=T+9
    assert build(observation({'derivatives':derivatives})).values['e_oi_units']==123
    derivatives['oi']['data']['time']=T+20
    assert build(observation({'derivatives':derivatives})).values['e_oi_units'] is None


def test_oi_changes_use_only_contiguous_past_history():
    rows=[dict(timestamp=T-i*300,sumOpenInterest=100-i) for i in range(25)]
    ctx={'derivatives':dict(observed_at=T,oi_history=dict(quality='REST_OBSERVED',data=rows))}
    a=build(observation(ctx)).values
    assert a['e_oi_change_5m']==pytest.approx(100/99-1)
    assert a['e_oi_zscore_2h'] is not None
    rows.append(dict(timestamp=T+300,sumOpenInterest=9999))
    assert build(observation(ctx)).values==a
    rows.pop(3)
    assert build(observation(ctx)).values['e_oi_zscore_2h'] is None


def test_gapped_cvd_excluded_but_observed_zero_delta_valid():
    ctx={'flow':dict(quality='GAPPED',last=T+5,cvd=999,delta_quality='OBSERVED_WINDOW',delta_5m=0,volume_5m=10,trade_count_5m=20)}
    snap=build(observation(ctx))
    assert snap.values['e_flow_cvd_units'] is None
    assert snap.values['e_flow_delta_5m_units']==0
    assert snap.values['e_flow_delta_fraction_5m']==0
    assert snap.quality['flow']['state']=='GAPPED'
    ctx['flow']['delta_quality']='INCOMPLETE'
    assert build(observation(ctx)).values['e_flow_delta_5m_units'] is None


def test_partial_book_excludes_incomplete_notionals():
    window=dict(quality='PARTIAL',bid_notional=50,ask_notional=100,imbalance=-.33)
    ctx={'book':dict(quality='SAMPLED_SNAPSHOT',observed_at=T,windows={'0.0025':window})}
    a=build(observation(ctx))
    assert a.values['e_book_bid_usdt_025'] is None
    window['quality']='SNAPSHOT'
    assert build(observation(ctx)).values['e_book_bid_usdt_025']==50
    ctx['book']['observed_at']=T+11
    assert build(observation(ctx)).values['e_book_bid_usdt_025'] is None


def test_liquidation_zero_requires_observation_window():
    ctx=dict(observed_at=T,liquidations=dict(quality='PARTIAL',observed_notional=0))
    assert build(observation(ctx)).values['e_liquidations_observed_total_1h_usdt'] is None
    ctx['liquidations']['window_ready_1h']=True
    assert build(observation(ctx)).values['e_liquidations_observed_total_1h_usdt']==0
    ctx['liquidations']['quality']='INITIALIZING'
    assert build(observation(ctx)).values['e_liquidations_observed_total_1h_usdt'] is None


def test_pattern_confirmation_cannot_be_backdated():
    p=dict(pattern_type='BREAKOUT_RETEST',timestamp=T-300,confirmed_at=T+1,state='CONFIRMED',direction='BULLISH')
    a=build(observation({'patterns':[p]}))
    assert a.values['e_patterns_breakout_retest_confirmed'] is None
    p['confirmed_at']=T
    a=build(observation({'patterns':[p]}))
    assert a.values['e_patterns_breakout_retest_confirmed']==1
    assert a.values['e_patterns_oi_expansion_count'] is None
    assert a.values['e_patterns_breakout_retest_quality_max'] is None


def test_cross_uses_availability_not_candle_timestamp():
    ref=observation(symbol='BTCUSDT',available_at=T+11)
    assert build(observation(),{'BTCUSDT':ref}).values['e_cross_btc_5m_rsi'] is None
    ref.available_at=T+9
    a=build(observation(),{'BTCUSDT':ref})
    assert a.values['e_cross_btc_5m_rsi']==50
    ref.candle_closed_at=T+300
    assert build(observation(),{'BTCUSDT':ref}).values['e_cross_btc_5m_rsi'] is None


def test_live_closed_htf_and_trade_profile():
    payload=dict(symbol='TESTUSDT',t=T,price=100.,features=CORE,
        flow=dict(quality='GAPPED',last=T,delta_quality='OBSERVED_WINDOW',delta_5m=0,profile_method='TRADE_BASED',
            profile=[dict(price=99,volume=3),dict(price=101,volume=1)]),
        frames={'60':{'timestamp':T-3600}})
    a=build(live_observation(payload,T+10))
    assert a.values['e_flow_profile_vwap_distance_atr']==.5
    assert a.values['e_flow_profile_largest_bin_fraction']==.75
    payload['frames']['60']['timestamp']=T
    with pytest.raises(ValueError,match='Unclosed'):live_observation(payload,T+10)


def fixture_source(path):
    db=sqlite3.connect(path)
    db.executescript('CREATE TABLE decisions(symbol TEXT,t REAL,body TEXT); CREATE TABLE samples(symbol TEXT,t REAL,price REAL,features TEXT);')
    for i in range(3):
        t=T+i*300
        db.execute('INSERT INTO samples VALUES (?,?,?,?)',('TESTUSDT',t,100,json.dumps(CORE)))
        ctx=dict(observed_at=t+10,patterns=[],flow=dict(quality='GAPPED',last=t,cvd=100,profile=[dict(price=100,volume=50)]))
        db.execute('INSERT INTO decisions VALUES (?,?,?)',('TESTUSDT',t,json.dumps(dict(context=ctx,prediction={'future_result':999}))))
    db.commit();db.close()


def test_readonly_resume_batch_match_and_export_dedup(tmp_path):
    source=tmp_path/'state.sqlite';fixture_source(source)
    before=source.read_bytes()
    a=Dataset(source,tmp_path/'a');b=Dataset(source,tmp_path/'b')
    try:
        with pytest.raises(sqlite3.OperationalError):a.src.execute('DELETE FROM samples')
        assert a.backfill(1)['saved']==1
        assert a.backfill()['saved']==2
        assert a.backfill()['saved']==0
        b.backfill()
        ar=a.export();br=b.export()
        assert ar['dataset_sha256']==br['dataset_sha256']
        a.save(observation({'patterns':[]},available_at=T+20,source='LIVE_CAPTURE'))
        a.db.commit();a.export()
        df=pl.read_parquet(tmp_path/'a/dataset.parquet')
        assert df.height==3
        assert df['available_at'][0]==T+20
        assert df['entry_not_before'][0]==T+60
        assert df['source'][0]=='LIVE_CAPTURE'
        assert df['e_flow_cvd_units'].null_count()==3
        assert not any(n.startswith('o_') for n in df.columns)
        assert (df['closed_1h_through']<=df['candle_closed_at']).all()
        assert source.read_bytes()==before
    finally:a.close();b.close()


def test_unknown_nan_and_outcome_context_do_not_change_features():
    a=build(observation({'future_outcome':1}))
    b=build(observation({'future_outcome':-99}))
    assert a.values==b.values
    assert all(not isinstance(v,float) or np.isfinite(v) for v in a.values.values())
