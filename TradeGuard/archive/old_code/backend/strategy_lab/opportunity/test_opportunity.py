from datetime import datetime,timedelta,timezone
import math
import polars as pl
import pytest
from backend.market.models import Candle
from .features import features
from .outcomes import outcomes,LabelConfig
from .evidence import Evidence

T=datetime(2026,1,1,tzinfo=timezone.utc)


def candles(tf,n=240):
    minutes={'5m':5,'15m':15,'1h':60}[tf]
    return [Candle(symbol='ADAUSDT',interval=str(minutes),timestamp=T+timedelta(minutes=minutes*i),
        open=100+math.sin(i),high=102+math.sin(i),low=98+math.sin(i),close=100+math.sin(i),volume=10+i,confirmed=True) for i in range(n)]


def minutes(highs,lows=None):
    return pl.DataFrame(dict(timestamp=[T+timedelta(minutes=i) for i in range(len(highs))],high=highs,low=lows or [100.]*len(highs)))


def label(frame,config=LabelConfig((3,),2,1),atr=1):
    return outcomes([int(T.timestamp())],[100],[atr],frame,config).to_dicts()[0]


def test_labels_positive_negative_neutral_and_ambiguity():
    assert label(minutes([102.,100.,100.]))['o_3m_long_label']=='POSITIVE'
    assert label(minutes([100.,102.,100.],[99.,100.,100.]))['o_3m_long_label']=='NEGATIVE'
    assert label(minutes([100.,100.,100.]))['o_3m_long_label']=='NEUTRAL'
    assert label(minutes([102.,100.,100.],[99.,100.,100.]))['o_3m_long_label']=='AMBIGUOUS'
    assert label(minutes([100.,100.,100.],[98.,100.,100.]))['o_3m_short_label']=='POSITIVE'


def test_outcome_extrema_and_hit_time():
    r=label(minutes([100.,103.,102.],[100.,100.,99.]))
    assert r['o_3m_long_mfe_atr']==3 and r['o_3m_long_mae_atr']==1
    assert r['o_3m_long_time_to_favorable_s']==120 and r['o_3m_long_time_to_adverse_s']==180


def test_incomplete_gap_and_missing_atr_not_negative():
    assert label(minutes([102.]))['o_3m_long_label']=='INCOMPLETE'
    assert label(minutes([102.,100.,100.]).slice(1))['o_3m_long_mfe_atr'] is None
    r=label(minutes([100.,100.,100.]),atr=float('nan'))
    assert r['o_3m_long_label']=='ATR_UNAVAILABLE' and r['o_3m_long_mfe_atr'] is None


def test_closed_htf_and_confirmed_structure_no_lookahead():
    data={tf:candles(tf) for tf in ('5m','15m','1h')};at=T+timedelta(hours=13,minutes=10)
    whole=features(data).filter(pl.col('timestamp')<=at)
    prefix={tf:[c for c in cs if c.timestamp+timedelta(minutes=int(c.interval))<=at] for tf,cs in data.items()}
    partial=features(prefix)
    assert whole.to_dicts()==partial.to_dicts()
    for row in whole.to_dicts():
        for key,value in row.items():
            if value is not None and (key.endswith('confirmed_at') or key.endswith('source_close')):assert value<=row['timestamp']
    changed={tf:[c.model_copy(update={'close':c.close+50,'high':c.high+50,'open':c.open+50,'low':c.low+50}) if c.timestamp>=at else c for c in cs] for tf,cs in data.items()}
    assert features(changed).filter(pl.col('timestamp')<=at).to_dicts()==whole.to_dicts()


def test_future_labels_change_features_do_not():
    data={tf:candles(tf,60) for tf in ('5m','15m','1h')};before=features(data)
    a=label(minutes([100.,100.,100.]));b=label(minutes([103.,100.,100.]))
    assert a['o_3m_long_label']!=b['o_3m_long_label']
    assert before.equals(features(data))


def test_unconfirmed_candle_excluded():
    data={tf:candles(tf,50) for tf in ('5m','15m','1h')}
    expected=features(data)
    for tf in data:
        c=data[tf][-1];data[tf].append(c.model_copy(update={'timestamp':c.timestamp+timedelta(minutes=int(c.interval)),'confirmed':False}))
    assert expected.equals(features(data))


def test_missing_evidence_and_future_observations():
    e=Evidence([]);e.oi[int(T.timestamp())+300]=123
    r=e.at(T);assert r['f_oi'] is None and r['f_delta_5m'] is None and r['f_cvd_utc_day'] is None
    assert r['q_orderflow']=='UNAVAILABLE'
    assert e.at(T+timedelta(minutes=5))['f_oi']==123
    assert e.at(T+timedelta(minutes=10))['f_oi'] is None


def test_label_parameters_independent():
    m=minutes([101.5,100.,100.]);assert label(m)['o_3m_long_label']=='NEUTRAL'
    assert label(m,LabelConfig((3,),1,1))['o_3m_long_label']=='POSITIVE'
    with pytest.raises(ValueError):LabelConfig((30,),0,1)


def test_archived_flow_future_isolation_and_midnight(tmp_path):
    import json
    (tmp_path/'minutes').mkdir()
    (tmp_path/'request.json').write_text(json.dumps({'symbol':'ADAUSDT'}))
    (tmp_path/'oi.json').write_text('[]')
    def bucket(i,delta):return dict(timestamp=(T+timedelta(minutes=i)).isoformat(),delta=delta,buy_volume=max(delta,0),sell_volume=max(-delta,0),trade_count=1)
    day=dict(date='2026-01-01',symbol='ADAUSDT',extracted=100,sha256='validated-fixture',buckets=[bucket(1,2),bucket(7,9)])
    path=tmp_path/'minutes'/'2026-01-01.json';path.write_text(json.dumps(day))
    first=Evidence([tmp_path]);at=T+timedelta(minutes=5)
    assert first.at(at)['f_delta_5m']==2 and first.at(at)['f_cvd_utc_day']==2
    day['buckets'][1]=bucket(7,1000);path.write_text(json.dumps(day))
    assert Evidence([tmp_path]).at(at)==first.at(at)
    assert first.at(T+timedelta(days=1))['f_cvd_utc_day']==11
    assert first.at(T+timedelta(days=1,minutes=5))['f_cvd_utc_day'] is None
    assert first.at(T+timedelta(minutes=15))['f_delta_5m']==0  # covered, genuinely empty
