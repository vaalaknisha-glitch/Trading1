import io
from zipfile import ZipFile
import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from backend.ada_bot.sequence_learning import opportunity_prior_year as experiment


@pytest.mark.parametrize('header',[True,False])
def test_official_archive_columns_and_millisecond_time(header):
    content=('open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n' if header else '')
    content+='1727395200000,1,1.2,0.8,1.1,100,1727395259999,105,12,40,42,0\n'
    buf=io.BytesIO()
    with ZipFile(buf,'w') as z:z.writestr('ADAUSDT-1m-2024-09.csv',content)
    a=experiment.decode_archive(buf.getvalue())
    np.testing.assert_array_equal(a,[[1727395200,1,1.2,.8,1.1,100,12,40]])
    experiment.validate_minutes(a,1727395200,1727395260)


def test_reject_gaps_and_fake_volume():
    a=np.array([[0,1,1.2,.8,1,100,12,40],[60,1,1.2,.8,1,100,12,40]],dtype=float)
    experiment.validate_minutes(a,0,120)
    gap=a.copy();gap[1,0]=120
    with pytest.raises(ValueError,match='GAP'):experiment.validate_minutes(gap,0,120)
    bad=a.copy();bad[1,7]=101
    with pytest.raises(ValueError,match='INVALID'):experiment.validate_minutes(bad,0,120)


def test_fixed_training_does_not_read_later_rows_and_resumes(tmp_path,monkeypatch):
    rng=np.random.default_rng(77);x=rng.normal(size=(240,3));y=np.ones((240,3,3),dtype=np.float32)
    y[:,:,0]=np.where(x[:,:3]>0,1,-1)
    monkeypatch.setattr(experiment,'CONFIG',dict(max_iter=3,max_leaf_nodes=3,min_samples_leaf=10,early_stopping=False,random_state=4))
    with threadpool_limits(limits=2):
        first=tmp_path/'first';first.mkdir();second=tmp_path/'second';second.mkdir()
        a,ra=experiment.train_fixed(x,y,np.arange(150),first,lambda s:None)
        probe=np.column_stack([m.predict_proba(x[:20])[:,1] for m in a])
        x[150:]=1e8;y[150:]=-y[150:]
        b,rb=experiment.train_fixed(x,y,np.arange(150),second,lambda s:None)
        again,records=experiment.train_fixed(x,y,np.arange(150),first,lambda s:None)
        for models in (b,again):
            np.testing.assert_array_equal(probe,np.column_stack([m.predict_proba(x[:20])[:,1] for m in models]))
    assert records==ra


def test_constant_probabilities_have_no_claimed_top_lift():
    y=np.zeros((100,3,3));y[:20,:,0]=1
    rows=experiment.metrics_with_ties(y,np.full((100,3),.2),np.full(3,.2))
    assert all(t['lift'] is None and not t['available'] for r in rows for t in r['top'])
