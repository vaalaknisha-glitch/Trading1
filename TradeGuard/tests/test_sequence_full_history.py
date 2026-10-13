import copy
import numpy as np
from backend.ada_bot.sequence_learning import data
from backend.ada_bot.sequence_learning.full_history import load_features


def test_full_features_same_labels_dates_and_no_global_mutation():
    before=copy.deepcopy(data.PROTOCOL)
    t,a,y,n,_=load_features(168)
    tt,b,yy,nn,_=load_features(243)
    assert len(nn)==243 and len(set(nn))==243
    assert n==nn[:168] and all(v.startswith('f_') for v in nn)
    np.testing.assert_array_equal(t,tt)
    np.testing.assert_allclose(a,b[:,:168],equal_nan=True)
    np.testing.assert_allclose(y,yy,equal_nan=True)
    assert data.PROTOCOL==before
    assert 'f_1h_confirmed_low_distance_atr' in nn and 'f_5m_rsi' in nn
