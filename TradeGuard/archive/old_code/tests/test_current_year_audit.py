import numpy as np
import pytest
from backend.ada_bot.sequence_learning.current_year_audit import copy_frozen,metrics


def test_snapshot_is_independent_and_rejects_changed_source(tmp_path):
    source=tmp_path/'live';copy=tmp_path/'copy';source.write_bytes(b'weights-v3')
    first=copy_frozen(source,copy)
    assert copy_frozen(source,copy)==first
    source.write_bytes(b'weights-v4')
    assert copy.read_bytes()==b'weights-v3'
    with pytest.raises(ValueError,match='SNAPSHOT_CHANGED'):copy_frozen(source,copy)


def test_direction_accuracy_is_not_ranking_auc():
    y=np.ones((10,3,3));y[:5,:,0]=-1;r=y.copy()
    p=np.tile(np.linspace(.6,.9,10)[:,None],(1,3))
    result=metrics(y,r,p)
    assert all(v['auc']==1 and v['direction_accuracy']==.5 and v['baseline_brier']==.25 for v in result)
