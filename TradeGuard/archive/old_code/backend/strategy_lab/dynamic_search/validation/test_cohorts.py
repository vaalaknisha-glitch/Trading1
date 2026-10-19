from .__main__ import eligible_windows

def test_first_cohort_has_all_windows():
    assert list(eligible_windows(0,4))==[0,1,2,3]

def test_later_cohort_never_backfills_prior_forward():
    for first in range(4):
        result=list(eligible_windows(first,4))
        assert min(result)==first and max(result)==3
        assert all(w>=first for w in result)
