import copy
import json
from scripts.core_validation import verify_baseline,assert_run_baseline,comparison,P1
from backend.shadow.research.analytics import metrics
import pytest


def test_frozen_manifest_matches_period1_and_is_stable():
    a=verify_baseline();b=verify_baseline();assert a==b
    original=json.loads((P1/'summary.json').read_text())
    assert assert_run_baseline(original,a)==a['baseline_fingerprint']
    altered=copy.deepcopy(original);altered['config']['min_rr']+=.1
    with pytest.raises(AssertionError):assert_run_baseline(altered,a)


def test_comparison_uses_weighted_combined_trades_not_mean_period_means():
    def positions(values,day):
        return [dict(id=f'{day}-{i}',signal_id=f'{day}-{i}',status='CLOSED',closed_at=f'2026-01-{day:02}T{i:02}:00:00Z',
            pnl_r=v,mfe=max(0,v),mae=max(0,-v),exit_reason='STOP' if v<0 else 'TP1',direction='LONG') for i,v in enumerate(values)]
    def summary(rows,start,end):
        return dict(requested=dict(start=start,end=end),performance=metrics(rows),
            funnel=dict(decision_snapshots=100,research_actionable=10,signals=5,plans_valid=3,plans_invalid=2,plans_incomplete=0,positions_opened=len(rows)),
            segments={'direction':{}},excursions={})
    a=positions([2,-1],1);b=positions([-1],2)
    report=comparison(summary(a,'2026-01-01T00:00:00Z','2026-03-02T00:00:00Z'),summary(b,'2025-11-02T00:00:00Z','2026-01-01T00:00:00Z'),a,b)
    assert report['combined']['performance']['trades']==3
    assert report['combined']['performance']['total_R']==0
    assert report['combined']['performance']['expectancy_R']==0
    assert report['combined']['performance']['win_rate']==pytest.approx(100/3)
    assert report['combined']['performance']['profit_factor_R']==1
    assert report['stability']['expectancy_R_difference']==-1.5
    assert report['stability']['win_rate_percentage_point_difference']==-50
    assert report['stability']['closed_trades_per_day_difference']==pytest.approx(-1/60)
    assert report['period1']['funnel_conversion']['valid_per_plan']==.6
    assert report['combined']['days']==120
