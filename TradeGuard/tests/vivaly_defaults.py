"""The bot's rules before the owner's 1.11 plan «путь к $1500», for the tests written for them: three versions, 10 paper
trades x 50 USDT 5x, a 15-minute coin pause (paper and real), the exit evaluator on, 240 minutes. The code still supports
them (settings bring them back); the 1.11 defaults have their own tests (marked new_defaults)."""
from contextlib import contextmanager
from backend.vivaly import real
from backend.vivaly.config import Settings

# Owner 2.11 «1 к 3» changed the defaults; the rules of the 1.11 plan (before it), for the tests written for them
PLAN_1_11 = dict(scalp_rr=None, scalp_label_rules=False, scalp_exit_ai=True, scalp_hold_min=15, scalp_stop_atr15=2.0,
                 scalp_loss_mult=2.0, scalp_stop_mult=3.0, scalp_min_pred_pct=-0.2, scalp_free_min_pred_pct=0.0,
                 scalp_real_versions='eval', scalp_paper_deposit=500.0, scalp_eval=True, scalp_time_limit_min=60,
                 scalp_spike_stop=0.5, scalp_min5_min=5)

OLD = dict(PLAN_1_11, pause_after_close_s=900, scalp_real_entry_days=30, scalp_positions=10, scalp_leverage=5, scalp_deposit_share=0.1,
           scalp_reinvest=False, scalp_days=[7, 14, 30], scalp_eval_floor_pct=-0.6, scalp_eval_deposit=500.0, scalp_eval_min_per_day=None,
           scalp_exit_eval=True, scalp_time_limit_min=240, scalp_spike_stop=None,   # the labels of then knew no spike
           # stage 1b (ladder.py, engine.scalp_filters, engine.min5_rule): off for the old rules
           scalp_take_min_pct=None, scalp_min5_min=None, scalp_need_leverage=None, scalp_min_volume_x=None,
           scalp_funding_skip_s=None, scalp_anomaly_atr=None, scalp_limit_entry=False, scalp_limit_take=False)


@contextmanager
def defaults(values, real_pause=None):
    """Settings() defaults set to `values` (and real's coin pause to real_pause seconds) while the test runs."""
    was = {k: Settings.model_fields[k].default for k in values}
    pause = real.PAUSE_AFTER_CLOSE_S, real.PAUSE_AFTER_LOSS_S
    for k, v in values.items():
        Settings.model_fields[k].default = v
    Settings.model_rebuild(force=True)
    if real_pause is not None:
        real.PAUSE_AFTER_CLOSE_S = real.PAUSE_AFTER_LOSS_S = real_pause
    try:
        yield
    finally:
        for k, v in was.items():
            Settings.model_fields[k].default = v
        Settings.model_rebuild(force=True)
        real.PAUSE_AFTER_CLOSE_S, real.PAUSE_AFTER_LOSS_S = pause
