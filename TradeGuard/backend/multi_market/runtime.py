"""Compute budgets; these do not change model parameters or trading thresholds."""
import os

TRAIN_THREADS=min(8,os.cpu_count() or 1)
ANALYSIS_WORKERS=min(2,max(1,(os.cpu_count() or 1)//4))
WORKER_THREADS=max(1,TRAIN_THREADS//ANALYSIS_WORKERS)

def initialize_worker():
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS'):
        os.environ[name]=str(WORKER_THREADS)
