"""Helper processes (the scanner's feature processes, the trainer's coin_map processes): memory and lifetime.

Owner 29.10 (the PC hung during training; measured 23:30 PC): 40 helper processes of scanners and trainers that were
already gone held ~31 GB (vivaly.restart stops only the scanner, its helpers stayed), and every idle helper reserved
~800 MB because numpy's OpenBLAS keeps buffers per core (97 MB with one BLAS thread). Now a helper uses one BLAS
thread and ends itself as soon as the process that started it is gone.
"""
import multiprocessing
import os
import threading

# read by OpenBLAS / MKL when numpy loads in a new process (the running process keeps its own threads)
BLAS_VARS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')


def one_blas_thread():
    """Called before a process pool is created: its processes inherit the environment (they do per-row numpy work;
    the threads run in parallel processes already)."""
    for k in BLAS_VARS:
        os.environ[k] = '1'


def without_blas_limit(env=None):
    """Environment for a child that is not a helper (the trainer: its own numpy as before)."""
    env = dict(os.environ if env is None else env)
    for k in BLAS_VARS:
        env.pop(k, None)
    return env


def die_with_parent():
    """Initializer of a helper process: a thread waits for the parent process and ends this one when it is gone."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def wait():
        try:
            parent.join()
        except Exception:
            return
        os._exit(0)

    threading.Thread(target=wait, name='die-with-parent', daemon=True).start()
