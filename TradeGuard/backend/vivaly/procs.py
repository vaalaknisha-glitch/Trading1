"""Helper processes (the scanner's feature processes, the trainer's coin_map processes): memory and lifetime.

Owner 29.10 (the PC hung during training; measured 23:30 PC): 40 helper processes of scanners and trainers that were
already gone held ~31 GB (vivaly.restart stops only the scanner, its helpers stayed), and every idle helper reserved
~800 MB because numpy's OpenBLAS keeps buffers per core (97 MB with one BLAS thread). Now a helper uses one BLAS
thread and ends itself as soon as the process that started it is gone.
"""
import ctypes
import multiprocessing
import os
import threading

# read by OpenBLAS / MKL when numpy loads in a new process (the running process keeps its own threads)
BLAS_VARS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
NORMAL_PRIORITY_CLASS = 0x20
ABOVE_NORMAL_PRIORITY_CLASS = 0x8000


def set_priority(cls):
    """Windows priority class of this process (no-op elsewhere); True when it was set."""
    if os.name != 'nt':
        return False
    try:
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        return bool(kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), cls))
    except (OSError, AttributeError):
        return False


def recorder_priority():
    """Owner 22.11.2026 (thread «Проверить запись стакана в боте»): the book / flow recorders run above normal. Started by
    their scheduled tasks (TradeGuard-Deep-Book, -Book-Recorder, -Book-Depth, -Liq-LSR: task priority 7 by default) they got
    BELOW NORMAL, the same class as the research jobs that load the PC to ~95 %; on 20–22.11 the full-book recorder then
    missed 5–8 % of all seconds (the same second for every coin: its loop did not get the CPU) and its connections fell on
    keepalive ping timeouts. They use little CPU, so above normal costs the desktop nothing."""
    return set_priority(ABOVE_NORMAL_PRIORITY_CLASS)


def normal_priority():
    """The scanner runs at normal priority. Owner 30.10 (CPU): started by the restart helper it inherited below-normal
    from the scheduled task, the same as the trainer, so training took the CPU from the live rounds as an equal. Its
    feature processes inherit normal, the trainer stays below normal (engine.trainer_loop)."""
    if os.name != 'nt':
        return
    try:
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), NORMAL_PRIORITY_CLASS)
    except (OSError, AttributeError):
        pass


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
