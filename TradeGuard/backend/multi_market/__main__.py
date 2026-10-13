import os
from .runtime import TRAIN_THREADS
os.environ.setdefault('OMP_NUM_THREADS',str(TRAIN_THREADS))
os.environ.setdefault('OPENBLAS_NUM_THREADS',str(TRAIN_THREADS))
os.environ.setdefault('POLARS_MAX_THREADS',str(TRAIN_THREADS))
import socket
import subprocess
import sys
import webbrowser
from .config import HOME,PORT

def main():
    HOME.mkdir(parents=True,exist_ok=True)
    if sys.stdout is None:sys.stdout=open(HOME/'server.log','a',encoding='utf8')
    if sys.stderr is None:sys.stderr=open(HOME/'server.err','a',encoding='utf8')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',PORT))==0:
            webbrowser.open(f'http://127.0.0.1:{PORT}');return
    if not (HOME/'model.joblib').exists():
        # File lock in training worker prevents a duplicate bootstrap.
        subprocess.Popen([sys.executable,'-m','backend.multi_market.learning'],
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0),
            stdout=open(HOME/'train.log','a'),stderr=open(HOME/'train.err','a'))
    def show_when_ready():
        import time
        for _ in range(100):
            with socket.socket() as check:
                if check.connect_ex(('127.0.0.1',PORT))==0:
                    webbrowser.open(f'http://127.0.0.1:{PORT}');return
            time.sleep(.3)
    import threading
    threading.Thread(target=show_when_ready,daemon=True).start()
    import uvicorn
    uvicorn.run('backend.multi_market.service:app',host='127.0.0.1',port=PORT,log_level='warning')

if __name__=='__main__':main()
