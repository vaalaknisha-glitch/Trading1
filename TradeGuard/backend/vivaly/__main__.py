import socket
import sys
from .config import HOME, PORT
from .procs import normal_priority


def main():
    normal_priority()
    HOME.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None:
        sys.stdout = open(HOME / 'server.log', 'a', encoding='utf8')
    if sys.stderr is None:
        sys.stderr = open(HOME / 'server.err', 'a', encoding='utf8')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', PORT)) == 0:
            print('already running');return
    import uvicorn
    uvicorn.run('backend.vivaly.service:app', host='127.0.0.1', port=PORT, log_level='warning')


if __name__ == '__main__':
    main()
