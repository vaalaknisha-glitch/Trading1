"""Local read-only status page and hidden PAPER launcher."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT/'data/ada_bot/forward_paper/7feca359a70e'
URL = 'http://127.0.0.1:8769/'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            body = Path(__file__).with_name('view.html').read_bytes()
            kind = 'text/html; charset=utf-8'
        elif self.path == '/state':
            state = json.loads((HOME/'status.json').read_text(encoding='utf-8')) if (HOME/'status.json').exists() else {'status': 'NOT_STARTED'}
            state['app'] = 'ADA_FROZEN_FORWARD_PAPER'
            body = json.dumps(state, ensure_ascii=False).encode()
            kind = 'application/json; charset=utf-8'
        else:
            self.send_error(404); return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def log_message(self, *_):
        pass


def launch():
    HOME.mkdir(parents=True, exist_ok=True)
    def start(module, args, label):
        with (HOME/(label+'.log')).open('ab') as out, (HOME/(label+'.error.log')).open('ab') as err:
            subprocess.Popen([sys.executable, '-m', module, *args], cwd=ROOT,
                stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    # Worker uses an OS lock; repeated launch cannot duplicate PAPER positions.
    start('backend.ada_bot.forward_paper', [], 'runner')
    try:
        with urllib.request.urlopen(URL+'state', timeout=2) as response:
            if json.load(response).get('app') != 'ADA_FROZEN_FORWARD_PAPER':
                raise RuntimeError('Port 8769 is occupied by another application')
    except OSError:
        start('backend.ada_bot.forward_paper.view', ['--serve'], 'view')
    import time
    for _ in range(30):
        try:
            with urllib.request.urlopen(URL+'state', timeout=1):
                break
        except OSError:
            time.sleep(.2)
    webbrowser.open(URL)


if __name__ == '__main__':
    if '--serve' in sys.argv:
        ThreadingHTTPServer(('127.0.0.1', 8769), Handler).serve_forever()
    else:
        launch()
