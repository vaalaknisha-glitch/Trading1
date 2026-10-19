"""Read-only live report. Separate from fingerprinted research code."""
import argparse
import json
import subprocess
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'data/ada_bot/rolling_audit/walk_forward_v1'
URL = 'http://127.0.0.1:8768'


def read(path):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError): return None


def snapshot(root=RUN):
    protocol=read(root/'protocol.json') or {}
    status=read(root/'status.json')
    summary=read(root/'summary.json')
    windows=protocol.get('windows',[])
    completed={v['window']['index']:v for v in (summary or {}).get('windows',[])}
    # A just-finished window can precede the next atomic summary update.
    for w in windows:
        result=read(root/f'window_{w["index"]:02d}'/'forward.json')
        if result: completed[w['index']]=result
    return dict(app='ADA_ROLLING_REPORT',status=status,summary=summary,
        windows=[dict(**w,result=completed.get(w['index'])) for w in windows],
        updated_at=(root/'status.json').stat().st_mtime if (root/'status.json').exists() else None,
        settings=protocol.get('config',{}))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/','/index.html'):
            body=Path(__file__).with_suffix('.html').read_bytes();mime='text/html; charset=utf-8'
        elif self.path=='/state':
            body=json.dumps(snapshot(),ensure_ascii=False).encode('utf-8');mime='application/json; charset=utf-8'
        else:
            self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
        self.end_headers();self.wfile.write(body)
    def log_message(self,*args): pass


def available():
    try:
        with urlopen(URL+'/state',timeout=.5) as response:
            return json.load(response).get('app')=='ADA_ROLLING_REPORT'
    except Exception: return False


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--serve',action='store_true');args=parser.parse_args()
    if args.serve:
        ThreadingHTTPServer(('127.0.0.1',8768),Handler).serve_forever();return
    if not available():
        RUN.mkdir(parents=True,exist_ok=True)
        with (RUN/'report_server.log').open('ab') as log:
            subprocess.Popen([sys.executable,'-m','backend.ada_bot.rolling_report','--serve'],cwd=ROOT,
                stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        for _ in range(30):
            if available():break
            time.sleep(.2)
        else:raise RuntimeError('Report server did not start; see report_server.log')
    webbrowser.open(URL)


if __name__=='__main__':main()
