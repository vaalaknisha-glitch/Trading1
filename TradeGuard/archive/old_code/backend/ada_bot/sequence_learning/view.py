import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT=Path(__file__).resolve().parents[3]
HOME=ROOT/'data/ada_bot/sequence_learning/v1'
URL='http://127.0.0.1:8770/'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/':
            body=Path(__file__).with_name('view.html').read_bytes(); content='text/html; charset=utf-8'
        elif self.path=='/state':
            def read(name):
                p=HOME/name
                return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
            body=json.dumps(dict(app='ADA_SEQUENCE_LEARNING',status=read('status.json'),summary=read('summary.json'),examples=read('examples.json'),continuous=read('../continuous_v1/status.json'))).encode(); content='application/json'
        else: self.send_error(404); return
        self.send_response(200); self.send_header('Content-Type',content); self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self,*_): pass


def launch():
    HOME.mkdir(parents=True,exist_ok=True)
    def start(module,args,label):
        with (HOME/(label+'.log')).open('ab') as out,(HOME/(label+'.error.log')).open('ab') as err:
            subprocess.Popen([sys.executable,'-m',module,*args],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    start('backend.ada_bot.sequence_learning.continuous',[],'continuous')
    try:
        with urllib.request.urlopen(URL+'state',timeout=2) as r:
            if json.load(r).get('app')!='ADA_SEQUENCE_LEARNING': raise ValueError('Port 8770 occupied')
    except OSError: start('backend.ada_bot.sequence_learning.view',['--serve'],'view')
    for _ in range(30):
        try:
            with urllib.request.urlopen(URL+'state',timeout=1): break
        except OSError: time.sleep(.2)
    webbrowser.open(URL)


if __name__=='__main__':
    if '--serve' in sys.argv: ThreadingHTTPServer(('127.0.0.1',8770),Handler).serve_forever()
    else: launch()
