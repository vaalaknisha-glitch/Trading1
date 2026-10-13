import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

ROOT=Path(__file__).resolve().parents[3]
HOME=ROOT/'data/ada_bot/sequence_learning/full_history_v1'
URL='http://127.0.0.1:8771/'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/':
            body=Path(__file__).with_name('full_view.html').read_bytes();mime='text/html; charset=utf-8'
        elif self.path=='/state':
            def read(path):return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
            s=read(HOME/'status.json') or {}
            progress=read(HOME/str(s.get('features',243))/'status.json')
            body=json.dumps(dict(app='ADA_FULL_HISTORY',status=s,progress=progress,result=read(HOME/'comparison.json'))).encode();mime='application/json'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def log_message(self,*_):pass


def launch():
    HOME.mkdir(parents=True,exist_ok=True)
    def start(module,args,label):
        with (HOME/(label+'.log')).open('ab') as out,(HOME/(label+'.error.log')).open('ab') as err:
            subprocess.Popen([sys.executable,'-m',module,*args],cwd=ROOT,stdout=out,stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    start('backend.ada_bot.sequence_learning.full_history',[],'train')
    try:
        with urllib.request.urlopen(URL+'state',timeout=2) as r:
            if json.load(r).get('app')!='ADA_FULL_HISTORY':raise ValueError('Port occupied')
    except OSError:start('backend.ada_bot.sequence_learning.full_view',['--serve'],'view')
    for _ in range(30):
        try:
            with urllib.request.urlopen(URL+'state',timeout=1):break
        except OSError:time.sleep(.2)
    webbrowser.open(URL)


if __name__=='__main__':
    if '--serve' in sys.argv:ThreadingHTTPServer(('127.0.0.1',8771),Handler).serve_forever()
    else:launch()
