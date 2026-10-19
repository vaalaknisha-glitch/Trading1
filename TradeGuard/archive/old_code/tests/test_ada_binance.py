import asyncio
import json
import httpx
import pytest
from fastapi.testclient import TestClient
from backend.ada_bot.feeds import BinanceFeed,check_binance_key
from backend.ada_bot.core import Config,Paper

def test_binance_candle_normalization():
    def handler(r):
        assert r.url.host=='fapi.binance.com' and r.url.params['interval']=='5m'
        return httpx.Response(200,json=[[300000,'1','2','.5','1.5','42',599999,'60',1,0,0,0]])
    async def run():
        async with BinanceFeed(transport=httpx.MockTransport(handler)) as f:
            return await f.get_klines('ADAUSDT','5')
    c=asyncio.run(run())[0]
    assert c.interval=='5' and c.close==1.5 and c.timestamp.timestamp()==300 and c.volume==42

def test_binance_key_check_is_read_only_and_sanitized():
    seen=[]
    def handler(r):
        seen.append(r.url.path);assert r.method=='GET'
        if r.url.path.endswith('/time'):result={'serverTime':1234567890000}
        elif r.url.path.endswith('/account'):
            assert r.headers['X-MBX-APIKEY']=='key'
            assert len(r.url.params['signature'])==64
            result={'canTrade':True,'uid':'DO_NOT_RETURN','availableBalance':'100'}
        else:result={'takerCommissionRate':'.0005','makerCommissionRate':'.0002'}
        return httpx.Response(200,json=result)
    r=asyncio.run(check_binance_key('key','secret',transport=httpx.MockTransport(handler)))
    assert r=={'can_trade':True,'taker':.0005,'maker':.0002}
    assert len(seen)==3 and 'uid' not in r

def test_key_error_never_returns_credentials():
    def handler(r):return httpx.Response(401,text='mysecret mykey')
    with pytest.raises(RuntimeError) as e:
        asyncio.run(check_binance_key('mykey','mysecret',transport=httpx.MockTransport(handler)))
    assert 'mysecret' not in str(e.value) and 'mykey' not in str(e.value)

def test_binance_real_cannot_route_to_bybit(tmp_path):
    from backend.ada_bot.__main__ import run
    with pytest.raises(ValueError,match='never route'):
        asyncio.run(run(tmp_path,True,object(),'binance'))
    assert not list(tmp_path.iterdir())

def test_fee_fingerprint_and_separate_status(tmp_path,monkeypatch):
    from backend.ada_bot import dashboard
    cfg=Config(fee_rate=.0005,policy='ADA_LONG_EXPERIMENT_V1_BINANCE')
    assert cfg.fingerprint!=Config().fingerprint
    b=Paper(tmp_path/'b.db',cfg);assert b.cfg.fee_rate==.0005;b.db.close()
    for name,exchange in [('paper','bybit'),('binance_paper','binance')]:
        (tmp_path/name).mkdir();(tmp_path/name/'status.json').write_text(json.dumps({'exchange':exchange}))
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    client=TestClient(dashboard.app)
    assert client.get('/status?exchange=binance').json()['exchange']=='binance'
    assert client.get('/status').json()['exchange']=='bybit'
    assert client.get('/real-status?exchange=binance').json()['connection']=='DISABLED'
    assert client.get('/status?exchange=../../').status_code==422

def test_windows_launcher_detects_actual_runner_lock(tmp_path,monkeypatch):
    import sys
    if sys.platform!='win32':pytest.skip('Windows launcher')
    import msvcrt
    from backend.ada_bot import desktop
    monkeypatch.setattr(desktop,'DATA',tmp_path)
    assert not desktop.runner_running()
    path=tmp_path/'runner.lock';path.write_bytes(b'0')
    assert not desktop.runner_running()
    with path.open('r+b') as handle:
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        assert desktop.runner_running()
        msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
    assert not desktop.runner_running()
