"""OI timing check (29.10): poll Binance REST openInterest every 10 s for ~65 min, then fetch the 5-minute history
(/futures/data/openInterestHist, same source as the daily metrics archive) and save everything for comparison.
Read-only public endpoints, ~1 request per coin per 10 s. Does not touch the bot."""
import json, sys, time, urllib.request
from pathlib import Path

COINS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'DOGEUSDT', 'XRPUSDT', 'ADAUSDT', 'BNBUSDT', 'LINKUSDT', 'AVAXUSDT', 'SUIUSDT']
BASE = 'https://fapi.binance.com'
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 65


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    polls = OUT / 'polls.jsonl'
    end = time.time() + MINUTES * 60
    n = 0
    with polls.open('a') as f:
        while time.time() < end:
            t0 = time.time()
            for s in COINS:
                try:
                    d = get(f'/fapi/v1/openInterest?symbol={s}')
                    f.write(json.dumps(dict(s=s, local=time.time(), srv=d.get('time'), oi=d['openInterest'])) + '\n')
                except Exception as e:
                    f.write(json.dumps(dict(s=s, local=time.time(), err=str(e))) + '\n')
            f.flush()
            n += 1
            if n % 30 == 0:
                print(time.strftime('%H:%M:%S'), 'rounds', n, flush=True)
            time.sleep(max(0.0, 10 - (time.time() - t0)))
    hist = {}
    for s in COINS:
        try:
            hist[s] = get(f'/futures/data/openInterestHist?symbol={s}&period=5m&limit=30')
        except Exception as e:
            hist[s] = dict(err=str(e))
    (OUT / 'hist.json').write_text(json.dumps(hist))
    print('done', n, 'rounds')


if __name__ == '__main__':
    main()
