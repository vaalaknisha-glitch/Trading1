import argparse
import asyncio
import json
import logging
import sys
from logging.handlers import RotatingFileHandler

from .recorder import ROOT, Recorder
from .storage import ProcessLock


def main():
    parser = argparse.ArgumentParser(description='Public Bybit flow recorder')
    parser.add_argument('command', nargs='?', choices=['run', 'status'], default='run')
    parser.add_argument('--seconds', type=int, help='Finite validation run; default is continuous')
    args = parser.parse_args()
    if args.command == 'status':
        path = ROOT / 'status.json'
        if not path.exists():
            print('Flow Recorder has not started'); return
        state = json.loads(path.read_text('utf-8'))
        from time import time
        age = time() - state['updated_at'] / 1000
        print(f"{state['state']} | status age {age:.0f}s | {len(state['symbols'])} symbols | "
              f"{state['messages_per_second']:.1f} msg/s | {state['bytes_today']/1e6:.1f} MB today | "
              f"{state['estimated_bytes_per_day']/1e6:.1f} MB/day | free {state['free_disk_bytes']/1024**3:.1f} GiB")
        if age > 90:
            print('STALE STATUS: process may be stopped; this is not confirmation it is running.')
        print('Gaps/uncertainty:', state['gaps_today'])
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(ROOT / 'recorder.log', maxBytes=5_000_000, backupCount=4, encoding='utf-8')
    logging.basicConfig(level=logging.INFO, handlers=[handler], format='%(asctime)sZ %(levelname)s %(message)s')
    import time
    logging.Formatter.converter = time.gmtime
    # Existing SubscriptionManager uses structlog. pythonw has no stdout.
    import structlog
    structlog.configure(logger_factory=structlog.stdlib.LoggerFactory(),
        processors=[structlog.processors.TimeStamper(fmt='iso'), structlog.processors.JSONRenderer()])
    try:
        with ProcessLock(ROOT):
            asyncio.run(Recorder().run(args.seconds))
    except RuntimeError as exc:
        if 'already running' in str(exc):
            logging.info('%s', exc)
            if sys.stdout: print(str(exc))
            return
        raise
    except KeyboardInterrupt:
        pass
    except Exception:
        logging.exception('Fatal recorder error')
        raise


if __name__ == '__main__':
    main()
