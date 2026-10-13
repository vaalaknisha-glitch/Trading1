import argparse
import json
from .run import run


def main():
    parser = argparse.ArgumentParser(description='Frozen 9C OOS validation; no optimization')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, help='Pause after N new persisted evaluations')
    args = parser.parse_args()
    print(json.dumps(run(resume=args.resume, stop_after=args.stop_after), indent=2))


if __name__ == '__main__':
    main()
