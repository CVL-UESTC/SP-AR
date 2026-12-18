#!/usr/bin/env python3
"""Replay an experiment journal to its configured backend with a bounded wait."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing manifest.json")
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    parser.add_argument("--timeout", type=float, default=300,
                        help="Maximum worker lifetime in seconds (default: 300)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    from sp_ar.experiment_tracking import sync_run

    return sync_run(args.run_dir, mode=args.mode, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
