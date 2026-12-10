"""Print the dataset registry. ``--scan`` refuses before any manifest is opened."""

from __future__ import annotations

import argparse
import json
import sys

from app.research.airportvisionnet.v1.data_contract import refuse_full_scan, registry_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="airportvisionnet-v1-data")
    parser.add_argument("--scan", action="store_true", help="Refused. Full dataset scans are disabled.")
    args = parser.parse_args(argv)
    if args.scan:
        refuse_full_scan()
    sys.stdout.write(json.dumps(registry_summary()) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
