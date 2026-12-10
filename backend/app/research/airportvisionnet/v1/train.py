"""Locked training entry.

Calling this module does not construct an optimizer. Authorization only
acknowledges that a future training phase may be added. This file has no
update step.
"""

from __future__ import annotations

import argparse
import sys

from app.research.airportvisionnet.v1.safety import require_training_authorization


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="airportvisionnet-v1-train")
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="Explicit owner authorization. Still does not run an optimization step.",
    )
    parser.add_argument("--stage", default="A", choices=("A", "B", "C", "D", "E", "F"))
    args = parser.parse_args(argv)
    require_training_authorization(authorized=args.authorize_training)
    sys.stderr.write(
        f"Training authorization accepted for stage {args.stage}. "
        "No dataset was loaded, no model was allocated, and no optimizer was constructed.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
