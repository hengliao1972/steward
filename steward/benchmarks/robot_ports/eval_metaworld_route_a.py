"""Thin compatibility wrapper delegating to the unified spec-driven ``eval_route_a.py``."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_route_a  # noqa: E402


def main() -> None:
    eval_route_a.main(default_benchmark="metaworld")


if __name__ == "__main__":
    main()
