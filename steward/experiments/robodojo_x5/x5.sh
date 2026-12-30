#!/bin/bash
set -euo pipefail
: "${XR_HARNESS_ROOT:?Set XR_HARNESS_ROOT to the XR-Harness checkout}"
export XR_HARNESS_ROOT="$(cd "$XR_HARNESS_ROOT" && pwd)"
test -f "$XR_HARNESS_ROOT/rap-runtime/src/rap/adapters/robodojo/pyrua_planner.py" || {
  echo "XR-Harness RoboDojo planner missing" >&2
  exit 1
}
cd "$(dirname "$0")"
export STEWARD_ROOT="$(cd ../.. && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$XR_HARNESS_ROOT/rap-runtime/src:$XR_HARNESS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
  test) shift; exec "${PYTHON:-python3}" -m unittest discover -s tests -t . -v "$@" ;;
  monitor) shift; exec "${PYTHON:-python3}" monitor_replay.py "$@" ;;
  run) shift; exec "${PYTHON:-python3}" run.py "$@" ;;
  *) echo "Usage: ./x5.sh test | ./x5.sh run --help | ./x5.sh monitor --help" >&2; exit 2 ;;
esac
