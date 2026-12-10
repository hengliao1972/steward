#!/usr/bin/env bash
# Generic 8-card Ascend NPU launcher template for Steward benchmark ports.
#
# Starts SAM 3 perception service replicas on SAM3_CARDS (default: 0,1) and runs
# a list of benchmark smoke/evaluation commands round-robin across RENDER_CARDS
# (default: 2,3,4,5,6,7) with unified NPU rendering (npu_tex or tex_lit).
#
# Usage:
#   SAM3_CKPT=/path/to/sam3.pt \
#   NPU_PYTHON=/path/to/steward-npu/bin/python \
#   STEWARD_BENCH_RENDERER=tex_lit \
#     bash launch_npu_8card.sh --jobs-file jobs.txt
#
# Each non-empty, non-comment line in jobs.txt is a shell command that reads
# $NPU_DEVICE, $STEWARD_BENCH_RENDERER, $LB_SIDE_PY, $STEWARD_NPU_PYTHON, and
# $SAM3_URLS (comma-separated healthy local SAM 3 endpoints).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO_STEWARD=$(cd "$HERE/../.." && pwd)

SAM3_CARDS="${SAM3_CARDS:-0,1}"
RENDER_CARDS="${RENDER_CARDS:-2,3,4,5,6,7}"
SAM3_BASE_PORT="${SAM3_BASE_PORT:-18230}"
SAM3_CKPT="${SAM3_CKPT:-}"
NPU_PYTHON="${NPU_PYTHON:-python3}"
CANN_SET_ENV="${CANN_SET_ENV:-}"
STEWARD_NPU_TEX_VENDOR="${STEWARD_NPU_TEX_VENDOR:-}"
STEWARD_BENCH_RENDERER="${STEWARD_BENCH_RENDERER:-tex_lit}"
STEWARD_NPU_TEX_MEMORY_FRACTION="${STEWARD_NPU_TEX_MEMORY_FRACTION:-0.25}"
OUT_DIR="${OUT_DIR:-$PWD/npu_8card_out}"
JOBS_FILE=""
START_SAM3=1

while [ $# -gt 0 ]; do
  case "$1" in
    --jobs-file) JOBS_FILE="$2"; shift 2 ;;
    --no-sam3) START_SAM3=0; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR/logs" "$OUT_DIR/tex_cache"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
export STEWARD_BENCH_RENDERER
export STEWARD_NPU_TEX_MEMORY_FRACTION
export STEWARD_NPU_TEX_CACHE="$OUT_DIR/tex_cache"
export STEWARD_NPU_SRC="$REPO_STEWARD/npu/src"
export STEWARD_ASCENDSIM_DIR="$REPO_STEWARD/npu/ascendsim"
export STEWARD_NPU_PYTHON="$NPU_PYTHON"
export STEWARD_NPU_TEX_PYTHON="$NPU_PYTHON"
export LB_SIDE_PY="$NPU_PYTHON"

if [ -n "$CANN_SET_ENV" ] && [ -f "$CANN_SET_ENV" ]; then
  set +u
  # shellcheck disable=SC1090
  source "$CANN_SET_ENV"
  set -u
fi

if [ -n "$STEWARD_NPU_TEX_VENDOR" ] && [ -f "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash" ]; then
  set +u
  # shellcheck disable=SC1090
  source "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash"
  set -u
fi

SAM3_PIDS=()
WORKER_PIDS=()
cleanup() {
  for p in "${WORKER_PIDS[@]:-}" "${SAM3_PIDS[@]:-}"; do
    if [ -n "$p" ] && kill -0 "$p" 2>&-; then
      kill "$p" 2>&- || true
    fi
  done
}
trap cleanup EXIT

SAM3_URLS_LIST=()
if [ "$START_SAM3" -eq 1 ]; then
  if [ -z "$SAM3_CKPT" ] || [ ! -f "$SAM3_CKPT" ]; then
    echo "SAM3_CKPT must point to a local sam3.pt checkpoint (or pass --no-sam3)" >&2
    exit 1
  fi
  IFS=',' read -r -a SCARDS <<< "$SAM3_CARDS"
  idx=0
  for card in "${SCARDS[@]}"; do
    port=$((SAM3_BASE_PORT + idx))
    log="$OUT_DIR/logs/sam3_card${card}_p${port}.log"
    (
      export ASCEND_RT_VISIBLE_DEVICES="$card"
      export PYTHONPATH="$STEWARD_NPU_SRC${PYTHONPATH:+:$PYTHONPATH}"
      exec "$NPU_PYTHON" -m steward_npu.perception.sam3_api_srv \
        --device-type npu --devices 0 --ckpt "$SAM3_CKPT" \
        --host 127.0.0.1 --port "$port"
    ) > "$log" 2>&1 0<&- &
    SAM3_PIDS+=("$!")
    SAM3_URLS_LIST+=("http://127.0.0.1:${port}")
    idx=$((idx + 1))
  done
  echo "Waiting for ${#SAM3_URLS_LIST[@]} SAM 3 replica(s)..."
  for url in "${SAM3_URLS_LIST[@]}"; do
    ok=0
    for _ in $(seq 1 180); do
      if "$NPU_PYTHON" -c "import urllib.request; urllib.request.urlopen('${url}/health', timeout=2)" 2>&-; then
        ok=1
        break
      fi
      sleep 1
    done
    if [ "$ok" -ne 1 ]; then
      echo "SAM 3 replica failed to become healthy at $url (see $OUT_DIR/logs/)" >&2
      exit 1
    fi
  done
fi

export SAM3_URLS
SAM3_URLS=$(IFS=','; echo "${SAM3_URLS_LIST[*]:-}")

if [ -z "$JOBS_FILE" ]; then
  echo "SAM 3 ready at: ${SAM3_URLS:-none}. Pass --jobs-file <file> to schedule benchmark jobs."
  wait
  exit 0
fi

IFS=',' read -r -a RCARDS <<< "$RENDER_CARDS"
num_cards=${#RCARDS[@]}
if [ "$num_cards" -eq 0 ]; then
  echo "RENDER_CARDS must list at least one NPU card" >&2
  exit 1
fi

slot=0
fail=0
while IFS= read -r cmd || [ -n "$cmd" ]; do
  case "$cmd" in
    ""|\#*) continue ;;
  esac
  card="${RCARDS[$((slot % num_cards))]}"
  job_id=$((slot + 1))
  log="$OUT_DIR/logs/job_${job_id}_card${card}.log"
  echo "[job $job_id -> NPU $card] $cmd"
  (
    export NPU_DEVICE="$card"
    export ASCEND_RT_VISIBLE_DEVICES="$card"
    bash -c "$cmd"
  ) > "$log" 2>&1 0<&- &
  WORKER_PIDS+=("$!")
  slot=$((slot + 1))

  if [ "${#WORKER_PIDS[@]}" -ge "$num_cards" ]; then
    for p in "${WORKER_PIDS[@]}"; do
      wait "$p" || fail=$((fail + 1))
    done
    WORKER_PIDS=()
  fi
done < "$JOBS_FILE"

for p in "${WORKER_PIDS[@]:-}"; do
  wait "$p" || fail=$((fail + 1))
done

echo "Completed $slot job(s) across $num_cards NPU card(s), failures=$fail"
exit "$fail"
