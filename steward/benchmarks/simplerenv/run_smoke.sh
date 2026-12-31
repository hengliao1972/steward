#!/usr/bin/env bash
# Brain-free smoke test of the SimplerEnv robot port: start the port on one official episode, read /identity and
# /sensors, save one RGB frame per camera, check the images, send one scripted arm command, advance the clock,
# and check that the arm moved. No Steward, no model, no network beyond 127.0.0.1.
#
# Environment (defaults in brackets):
#   PYTHON [python3]  KEY [coke_h]  IDX [0]  PORT [20961]  OUT [./smoke_out]
#   STEWARD_BODY [inferred from KEY]  STEWARD_BENCH_RENDERER [native]
#   VK_ICD_FILENAMES [unset = system Vulkan driver]  (point it at Mesa lavapipe's ICD json on CPU-only hosts)
# Exit code 0 = pass. Results: $OUT/smoke.json, frames $OUT/<camera>.png, port log $OUT/port.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-${STEWARD_SIMPLERENV_PYTHON:-python3}}
KEY=${KEY:-coke_h}; IDX=${IDX:-0}; PORT=${PORT:-20961}
case "$KEY" in
  widowx_*) expected_body=simplerenv-widowx ;;
  *) expected_body=simplerenv-google-robot ;;
esac
OUT=${OUT:-$PWD/smoke_out}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT"
T0=$(date +%s)
"$PYTHON" "$HERE/simplerenv_port.py" --key "$KEY" --idx "$IDX" --port "$PORT" --out "$OUT" \
  > "$OUT/port.log" 2>&1 0<&- &
PID=$!
echo "port pid $PID"
cleanup() { if kill -0 "$PID" 2>&-; then echo "stopping port pid $PID: $(tr '\0' ' ' < /proc/$PID/cmdline | cut -c1-200)"; kill "$PID"; fi; }
trap cleanup EXIT
for _ in $(seq 1 1800); do
  grep -q "robot port up" "$OUT/port.log" && break
  kill -0 "$PID" 2>&- || { echo "port exited during start"; tail -20 "$OUT/port.log"; exit 1; }
  sleep 1
done
grep -q "robot port up" "$OUT/port.log" || { echo "port did not start in 30 min"; exit 1; }
echo "port up after $(( $(date +%s) - T0 )) s"
"$PYTHON" - "$PORT" "$OUT" "$expected_body" <<'EOF'
import io, json, sys, urllib.request
import numpy as np
from PIL import Image

port, out, body = int(sys.argv[1]), sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"

def get(path):
    with urllib.request.urlopen(base + path, timeout=600) as r:
        return r.read()

def post(path, obj):
    req = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())

res, ok = {}, True
ident = json.loads(get("/identity"))
res["identity"] = ident
res["profile_ok"] = ident.get("embodiment") == body
ok &= res["profile_ok"]
sens = json.loads(get("/sensors"))
res["cameras"] = [c["id"] for c in sens["cameras"]]
kin = json.loads(get("/sensors/kinematics"))
res["kinematics"] = {"reference_camera": kin["reference_camera"], "views": sorted(kin["views"])}
camera = "3rd_view_camera" if body == "simplerenv-widowx" else "overhead_camera"
view = kin["views"][camera]
matrix = np.asarray(view["camera_to_base"])
res["kinematics_ok"] = bool(kin["reference_camera"] == camera and res["cameras"] == [camera]
                            and list(kin["views"]) == [camera] and np.allclose(view["camera_to_reference"], np.eye(4))
                            and matrix.shape == (4, 4) and np.isfinite(matrix).all()
                            and np.isclose(np.linalg.det(matrix[:3, :3]), 1) and view["fx"] > 0 and view["fy"] > 0)
ok &= res["kinematics_ok"]
res["images"] = {}
for c in sens["cameras"]:
    w, h = c["intrinsics"]["width"], c["intrinsics"]["height"]
    png = get(f"/camera/rgb?camera={c['id']}&width={w}&height={h}")
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    Image.fromarray(img).save(f"{out}/{c['id']}.png")
    z = np.load(io.BytesIO(get(f"/sensors/rgbd?camera={c['id']}")))
    depth = z["depth"]
    st = {"shape": list(img.shape), "mean": round(float(img.mean()), 2), "std": round(float(img.std()), 2),
          "depth_valid_frac": round(float((depth > 0).mean()), 3),
          "depth_median_m": round(float(np.median(depth[depth > 0])) / 1000, 3) if (depth > 0).any() else None}
    st["sane"] = img.shape[0] == h and img.shape[1] == w and 5 < st["mean"] < 250 and st["std"] > 5 and st["depth_valid_frac"] > 0.3
    ok &= st["sane"]
    res["images"][c["id"]] = st
j0 = sens["joints"]
cmd = {"lift": j0["lift"] - 0.05}  # one planar target; the others stay where they are
res["command"] = post("/command", cmd)
res["clock"] = post("/clock/wait", {"seconds": 1.5, "timeoutS": 600})
j1 = json.loads(get("/sensors/proprioception"))["joints"]
res["lift_before_after"] = [round(j0["lift"], 4), round(j1["lift"], 4)]
res["moved"] = j0["lift"] - j1["lift"] > 0.02
ok &= res["moved"]
import urllib.error
try:
    post("/command", {"base": [0.1, 0.0, 0.0]})
    res["unsupported_rejected"] = False
except urllib.error.HTTPError as exc:
    res["unsupported_rejected"] = exc.code == 400
ok &= res["unsupported_rejected"]
res["pass"] = bool(ok)
json.dump(res, open(f"{out}/smoke.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
EOF
