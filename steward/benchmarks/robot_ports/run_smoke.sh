#!/usr/bin/env bash
# Brain-free smoke test of one robot port: start the port on one official episode, read /identity, /sensors and
# /sensors/kinematics, fetch one RGB-D frame per camera, verify an idle /clock/wait burns zero benchmark steps,
# send one arm command (lift +0.05 m on planar single-arm ports; joint delta +0.15 rad on direct joint ports), check
# that the arm moved, check that a base translation gets HTTP 400, and read the evaluator record. No Steward, no
# model, no network beyond 127.0.0.1.
#
# usage: run_smoke.sh BENCH [port args...]
#   BENCH: calvin | libero | libero_plus | libero_pro | vlabench | maniskill2 | maniskill3 | metaworld | robotwin | aloha | molmospaces
#   port args as the port's own --help, for example:
#     run_smoke.sh calvin --jobs jobs.json --job lift_red_block_table__r00
#     run_smoke.sh libero --suite libero_spatial --task-id 0 --init 0
#     run_smoke.sh libero_plus --suite libero_spatial --task-id 0 --init 0
#     run_smoke.sh libero_pro --suite libero_spatial_swap --task-id 0 --init 0
#     run_smoke.sh vlabench --track track_1_in_distribution --task select_toy --episode 0
#     run_smoke.sh maniskill2 --env LiftCube-v0 --seed 0
#     run_smoke.sh maniskill3 --env PickCube-v1 --seed 0
#     run_smoke.sh metaworld --task bin-picking-v3 --variant 0
#     run_smoke.sh robotwin --task place_empty_cup --key 0
#     run_smoke.sh aloha --task transfer_cube --seed 0
#     run_smoke.sh molmospaces --bench-dir /path/to/json_benchmark --episode 0
# Environment (defaults in brackets): PYTHON [python3] (a command; may include a wrapper)  PORT [20951]  OUT [./smoke_out_BENCH]
#   STEWARD_PROFILE_PATH [the body's profile in steward/embodiments/generated]  plus what the port needs (setup.md)
# Exit code 0 = pass. Results: $OUT/smoke.json, port log $OUT/port.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$1; shift
MODE=planar
case $BENCH in
  calvin) BODY=calvin-panda;;
  libero|libero_plus|libero_pro) BODY=${STEWARD_BODY:-libero-mounted-panda};;
  vlabench) BODY=vlabench-franka;;
  maniskill2) BODY=maniskill2-panda;;
  maniskill3) BODY=maniskill3-panda;;
  metaworld) BODY=metaworld-sawyer;;
  robotwin) BODY=${STEWARD_BODY:-robotwin-aloha-agilex}; MODE=robotwin;;
  aloha) BODY=${STEWARD_BODY:-aloha-vx300s}; MODE=aloha;;
  molmospaces) BODY=${STEWARD_BODY:-molmospaces-franka}; MODE=molmospaces;;
  *) echo "unknown benchmark $BENCH"; exit 2;;
esac
PYTHON=${PYTHON:-python3}; PORT=${PORT:-20951}; OUT=${OUT:-$PWD/smoke_out_$BENCH}
export STEWARD_BODY=$BODY
if [ "$MODE" != "aloha" ] && [ "$MODE" != "molmospaces" ]; then
  export STEWARD_PROFILE_PATH=${STEWARD_PROFILE_PATH:-$HERE/../../embodiments/generated/$BODY.yaml}
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT"
if [ "$MODE" = "planar" ]; then
  (cd "$HERE" && exec $PYTHON -u planar_bridge.py "${BENCH}_port" "$@" --port "$PORT" --out "$OUT") > "$OUT/port.log" 2>&1 0<&- &
else
  (cd "$HERE" && exec $PYTHON -u "${BENCH}_port.py" "$@" --port "$PORT" --out "$OUT") > "$OUT/port.log" 2>&1 0<&- &
fi
PID=$!
cleanup() { if kill -0 "$PID" 2>&-; then kill "$PID"; fi; }
trap cleanup EXIT
for _ in $(seq 1 900); do
  grep -q "robot port up" "$OUT/port.log" && break
  kill -0 "$PID" 2>&- || { echo "port exited during start"; tail -20 "$OUT/port.log"; exit 1; }
  sleep 1
done
grep -q "robot port up" "$OUT/port.log" || { echo "port did not start in 15 min"; exit 1; }
$PYTHON - "$PORT" "$OUT" "$BODY" "$MODE" <<'EOF'
import io, json, sys, urllib.error, urllib.request
import numpy as np

port, out, body, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
base = f"http://127.0.0.1:{port}"


def get(path):
    with urllib.request.urlopen(base + path, timeout=600) as r:
        return r.read()


def post(path, obj):
    req = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def read_eval():
    with open(f"{out}/eval.json") as f:
        return json.load(f)


def step_count(ev):
    return int(ev.get("steps", ev.get("take_action_cnt", 0)))


res = {"mode": mode}
ident = json.loads(get("/identity"))
res["identity_ok"] = ident.get("embodiment") == body
sens = json.loads(get("/sensors"))
cams = [c["id"] for c in sens["cameras"]]
res["cameras"] = cams
kin = json.loads(get("/sensors/kinematics"))
enc = kin["joint_encoders"]
if mode == "planar":
    res["encoders_ok"] = all(k in enc for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"))
elif mode == "robotwin":
    res["encoders_ok"] = all(k in enc for k in ("L_joint1", "L_joint6", "R_joint1", "R_joint6", "lift"))
elif mode == "molmospaces":
    res["encoders_ok"] = any(k.endswith("fr3_joint1") for k in enc) and any(k.endswith("fr3_joint7") for k in enc)
else:
    res["encoders_ok"] = all(k in enc for k in ("vx300s_left/waist", "vx300s_right/waist"))

frames = {}
for c in cams:
    z = np.load(io.BytesIO(get(f"/sensors/rgbd?camera={c}")))
    rgb, depth = z["rgb"], z["depth"]
    frames[c] = {"shape": list(rgb.shape), "rgb_std": float(rgb.std()), "depth_valid": float((depth > 0).mean())}
res["frames"] = frames
res["frames_ok"] = bool(frames) and all(f["rgb_std"] > 1.0 and f["depth_valid"] > 0.1 for f in frames.values())

ev0 = read_eval()
s0 = step_count(ev0)
idle_code, _ = post("/clock/wait", {"seconds": 1.0, "timeoutS": 600})
s1 = step_count(read_eval())
res["idle_steps"] = [s0, s1]
res["idle_wait_ok"] = idle_code == 200 and s0 == 0 and s1 == 0

if mode == "planar":
    lift0 = float(enc["lift"])
    code, _ = post("/command", {"lift": lift0 + 0.05})
    res["command_status"] = code
    post("/clock/wait", {"seconds": 3.0, "timeoutS": 600})
    lift1 = float(json.loads(get("/sensors/kinematics"))["joint_encoders"]["lift"])
    res["lift_before_after"] = [round(lift0, 4), round(lift1, 4)]
    res["arm_moved_ok"] = code == 200 and (lift1 - lift0 > 0.02)
elif mode == "robotwin":
    q0 = float(enc["L_joint1"])
    code, _ = post("/command", {"joints": {"L_joint1": q0 + 0.15}})
    res["command_status"] = code
    q1 = float(json.loads(get("/sensors/kinematics"))["joint_encoders"]["L_joint1"])
    res["joint_before_after"] = ["L_joint1", round(q0, 4), round(q1, 4)]
    res["arm_moved_ok"] = code == 200 and (abs(q1 - q0) > 0.05)
elif mode == "molmospaces":
    j1 = next(k for k in enc if k.endswith("fr3_joint1"))
    q0 = float(enc[j1])
    code, _ = post("/command", {"joints": {j1: q0 + 0.15}})
    res["command_status"] = code
    post("/clock/wait", {"seconds": 2.0, "timeoutS": 600})
    q1 = float(json.loads(get("/sensors/kinematics"))["joint_encoders"][j1])
    res["joint_before_after"] = [j1, round(q0, 4), round(q1, 4)]
    res["arm_moved_ok"] = code == 200 and (abs(q1 - q0) > 0.05)
else:
    q0 = float(enc["vx300s_right/waist"])
    code, _ = post("/command", {"joints": {"vx300s_right/waist": q0 + 0.15}})
    res["command_status"] = code
    post("/clock/wait", {"seconds": 2.0, "timeoutS": 600})
    q1 = float(json.loads(get("/sensors/kinematics"))["joint_encoders"]["vx300s_right/waist"])
    res["joint_before_after"] = ["vx300s_right/waist", round(q0, 4), round(q1, 4)]
    res["arm_moved_ok"] = code == 200 and (abs(q1 - q0) > 0.05)

code, _ = post("/command", {"base": [0.5, 0.0, 0.0]})
res["base_translation_refused_ok"] = code == 400

try:
    ev = read_eval()
    lang = ev.get("lang") or ev.get("instruction")
    res["eval"] = {
        "lang": lang,
        "steps": step_count(ev),
        "horizon_steps": ev.get("horizon_steps", ev.get("step_lim")),
        "success": ev.get("success"),
    }
    res["eval_ok"] = bool(lang) and "success" in ev
except (OSError, ValueError) as exc:
    res["eval_ok"], res["eval_error"] = False, repr(exc)

ok = all(v for k, v in res.items() if k.endswith("_ok"))
res["pass"] = ok
json.dump(res, open(f"{out}/smoke.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
EOF
