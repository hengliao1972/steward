#!/bin/sh
set -eu
umask 077
tar xzf /source.tar.gz --no-same-owner --no-same-permissions --strip-components=1 --wildcards '*/steward/*'
cd /tmp/steward
for file in uv.lock pyproject.toml; do
    cmp "$file" "/opt/locked/$file" || { echo "Rebuild the ARM image for the new $file before rerunning."; exit 78; }
done
python - <<'PY'
import mujoco
model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, height=64, width=64) as renderer:
    renderer.update_scene(data)
    assert renderer.render().shape == (64, 64, 3)
print("MuJoCo EGL rendering passed")
PY
# The USD decoder only ships x86-64 Linux wheels. Keep pytest's no-skip policy in both processes.
STEWARD_ASSEMBLY_PROFILE=off PYTHONPATH=/tmp/steward/src:/opt/x86/site PXR_WORK_THREAD_LIMIT=2 MUJOCO_GL=disable \
    qemu-x86_64 -L /opt/x86 -E PYTHONHOME=/opt/x86/usr /opt/x86/usr/bin/python3.11 \
    -m pytest tests/test_usd.py --steward-suite=core -ra -q --tb=short
STEWARD_ASSEMBLY_PROFILE=off python /opt/sam_check.py
STEWARD_ASSEMBLY_PROFILE=off python -m pytest tests --steward-suite=core \
    -k 'not test_usd.py' --cov=steward --cov-branch --cov-report=term -ra -q --tb=short
STEWARD_ASSEMBLY_PROFILE=toy python -m pytest tests --steward-suite=toy \
    --cov=steward --cov-branch --cov-report=term -ra -q --tb=short
PYTHONPATH=src:npu/src python -m pytest npu/tests/test_renderer_tex.py -ra -q --tb=short
