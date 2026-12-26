"""Resolve external models separately from writable output directories."""
import os
from pathlib import Path

here = Path(__file__).resolve().parent


def path(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


private = here.parent / "external"
shared = os.environ.get("REAL2SIM_DEPLOY_HOME")
home = Path(shared).expanduser().resolve() if shared else None
root = path("REAL2SIM_MODEL_ROOT", home / "projects/real2scene_npu" if home else private)
models = path("REAL2SIM_MODELS", root / "models")
hy3d_source = path("HUNYUAN3D_ROOT", root / "repos/Hunyuan3D-2.1")
sam_source = path("SAM3_ROOT", home / "ta_npu/sam3_src" if home else root / "repos/sam3")
sam_checkpoint = path("SAM3_CKPT", (home / "models" if home else models) / "sam3/sam3.pt")
outputs = path("REAL2SIM_7450_OUTPUTS", private / "outputs/7450")
