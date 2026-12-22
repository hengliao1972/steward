"""Run in the CPU-only disposable container. The host only accepts validated outputs."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def main():
    os.chdir("/tmp")
    source = Path("/case/program.py").read_text()
    scope = {"__name__": "__main__", "DATA": Path("/case/data")}
    with contextlib.redirect_stdout(sys.stderr):
        exec(compile(source, "program.py", "exec"), scope)
    payload = {"result": scope.get("result")}
    image = scope.get("view")
    if image is not None:
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("RGB")
        image.thumbnail((960, 960))
        buf = io.BytesIO()
        image.save(buf, "PNG")
        payload["png"] = base64.b64encode(buf.getvalue()).decode("ascii")
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
