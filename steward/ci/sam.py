"""Fetch one fixed live SAM result without executing the submitted code on the worker."""

from contextlib import closing
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import uuid

TARGET = "https://linxlab-research.com/sam3/api/segment"
OPTIONS = {"prompts": [{"text": "blue mug"}], "threshold": 0.4, "outputs": ["prompt", "scores"]}
MUG = Path(__file__).with_name("mug.png")
MAX_BYTES = 2 * 1024 * 1024


def create_mug(path: Path) -> None:
    """Generate the trusted counterpart of tests/sam_live.py at image build time."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 256), "#e7e0d4")
    draw = ImageDraw.Draw(image)
    draw.ellipse((233, 91, 304, 162), fill="#204d9b")
    draw.ellipse((244, 105, 290, 147), fill="#e7e0d4")
    draw.rounded_rectangle((107, 77, 256, 208), radius=23, fill="#245ab2")
    draw.ellipse((107, 62, 256, 112), fill="#174075", outline="#669cf5", width=7)
    png = BytesIO()
    image.save(png, format="PNG")
    path.write_bytes(png.getvalue())


def multipart(boundary: str) -> bytes:
    """The same fixed request must be produced by the isolated Steward client."""
    return b"".join((
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="frame.png"\r\n'
        'Content-Type: image/png\r\n\r\n'.encode(),
        MUG.read_bytes(),
        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="options"\r\n\r\n'
        f'{json.dumps(OPTIONS)}\r\n--{boundary}--\r\n'.encode(),
    ))


def fetch(output: Path) -> None:
    """Write a fresh, size-limited response for this job. Redirects and service errors fail."""
    boundary = uuid.uuid4().hex
    # Keep the public URL for the isolated client assertion. Pin live traffic to the extension replica.
    with closing(HTTPConnection("127.0.0.1", 18100, timeout=60)) as connection:
        connection.request("POST", "/api/segment", multipart(boundary),
                           {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with connection.getresponse() as reply:
            if reply.status != 200 or reply.headers.get_content_type() != "application/json":
                raise ValueError(f"Expected SAM JSON, received HTTP {reply.status} {reply.headers.get_content_type()}")
            raw = reply.read(MAX_BYTES + 1)
            if not 0 < len(raw) <= MAX_BYTES or reply.length:
                raise ValueError("Empty, incomplete or oversized SAM response")
    with output.open("xb") as file:
        file.write(raw)
