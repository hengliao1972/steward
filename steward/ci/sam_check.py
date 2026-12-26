"""Run only the live SAM test against the worker's response inside the offline container."""

from io import BytesIO
from pathlib import Path
import re
from unittest.mock import patch
from urllib.request import Request

import sam


def response(request: Request, timeout: float) -> BytesIO:
    """Reject any change to the trusted upload except the random multipart boundary."""
    content_type = request.get_header("Content-type", "")
    match = re.fullmatch(r"multipart/form-data; boundary=([a-f0-9]{32})", content_type)
    if (request.get_method() != "POST" or request.full_url != sam.TARGET
            or not match or request.data != sam.multipart(match[1])):
        raise ValueError("Steward's SAM request differs from the worker's live request")
    reply = BytesIO(Path("/sam.json").read_bytes())
    reply.headers = {"Content-Type": "application/json"}
    return reply


def main() -> int:
    """Only the expected single upload can consume the job's live response."""
    import pytest

    def once(request, timeout):
        if upload.call_count != 1:
            raise RuntimeError("A second SAM request cannot reuse a live response")
        return response(request, timeout)

    with patch("urllib.request.urlopen", side_effect=once) as upload:
        status = pytest.main(["tests/sam_live.py", "--steward-suite=core", "-ra", "--tb=short"])
    if status == 0 and upload.call_count != 1:
        raise RuntimeError(f"Expected one SAM upload, received {upload.call_count}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
