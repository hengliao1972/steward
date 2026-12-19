"""Exercise live upload limits and the offline client's request matching without a network."""

from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import urllib.request
from urllib.request import Request

import sam
import sam_check


class LiveSamTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "response.json"
        mug = Path(directory.name) / "mug.png"
        mug.write_bytes(b"blue mug")
        fixture = patch.object(sam, "MUG", mug)
        fixture.start()
        self.addCleanup(fixture.stop)
        self.boundary = "a" * 32
        self.headers = {"Content-Type": f"multipart/form-data; boundary={self.boundary}"}

    def fetch(self, status=200, body=b"{}", kind="application/json", length=None):
        socket = Mock()
        socket.makefile.return_value = BytesIO(
            f"HTTP/1.1 {status} response\r\nContent-Type: {kind}\r\n"
            f"Content-Length: {len(body) if length is None else length}\r\n\r\n".encode() + body)
        reply = HTTPResponse(socket)
        reply.begin()
        with patch.object(sam, "HTTPSConnection") as client:
            client.return_value.getresponse.return_value = reply
            sam.fetch(self.output)
        client.assert_called_once_with("linxlab-research.com", timeout=60)
        method, path, data, headers = client.return_value.request.call_args.args
        self.assertEqual((method, path), ("POST", "/sam3/api/segment"))
        self.assertEqual(data, sam.multipart(headers["Content-Type"].split("=")[1]))

    def test_bounded_response_and_no_overwrite(self):
        self.fetch()
        self.assertEqual(self.output.read_bytes(), b"{}")
        with self.assertRaises(FileExistsError):
            self.fetch(body=b"[]")
        self.assertEqual(self.output.read_bytes(), b"{}")

    def test_rejects_bad_responses_before_publication(self):
        for options in (dict(status=302), dict(status=500), dict(kind="text/plain"),
                        dict(body=b""), dict(length=8), dict(body=b"0" * (sam.MAX_BYTES + 1))):
            with self.assertRaises(ValueError):
                self.fetch(**options)
            self.assertFalse(self.output.exists())

    def test_only_matching_request_can_decode_the_response(self):
        data = sam.multipart(self.boundary)
        for request in (Request(sam.TARGET, data + b"extra", self.headers),
                        Request(sam.TARGET, data, self.headers, method="GET"),
                        Request("https://invalid.test/", data, self.headers),
                        Request(sam.TARGET, data, {})):
            with self.assertRaises(ValueError):
                sam_check.response(request, timeout=60)
        self.output.write_bytes(b'{"results":[]}')
        valid = Request(sam.TARGET, data, self.headers)

        def run(attempts):
            for _ in range(attempts):
                with urllib.request.urlopen(valid, timeout=60) as reply:
                    self.assertEqual(reply.read(), self.output.read_bytes())
            return 0

        pytest = Mock()
        with patch.object(sam_check, "Path", return_value=self.output), patch.dict(sys.modules, pytest=pytest), \
                patch.object(urllib.request, "urlopen", side_effect=AssertionError("Unexpected network")) as blocked:
            pytest.main.side_effect = lambda args: run(1)
            self.assertEqual(sam_check.main(), 0)
            for count in (0, 2):
                pytest.main.side_effect = lambda args, n=count: run(n)
                with self.assertRaises(RuntimeError):
                    sam_check.main()
            self.assertIs(urllib.request.urlopen, blocked)
