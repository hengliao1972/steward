"""Exercise both relay hops where Unix sockets are available and fake only the upstream connections."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from http.client import HTTPConnection, HTTPResponse
from io import BytesIO
import json
from pathlib import Path
import secrets
import socket
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

import relay


STREAM = (b'event: message_start\ndata: {"type":"message_start"}\n\n'
          b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
MESSAGE = {"model": "deepseek-flash", "stream": True, "max_tokens": 256000,
           "messages": [{"role": "user", "content": "Open the drawer"}],
           "thinking": {"type": "enabled"}, "output_config": {"effort": "low"}}
FORM = "multipart/form-data; boundary=" + "a" * 32


def response(body=STREAM, mime="text/event-stream", status=200):
    raw = (f"HTTP/1.1 {status} test\r\nContent-Type: {mime}\r\nSet-Cookie: secret=1\r\n"
           f"Content-Length: {len(body)}\r\n\r\n").encode() + body
    incoming = Mock()
    incoming.makefile.return_value = BytesIO(raw)
    result = HTTPResponse(incoming)
    result.begin()
    return result


class RelayTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.key = secrets.token_hex(24)
        self.tls = stack.enter_context(patch.object(relay, "HTTPSConnection"))
        self.sam = stack.enter_context(patch.object(relay, "HTTPConnection"))
        self.tls.return_value.getresponse.side_effect = response
        if hasattr(socket, "AF_UNIX"):
            path = Path(stack.enter_context(TemporaryDirectory())) / "api.sock"
            self.usage = stack.enter_context(relay.serve(path, self.key))
            server = stack.enter_context(relay._Server(("127.0.0.1", 0), relay._Bridge))
            server.path = str(path)
        else:
            # Windows has no Unix socket in the Python standard library.
            server = stack.enter_context(relay._Server(("127.0.0.1", 0), relay._Handler))
            server.key, server.usage = self.key, relay.Usage()
            self.usage = server.usage
        self.address = server.server_address
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)

    def request(self, path=relay.MESSAGES, body=None, mime="application/json", method="POST", **headers):
        with closing(HTTPConnection(*self.address, timeout=5)) as client:
            client.request(method, path, json.dumps(MESSAGE) if body is None else body,
                           {"Content-Type": mime, "Authorization": "Bearer ignore",
                            "Host": "ignored.invalid", "x-api-key": "placeholder", **headers})
            with client.getresponse() as reply:
                self.assertIsNone(reply.getheader("Set-Cookie"))
                return reply.status, reply.read()

    def test_health_and_malformed_attempts_do_not_contact_services(self):
        self.assertEqual(self.request("/health", method="GET"), (200, b""))
        for path in ("https://ignored.invalid/anthropic/v1/messages", "/anthropic/v1/files",
                     "/anthropic/v1/messages?key=x", "/sam3/api/sessions"):
            self.assertEqual(self.request(path)[0], 404)
        for changes in ({"model": "other"}, {"stream": False}, {"max_tokens": True}, {"messages": []},
                        {"max_tokens": 0}, {"thinking": {"budget_tokens": False}},
                        {"max_tokens": 2000, "thinking": {"budget_tokens": 2000}},
                        {"messages": [{"content": [{"source": {"file_id": "account-file"}}]}]},
                        {"messages": [{"content": [{"source": {"type": "url"}}]}]}):
            self.assertEqual(self.request(body=json.dumps(MESSAGE | changes))[0], 400)
        self.assertEqual(self.request(**{"Transfer-Encoding": "chunked"})[0], 400)
        limit = relay.ROUTES[relay.MESSAGES][2]
        self.assertEqual(self.request(**{"Content-Length": str(limit + 1)})[0], 413)
        self.assertEqual(self.request(body=b"bad json")[0], 400)
        self.assertEqual(self.request(relay.SEGMENT)[0], 415)
        self.assertEqual(self.request(mime=FORM)[0], 415)
        self.tls.assert_not_called()
        self.assertEqual(self.usage.counts(), {"deepseek": 0, "sam": 0})

    def test_streamed_message_preserves_the_provider_budget_and_pins_headers(self):
        self.assertEqual(self.request(**{"anthropic-beta": relay.TOOL_BETA}), (200, STREAM))
        self.tls.assert_called_once_with("api.deepseek.com", timeout=300)
        method, path, body, headers = self.tls.return_value.request.call_args.args
        self.assertEqual((method, path), ("POST", "/anthropic/v1/messages"))
        self.assertEqual(json.loads(body), MESSAGE)
        self.assertEqual(headers, {"Content-Type": "application/json", "Accept": "text/event-stream",
                                   "anthropic-version": "2023-06-01", "x-api-key": self.key,
                                   "anthropic-beta": relay.TOOL_BETA})
        self.assertEqual(self.usage.counts(), {"deepseek": 1, "sam": 0})

    def test_large_and_small_thinking_budgets_pass_through_unchanged(self):
        for output, thinking in ((256000, 64000), (3000, 2000)):
            message = MESSAGE | {"model": "deepseek-v4-flash", "max_tokens": output,
                                 "thinking": {"type": "enabled", "budget_tokens": thinking}}
            self.assertEqual(self.request(body=json.dumps(message)), (200, STREAM))
            self.assertEqual(json.loads(self.tls.return_value.request.call_args.args[2]), message)

    def test_inline_conversation_can_exceed_four_mib(self):
        body = json.dumps(MESSAGE | {"messages": [{"role": "user", "content": "a" * (4 * 1024 ** 2)}]})
        self.assertEqual(self.request(body=body), (200, STREAM))
        self.assertEqual(json.loads(self.tls.return_value.request.call_args.args[2]), json.loads(body))

    def test_stream_memory_bound_applies_to_one_line_not_the_whole_reply(self):
        delta = b'data: {"type":"content_block_delta"}\n\n'
        stream = delta * 12 + STREAM
        self.tls.return_value.getresponse.side_effect = [response(stream), response(b'x' * 65 + STREAM)]
        with patch.object(relay, "MAX_REPLY", 64):
            self.assertEqual(self.request(), (200, stream))
            self.assertEqual(self.request(), (200, b""))
        self.assertEqual(self.usage.counts()["deepseek"], 1)

    def test_closing_excludes_incomplete_responses(self):
        handler = object.__new__(relay._Handler)
        handler.server = Mock()
        handler.server.closing.is_set.return_value = True
        handler._headers = Mock()
        handler.wfile = BytesIO()
        with self.assertRaises(ValueError):
            handler._reply(response(), "deepseek")
        self.assertEqual(handler.wfile.getvalue(), b"")
        handler.server.usage.record.assert_not_called()

    def test_segment_never_receives_deepseek_credentials(self):
        result = b'{"results":[]}'
        self.sam.return_value.getresponse.side_effect = lambda: response(result, "application/json")
        for _ in range(26):
            self.assertEqual(self.request(relay.SEGMENT, b"test", FORM), (200, result))
        self.tls.assert_not_called()
        self.sam.assert_called_with("127.0.0.1", 18100, timeout=120)
        self.sam.return_value.request.assert_called_with("POST", "/api/segment", b"test",
                                                        {"Content-Type": FORM})
        self.assertEqual(self.usage.counts(), {"deepseek": 0, "sam": 26})

    def test_concurrent_failures_release_the_slot_without_exposing_errors(self):
        self.tls.return_value.getresponse.side_effect = OSError(self.key)
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: self.request(), range(11)))
        self.assertCountEqual(results, [(502, b"")] * 11)
        self.assertEqual(self.tls.call_count, 11)
        self.assertEqual(self.usage.counts()["deepseek"], 0)

    def test_successive_calls_have_no_artificial_delay_or_count_cutoff(self):
        with patch("time.sleep") as pause:
            for _ in range(10):
                self.assertEqual(self.request(), (200, STREAM))
        pause.assert_not_called()
        self.assertEqual(self.usage.counts()["deepseek"], 10)

    def test_bad_response_or_truncated_stream_does_not_count(self):
        self.tls.return_value.getresponse.side_effect = [
            response(status=302), response(self.key.encode(), status=401),
            response(mime="text/plain"), response(b'data: {"type":"message_start"}\n\n'),
            response(b'data: {"type":"error"}\n\n'), response(self.key.encode()),
        ]
        self.sam.return_value.getresponse.side_effect = [
            response(b'{"error":"missing results"}', "application/json"),
            response(b'{"results":[]}', "application/json"),
        ]
        for status in (502, 401, 502):
            self.assertEqual(self.request(), (status, b""))
        for _ in range(3):
            self.assertNotIn(self.key.encode(), self.request()[1])
        self.assertEqual(self.request(relay.SEGMENT, b"test", FORM)[0], 502)
        with patch.object(relay, "MAX_REPLY", 4):
            self.assertEqual(self.request(relay.SEGMENT, b"test", FORM)[0], 502)
        self.assertEqual(self.usage.counts(), {"deepseek": 0, "sam": 0})


if __name__ == "__main__":
    unittest.main()
