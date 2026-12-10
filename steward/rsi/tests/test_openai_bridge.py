"""Tests for the recording pass-through proxy and its incremental trace."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from steward_rsi.openai_bridge import (
    BridgeConfig,
    OpenAIBridgeServer,
    harness_model_patch,
    install_harness_model_patch,
    replay_trace,
)

SECRET = "sk-upstream-secret"


class FakeUpstream:
    """OpenAI-compatible server that records requests and answers with text or a streamed tool call."""

    def __init__(self):
        self.requests: list[dict] = []
        self.auth: list[str] = []
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: A002
                return

            def do_GET(self):  # noqa: N802
                body = json.dumps({"data": [{"id": "local-4b"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):  # noqa: N802
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                upstream.requests.append(req)
                upstream.auth.append(self.headers.get("Authorization", ""))
                if req.get("messages", [{}])[-1].get("content") == "fail":
                    body = json.dumps({"error": {"message": f"bad key {SECRET}"}}).encode()
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if req.get("stream"):
                    chunks = [
                        {"model": "local-4b", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "look "}}]},
                        {"choices": [{"index": 0, "delta": {"reasoning_content": "first"}}]},
                        {"choices": [{"index": 0, "delta": {"tool_calls": [
                            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "observe", "arguments": "{\"cam"}}]}}]},
                        {"choices": [{"index": 0, "delta": {"tool_calls": [
                            {"index": 0, "function": {"arguments": "\": \"wrist\"}"}}]}}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                         "usage": {"prompt_tokens": 9, "completion_tokens": 4}},
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for c in chunks:
                        self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                body = json.dumps({"model": "local-4b", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": "done"}}], "usage": {"total_tokens": 3}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def _post(url: str, payload: dict) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer placeholder"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


class RecordingProxyTest(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.td = tempfile.TemporaryDirectory()
        self.trace = Path(self.td.name) / "ep" / "trace.jsonl"
        self.proxy = OpenAIBridgeServer(BridgeConfig(upstream_base_url=self.up.base_url, model="local-4b",
                                                     api_key=SECRET, trace_path=self.trace)).start()

    def tearDown(self):
        self.proxy.stop()
        self.up.stop()
        self.td.cleanup()

    def test_conversation_is_forwarded_and_traced_incrementally(self):
        url = self.proxy.base_url + "/chat/completions"
        tools = [{"type": "function", "function": {"name": "observe", "parameters": {"type": "object"}}}]
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 4000}}
        m1 = [{"role": "system", "content": "robot"}, {"role": "user", "content": [{"type": "text", "text": "go"}, image]}]
        status, body = _post(url, {"model": "anything", "stream": True, "tools": tools, "messages": m1})
        self.assertEqual(status, 200)
        self.assertIn(b"data: [DONE]", body)  # the SSE stream reaches the client unchanged

        a1 = {"role": "assistant", "content": None, "reasoning_content": "look first", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "observe", "arguments": "{\"cam\": \"wrist\"}"}}]}
        m2 = m1 + [a1, {"role": "tool", "tool_call_id": "call_1", "content": [image]}]
        status, body = _post(url, {"model": "anything", "tools": tools, "messages": m2})
        self.assertEqual((status, json.loads(body)["choices"][0]["message"]["content"]), (200, "done"))

        # The upstream got the overridden model and the real key; the Harness only sent a placeholder.
        self.assertEqual([r["model"] for r in self.up.requests], ["local-4b", "local-4b"])
        self.assertEqual(self.up.auth, [f"Bearer {SECRET}"] * 2)
        self.assertEqual(self.up.requests[1]["messages"], m2)

        rows = [json.loads(line) for line in self.trace.read_text().splitlines()]
        self.assertEqual([r["prefix_len"] for r in rows], [0, 3])
        self.assertEqual(rows[0]["assistant_message"], a1)
        self.assertEqual(rows[0]["usage"], {"prompt_tokens": 9, "completion_tokens": 4})
        self.assertEqual(rows[1]["new_messages"], m2[3:])
        self.assertIn("tools", rows[0])
        self.assertNotIn("tools", rows[1])  # unchanged tool list is not repeated
        self.assertEqual(self.trace.read_text().count("A" * 4000), 2)  # each image stored once
        self.assertNotIn(SECRET, self.trace.read_text())

        full = replay_trace(rows)
        self.assertEqual(full[1]["request_messages"], m2)
        self.assertEqual(full[1]["tools"], tools)

    def test_unrelated_request_and_errors_are_stored_whole(self):
        url = self.proxy.base_url + "/chat/completions"
        _post(url, {"messages": [{"role": "user", "content": "a"}]})
        status, body = _post(url, {"messages": [{"role": "user", "content": "fail"}]})
        self.assertEqual(status, 429)
        self.assertNotIn(SECRET.encode(), body)
        _post(url, {"messages": [{"role": "user", "content": "b"}]})
        rows = [json.loads(line) for line in self.trace.read_text().splitlines()]
        self.assertEqual([(r["status"], r["prefix_len"]) for r in rows], [(200, 0), (429, 0), (200, 0)])
        self.assertEqual([r["request_messages"][-1]["content"] for r in replay_trace(rows)], ["a", "fail", "b"])

    def test_buffered_sse_under_json_content_type(self):
        sse = (b'data: {"model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
               b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        proxy = OpenAIBridgeServer(
            BridgeConfig(upstream_base_url="http://unused/v1", trace_path=self.trace),
            transport=lambda method, url, headers, body, timeout: (200, "application/json", [sse])).start()
        try:
            req = urllib.request.Request(proxy.base_url + "/chat/completions", method="POST",
                                         data=json.dumps({"stream": True, "messages": [{"role": "user", "content": "x"}]}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.headers["Content-Type"], "text/event-stream")
                self.assertEqual(resp.read(), sse)
        finally:
            proxy.stop()
        row = json.loads(self.trace.read_text().splitlines()[-1])
        self.assertEqual((row["status"], row["assistant_message"]["content"], row["finish_reason"]), (200, "hi", "stop"))

    def test_models_endpoint_is_forwarded(self):
        with urllib.request.urlopen(self.proxy.base_url + "/models", timeout=10) as resp:
            self.assertEqual(json.loads(resp.read())["data"][0]["id"], "local-4b")


class HarnessPatchTest(unittest.TestCase):
    def test_patch_selects_openai_completions_provider(self):
        text = harness_model_patch("http://127.0.0.1:9/v1", "local-4b", reasoning_effort="high")
        self.assertIn("api: openai-completions", text)
        self.assertIn('baseURL: "http://127.0.0.1:9/v1"', text)
        self.assertIn("apiKeyEnv: STEWARD_RSI_CONTROLLER_KEY", text)
        self.assertIn("input: [text, image]", text)
        self.assertIn('- id: agent-default-model\n  config: {provider: rsi, model: "local-4b", reasoningEffort: high}', text)

    def test_install_refuses_existing_home_patch(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            install_harness_model_patch(home, "- id: x\n")
            (home / "cordis.patch.yml").write_text("- id: llm-pi-ai\n")
            with self.assertRaises(RuntimeError):
                install_harness_model_patch(home, "- id: x\n")
            (home / "cordis.patch.yml").write_text("[]\n")
            install_harness_model_patch(home, "- id: y\n")
            self.assertEqual((home / "cordis.patch.yml").read_text(), "- id: y\n")


if __name__ == "__main__":
    unittest.main()
