"""Recording pass-through proxy for an OpenAI-compatible controller endpoint.

The Steward Robot Harness reaches OpenAI-compatible servers natively: its ``llm-pi-ai`` provider
with ``api: openai-completions`` posts ``/chat/completions`` to any ``baseURL``
(:func:`harness_model_patch` writes that configuration). No protocol translation is needed.

:class:`OpenAIBridgeServer` sits between the Harness and the real endpoint (a local ``sglang`` /
``vllm`` server or a remote API). It forwards ``POST /v1/chat/completions`` unchanged except for
the optional model / ``reasoning_effort`` override and the upstream key, relays streaming
responses chunk by chunk, forwards ``GET /v1/models``, and appends one row per completed call to
``trace.jsonl``. The upstream key lives only in this process; the Harness sees a placeholder.

Trace rows are incremental. A request whose messages extend the previous request plus its reply
is stored as ``prefix_len`` and the ``new_messages`` after that prefix; any other request is
stored whole with ``prefix_len = 0``. ``tools`` is stored only when it changes. Use
:func:`replay_trace` to rebuild each call's full conversation.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterable

from .providers import redact

TRACE_FORMAT = "openai-incremental-1"
CONTROLLER_KEY_ENV = "STEWARD_RSI_CONTROLLER_KEY"
PROXY_PLACEHOLDER_KEY = "steward-rsi-proxy"  # the proxy replaces it with the upstream key

# (method, url, headers, body | None, timeout) -> (status, content type, body chunks)
Transport = Callable[[str, str, dict[str, str], "bytes | None", float], tuple[int, str, Iterable[bytes]]]


def _default_transport(method: str, url: str, headers: dict[str, str], body: bytes | None,
                       timeout: float) -> tuple[int, str, Iterable[bytes]]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - configured endpoint
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", "application/json"), [err.read()]

    def lines() -> Iterable[bytes]:
        with resp:
            yield from resp  # line by line, so SSE events are relayed as they arrive

    return resp.status, resp.headers.get("Content-Type", "application/json"), lines()


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _digest(obj) -> str:
    return hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()[:16]


class StreamAssembler:
    """Fold OpenAI ``chat.completion.chunk`` SSE lines into one assistant message."""

    def __init__(self) -> None:
        self._buf = b""
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.tool_calls: dict[int, dict] = {}
        self.finish_reason: str | None = None
        self.usage: dict | None = None
        self.model: str | None = None

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            self._line(line.strip())

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            return
        try:
            obj = json.loads(data.decode("utf-8"))
        except ValueError:
            return
        if not isinstance(obj, dict):
            return
        self.model = obj.get("model") or self.model
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                self.content.append(delta["content"])
            if isinstance(delta.get("reasoning_content"), str):
                self.reasoning.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                slot = self.tool_calls.setdefault(int(tc.get("index", 0)), {
                    "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    def message(self) -> dict:
        if self._buf.strip():
            self._line(self._buf.strip())
            self._buf = b""
        msg: dict = {"role": "assistant", "content": "".join(self.content) or None}
        if self.reasoning:
            msg["reasoning_content"] = "".join(self.reasoning)
        if self.tool_calls:
            msg["tool_calls"] = [self.tool_calls[i] for i in sorted(self.tool_calls)]
        return msg


class TraceWriter:
    """Append incremental trace rows; thread-safe, one row per completed call."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._prev_digests: list[str] = []
        self._prev_tools: str | None = None
        self._turn = 0

    def record(self, request: dict, assistant: dict | None, *, status: int, elapsed_s: float,
               model: str | None, finish_reason: str | None, usage: dict | None) -> None:
        messages = request.get("messages") if isinstance(request.get("messages"), list) else []
        digests = [_digest(m) for m in messages]
        tools = request.get("tools")
        tools_key = _digest(tools) if tools is not None else None
        with self._lock:
            n = len(self._prev_digests)
            prefix_len = n if n and digests[:n] == self._prev_digests else 0
            row = {
                "format": TRACE_FORMAT,
                "turn": self._turn,
                "ts": round(time.time(), 3),
                "elapsed_s": round(elapsed_s, 3),
                "status": status,
                "model": model or request.get("model"),
                "prefix_len": prefix_len,
                "new_messages": messages[prefix_len:],
                "assistant_message": assistant,
                "finish_reason": finish_reason,
                "usage": usage,
            }
            if self._turn == 0 or tools_key != self._prev_tools:
                row["tools"] = tools
            self._turn += 1
            if status < 400 and assistant:
                self._prev_digests = digests + [_digest(assistant)]
            else:
                self._prev_digests = digests
            self._prev_tools = tools_key
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def replay_trace(rows: Iterable[dict]) -> list[dict]:
    """Rebuild every call of an incremental trace.

    Returns one dict per row with the row's fields plus ``request_messages`` (the full message list
    the model saw) and ``tools`` (the tool list in effect). The writer chains each prefix to the
    previous row's messages plus its assistant reply, so rows must be passed in file order.
    """
    out: list[dict] = []
    context: list[dict] = []
    tools = None
    for row in rows:
        if "tools" in row:
            tools = row["tools"]
        n = int(row.get("prefix_len") or 0)
        if n > len(context):
            raise ValueError(f"trace row {row.get('turn')} references {n} earlier messages; only {len(context)} known")
        messages = context[:n] + list(row.get("new_messages") or [])
        full = dict(row)
        full["request_messages"] = messages
        full["tools"] = tools
        out.append(full)
        assistant = row.get("assistant_message")
        context = messages + [assistant] if (assistant and int(row.get("status", 200)) < 400) else messages
    return out


@dataclass
class BridgeConfig:
    upstream_base_url: str
    model: str = ""
    api_key: str = ""
    reasoning_effort: str = ""
    timeout_s: float = 300.0
    trace_path: Path | None = None
    extra_headers: dict[str, str] | None = None


class OpenAIBridgeServer:
    """In-process threaded HTTP proxy that forwards OpenAI Chat Completions and records traces."""

    def __init__(self, cfg: BridgeConfig, host: str = "127.0.0.1", port: int = 0,
                 transport: Transport = _default_transport):
        self.cfg = cfg
        self.transport = transport
        self.trace = TraceWriter(cfg.trace_path) if cfg.trace_path is not None else None
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def host(self) -> str:
        return str(self._server.server_address[0])

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        """OpenAI base URL to give the Harness (ends in ``/v1``)."""
        return f"http://{self.host}:{self.port}/v1"

    def start(self) -> "OpenAIBridgeServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _upstream(self, suffix: str) -> str:
        base = self.cfg.upstream_base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")]
        return base + suffix

    def _headers(self, accept: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": accept}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        if self.cfg.extra_headers:
            headers.update(self.cfg.extra_headers)
        return headers

    def _make_handler(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # noqa: A002
                return

            def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _error(self, code: int, message: str) -> None:
                msg = redact(message, bridge.cfg.api_key)[:1000]
                self._send(code, json.dumps({"error": {"type": "proxy_error", "message": msg}}).encode("utf-8"))

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                if path in ("", "/health", "/v1/health"):
                    self._send(200, json.dumps({"ok": True, "model": bridge.cfg.model}).encode("utf-8"))
                    return
                if path not in ("/v1/models", "/models"):
                    self._error(404, f"unknown path: {path}")
                    return
                try:
                    status, ctype, chunks = bridge.transport(
                        "GET", bridge._upstream("/models"), bridge._headers("application/json"), None,
                        bridge.cfg.timeout_s)
                    body = b"".join(chunks)
                except Exception as err:  # noqa: BLE001 - reported to the client as 502
                    self._error(502, f"upstream unreachable: {err}")
                    return
                self._send(status, body, ctype)

            def do_POST(self):  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                if path not in ("/v1/chat/completions", "/chat/completions"):
                    self._error(404, f"unsupported endpoint: {path}")
                    return
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except ValueError as err:
                    self._error(400, f"invalid JSON: {err}")
                    return
                if not isinstance(payload, dict):
                    self._error(400, "request body must be a JSON object")
                    return
                if bridge.cfg.model:
                    payload["model"] = bridge.cfg.model
                if bridge.cfg.reasoning_effort:
                    payload["reasoning_effort"] = bridge.cfg.reasoning_effort
                stream = bool(payload.get("stream"))
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                t0 = time.monotonic()
                try:
                    status, ctype, chunks = bridge.transport(
                        "POST", bridge._upstream("/chat/completions"),
                        bridge._headers("text/event-stream" if stream else "application/json"),
                        body, bridge.cfg.timeout_s)
                except Exception as err:  # noqa: BLE001 - reported to the client as 502
                    self._error(502, f"upstream unreachable: {err}")
                    return

                # A streamed reply has no Content-Length and closes the connection after the trace
                # row is written, so the caller sees the end of the stream only after recording.
                if status >= 400 or not stream or "text/event-stream" not in ctype:
                    try:
                        data = b"".join(chunks)
                    except Exception as err:  # noqa: BLE001 - connection dropped mid-body
                        self._error(502, f"upstream read failed: {err}")
                        return
                    if status >= 400:
                        bridge._record(payload, None, status, t0, None, None, None)
                        self._error(status, data.decode("utf-8", errors="replace"))
                        return
                    if stream and data.lstrip().startswith(b"data:"):
                        # A buffering forwarder returned the SSE body under a JSON content type.
                        asm = StreamAssembler()
                        asm.feed(data + b"\n")
                        bridge._record(payload, asm.message(), status, t0, asm.model,
                                       asm.finish_reason, asm.usage)
                        self._send(status, data, "text/event-stream")
                        return
                    # Record before replying so the row exists once the caller has the answer.
                    try:
                        resp = json.loads(data.decode("utf-8"))
                        choice = (resp.get("choices") or [{}])[0]
                        bridge._record(payload, choice.get("message"), status, t0, resp.get("model"),
                                       choice.get("finish_reason"), resp.get("usage"))
                    except (ValueError, AttributeError, IndexError):
                        bridge._record(payload, None, 502, t0, None, None, None)
                    self._send(status, data, ctype)
                    return

                asm = StreamAssembler()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                ok = True
                try:
                    for chunk in chunks:
                        asm.feed(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except Exception:  # noqa: BLE001 - either side dropped; the call is recorded as failed
                    ok = False
                msg = asm.message()
                bridge._record(payload, msg if ok else None, status if ok else 502, t0, asm.model,
                               asm.finish_reason, asm.usage)

        return Handler

    def _record(self, request: dict, assistant: dict | None, status: int, t0: float,
                model: str | None, finish_reason: str | None, usage: dict | None) -> None:
        if self.trace is None:
            return
        self.trace.record(request, assistant, status=status, elapsed_s=time.monotonic() - t0,
                          model=model, finish_reason=finish_reason, usage=usage)


def harness_model_patch(base_url: str, model: str, *, api_key_env: str = CONTROLLER_KEY_ENV,
                        provider: str = "rsi", reasoning_effort: str = "",
                        context_window: int = 131072, max_tokens: int = 32768,
                        images: bool = True) -> str:
    """Cordis loader patch that points the Harness default model at ``base_url``.

    The rows configure ``llm-pi-ai`` with one ``openai-completions`` provider and select it in
    ``agent-default-model``. ``api_key_env`` names the environment variable the Harness reads for
    its bearer token; with the recording proxy that value is a placeholder.
    """
    name = model or "default"
    inputs = "[text, image]" if images else "[text]"
    effort = f", reasoningEffort: {reasoning_effort}" if reasoning_effort else ""
    return (
        "- id: llm-pi-ai\n"
        "  config:\n"
        "    providers:\n"
        f"      {provider}:\n"
        "        api: openai-completions\n"
        f"        baseURL: {json.dumps(base_url)}\n"
        f"        apiKeyEnv: {api_key_env}\n"
        "        compat: {thinkingFormat: deepseek, supportsDeveloperRole: false}\n"
        "        models:\n"
        f"          - {{id: {json.dumps(name)}, name: {json.dumps(name)}, contextWindow: {context_window}, "
        f"maxTokens: {max_tokens}, input: {inputs}, "
        "reasoningEfforts: {low: low, medium: medium, high: high}}\n"
        "- id: agent-default-model\n"
        f"  config: {{provider: {provider}, model: {json.dumps(name)}{effort}}}\n"
    )


def install_harness_model_patch(harness_home: Path, patch_text: str) -> Path:
    """Write ``patch_text`` as the home-level ``cordis.patch.yml`` of a per-episode Harness copy.

    The home-level layer applies after the profile's own patch, so it overrides the profile's
    model rows. An existing non-empty home-level patch is refused rather than merged.
    """
    target = harness_home / "cordis.patch.yml"
    if target.is_file() and target.read_text(encoding="utf-8").strip() not in ("", "[]"):
        raise RuntimeError(f"{target} already holds a home-level patch; remove it from the harness template "
                           "or configure the model there")
    target.write_text(patch_text, encoding="utf-8")
    return target


def probe_openai_endpoint(base_url: str, api_key: str = "", timeout_s: float = 10.0) -> tuple[bool, str]:
    """Read-only health/models probe for an OpenAI-compatible server (never logs the key)."""
    base = base_url.rstrip("/")
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err = "no response"
    for suffix in ("/models", "/health"):
        url = base + suffix
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - configured endpoint
                body = resp.read().decode("utf-8", errors="replace")
                return True, f"HTTP {resp.status} from {url} ({body[:120].strip()})"
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                return False, f"HTTP {err.code} auth error at {url}"
            last_err = f"HTTP {err.code}"
        except Exception as err:  # noqa: BLE001 - probe reports any failure as text
            last_err = redact(str(err), api_key)
    return False, f"unreachable at {base} ({last_err})"


def serve_forever(cfg: BridgeConfig, host: str = "127.0.0.1", port: int = 18742) -> None:
    """Run the proxy in the foreground until interrupted."""
    server = OpenAIBridgeServer(cfg, host=host, port=port)
    print(f"steward_rsi recording proxy on {server.base_url} -> {cfg.upstream_base_url} "
          f"(model={cfg.model or '<passthrough>'}, trace={cfg.trace_path or 'off'})", flush=True)
    server.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
