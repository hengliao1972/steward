"""Shared race-free local VLM Unix-socket & token transport for Real2Sim v2.6.

Consolidates security-hardened local relay transport across:
  - `eval/semantic_terminal_verifier.py` (Stage 6b terminal VLM audit)
  - `control/agentic_stage5_loop.py` (Stage 5 closed-loop VLM repair agent)

Security invariants:
  1. Raw path component walk via `openat(O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`
     + `os.fstat`: rejects `..` traversal, rejects symlinks and non-directories at every level,
     and pins the immediate parent directory inode as a file descriptor (`parent_fd`).
  2. Socket paths (`require_private_parent=True`): immediate parent must be owned by `euid`
     with mode `(st_mode & 0o077) == 0` (`0700`); non-immediate ancestors forbid world-write
     (`0o002`, except root-owned sticky `/tmp`) and shared multi-user group-write (permitting
     only single-owner Linux UPG `0775` or `0755`).
  3. Token file paths (`require_private_parent=False`): strictly preserves `st_uid in (0, euid)`
     and no group/world-write (unless root-owned sticky) across every ancestor, and opens the
     leaf via `os.open(leaf, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW, dir_fd=parent_fd)`
     followed by `os.fstat` verifying `S_ISREG`, `st_uid == euid`, `0600`, and bounded size.
  4. On Linux, AF_UNIX connections target `/proc/self/fd/{parent_fd}/{leaf}` directly (zero
     ancestor-rename TOCTOU window) and enforce `SO_PEERCRED.uid == euid` fail-closed before
     any HTTP bytes or Bearer token are transmitted.
  5. Chat-completion payloads support explicit DeepSeek `thinking_mode` (`"enabled"` / `"disabled"`,
     overridable via `R2S_VLM_THINKING_MODE`), automatically scaling `max_tokens` to at least
     `DEFAULT_VLM_THINKING_MAX_TOKENS` (16384) when thinking is enabled, extracting strictly
     `message["content"]` (never `reasoning_content`), and detecting truncated empty responses for retry.
"""
from __future__ import annotations

import copy
import errno
import os
import socket
import stat
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    import grp
    import pwd
except ImportError:
    grp = None  # type: ignore[assignment]
    pwd = None  # type: ignore[assignment]

DEFAULT_VLM_MODEL = "deepseek-flash"
DEFAULT_VLM_MAX_TOKENS = 2048
DEFAULT_VLM_THINKING_MAX_TOKENS = 16384
RETRY_VLM_THINKING_MAX_TOKENS = 32768
DEFAULT_VLM_THINKING_TIMEOUT_S = 180.0
MAX_VLM_TOKEN_BYTES = 512
MAX_VLM_RESPONSE_BYTES = 524_288
VLM_THINKING_ENV_VAR = "R2S_VLM_THINKING_MODE"
_VALID_THINKING_MODES = frozenset({"enabled", "disabled"})


def close_fd_safely(fd: int | None) -> None:
    if fd is not None and isinstance(fd, int) and not isinstance(fd, bool) and fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass


def is_single_owner_upg(st: os.stat_result) -> bool:
    """Return True iff st_uid == st_gid and no other passwd/group account belongs to st_gid."""
    if grp is None or pwd is None or st.st_uid != st.st_gid:
        return False
    try:
        pw = pwd.getpwuid(st.st_uid)
        gr = grp.getgrgid(st.st_gid)
    except KeyError:
        return False
    if any(member != pw.pw_name for member in gr.gr_mem):
        return False
    for entry in pwd.getpwall():
        if entry.pw_gid == st.st_gid and entry.pw_uid != st.st_uid:
            return False
    return True


def open_verified_parent_dirfd(target: Path, *, require_private_parent: bool = True) -> tuple[int, str]:
    """Walk raw path components via O_DIRECTORY|O_NOFOLLOW dirfds and return (pinned_parent_fd, leaf_name)."""
    raw_str = str(target)
    raw_parts = Path(raw_str).parts
    if ".." in raw_parts:
        raise PermissionError(f"path_traversal_dotdot_rejected:{raw_str}")
    if not target.is_absolute():
        cwd_parts = Path(os.getcwd()).parts
        if ".." in cwd_parts:
            raise PermissionError("cwd_contains_dotdot")
        full_parts = cwd_parts + tuple(p for p in raw_parts if p not in ("", "."))
    else:
        full_parts = tuple(p for p in raw_parts if p not in ("", "."))
    if len(full_parts) < 2:
        raise PermissionError(f"invalid_target_path:{raw_str}")

    leaf_name = full_parts[-1]
    if not leaf_name or leaf_name in (".", "..") or "/" in leaf_name:
        raise PermissionError(f"invalid_target_leaf:{raw_str}")

    euid = os.geteuid()
    parent_parts = full_parts[:-1]
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    step_flags = dir_flags | getattr(os, "O_NOFOLLOW", 0)

    cur_fd: int | None = None
    cur_path = Path(parent_parts[0])
    try:
        try:
            cur_fd = os.open(str(cur_path), dir_flags)
        except OSError as exc:
            raise PermissionError(f"untrusted_non_dir_or_symlink_ancestor:{cur_path}") from exc

        for idx in range(len(parent_parts)):
            if idx > 0:
                seg = parent_parts[idx]
                cur_path = cur_path / seg
                try:
                    next_fd = os.open(seg, step_flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise PermissionError(f"untrusted_non_dir_or_symlink_ancestor:{cur_path}") from exc
                    raise
                os.close(cur_fd)
                cur_fd = next_fd

            st = os.fstat(cur_fd)
            if not stat.S_ISDIR(st.st_mode):
                raise PermissionError(f"untrusted_non_dir_or_symlink_ancestor:{cur_path}")

            is_immediate_parent = idx == len(parent_parts) - 1
            is_sticky_root = st.st_uid == 0 and bool(st.st_mode & stat.S_ISVTX)

            if require_private_parent:
                if is_immediate_parent:
                    if st.st_uid != euid or (st.st_mode & 0o077) != 0:
                        raise PermissionError(f"insecure_parent_dir:{cur_path}")
                else:
                    if bool(st.st_mode & 0o002) and not is_sticky_root:
                        raise PermissionError(f"world_writable_ancestor_dir:{cur_path}")
                    if bool(st.st_mode & 0o020) and not is_sticky_root and not is_single_owner_upg(st):
                        raise PermissionError(f"writable_ancestor_dir:{cur_path}")
            else:
                if st.st_uid not in (0, euid):
                    raise PermissionError(f"untrusted_ancestor_owner:{cur_path}")
                if bool(st.st_mode & 0o022) and not is_sticky_root:
                    raise PermissionError(f"writable_ancestor_dir:{cur_path}")

        assert cur_fd is not None
        out_fd = cur_fd
        cur_fd = None
        return out_fd, leaf_name
    finally:
        if cur_fd is not None:
            close_fd_safely(cur_fd)


def verify_trusted_ancestors(target: Path, *, require_private_parent: bool = True) -> None:
    """Verify full ancestor chain via race-free dirfd O_NOFOLLOW traversal."""
    parent_fd, _ = open_verified_parent_dirfd(target, require_private_parent=require_private_parent)
    close_fd_safely(parent_fd)


def open_verified_unix_socket_endpoint(
    sock_path: Path,
    *,
    non_socket_exc: type[Exception] = ValueError,
) -> tuple[int, str]:
    """Pin and verify AF_UNIX socket parent dirfd + leaf socket; return (parent_fd, connect_target).

    Caller MUST close the returned `parent_fd` in a `finally:` block after `connect()` completes.
    """
    euid = os.geteuid()
    parent_fd: int | None = None
    try:
        parent_fd, leaf_name = open_verified_parent_dirfd(sock_path, require_private_parent=True)
        ss = os.lstat(leaf_name, dir_fd=parent_fd)
        if not stat.S_ISSOCK(ss.st_mode):
            if issubclass(non_socket_exc, PermissionError):
                raise non_socket_exc(f"vlm_socket_insecure_or_not_socket:{sock_path}")
            raise non_socket_exc(f"Path is not a Unix domain socket: {sock_path}")
        if ss.st_uid != euid or (ss.st_mode & 0o077) != 0:
            raise PermissionError(f"vlm_socket_insecure_or_not_socket:{sock_path}")

        if sys.platform.startswith("linux"):
            if not hasattr(socket, "SO_PEERCRED"):
                raise PermissionError("vlm_peercred_unavailable")
            if not os.path.isdir("/proc/self/fd"):
                raise PermissionError("vlm_proc_self_fd_unavailable")
            connect_target = f"/proc/self/fd/{parent_fd}/{leaf_name}"
            if len(connect_target.encode("utf-8")) > 104:
                raise PermissionError("vlm_socket_pinned_path_too_long")
        else:
            connect_target = str(sock_path)

        out_fd = parent_fd
        parent_fd = None
        return out_fd, connect_target
    finally:
        if parent_fd is not None:
            close_fd_safely(parent_fd)


def validate_unix_socket_security(sock_path: Path) -> None:
    """Validate AF_UNIX socket ancestor chain, private parent, ownership, and 0600/0700 mode."""
    parent_fd, _ = open_verified_unix_socket_endpoint(sock_path)
    close_fd_safely(parent_fd)


def connect_pinned_unix_socket(
    connect_target: str,
    *,
    expected_uid: int | None = None,
    timeout: float | None = None,
) -> socket.socket:
    """Connect to a pinned AF_UNIX endpoint and enforce SO_PEERCRED UID equality before returning."""
    uid_check = os.geteuid() if expected_uid is None else int(expected_uid)
    if sys.platform.startswith("linux") and not hasattr(socket, "SO_PEERCRED"):
        raise PermissionError("vlm_peercred_unavailable")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        if timeout is not None:
            sock.settimeout(timeout)
        sock.connect(connect_target)
        if hasattr(socket, "SO_PEERCRED"):
            cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            _pid, peer_uid, _gid = struct.unpack("3i", cred)
            if peer_uid != uid_check:
                raise PermissionError(f"vlm_peer_uid_mismatch:{peer_uid}!={uid_check}")
        return sock
    except Exception:
        try:
            sock.close()
        except OSError:
            pass
        raise


def read_verified_token_file(token_file: Path, *, max_bytes: int = MAX_VLM_TOKEN_BYTES) -> bytes:
    """Read a 0600 euid-owned token file via dirfd-pinned O_NOFOLLOW open and fstat verification."""
    parent_fd, leaf_name = open_verified_parent_dirfd(token_file, require_private_parent=False)
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd: int | None = None
    try:
        try:
            fd = os.open(leaf_name, flags, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PermissionError("vlm_token_symlink_rejected") from exc
            raise
    finally:
        close_fd_safely(parent_fd)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or (st.st_mode & 0o077) != 0:
            raise PermissionError("vlm_token_file_insecure_permissions")
        if st.st_size > max_bytes:
            raise PermissionError("vlm_token_file_too_large")
        raw = os.read(fd, max_bytes + 1)
        if len(raw) > max_bytes:
            raise PermissionError("vlm_token_file_too_large")
        return raw.strip()
    finally:
        close_fd_safely(fd)


def resolve_vlm_thinking_mode(thinking_mode: str = "disabled") -> str:
    """Resolve effective DeepSeek thinking mode ('enabled' | 'disabled'), honoring R2S_VLM_THINKING_MODE override."""
    env_override = os.environ.get(VLM_THINKING_ENV_VAR, "").strip().lower()
    raw_mode = env_override if env_override else str(thinking_mode or "disabled").strip().lower()
    if raw_mode not in _VALID_THINKING_MODES:
        raise ValueError(f"Invalid VLM thinking_mode={raw_mode!r}; expected one of {sorted(_VALID_THINKING_MODES)}")
    return raw_mode


def build_vlm_chat_payload(
    model_name: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_VLM_MAX_TOKENS,
    thinking_mode: str = "disabled",
) -> dict[str, Any]:
    """Construct OpenAI-compatible chat-completions payload with configurable DeepSeek thinking mode.

    When `thinking_mode == "enabled"` (or `R2S_VLM_THINKING_MODE=enabled`) on a `deepseek*` model,
    sets `thinking={"type": "enabled"}` and ensures `max_tokens >= DEFAULT_VLM_THINKING_MAX_TOKENS` (16384)
    so long reasoning chains do not truncate `message["content"]` to an empty string.
    """
    eff_mode = resolve_vlm_thinking_mode(thinking_mode)
    is_deepseek = str(model_name).lower().startswith("deepseek")
    eff_max_tokens = int(max_tokens)
    if eff_max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens!r}")
    if is_deepseek and eff_mode == "enabled":
        eff_max_tokens = max(eff_max_tokens, DEFAULT_VLM_THINKING_MAX_TOKENS)
    payload: dict[str, Any] = {
        "model": str(model_name),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": eff_max_tokens,
    }
    if is_deepseek:
        payload["thinking"] = {"type": eff_mode}
    return payload


def extract_vlm_chat_content(
    envelope: Mapping[str, Any],
    *,
    strict_single_choice: bool = False,
) -> dict[str, Any]:
    """Extract ONLY final `message["content"]` from a chat-completions envelope (never `reasoning_content`).

    Detects thinking-budget truncation (`finish_reason == "length"` or empty `content` with non-empty
    `reasoning_content`) so callers can log diagnostics and retry cleanly instead of silently failing.
    """
    if not isinstance(envelope, Mapping):
        raise ValueError("vlm_envelope_not_mapping")
    choices = envelope.get("choices")
    if not isinstance(choices, list) or len(choices) == 0:
        raise ValueError("vlm_envelope_missing_choices")
    if strict_single_choice and len(choices) != 1:
        raise ValueError(f"vlm_envelope_expected_single_choice_got_{len(choices)}")
    choice0 = choices[0]
    if not isinstance(choice0, Mapping):
        raise ValueError("vlm_envelope_choice0_not_mapping")
    msg = choice0.get("message")
    if not isinstance(msg, Mapping):
        raise ValueError("vlm_envelope_missing_message")

    raw_content = msg.get("content")
    if raw_content is None:
        content = ""
    elif isinstance(raw_content, str):
        content = raw_content
    else:
        raise ValueError(f"vlm_message_content_invalid_type:{type(raw_content).__name__}")

    raw_reasoning = msg.get("reasoning_content")
    reasoning_chars = len(raw_reasoning) if isinstance(raw_reasoning, str) else 0
    finish_reason_raw = choice0.get("finish_reason")
    finish_reason = str(finish_reason_raw).strip().lower() if isinstance(finish_reason_raw, str) else None

    truncated_empty = (not content.strip()) and (finish_reason == "length" or reasoning_chars > 0)
    needs_retry = (finish_reason == "length") or (not content.strip() and reasoning_chars > 0)
    return {
        "content": content,
        "finish_reason": finish_reason,
        "reasoning_chars": reasoning_chars,
        "truncated_empty": truncated_empty,
        "needs_retry": needs_retry,
    }


def build_thinking_retry_payload(
    payload: Mapping[str, Any],
    *,
    retry_max_tokens: int = RETRY_VLM_THINKING_MAX_TOKENS,
) -> dict[str, Any]:
    """Build a single anti-truncation retry payload with boosted max_tokens and concise-reasoning reminder."""
    out = copy.deepcopy(dict(payload))
    cur_max = int(out.get("max_tokens", DEFAULT_VLM_THINKING_MAX_TOKENS))
    out["max_tokens"] = max(cur_max * 2, int(retry_max_tokens))
    reminder = (
        "\n\nIMPORTANT: Keep your internal reasoning concise so you leave plenty of output tokens "
        "to emit the complete, valid JSON object in your final response."
    )
    msgs = out.get("messages")
    if isinstance(msgs, list) and msgs:
        last = msgs[-1]
        if isinstance(last, dict):
            c = last.get("content")
            if isinstance(c, str):
                last["content"] = c + reminder
            elif isinstance(c, list):
                c.append({"type": "text", "text": reminder.strip()})
    return out
