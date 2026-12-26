"""Read a prior shared policy and pin it once per isolated worker directory.

For a new campaign, set RSI_BASELINE on the controller and both workers to
local absolute paths to the same trusted approved.json. Leave it unset on all
three for the empty policy. Never point it at the current campaign's output.
"""

import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from actors96 import _component, core_enabled, lite_enabled, validate_lite

FILES = {"guidance": "guidance.txt", "helpers": "helpers.py", "guards": "guards.py"}

def policy_files():
    files = {**FILES, "core": "lite_policy_core.py"} if core_enabled() else FILES.copy()
    if os.getenv("RSI_RESEARCH") == "1":
        if not core_enabled() or os.getenv("RSI_LITE_BIDIRECTIONAL") != "1":
            raise ValueError("Research requires bidirectional Lite and the native core")
        files["robot"] = "robot.json"
    return files


def _contents(policy):
    return {
        name: policy[key].encode("utf8") for key, name in policy_files().items() if key == "guidance" or policy[key]
    }


def policysha(policy):
    """Match trial.policy's digest of the exact UTF-8 files, omitting empty libraries."""
    if ("core" in policy) != core_enabled() or ("robot" in policy) != ("robot" in policy_files()):
        raise ValueError("Mismatched native RSI mode")
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in _contents(policy).items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_baseline():
    """Select only the policy payload. Never forward the approval's audit data to an actor."""
    if os.getenv("RSI_NATIVE_CORE") == "1" and (
        not core_enabled() or os.getenv("RSI_LITE_BIDIRECTIONAL") != "1"
        or os.getenv("STEWARD_LITE_LEGACY_SKILLS") == "1"
    ):
        raise ValueError("Native evolution requires explicit bidirectional Lite")
    if "RSI_BASELINE" not in os.environ:
        empty = dict.fromkeys(FILES, "")
        if "robot" in policy_files():
            from research_policy import encode
            empty["robot"] = encode({})
        if core_enabled():
            from core96 import DEFAULT_SOURCE, compile_rules
            compile_rules(DEFAULT_SOURCE)
            empty["core"] = DEFAULT_SOURCE
        return empty
    path = Path(os.environ["RSI_BASELINE"])
    if not path.is_absolute() or not path.is_file():
        raise ValueError("RSI_BASELINE must name an existing absolute approved.json path")
    record = json.loads(path.read_bytes())
    if (
        not isinstance(record, dict)
        or record.get("stage") != "shared"
        or not isinstance(record.get("version"), str)
        or not re.fullmatch(r"r[0-9]{2}", record["version"])
    ):
        raise ValueError("Only a shared RSI approval can seed a new baseline")
    policy = record.get("policy")
    if (
        not isinstance(policy, dict)
        or policy.keys() != policy_files().keys()
        or not all(isinstance(v, str) and "\x00" not in v for v in policy.values())
        or (not lite_enabled() and not policy["guidance"].strip())
        or sum(len(v) for k,v in policy.items() if k != "robot") > 4000
        or policysha(policy) != record.get("sha256")
    ):
        raise ValueError("Invalid shared policy or mismatched SHA-256")
    if "robot" in policy:
        from research_policy import decode
        decode(policy["robot"])
    if lite_enabled():
        validate_lite(policy)
    else:
        for key in ("helpers", "guards"):
            _component(policy[key], policy["guidance"])
    return policy


def worker_base(root, submission=None):
    """Pin a complete file set atomically, or verify a previously pinned worker on resume."""
    policy = load_baseline()
    if submission is not None:
        digest = submission.get("baseSha256")
        if (digest is not None or "RSI_BASELINE" in os.environ) and digest != policysha(policy):
            raise ValueError("Controller and worker baselines disagree")
        if submission["revision"] == "base" and submission["policy"] != policy:
            raise ValueError("A queued job cannot change the selected baseline")

    files = _contents(policy)
    revisions = root / "revisions"
    selected = revisions / "selected"
    base = selected / "base"  # trial.policy uses the last path component as the revision.
    if revisions.is_symlink() or selected.is_symlink() or base.is_symlink():
        raise ValueError("Use local revision directories")
    if not selected.exists():
        if (
            any(any((root / name).iterdir()) for name in ("queue", "active", "done", "runs"))
            or any(revisions.glob("r[0-9][0-9]"))
            or (root / "DRAIN").exists()
        ):
            raise ValueError("Select a baseline in a fresh worker directory before scheduling jobs")
        with TemporaryDirectory(dir=revisions) as tmp:
            staged = Path(tmp) / "selection"
            (staged / "base").mkdir(parents=True)
            for name, data in files.items():
                (staged / "base" / name).write_bytes(data)
            try:
                staged.rename(selected)
            except OSError:
                if not selected.is_dir():
                    raise
                # A concurrent worker may have published its selection. Verify it below.
    if (
        not base.is_dir()
        or {p.name for p in base.iterdir()} != files.keys()
        or any(
            (base / name).is_symlink() or (base / name).read_bytes() != data for name, data in files.items()
        )
    ):
        raise ValueError("Worker baseline changed. Use a fresh worker directory for a new campaign")
    return base
