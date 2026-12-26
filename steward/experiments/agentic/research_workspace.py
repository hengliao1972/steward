"""Persistent robot-side source projection for a single research round.

This is a file broker, not a Python sandbox. No candidate is executed here.
Only the controller may place evidence in the root, via research_evidence.materialize.
Research tools must run in a separate sandbox on copies, never in this directory.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import tomllib

# Enumerate the checked-in source, rather than accepting any .py file dropped in
# Ego (e.g. run-specific configuration, generated assets or private fixtures).
_EGO = "src/steward/ego/"
_ALGORITHMS = """
agilex arm assemble assembly_destination assembly_edge assembly_edge_hint assembly_edge_observation
assembly_final_pose assembly_landing assembly_memory assembly_motion assembly_outcome
assembly_precision assembly_quick assembly_release_height assembly_session assembly_status
axial_release bodies box_placement classify cobot_arm
cobot_mission cobot_runtime cobot_skills component_alignment component_measurement
component_measurement_admission component_registration component_report current_entry
decision_observation directed_orientation distance_localization doro_runtime driver_batch
driver_contact driver_pose driver_view edge_face edge_geometry edge_result edge_retention
entry_layout estimator fasten fasten_accounting fasten_align fasten_completion fasten_delivery
fasten_driver fasten_efficiency fasten_geometry fasten_identity fasten_landing fasten_lower
fasten_plan fasten_release fasten_seat fasten_sequence fasten_simple fasten_supply fasten_target
fasten_upright first_interface flip_evidence flip_grasp geometry_relocalization grasp_binding
grasp_diagnostics grasp_endpoints grid_arm grid_policy hand_observation hole_registration
hole_seating ik inhand insertion_search insertion_vision interface_entry interface_sequence
key_observation kinematics layout_pose lift_endpoint_compensation localization_feedback look_timeout
mating_face memory_checkpoint motion_errors motion_policy navigation_escape
pandaomron perception perception_python phase_timing piper_arm piper_ik piper_workspace pitched_drive
place_surface placement_body_frame placement_ready placement_support_margin placement_xy_compensation
planar_tcp planner point_location pose_ekf postflip_destination precision_probe precision_views
preconditions preplace_relocalization prerelease_tip print_grid priors procedure_advice
program_tracks recording_evidence reflection registered_alignment
relative_entrance_servo release_conditions release_height release_observation release_plane
released_object roles runtime seating_geometry segmenter selfmask session_faces
session_identity session_initial session_inventory session_observation skill_catalog skills
slender_tool stationary_assembly stationary_entrance_layers
stationary_reacquisition supply_pregrasp supply_reliability support_hole_edges support_holes
support_registration surface_landmarks tip_entry_servo universal_objects
universal_runtime view visible_entry vlm_grounder wiping work_block working_face wrist_assembly
wrist_fasten wrist_landing wrist_observation wrist_release_capture wrist_release_geometry
wrist_release_view wrist_surface wrist_target lite_motion universal_lite universal_plus
""".split()
_INTERFACES = """
__init__ action_budget base_command_ledger capabilities capability_usage
collision_policy identity lite_core_rules lite_policy_core
lite_port_motion plugin_boot plugin_worker plus_bench_hooks public python_worker
receipt_log seat_safety server universal_hooks
providers/__init__ providers/geometric_masks providers/novelanything_client
providers/nvs_client providers/slarm_client
""".split()
TOOL_CONFIG = "config/ego_research_tools.json"
EDITABLE = frozenset(_EGO + x + ".py" for x in _ALGORITHMS) | {"config/segmentation.toml", TOOL_CONFIG}
READABLE = (
    EDITABLE
    | frozenset(_EGO + x + ".py" for x in _INTERFACES)
    | {
        "dsh/packages/dsh-tool-ego/src/index.ts",
        "experiments/agentic/dsh/lite_tools.js",
        "src/steward/math3d.py",
        "src/steward/perception_services.py",
        "src/steward/embodiments.py",
        "src/steward/assembly_profile.py",
        "src/steward/diagnosis.py",
        "src/steward/json_types.py",
        "experiments/agentic/lite/prompt.txt",
        "experiments/agentic/hooks/bridge.py",
        "experiments/agentic/hooks/port_motion.py",
        "dsh/packages/dsh-ego/src/index.ts",
        "dsh/packages/dsh-tool-ego-capabilities/src/index.ts",
        "dsh/packages/dsh-ego-runtime-client/src/index.ts",
        "dsh/packages/dsh-ego-runtime-client/src/location.ts",
        "dsh/packages/dsh-ego-runtime-client/src/camera-capture.ts",
        "dsh/packages/dsh-ego-runtime-client/src/sensor-packet.ts",
    }
)
_FILE_LIMIT = 1536 * 1024  # universal_runtime.py alone is nearly 900 KiB.
_PATCH_LIMIT = 4 * 1024 * 1024
_META = ".research-workspace.json"
_SCRATCH = re.compile(r"scratch/(?:[a-zA-Z0-9_-]+/){0,3}[a-zA-Z0-9_-]+\.(?:py|json|csv|txt|md)")
# Same public export layout as research_evidence. No hidden tags, logs, or arbitrary host files.
_EVIDENCE = re.compile(
    r"evidence/(?:b|r[0-9]{2}|x[0-9]{4,})-(?:robotwin|robocasa|libero)-(?:0|[1-9][0-9]*)(?:-repeat)?(?:-try[23])?/"
    r"(?:(?:actions|index|tool_clocks)\.json|frames/[1-9][0-9]{0,3}/(?:f[0-4]\.npz|program\.py|result\.json|view\.png))"
)
_DEVICE = re.compile(r"(?i)(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\..*)?")


def _path(name):
    if (
        type(name) is not str
        or not 0 < len(name) <= 200
        or any(
            not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,90}", part)
            or part.endswith(".")
            or _DEVICE.fullmatch(part)
            for part in name.split("/")
        )
    ):
        raise ValueError("Expected a canonical relative POSIX path")
    return name


def _check(path: Path, *, directory=False, parent_checked=False):
    """Reject traversal via any link component, Windows junction or regular-file alias."""
    for p in ((path,) if parent_checked else (*reversed(path.parents), path)):
        try:
            st = p.lstat()
        except FileNotFoundError:
            continue
        if (
            stat.S_ISLNK(st.st_mode)
            or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("Links are not permitted")
        if (p != path or directory) and stat.S_ISDIR(st.st_mode):
            continue
        if p == path and not directory and stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
            continue
        raise ValueError("Invalid directory, special file or hard link")


def _root(p):
    p = Path(p).absolute()
    if ".." in p.parts:
        raise ValueError("Resolve trusted source and workspace roots before use")
    _check(p, directory=True)
    return p


def _text(path, *, parent_checked=False):
    _check(path, parent_checked=parent_checked)
    with path.open("rb") as stream:
        raw = stream.read(_FILE_LIMIT + 1)
    if len(raw) > _FILE_LIMIT or b"\0" in raw:
        raise ValueError("Expected bounded UTF-8 text")
    return raw.decode("utf-8").replace("\r\n", "\n")


def _store(path, text):
    _check(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _check(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(text.encode("utf-8"))
    os.replace(f.name, path)


def readable_files(source: Path) -> list[str]:
    """Steward-relative source names only. No walk of potentially private directories."""
    source = _root(source)
    if not source.is_dir():
        raise ValueError("Expected a Steward source directory")
    result = []
    checked_dirs = set()
    for name in sorted(READABLE):
        path = source / name
        if path.parent not in checked_dirs:
            _check(path.parent, directory=True)
            checked_dirs.add(path.parent)
        if path.exists() or path.is_symlink():
            _check(path, parent_checked=True)
            result.append(name)
    return result


def _allow_change(source, name):
    path = source / _path(name)
    _check(path)
    if name == TOOL_CONFIG or (name in EDITABLE and path.is_file()):
        return
    # A new sibling can be introduced but cannot shadow an existing module/package.
    if (
        name not in READABLE
        and not path.exists()
        and not path.with_suffix("").exists()
        and re.fullmatch(_EGO + r"[a-z][a-z0-9_]{0,63}\.py", name)
        and not re.match(r"(?:server|auth|conftest|test_|sitecustomize|usercustomize)", path.stem)
    ):
        return
    raise ValueError("Not an editable robot source path")


def _size(text):
    if type(text) is not str or "\0" in text or "\r" in text:
        raise ValueError("Use UTF-8 source with LF newlines")
    size = len(text.encode("utf-8"))
    if size > _FILE_LIMIT:
        raise ValueError("File exceeds size limit")
    return size


_GUARDS = set("""
identity _check_control acquire_control release_control control stop stop_motion _check_stop
_consume_receipt receipt plus_routes _dispatch_run _dispatch_predict _lite_id _disabled
review_version finish_program_cell _held invalidate _checked_ticks _event
""".split())
_MODULE_GUARDS = {
    "lite_motion.py": {"__init__", "close", "run", "atomic", "_atomic", "_execute"},
    "universal_lite.py": {"__init__", "_cell", "_handoff", "_send_cmd"},
    "universal_plus.py": {"__init__", "rgbd", "audit", "run"},
    "universal_objects.py": {"__init__", "commit", "_changed", "_forget_measurement"},
    "universal_runtime.py": {"run", "_set_arm_held", "_start_job"},
}


def _guards(module, tree):
    """Compare definitions, including decorators, not comments/formatting or line numbers.

    This regression check is in addition to independent sandboxing and review.
    It cannot rule out equivalent indirect actions in arbitrary Python.
    """
    protected = _GUARDS | _MODULE_GUARDS.get(module.name, set())
    found = []
    for scope in (tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))):
        for n in scope.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in protected:
                found.append((getattr(scope, "name", ""), ast.dump(n)))
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(isinstance(t, ast.Name) and t.id in protected | {"_LITE_ROUTES"} for t in targets):
                    found.append((getattr(scope, "name", ""), ast.dump(n)))
    return found


def validate_patch(source: Path, changes: dict[str, str]) -> None:
    """Validate replacement names, size and syntax. Does not import or run them."""
    source = _root(source)
    if not source.is_dir() or type(changes) is not dict or len(changes) > 24:
        raise ValueError("Expected at most 24 source replacements")
    total = 0
    for name, text in changes.items():
        _allow_change(source, name)
        total += _size(text)
        if total > _PATCH_LIMIT:
            raise ValueError("Replacement payload exceeds size limit")
        try:
            if name.endswith(".py"):
                module = source / name
                original = _text(module) if module.exists() else ""
                tree = ast.parse(text, filename=name)
                # ast.parse alone accepts a top-level return, break or await.
                compile(tree, name, "exec", dont_inherit=True)
                if _guards(module, ast.parse(original)) != _guards(module, tree):
                    raise ValueError(f"Protected runtime decisions changed in {name}")
            elif name.endswith(".toml"):
                tomllib.loads(text)
            elif name == TOOL_CONFIG:
                json.loads(text)
        except (SyntaxError, RecursionError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"Invalid source in {name}: {exc}") from exc


def patch_sha256(changes: dict[str, str]) -> str:
    raw = json.dumps(changes, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class Workspace:
    """One trusted directory per draft. Parent changes are relative to the frozen source."""

    def __init__(self, source: Path, root: Path, parent: dict[str, str] | None = None):
        self.source, self.root = _root(source), _root(root)
        if self.root == self.source or self.root in self.source.parents:
            raise ValueError("Use a separate research directory")
        self._base = {k: _text(self.source / k, parent_checked=True) for k in readable_files(self.source)}
        if not self._base:
            raise ValueError("No public robot source found")
        parent = {} if parent is None else parent
        validate_patch(self.source, parent)
        self._parent = self._base | parent
        stamp = {"schema": 1, "source": patch_sha256(self._base), "parent": patch_sha256(parent)}
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker = self.root / _META
        _check(marker)
        if marker.exists():
            if json.loads(_text(marker)) != stamp:
                raise ValueError("Source or parent differs from this saved workspace")
            self._contents()
        else:
            if any(p.name != "evidence" for p in self.root.iterdir()):
                raise ValueError("Refusing to initialize over an existing directory")
            self.list("evidence")
            created = set()
            for name, text in self._parent.items():
                path = self.root / name
                if path.parent not in created:
                    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    _check(path.parent, directory=True)
                    created.add(path.parent)
                with path.open("xb") as stream:
                    stream.write(text.encode("utf-8"))
            (self.root / "scratch").mkdir(mode=0o700)
            _store(marker, json.dumps(stamp))

    def _kind(self, name):
        _path(name)
        if name in self._base:
            return "source"
        if _EVIDENCE.fullmatch(name):
            return "evidence"
        if _SCRATCH.fullmatch(name):
            return "scratch"
        _allow_change(self.source, name)
        return "source"

    def list(self, path="") -> list[str]:
        """Return flat workspace-relative names; argument is a directory or exact file."""
        path = path.removesuffix("/") if isinstance(path, str) and path != "/" else path
        if path != "":
            _path(path)
        found = []
        folders = [self.root]
        while folders:
            folder = folders.pop()
            _check(folder, directory=True)
            for p in folder.iterdir():
                name = p.relative_to(self.root).as_posix()
                if name == _META:
                    continue
                _path(name)
                if p.is_dir():
                    _check(p, directory=True, parent_checked=True)
                    folders.append(p)
                else:
                    _check(p, parent_checked=True)
                    self._kind(name)
                    if not path or name == path or name.startswith(path + "/"):
                        found.append(name)
        return sorted(found)

    def read(self, path, start=1, limit=150) -> str:
        self._kind(path)
        if path.endswith((".npz", ".png")):
            raise ValueError("Use a replay tool for binary evidence")
        if type(start) is not int or start < 1 or type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("Use a 1-based start and a line limit in 1..500")
        data = _text(self.root / path)
        return "".join(data.splitlines(keepends=True)[start - 1 : start - 1 + limit])[:32000]

    def search(self, pattern, path="") -> str:
        if type(pattern) is not str or not 1 <= len(pattern) <= 256:
            raise ValueError("Use a nonempty literal substring, up to 256 characters")
        needle = pattern.casefold()
        rows = []
        for name in self.list(path):
            if name.endswith((".npz", ".png")):
                continue
            for i, line in enumerate(_text(self.root / name, parent_checked=True).splitlines(), 1):
                if needle in line.casefold():
                    rows.append(f"{name}:{i}: {line[:360]}")
                    if len(rows) == 80:
                        return "\n".join(rows)[:24000]
        return "\n".join(rows)[:24000]

    def write(self, path, content):
        kind = self._kind(path)
        if kind != "scratch":
            _allow_change(self.source, path)
        size = _size(content)
        if kind == "scratch":
            if size > 128 * 1024 or len(set(self.list("scratch")) | {path}) > 32:
                raise ValueError("Scratch budget exceeded")
        else:
            staged = self._contents()
            staged[path] = content
            delta = self._delta(staged)
            if len(delta) > 24 or sum(_size(x) for x in delta.values()) > _PATCH_LIMIT:
                raise ValueError("Replacement payload exceeds size limit")
        _store(self.root / path, content)

    def edit(self, path, old, new):
        self._kind(path)
        if type(old) is not str or not old or type(new) is not str:
            raise ValueError("Supply a unique, nonempty old string and replacement")
        text = _text(self.root / path)
        i = text.find(old)
        if i < 0 or text.find(old, i + 1) >= 0:
            raise ValueError("Old text must match exactly once")
        self.write(path, text.replace(old, new, 1))

    def _contents(self):
        contents = {
            k: _text(self.root / k, parent_checked=True) for k in self.list() if self._kind(k) == "source"
        }
        if not self._parent.keys() <= contents.keys():
            raise ValueError("Deleting source files is not supported")
        for name, text in self._base.items():
            if name not in EDITABLE and contents[name] != text:
                raise ValueError("A read-only interface was modified")
        return contents

    def _delta(self, contents):
        return {k: v for k, v in contents.items() if self._base.get(k) != v}

    def changes(self) -> dict[str, str]:
        changes = self._delta(self._contents())
        validate_patch(self.source, changes)
        return changes

    def _diff(self, changes):
        out = []
        for name, text in sorted((self._base | changes).items()):
            if self._parent.get(name) == text:
                continue
            before = self._parent.get(name, "")
            lines = difflib.unified_diff(
                before.splitlines(True),
                text.splitlines(True),
                fromfile="a/" + name if name in self._parent else "/dev/null",
                tofile="b/" + name,
            )
            for line in lines:
                out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
        return "".join(out)

    def diff(self) -> str:
        return self._diff(self.changes())

    def snapshot(self) -> dict:
        changes = self.changes()
        return dict(changes=changes, diff=self._diff(changes), sha256=patch_sha256(changes))
