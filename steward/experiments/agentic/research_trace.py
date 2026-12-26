"""Observe execution of changed Ego code in the disposable Python 3.11 child.

Build only parses source; it never imports or executes a candidate on the host.
A hit is exposure, not proof of a causal effect. Deletion and config counters
are explicitly weaker: only entry into the surviving function/consumer is known.
"""

from __future__ import annotations

import ast
from collections import Counter
from difflib import SequenceMatcher
import dis
import json
from pathlib import Path
import re
import sys
import threading
import tomllib

_ROOT = Path("/work")
_PY = re.compile(r"src/steward/ego/(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py")
_SEG = "config/segmentation.toml"
_CONSUMER = "src/steward/ego/segmenter.py"
_counts = Counter()
_lines = {}
_lock = threading.Lock()


def _functions(text):
    """Fingerprint executable nodes per function, excluding position and trivia.

    Shallow signatures keep a change inside a branch from marking its enclosing
    if/def as changed. AST coordinates are byte offsets like Python 3.11 dis.
    """
    functions = {}

    def visit(node, scope, current):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass)):
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
            current = None
            if not isinstance(node, ast.ClassDef):
                current = []
                functions[".".join(scope)] = current
            for child in node.body:
                visit(child, scope, current)
            return
        if current is not None and isinstance(node, (ast.stmt, ast.expr)) and not hasattr(node, "body"):
            fields = []
            for key, value in ast.iter_fields(node):
                if isinstance(value, ast.AST):
                    if not hasattr(value, "lineno"):
                        fields.append((key, type(value).__name__))
                elif isinstance(value, list):
                    if key == "ops":
                        fields.append((key, tuple(type(op).__name__ for op in value)))
                else:
                    fields.append((key, repr(value)))
            current.append(
                (
                    (type(node).__name__, tuple(fields)),
                    (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset),
                )
            )
        for child in ast.iter_child_nodes(node):
            visit(child, scope, current)

    visit(ast.parse(text), (), None)
    return functions


def build(source: Path, before: dict[str, str], after: dict[str, str]) -> dict:
    """Return JSON data for /work/trace.json. Inputs are source replacement maps."""
    result = {}
    for name in sorted(before.keys() | after.keys()):
        if not (_PY.fullmatch(name) or name == _SEG):
            continue
        original = ""
        if name not in before or name not in after:
            # An Evolver can create a new sibling module or undo that addition.
            path = source / name
            if path.is_file():
                original = path.read_text(encoding="utf8")
        old, new = before.get(name, original), after.get(name, original)
        if old == new:
            continue
        if name == _SEG:
            if tomllib.loads(old) != tomllib.loads(new):
                result.setdefault(_CONSUMER, {}).setdefault("Segmenter.segment", {})["usage"] = True
            continue
        frozen = _functions(old)
        # A removed line must represent a complete executable statement, not
        # a shared one-line condition, docstring, annotation or import.
        deleted = set()
        for op, start, end, _, _ in SequenceMatcher(
            None, old.splitlines(), new.splitlines(), autojunk=False
        ).get_opcodes():
            if op == "delete":
                deleted.update(range(start + 1, end + 1))
        candidates = {
            n.lineno
            for n in ast.walk(ast.parse(old))
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.Expr, ast.Return, ast.Raise))
            and n.lineno in deleted
            and n.lineno == n.end_lineno
            and not old.splitlines()[n.lineno - 1][: n.col_offset].strip()
        }
        for method, live in _functions(new).items():
            prior = frozen.get(method, [])
            left, right = [v for v, _ in prior], [v for v, _ in live]
            if left == right:
                continue
            changed = set()
            matcher = SequenceMatcher(None, left, right, autojunk=False)
            for tag, _, _, begin, end in matcher.get_opcodes():
                if tag in {"replace", "insert"}:
                    changed.update(span for _, span in live[begin:end])
            entry = result.setdefault(name, {}).setdefault(method, {})
            if changed:
                entry["spans"] = [list(span) for span in sorted(changed)]
            elif prior:
                entry["deletion"] = True
                entry["removed"] = sorted(candidates & {span[0] for _, span in prior})
    return result


def _offsets(code, spans):
    """Count only instructions contained in an edited expression/statement.

    Merely starting the physical line of 'if x: return NEW' is insufficient.
    A constant eliminated by compilation may therefore produce no evidence.
    """
    lines = {}
    for instruction in dis.get_instructions(code):
        pos = instruction.positions
        if not pos or None in pos or instruction.opname in {"RESUME", "NOP", "CACHE", "EXTENDED_ARG"}:
            continue
        if pos.lineno == pos.end_lineno and pos.col_offset == pos.end_col_offset:
            continue
        if any(
            (start, col) <= (pos.lineno, pos.col_offset)
            and (pos.end_lineno, pos.end_col_offset) <= (end, last)
            for start, col, end, last in spans
        ):
            lines.setdefault(pos.lineno, set()).add(instruction.offset)
    return lines


def _record(key):
    with _lock:
        _counts[key] += 1


def _tracer(config, root, *, capture=False):
    files = {str(root / name): (name, plans) for name, plans in config.items()}
    cached = {}
    record = {}
    if capture:
        for p in (root / "src/steward/ego").rglob("*.py"):
            name = p.relative_to(root).as_posix()
            lines = _lines.setdefault(name, set())

            def observe(frame, event, arg, seen=lines):
                if event == "line":
                    seen.add(frame.f_lineno)
                return record.get(frame.f_code.co_filename)

            record[str(p)] = observe

    def enter(frame, event, arg):
        code = frame.f_code
        item = files.get(code.co_filename)
        if code.co_name == "<module>":
            return None
        watch = record.get(code.co_filename)
        if not item:
            return watch
        name, plans = item
        method = code.co_qualname.replace(".<locals>.", ".")
        plan = plans.get(method)
        if not plan:
            return watch
        key = name + "@" + method
        if plan.get("usage"):
            _record(_SEG + "@Segmenter.segment[usage]")
        if plan.get("deletion"):
            _record(key + "[deletion]")
        if "spans" not in plan:
            return watch
        if code not in cached:
            cached[code] = _offsets(code, plan["spans"])
        targets = cached[code]
        if not targets:
            return watch

        def local(frame, event, arg):
            if event == "line":
                if watch:
                    watch(frame, event, arg)
                frame.f_trace_opcodes = frame.f_lineno in targets
            elif event == "opcode" and frame.f_lasti in targets.get(frame.f_lineno, ()):
                # Multiple changed operands on one line count once per visit.
                _record(key)
                frame.f_trace_opcodes = False
            return local

        return local

    return enter


def start():
    """Call once before loading Ego, also covering future HTTP and motion threads."""
    config = json.loads((_ROOT / "trace.json").read_bytes())
    with _lock:
        _counts.clear()
        _lines.clear()
    capture = (_ROOT / "capture-lines").is_file()
    if config or capture:
        trace = _tracer(config, _ROOT, capture=capture)
        threading.settrace(trace)
        sys.settrace(trace)


def hits():
    with _lock:
        return dict(_counts)


def coverage():
    # Only used by the controller for retrospective removal tests. Missing
    # evidence stays unknown, never guess whether a removed line was run.
    data = {k: sorted(v.copy()) for k, v in _lines.items() if v}
    return data if len(json.dumps(data)) < 65000 else {}
