"""Expose the frozen Steward interpreter without loading model source as a module."""
import importlib.util
import os
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parent
STEWARD = Path(os.environ.get("STEWARD_SOURCE", ROOT.parents[1])).resolve()
_rules = STEWARD / "src/steward/ego/lite_core_rules.py"
_spec = importlib.util.spec_from_file_location("_steward_lite_rules", _rules)
_native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_native)
DEFAULT_SOURCE = _native.DEFAULT_SOURCE
compile_rules = _native.compile_rules
changed_functions = _native.changed_functions
FUNCTIONS = ("estimate", "plan", "execute")
NAME = "lite_policy_core.py"


class MeasuredRules:
    """Compare actual decisions to the frozen source on the same scalar inputs.

    The comparator is shadow-only. It cannot access a robot or change the live result.
    Summarize effective intervals after clamping to avoid crediting inert tick changes.
    """
    def __init__(self, frozen, candidate):
        self.reference = compile_rules(frozen)
        self.live = compile_rules(candidate)
        self.stats = {k: {"calls": 0, "changed": 0} for k in FUNCTIONS}
        self.lock = threading.Lock()

    def _apply(self, name, *args):
        old = getattr(self.reference, name)(*args)
        new = getattr(self.live, name)(*args)
        if name == "execute":
            old, new = min(args[0], old), min(args[0], new)
        with self.lock:
            self.stats[name]["calls"] += 1
            self.stats[name]["changed"] += int(old != new)
        return new

    def estimate(self, confidence, sigma_m, size_m):
        return self._apply("estimate", float(confidence), float(sigma_m), float(size_m))

    def plan(self, grip, base, move, count):
        return self._apply("plan", grip, base, move, count)

    def execute(self, remaining, grip, base, move):
        return self._apply("execute", remaining, grip, base, move)

    def summary(self):
        with self.lock:
            return {k: dict(v) for k,v in self.stats.items()}


def counters(value):
    """Only aggregate call and effect counts may enter actor evidence or snapshots."""
    if not isinstance(value, dict) or set(value) != set(FUNCTIONS):
        return {}
    out = {}
    for k in FUNCTIONS:
        pair = value[k]
        if not isinstance(pair, dict):
            return {}
        n, m = pair.get("calls"), pair.get("changed")
        if type(n) is not int or type(m) is not int or not 0 <= m <= n <= 1000000:
            return {}
        out[k] = dict(calls=n, changed=m)
    return out
