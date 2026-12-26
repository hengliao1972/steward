"""Interpret the three Lite policy expressions. Candidate source is never imported."""

import ast
from functools import lru_cache
from itertools import product
import operator
from pathlib import Path


DEFAULT_SOURCE = Path(__file__).with_name("lite_policy_core.py").read_text(encoding="utf-8")
_SIGNATURES = {
    "estimate": ("confidence", "sigma_m", "size_m"),
    "plan": ("grip", "base", "move", "count"),
    "execute": ("remaining", "grip", "base", "move"),
}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
_COMPARE = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
}


def _bounded(x):
    if type(x) not in (int, float) or not -1_000_000 <= x <= 1_000_000:
        raise ValueError("Core number must be finite and have magnitude <= 1000000")
    return x


def _expression(node, names, depth=0):
    """Build closures over scalars only. Validate even unreachable branches."""
    if depth > 16:
        raise ValueError("Core expression is too deep")

    def child(expr):
        return _expression(expr, names, depth + 1)

    if isinstance(node, ast.Name) and node.id in names:
        return operator.itemgetter(names.index(node.id))
    if isinstance(node, ast.Constant):
        value = node.value if type(node.value) is bool else _bounded(node.value)
        return lambda args: value
    if isinstance(node, ast.IfExp):
        test, yes, no = child(node.test), child(node.body), child(node.orelse)
        return lambda args: yes(args) if test(args) else no(args)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right, op = child(node.left), child(node.right), _BINARY[type(node.op)]
        return lambda args: _bounded(op(left(args), right(args)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        value_fn, op = child(node.operand), _UNARY[type(node.op)]
        return lambda args: op(value_fn(args))
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        initial = child(node.left)
        steps = [(_COMPARE[type(op)], child(rhs)) for op, rhs in zip(node.ops, node.comparators)]

        def compare(args):
            x = initial(args)
            for op, rhs in steps:
                y = rhs(args)
                if not op(x, y):
                    return False
                x = y
            return True

        return compare
    if isinstance(node, ast.BoolOp):
        operands = [child(x) for x in node.values]
        stop = isinstance(node.op, ast.Or)

        def boolean(args):
            for f in operands:
                x = f(args)
                if bool(x) == stop:
                    break
            return x

        return boolean
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        operands = [child(x) for x in node.args]
        if name == "abs" and len(operands) == 1:
            return lambda args: abs(operands[0](args))
        if name in ("min", "max") and 2 <= len(operands) <= 8:
            reduce_fn = min if name == "min" else max
            return lambda args: reduce_fn(f(args) for f in operands)
    raise ValueError(f"Unsupported core expression: {type(node).__name__}")


def _parse(source):
    if type(source) is not str or len(source) > 4096:
        raise ValueError("Core source must be a string of at most 4096 characters")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid core syntax") from exc
    if len(tree.body) != 3:
        raise ValueError("Expected exactly estimate, plan and execute")
    result = {}
    for f in tree.body:
        if not isinstance(f, ast.FunctionDef) or f.name not in _SIGNATURES or f.name in result:
            raise ValueError("Unknown or duplicate core function")
        a = f.args
        if (f.decorator_list or f.returns or getattr(f, "type_params", None)
                or a.posonlyargs or a.vararg or a.kwarg or a.kwonlyargs or a.defaults
                or any(p.annotation for p in a.args)
                or tuple(p.arg for p in a.args) != _SIGNATURES[f.name]
                or len(f.body) != 1 or not isinstance(f.body[0], ast.Return)):
            raise ValueError(f"Preserve the signature of {f.name} and supply one return expression")
        expr = f.body[0].value
        if expr is None or sum(1 for _ in ast.walk(expr)) > 128:
            raise ValueError("Expected a core expression of at most 128 AST nodes")
        result[f.name] = expr
    return result


def _ticks(value, limit):
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"Core ticks must be an integer in [1, {limit}]")
    return value


def _flags(*flags):
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("Core motion flags must be booleans")


class _Rules:
    def __init__(self, trees):
        self._run = {name: _expression(expr, _SIGNATURES[name]) for name, expr in trees.items()}

    def estimate(self, confidence, sigma_m, size_m):
        if not 0 <= _bounded(confidence) <= 1 or _bounded(sigma_m) < 0 or _bounded(size_m) < 0:
            raise ValueError("Invalid measurement inputs")
        value = _bounded(self._run["estimate"]((confidence, sigma_m, size_m)))
        if not 0 <= value <= confidence:
            raise ValueError("Core estimate must not inflate confidence or return a negative value")
        return float(value)

    def plan(self, grip, base, move, count):
        _flags(grip, base, move)
        return _ticks(self._run["plan"]((grip, base, move, _ticks(count, 40))), 16)

    def execute(self, remaining, grip, base, move):
        _flags(grip, base, move)
        return _ticks(self._run["execute"]((_ticks(remaining, 100), grip, base, move)), 4)


@lru_cache(maxsize=16)
def _compile(source):
    trees = _parse(source)
    rules = _Rules(trees)
    for flags in product((False, True), repeat=3):
        for count in range(1, 41):
            rules.plan(*flags, count)
        for remaining in range(1, 101):
            rules.execute(remaining, *flags)
    return rules, {k: ast.dump(v) for k, v in trees.items()}


def compile_rules(source: str):
    """Check the complete motion domain once. Confidence is checked on each measurement."""
    if type(source) is not str:
        raise ValueError("Expected core source text")
    return _compile(source)[0]


def changed_functions(a: str, b: str) -> set[str]:
    """Ignore formatting and order, reject invalid programs on either side."""
    compile_rules(a)
    compile_rules(b)
    left, right = _compile(a)[1], _compile(b)[1]
    return {name for name in left if left[name] != right[name]}
