"""Offline checks for editable Steward functions. No robot or model calls."""

import unittest

from steward.ego.lite_core_rules import DEFAULT_SOURCE, changed_functions, compile_rules


def estimate(expr):
    return DEFAULT_SOURCE.replace("return confidence", "return " + expr)


class TestCoreRules(unittest.TestCase):
    def test_default_and_independent_edits(self):
        defaults = compile_rules(DEFAULT_SOURCE)
        self.assertEqual(defaults.estimate(.85, .02, .03), .85)
        self.assertEqual(defaults.plan(True, False, False, 40), 8)
        self.assertEqual(defaults.execute(1, False, True, True), 4)
        source = estimate("confidence * .5 if sigma_m * 2 > size_m else confidence")
        self.assertEqual(changed_functions(DEFAULT_SOURCE, source), {"estimate"})
        source = source.replace("return 8", "return 5 if not base and 2 <= count <= 5 else 8")
        source = source.replace("return 4", "return min(remaining, 2 if move or grip else 4)")
        self.assertEqual(changed_functions(DEFAULT_SOURCE, source), {"estimate", "plan", "execute"})
        modified = compile_rules(source)
        self.assertEqual(modified.estimate(.85, .02, .03), .425)
        self.assertEqual(modified.estimate(.85, .02, .04), .85)
        self.assertEqual(modified.plan(True, False, True, 4), 5)
        self.assertEqual(modified.plan(True, True, True, 4), 8)
        self.assertEqual(modified.execute(99, True, False, False), 2)
        self.assertEqual(modified.execute(1, False, True, True), 1)
        self.assertEqual(defaults.plan(True, False, True, 4), 8)

    def test_structure_never_executes_candidate(self):
        rejected = [
            None, [], "", "import sys\n" + DEFAULT_SOURCE, DEFAULT_SOURCE * 2,
            "@decorator\n" + DEFAULT_SOURCE,
            DEFAULT_SOURCE.replace("def estimate", "async def estimate"),
            DEFAULT_SOURCE.replace("def plan", "def execute"),
            DEFAULT_SOURCE.replace("count):", "count=1):"),
            DEFAULT_SOURCE.replace("count):", "count):\n    x = 5"),
            DEFAULT_SOURCE.replace("count):", "count: int):"),
            DEFAULT_SOURCE.replace("count):", "count) -> int:"),
            DEFAULT_SOURCE.replace("count):", "count, *extra):"),
            DEFAULT_SOURCE.replace("count):", "count, **extra):"),
            DEFAULT_SOURCE.replace("count):", "count, /):"),
            DEFAULT_SOURCE.replace("count):", "number):"),
            DEFAULT_SOURCE.replace("return 4", "return"),
            DEFAULT_SOURCE + " " * 4096,
        ]
        for source in rejected:
            with self.subTest(candidate=str(source)[:100]), self.assertRaises(ValueError):
                compile_rules(source)

    def test_all_branches_syntax_checked(self):
        for expr in [
            "lambda: confidence", "open('x')", "__import__('sys')", "abs(x=1)",
            "confidence.__class__", "[confidence][0]", "99 ** 999", "1 << 99",
            "'a' * 99999", "None", "(x := 1)", "abs(*(confidence,))", "max(1)",
            "sum(i for i in [])", "unknown", "min", "1e9999", "1000001",
            "-" * 20 + "confidence", "-".join(["1"] * 100),
            " or ".join(["False"] * 150), "(",
        ]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                compile_rules(estimate("confidence if True else (" + expr + ")"))

    def test_exhaustive_motion_bounds(self):
        for old, value in [
            ("8", "17 if count == 40 and grip and base and move else 8"),
            ("8", "0 if count == 1 else 8"), ("8", "1.0"), ("8", "True"),
            ("4", "5 if remaining == 100 and grip and not move else 4"),
            ("4", "0 if remaining == 1 else 4"), ("4", "False"), ("4", "2.0"),
        ]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                compile_rules(DEFAULT_SOURCE.replace("return " + old, "return " + value))

    def test_measurement_runtime_constraints(self):
        for expr in ["True", "-0.1", "confidence + .01", "min(confidence, 99999 * 99999)"]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                compile_rules(estimate(expr)).estimate(.5, .01, .1)
        modified = compile_rules(estimate("max(0, confidence - abs(sigma_m - size_m))"))
        self.assertEqual(modified.estimate(.8, .5, .25), .55)
        self.assertEqual(modified.estimate(0, .5, .25), 0)
        for args in [(-.1, .01, .01), (.5, -.2, .2), (True, 0, 1), (.2, float("nan"), .1),
                     (float("inf"), 1, 2), (1, 2, [1, 2, 3]), (2, 0, .1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                modified.estimate(*args)

    def test_motion_input_domains(self):
        rules = compile_rules(DEFAULT_SOURCE)
        for count in [0, True, 41, 10.0]:
            with self.subTest(count=count), self.assertRaises(ValueError):
                rules.plan(False, False, True, count)
        for left in [0, True, 101, 11.0]:
            with self.subTest(left=left), self.assertRaises(ValueError):
                rules.execute(left, False, False, True)
        with self.assertRaises(ValueError):
            rules.plan(1, True, False, 1)
        with self.assertRaises(ValueError):
            rules.execute(2, True, None, False)

    def test_ast_comparison_ignores_order_comments_and_formatting(self):
        blocks = DEFAULT_SOURCE.strip().split("\n\n\n")
        reordered = "\n\n".join(reversed(blocks)).replace("return 8", "return (8)  # same")
        self.assertEqual(changed_functions(DEFAULT_SOURCE, reordered), set())
        with self.assertRaises(ValueError):
            changed_functions(DEFAULT_SOURCE, estimate("globals()"))


if __name__ == "__main__":
    unittest.main()
