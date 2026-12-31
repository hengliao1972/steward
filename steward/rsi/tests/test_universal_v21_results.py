"""Offline checks of the published Universal v2.1 episodes and their scoring rules."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import unittest


RSI = Path(__file__).resolve().parents[1]
FIELDS = (
    "Case Group Split Index Rep Task Scenario Selector Value RoboTwinSeed RoboCasaSplit Attempt "
    "State Success SuccessWithSimplerSnapshot Steps Horizon Wall_s WallLimit_s WorldReport "
    "GoalCompleteAtStop GoalSatisfied GoalTotal ProtocolComplete Cells CellsOK SAMCells "
    "Installs OnEstimate OnPlan OnMotion OnEstimateInferred HookFaults ValidationErrors LogErrors"
).split()

# Each row gives the published #104 wins (when available), Universal wins and episode count.
SCORES = {
    ("metaworld", "validation"): (16, 29, 45),
    ("metaworld", "test"): (10, 10, 50),
    ("robotwin", "validation"): (22, 29, 40),
    ("robotwin", "test"): (11, 28, 50),
    ("libero", "validation"): (21, 55, 78),
    ("libero", "test"): (106, 130, 350),
    ("robocasa", "validation"): (None, 31, 265),
    ("robocasa", "test"): (13, 22, 250),
    ("steward", "validation"): (None, 1, 30),
    ("steward", "test"): (None, 3, 30),
    ("simplerenv", "test"): (None, 26, 540),
}


def score(rows, column="Success"):
    return sum(r[column] == "True" for r in rows), len(rows)


def selectors(group, split, item):
    validation = split == "validation"
    if group == "simplerenv":
        return item["key"], "idx", [item["idx"]]
    if group == "libero":
        return f"{item['suite']}/{item['task-id']}", "init", ["0", "1", "2"] if validation else [item["init"]]
    if group == "robotwin":
        return item["task"], "key", range(10, 15) if validation else range(5)
    if group == "metaworld":
        return item["task"], "variant", range(10, 15) if validation else range(10)
    return item.get("task", item.get("scenario")), "seed", range(100, 105) if validation else range(200, 205)


class UniversalV21ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (RSI / "universal-v21.csv").open(encoding="ascii", newline="") as stream:
            reader = csv.DictReader(stream)
            cls.header = reader.fieldnames
            cls.rows = list(reader)
        cls.groups = defaultdict(list)
        for row in cls.rows:
            cls.groups[row["Group"], row["Split"]].append(row)

    def test_manifest_selectors_and_repetitions(self):
        manifest = json.loads((RSI.parent / "src/steward/benchmark-splits.v2.1.json").read_bytes())
        self.assertEqual(manifest["version"], "2.1")
        self.assertEqual(self.header, FIELDS)
        self.assertEqual(set(self.groups), set(SCORES))
        cases = {r["Case"]: r for r in self.rows}
        self.assertEqual(len(cases), len(self.rows))
        for group, split in SCORES:
            for index, item in enumerate(manifest["benchmarks"][group][split]):
                task, selector, values = selectors(group, split, item)
                for rep, value in enumerate(values):
                    case = f"{group}-{split}-{index:03d}-{rep}"
                    row = cases.pop(case)
                    expected = dict(Group=group, Split=split, Index=str(index), Rep=str(rep),
                                    Task=task, Scenario=item.get("scenario", group), Selector=selector,
                                    Value=str(value), RoboCasaSplit=item.get("split", ""))
                    self.assertEqual({k: row[k] for k in expected}, expected, case)
                    self.assertEqual(set(row), set(FIELDS), case)
                    if group == "robotwin":
                        self.assertRegex(row["RoboTwinSeed"], r"^[0-9]+$")
                    else:
                        self.assertEqual(row["RoboTwinSeed"], "")
        self.assertFalse(cases)
        self.assertEqual(len({(r["Task"], r["RoboTwinSeed"]) for r in self.rows if r["Group"] == "robotwin"}), 90)
        libero = self.groups["libero", "test"]
        self.assertEqual(score([r for r in libero if r["Scenario"] == "libero-pro"]), (54, 150))
        self.assertEqual(score([r for r in libero if r["Scenario"] == "libero-plus"]), (76, 200))

    def test_published_denominators(self):
        compared = []
        for key, (baseline, wins, count) in SCORES.items():
            self.assertEqual(score(self.groups[key]), (wins, count), key)
            if baseline is not None:
                compared.extend(self.groups[key])
        self.assertEqual(sum(old for old, _, _ in SCORES.values() if old is not None), 199)
        self.assertEqual(score(compared), (303, 863))
        self.assertEqual(score([r for r in self.rows if r["Group"] != "simplerenv"]), (338, 1188))
        self.assertEqual(score([r for r in self.rows if r["Split"] == "validation"]), (145, 458))
        self.assertEqual(score([r for r in self.rows if r["Split"] == "test"]), (219, 1270))
        self.assertEqual(score(self.rows), (364, 1728))
        self.assertEqual(score(self.rows, "SuccessWithSimplerSnapshot"), (634, 1728))

    def test_simplerenv_one_attempt_and_two_success_definitions(self):
        rows = self.groups["simplerenv", "test"]
        self.assertEqual(len({(r["Task"], r["Value"]) for r in rows}), 540)
        for row in rows:
            self.assertEqual((row["Attempt"], row["Horizon"]), ("1", "80"))
            snapshot = row["SuccessWithSimplerSnapshot"]
            self.assertIn(snapshot, ("True", "False"))
            self.assertEqual(row["Success"], snapshot if row["Steps"] == "80" else "False")
        # Episodes, successes at termination, episodes reaching step 80, successes at step 80.
        for key, expected in {"coke_h": (100, 71, 29, 7), "coke_s": (100, 44, 37, 1),
                              "coke_v": (100, 100, 1, 1), "move_near": (240, 81, 161, 17)}.items():
            selected = [r for r in rows if r["Task"] == key]
            self.assertEqual((len(selected), score(selected, "SuccessWithSimplerSnapshot")[0],
                              sum(r["Steps"] == "80" for r in selected), score(selected)[0]), expected, key)
        self.assertEqual(score(rows, "SuccessWithSimplerSnapshot"), (296, 540))
        self.assertEqual(score([r for r in rows if r["Steps"] == "80"]), (26, 228))

    def test_terminal_states_and_wall_limits(self):
        self.assertEqual(Counter(r["State"] for r in self.rows),
                         dict(success=364, agent_done=568, horizon_done=295, timeout=501))
        self.assertEqual(Counter(r["Attempt"] for r in self.rows), {"1": 1723, "2": 2, "3": 3})
        for row in self.rows:
            self.assertEqual(row["Success"], str(row["State"] == "success"))
            if row["Group"] != "simplerenv":
                self.assertEqual(row["SuccessWithSimplerSnapshot"], row["Success"])
            short = row["Group"] == "libero" and row["Split"] == "test"
            self.assertEqual(row["WallLimit_s"], "720" if short else "1800")
            self.assertRegex(row["Wall_s"], r"^[0-9]+(?:\.[0-9]+)?$")
            self.assertGreater(float(row["Wall_s"]), 0)
            if row["Group"] == "steward":
                self.assertEqual((row["Steps"], row["Horizon"]), ("", ""))
                self.assertIn(row["WorldReport"], ("passed", "incomplete", "violated", "stopped"))
                self.assertEqual(row["Success"], str(row["WorldReport"] == "passed"))
                self.assertTrue(0 <= int(row["GoalSatisfied"]) <= int(row["GoalTotal"]))
                self.assertEqual(row["GoalCompleteAtStop"], str(row["GoalSatisfied"] == row["GoalTotal"]))
            else:
                self.assertTrue(0 <= int(row["Steps"]) <= int(row["Horizon"]))
                for key in ("WorldReport", "GoalCompleteAtStop", "GoalSatisfied", "GoalTotal"):
                    self.assertEqual(row[key], "")
        # A satisfied goal did not override the batch timeout.
        self.assertEqual([(r["Task"], r["Value"]) for r in self.rows
                          if r["GoalCompleteAtStop"] == "True" and r["State"] == "timeout"],
                         [("test-occluded-search", "200")])

    def test_observed_protocol(self):
        totals = Counter()
        for row in self.rows:
            for field in ("Cells", "CellsOK", "SAMCells", "Installs", "OnEstimate", "OnPlan",
                          "OnMotion", "HookFaults", "ValidationErrors", "LogErrors"):
                self.assertTrue(row[field].isdigit())
                totals[field] += int(row[field])
            self.assertLessEqual(int(row["SAMCells"]), int(row["CellsOK"]))
            self.assertLessEqual(int(row["CellsOK"]), int(row["Cells"]))
            self.assertEqual(int(row["OnEstimate"]), int(row["OnPlan"]) + int(row["OnMotion"]))
            self.assertEqual(row["OnEstimateInferred"], "False")
            live = all(int(row[k]) > 0 for k in ("SAMCells", "Installs", "OnEstimate", "OnPlan", "OnMotion"))
            self.assertEqual(row["ProtocolComplete"], str(live and row["LogErrors"] == "0"))
        self.assertEqual(totals, dict(Cells=35305, CellsOK=33214, SAMCells=19993, Installs=1755,
                                      OnEstimate=165962, OnPlan=25027, OnMotion=140935,
                                      HookFaults=81, ValidationErrors=42, LogErrors=0))
        self.assertEqual(score(self.rows, "ProtocolComplete"), (1712, 1728))


if __name__ == "__main__":
    unittest.main()
