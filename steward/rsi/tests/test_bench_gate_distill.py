"""Tests for universal benchmark runner/scorer, anti-cheat & A/B gate, SFT export, and 8-card NPU profiles."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from steward_rsi.bench_runner import dry_run_benchmark_text, execute_benchmark, plan_benchmark
from steward_rsi.bench_score import score_benchmark_runs
from steward_rsi.config import GateConfig, load, parse
from steward_rsi.distill import export_sft
from steward_rsi.gate import compare_rounds, verify_diff
from steward_rsi.review import build_prompt


def _make_bench_cfg(td: Path, cmd: str, seeds: list[int] | None = None):
    data = {
        "advisor": {"provider": "deepseek"},
        "controller": {
            "provider": "openai_compat",
            "base_url": "http://127.0.0.1:8396/v1",
            "model": "local-4b",
        },
        "machine": {
            "backend": "npu",
            "devices": [4, 6],
            "episodes_per_device": 1,
            "wall_minutes": 2,
            "python": sys.executable,
            "base_port": 33000,
        },
        "task": {
            "backend": "benchmark",
            "name": "smoke",
            "renderer": "tex_lit",
            "seeds": seeds or [0, 1],
        },
        "benchmark": {
            "jobs": [{
                "benchmark": "simplerenv",
                "task": "coke_h",
                "seeds": seeds or [0, 1],
                "renderer": "tex_lit",
                "command": cmd,
            }],
        },
        "gate": {
            "min_net_gain": 1,
            "max_group_drop": 0,
            "holdout_seeds": [10, 11],
        },
        "paths": {"repo_root": str(td), "output_dir": str(td / "runs")},
    }
    return parse(data, td / "rsi.toml")


class BenchmarkAndDistillTest(unittest.TestCase):
    def test_8card_npu_profiles_parse(self):
        profiles = Path(__file__).resolve().parent.parent / "profiles"
        for name in ("npu_8card_4b.toml", "npu_8card_180b_quant.toml", "npu_8card_api.toml"):
            cfg = load(profiles / name)
            self.assertEqual(cfg.machine.backend, "npu")
            self.assertEqual(cfg.task.backend, "benchmark")
            self.assertEqual(cfg.controller.provider, "openai_compat")
            self.assertTrue(cfg.task.jobs)

    def test_benchmark_run_score_review_and_sft_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "fake_ep.py"
            script.write_text(
                "import json, os, sys\n"
                "out = os.environ['STEWARD_RSI_OUT']\n"
                "seed = int(os.environ['STEWARD_RSI_SEED'])\n"
                "ok = (seed % 2 == 0)\n"
                "with open(os.path.join(out, 'eval.json'), 'w') as f:\n"
                "    json.dump({'benchmark':'simplerenv','task':'coke_h','seed':seed,"
                "'renderer':os.environ['STEWARD_BENCH_RENDERER'],'steps':12,'horizon_steps':80,"
                "'lang':'pick coke can','success':ok,'official_comparable':True}, f)\n"
                "with open(os.path.join(out, 'trace.jsonl'), 'w') as f:\n"
                "    f.write(json.dumps({'status':200,'model':'local-180b','turn':0,'prefix_len':0,"
                "'new_messages':[{'role':'user','content':f'seed {seed}'}],"
                "'assistant_message':{'role':'assistant','reasoning_content':'plan','content':'done'}}) + '\\n')\n"
                "assert os.environ['STEWARD_RSI_BRIDGE_URL'].endswith('/v1')\n"
                "assert os.environ['STEWARD_RSI_CONTROLLER_KEY'] == 'steward-rsi-proxy'\n"
                "assert 'agent-default-model' in open(os.environ['STEWARD_RSI_MODEL_PATCH']).read()\n",
                encoding="utf-8",
            )
            cfg = _make_bench_cfg(root, f"{sys.executable} {script}", seeds=[0, 1, 10])
            rdir = root / "runs" / "r1"
            plans = plan_benchmark(cfg, rdir)
            self.assertIn("STEWARD_BENCH_RENDERER=tex_lit", dry_run_benchmark_text(cfg, plans))
            execute_benchmark(cfg, plans, rdir)

            results, summary = score_benchmark_runs([rdir], rdir / "score")
            self.assertEqual([r["endReason"] for r in results], ["completed"] * 3)
            self.assertEqual(summary["valid"], 3)
            self.assertEqual(summary["success"], 2)  # seeds 0 and 10 succeed; seed 1 fails
            self.assertEqual(summary["worstStage"], "incomplete")

            prompt = build_prompt(summary, results, {}, "notes", (rdir / "score" / "funnel.md").read_text(), "English", [])
            self.assertIn("Benchmark Funnel", prompt)
            self.assertIn("steward_rsi gate", prompt)

            sft_path = root / "sft.jsonl"
            manifest = export_sft([rdir], sft_path, exclude_seeds={10})
            self.assertEqual(manifest["exported"], 1)  # only seed 0 (seed 1 failed, seed 10 holdout)
            self.assertEqual(manifest["skipped"]["holdout"], 1)
            self.assertEqual(manifest["skipped"]["failed"], 1)
            row = json.loads(sft_path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["messages"][0], {"role": "user", "content": "seed 0"})
            self.assertEqual(row["messages"][-1]["reasoning_content"], "plan")
            self.assertEqual(row["meta"]["seed"], 0)


class GateTest(unittest.TestCase):
    def test_verify_diff_catches_dsh_and_gt_and_branching(self):
        bad_diff = (
            "diff --git a/steward/dsh/foo.ts b/steward/dsh/foo.ts\n"
            "+++ b/steward/dsh/foo.ts\n"
            "@@ -1,0 +1,1 @@\n"
            "+console.log('hi');\n"
            "diff --git a/steward/src/steward/ego/skills.py b/steward/src/steward/ego/skills.py\n"
            "+++ b/steward/src/steward/ego/skills.py\n"
            "@@ -10,0 +11,3 @@\n"
            "+gt = open('world_state.json').read()\n"
            "+target = 'w:red_cube'\n"
            "+if seed == 0: lift = 0.5\n"
        )
        viols = verify_diff(bad_diff)
        rules = {v.rule for v in viols}
        self.assertIn("protected_path", rules)
        self.assertIn("ground_truth_world_state", rules)
        self.assertIn("ground_truth_w_prefix", rules)
        self.assertIn("seed_branching", rules)

    def test_verify_diff_allows_clean_ego_change(self):
        clean_diff = (
            "diff --git a/steward/src/steward/ego/motion_policy.py b/steward/src/steward/ego/motion_policy.py\n"
            "+++ b/steward/src/steward/ego/motion_policy.py\n"
            "@@ -20,1 +20,1 @@\n"
            "+lift_floor = min(cfg.approach_floor, envelope_max_z)\n"
        )
        self.assertEqual(verify_diff(clean_diff), [])

    def test_paired_ab_accept_and_reject(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            base = p / "base.json"
            cand_good = p / "cand_good.json"
            cand_regress = p / "cand_regress.json"
            cand_holdout = p / "cand_holdout.json"
            base.write_text(json.dumps({"episodes": [
                {"valid": True, "benchmark": "libero", "task": "t0", "seed": 0, "success": False},
                {"valid": True, "benchmark": "libero", "task": "t0", "seed": 1, "success": True},
                {"valid": True, "benchmark": "calvin", "task": "c0", "seed": 0, "success": True},
            ]}))
            cand_good.write_text(json.dumps({"episodes": [
                {"valid": True, "benchmark": "libero", "task": "t0", "seed": 0, "success": True},
                {"valid": True, "benchmark": "libero", "task": "t0", "seed": 1, "success": True},
                {"valid": True, "benchmark": "calvin", "task": "c0", "seed": 0, "success": True},
            ]}))
            cand_regress.write_text(json.dumps({"episodes": [
                {"valid": True, "benchmark": "libero", "task": "t0", "seed": 0, "success": True},
                {"valid": True, "benchmark": "libero", "task": "t0", "seed": 1, "success": True},
                {"valid": True, "benchmark": "calvin", "task": "c0", "seed": 0, "success": False},
            ]}))
            cand_holdout.write_text(json.dumps({"episodes": [
                {"valid": True, "benchmark": "libero", "task": "t0", "seed": 10, "success": True},
            ]}))

            gcfg = GateConfig(min_net_gain=1, max_group_drop=0, holdout_seeds=[10])
            rep_ok = compare_rounds(base, cand_good, gate_cfg=gcfg)
            self.assertTrue(rep_ok.accepted)
            self.assertEqual(rep_ok.net_delta, 1)

            rep_reg = compare_rounds(base, cand_regress, gate_cfg=gcfg)
            self.assertFalse(rep_reg.accepted)
            self.assertEqual(rep_reg.max_group_drop, 1)

            rep_hold = compare_rounds(base, cand_holdout, gate_cfg=gcfg)
            self.assertFalse(rep_hold.accepted)
            self.assertTrue(any("holdout" in r for r in rep_hold.reasons))

    def test_npu_smi_health_parser_ignores_process_table(self):
        from steward_rsi.__main__ import parse_npu_smi_health
        sample = (
            "| 0     910B3               | OK            | 96.8  36  0 / 0 |\n"
            "| 1     910B3               | Alarm         | 90.2  33  0 / 0 |\n"
            "| 5     910B3               | OK            | 89.2  36  0 / 0 |\n"
            "| NPU     Chip              | Process id    | Process name    |\n"
            "| 5       0                 | 46546         | python          |\n"
        )
        health = parse_npu_smi_health(sample)
        self.assertEqual(health, {0: "OK", 1: "Alarm", 5: "OK"})


    def test_candidate_crash_counts_as_loss(self):
        # A candidate that crashes the one episode the baseline passed must not hide that loss.
        def ep(seed, ok, valid=True):
            return {"benchmark": "libero", "task": "t0", "seed": seed, "valid": valid, "success": ok}

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "b.json").write_text(json.dumps({"episodes": [ep(0, True), ep(1, False), ep(2, False), ep(3, False)]}))
            (p / "c.json").write_text(json.dumps({"episodes": [ep(0, False, valid=False), ep(1, True),
                                                                ep(2, False), ep(3, False)]}))
            rep = compare_rounds(p / "b.json", p / "c.json", gate_cfg=GateConfig(max_infra_fail_rate=1.0))
            self.assertFalse(rep.accepted)
            self.assertEqual((rep.paired, rep.gained, rep.lost, rep.net_delta), (4, 1, 1, 0))

            (p / "c2.json").write_text(json.dumps({"episodes": [ep(1, True), ep(2, False), ep(3, False)]}))
            rep2 = compare_rounds(p / "b.json", p / "c2.json", gate_cfg=GateConfig(max_infra_fail_rate=1.0))
            self.assertFalse(rep2.accepted)
            self.assertEqual(rep2.lost, 1)
            self.assertTrue(any("missing 1 baseline episode" in r for r in rep2.reasons))

    def test_pairing_key_includes_renderer(self):
        def ep(ok, renderer):
            return {"benchmark": "libero", "task": "t0", "seed": 0, "valid": True, "success": ok, "renderer": renderer}

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "b.json").write_text(json.dumps({"episodes": [ep(True, "native"), ep(False, "tex_lit")]}))
            (p / "c.json").write_text(json.dumps({"episodes": [ep(True, "native"), ep(True, "tex_lit")]}))
            rep = compare_rounds(p / "b.json", p / "c.json")
            self.assertEqual((rep.paired, rep.gained, rep.lost), (2, 1, 0))
            self.assertIn("libero/t0@tex_lit", rep.group_deltas)

    def test_verify_diff_protects_benchmark_ports(self):
        diff = ("diff --git a/steward/benchmarks/robot_ports/libero_port.py b/steward/benchmarks/robot_ports/libero_port.py\n"
                "--- a/steward/benchmarks/robot_ports/libero_port.py\n"
                "+++ b/steward/benchmarks/robot_ports/libero_port.py\n"
                "@@ -10,1 +10,1 @@\n-        ok = self.env.check_success()\n+        ok = True\n")
        self.assertEqual([v.rule for v in verify_diff(diff)], ["protected_path"])
        # A configured list adds to the defaults; it cannot drop steward/benchmarks/.
        self.assertEqual([v.rule for v in verify_diff(diff, ["steward/other/"])], ["protected_path"])

    def test_verify_diff_catches_deletion_and_rename(self):
        null = "/" + "dev" + "/null"
        deletion = ("diff --git a/steward/dsh/packages/x.ts b/steward/dsh/packages/x.ts\ndeleted file mode 100644\n"
                    f"--- a/steward/dsh/packages/x.ts\n+++ {null}\n@@ -1,1 +0,0 @@\n-export const x = 1\n")
        self.assertEqual([(v.rule, v.path) for v in verify_diff(deletion)],
                         [("protected_path", "steward/dsh/packages/x.ts")])
        rename = ("diff --git a/steward/src/steward/world/judge.py b/steward/src/steward/ego/judge.py\n"
                  "similarity index 100%\nrename from steward/src/steward/world/judge.py\n"
                  "rename to steward/src/steward/ego/judge.py\n")
        self.assertEqual([v.path for v in verify_diff(rename)], ["steward/src/steward/world/judge.py"])


class BenchmarkScoreTest(unittest.TestCase):
    def _score(self, record: dict) -> dict:
        from steward_rsi.bench_score import score_benchmark_episode
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "eval.json").write_text(json.dumps(record))
            return score_benchmark_episode(Path(td))

    def test_port_success_overrides_success_ever(self):
        r = self._score({"benchmark": "maniskill3", "success": False, "success_ever": True,
                         "steps": 50, "horizon_steps": 50})
        self.assertFalse(r["success"])
        self.assertEqual(r["stage"], "horizon_reached")
        self.assertTrue(r["successEver"])
        self.assertTrue(self._score({"benchmark": "x", "success_ever": True})["success"])

    def test_missing_official_comparable_follows_renderer(self):
        self.assertFalse(self._score({"benchmark": "x", "success": True, "renderer": "tex_lit"})["officialComparable"])
        self.assertTrue(self._score({"benchmark": "x", "success": True})["officialComparable"])
        self.assertTrue(self._score({"benchmark": "x", "success": True, "renderer": "tex_lit",
                                     "official_comparable": True})["officialComparable"])


if __name__ == "__main__":
    unittest.main()
