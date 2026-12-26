"""Concise pure-CPU unit tests for steward/npu/benchmarks metrics, reports, and concurrency."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import compare_renderers as four  # noqa: E402
import compare_reports as cr  # noqa: E402
import kunpeng_phys_bench as kp  # noqa: E402
import robotwin_bench as rb  # noqa: E402


def _delayed_root_cause_worker(idx: int, job_kw: dict, bar, q) -> None:
    marker = Path(job_kw["w1_sent_marker"])
    if idx == 1:
        try:
            bar.wait(timeout=float(job_kw.get("barrier_timeout_s", 5.0)))
        except BaseException as exc:
            q.put((idx, {"error": repr(exc), "is_broken_barrier": isinstance(exc, threading.BrokenBarrierError)}))
            marker.write_text("sent", encoding="utf-8")
        return
    bar.abort()
    t0 = time.monotonic()
    while not marker.exists() and (time.monotonic() - t0) < 2.0:
        time.sleep(0.005)
    time.sleep(0.02)
    q.put((idx, {"error": "RuntimeError('boom_during_init')", "is_broken_barrier": False}))


def _exit_nonzero_after_result_worker(idx: int, job_kw: dict, bar, q) -> None:
    q.put((idx, {"ok": True, "worker": idx}))
    if idx == 0:
        os._exit(9)


def _two_stage_barrier_worker(idx: int, job_kw: dict, bar, q) -> None:
    timeout = float(job_kw.get("barrier_timeout_s", 5.0))
    bar.wait(timeout=timeout)
    bar.wait(timeout=timeout)
    q.put((idx, {"ok": True, "worker": idx}))


class TestBenchmarks(unittest.TestCase):
    def test_four_renderers_reject_unpaired_states_and_incomplete_fusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode, actual in four.MODES.items():
                folder = root / mode / "cup" / actual
                folder.mkdir(parents=True)
                state = dict(depth_unit="m", source_depth_unit="mm" if mode == "native" else "m", init={}, final={})
                (folder / "physics_state.json").write_text(json.dumps(state))
                for frame in ("frame0", "frame_last"):
                    np.save(folder / f"{frame}_cam_rgb.npy", np.zeros((1, 2, 3), np.uint8))
                    np.save(folder / f"{frame}_cam_depth_m.npy", np.ones((1, 2), np.float32))
                config = dict(warmup=1, steps=2, effective_action_steps=0, concurrency=1, effective_save_snapshot=mode)
                runtime = dict(device="npu:0", ready=True, using_ascendc=mode == "t4", ascendc_captures=3, t3_blob="pinned")
                result = dict(task="cup", seed=42, cameras={"cam": dict(width=2, height=1)}, runtime=runtime,
                              renderer=actual, shadows_active=False, obs_ms=[10, 12])
                report = dict(requested_renderer=mode, renderer=actual, hardware={"sapien_version": "3"},
                              config=config, results=[result])
                (root / mode / "result.json").write_text(json.dumps(report))
            values = four.compare(root)
            self.assertEqual(values["obs_ms"]["t4"]["p50"], 11)
            self.assertEqual(values["t4_vs_t3"]["rgb_pixels_changed"], 0)
            self.assertEqual(values["unique_t4_views"], 1)
            path = root / "t4" / "result.json"
            payload = json.loads(path.read_text())
            payload["results"][0]["runtime"]["ascendc_captures"] = 2
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "Ascend C"):
                four.compare(root)
            payload["results"][0]["runtime"]["ascendc_captures"] = 3
            path.write_text(json.dumps(payload))
            state["final"] = {"left_q": [1]}
            (root / "t2/cup/npu_tex/physics_state.json").write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                four.compare(root)

    def test_depth_normalization_and_parity_metrics(self) -> None:
        mm = np.array([[0.0, 500.0], [1000.0, 1500.0]], dtype=np.float32)
        np.testing.assert_allclose(rb._depth_to_meters(mm, renderer="native_raster"), [[0.0, 0.5], [1.0, 1.5]])
        outdoor_m = np.array([[0.0, 25.0], [30.0, 40.0]], dtype=np.float32)
        np.testing.assert_allclose(rb._depth_to_meters(outdoor_m, renderer="tex_lit"), outdoor_m)
        with self.assertRaises(ValueError):
            rb._depth_to_meters(mm)

        rgb = np.full((16, 16, 3), 100, dtype=np.uint8)
        rgb2 = np.full((16, 16, 3), 102, dtype=np.uint8)
        self.assertAlmostEqual(cr.compute_rgb_metrics(rgb, rgb2)["l1_mae"], 2.0)

        d1 = np.full((16, 16), 1.0, dtype=np.float32)
        d2 = np.full((16, 16), 1.005, dtype=np.float32)
        dm = cr.compute_depth_metrics(d1, d2)
        self.assertTrue(dm["valid"])
        self.assertAlmostEqual(dm["mae_mm"], 5.0, places=2)
        self.assertFalse(cr.compute_depth_metrics(d1, np.zeros_like(d1))["valid"])

        ref_s = {"init": {"actors": {"a": [0, 0, 0, 1, 0, 0, 0], "b": [1, 0, 0, 1, 0, 0, 0]}}}
        bad_s = {"init": {"actors": {"a": [0, 0, 0, 0, 0, 0, 0]}}}
        pd = cr.compute_physics_drift(ref_s, bad_s)
        self.assertFalse(pd["valid"])
        self.assertEqual(pd["init_missing_actors"], ["b"])

        with tempfile.TemporaryDirectory() as tmp:
            ref_d, test_d = Path(tmp) / "ref", Path(tmp) / "test"
            ref_d.mkdir(); test_d.mkdir()
            np.save(ref_d / "frame0_head_camera_rgb.npy", rgb)
            np.save(test_d / "frame0_head_camera_rgb.npy", rgb2)
            np.save(ref_d / "frame0_head_camera_depth_m.npy", d1)
            np.save(test_d / "frame0_head_camera_depth_m.npy", d2)
            st = {"init": {"left_q": [0.0], "right_q": [0.2], "actors": {"cup": [0.1, 0.2, 0.3, 1, 0, 0, 0]}},
                  "final": {"left_q": [0.0], "right_q": [0.2], "actors": {"cup": [0.1, 0.2, 0.3, 1, 0, 0, 0]}}}
            (ref_d / "physics_state.json").write_text(json.dumps(st))
            (test_d / "physics_state.json").write_text(json.dumps(st))
            out = cr.compare_snapshot_dirs(ref_d, test_d, cameras=("head_camera",))
            self.assertTrue(out["parity_valid"])
            self.assertEqual(out["physics"]["init_max_actor_pos_mm"], 0.0)
            for field, value in (("seed", 2), ("task", "different"), ("cameras", {"head": {"width": 640}})):
                with self.subTest(field=field):
                    (test_d / "physics_state.json").write_text(json.dumps({**st, field: value}))
                    result = cr.compare_snapshot_dirs(ref_d, test_d, cameras=("head_camera",))
                    self.assertFalse(result["parity_valid"])
                    self.assertIn(f"mismatch_{field}", result["physics"]["invalid_reasons"])

    def test_format_markdown_table_all_four_schemas(self) -> None:
        stats = {"count": 10, "mean_ms": 50.0, "median_ms": 50.0, "p90_ms": 52.0, "min_ms": 48.0, "max_ms": 55.0}
        reports = [
            {"benchmark": "robotwin_2.0", "hardware": {"hostname": "n", "npu_device": "0"},
             "results": [{"renderer": "tex_lit", "task": "t", "setup_scene_s": 2.0, "renderer_init_s": 5.0,
                          "physics_step": stats, "render_capture": stats, "total_obs": stats,
                          "obs_fps_median": 20.0, "take_action": stats}]},
            {"benchmark": "isaac_sim_5.1_robodojo", "hardware": {"hostname": "g", "gpu_name": "RTX"},
             "task_name": "t", "app_boot_s": 14.0, "scene_init_s": 34.0, "physics_step": stats,
             "render_for_capture": stats, "get_obs": stats, "total_obs": stats, "obs_fps_median": 18.2},
            {"benchmark": "isaac_sim_5.1_ascend_910b3", "hardware": {"hostname": "n", "npu_device": 0},
             "episode_id": "t/ep0", "init_s": {"tex_lit": 1.5},
             "results": [{"mode": "tex_lit_noshadow", "render_mode": "tex_lit", "resolution": "320x240",
                          "latency": stats, "fps_median": 19.1}]},
            {"benchmark": "arx_x5_kunpeng_ascend_closed_loop", "hardware": {"hostname": "n", "npu_device": "0"},
             "results": [{"mode": "tex_lit", "resolution": "320x240", "scene_init_s": 1.1, "renderer_init_s": 2.2,
                          "physics_step": stats, "closed_loop_render": stats, "closed_loop_total": stats,
                          "closed_loop_fps_median": 41.0}]},
        ]
        md = cr.format_markdown_table(reports)
        for header in ("RoboTwin 2.0", "Isaac Sim 5.1", "OpenUSD offline (Ascend)", "Kunpeng+Ascend X5"):
            self.assertIn(header, md)
        with self.assertRaises(ValueError):
            cr.format_markdown_table([{"benchmark": "unknown_schema"}])

    def test_lockstep_p90_per_frame_max_counterexample(self) -> None:
        w_a = [100.0] + [1.0] * 9
        w_b = [1.0, 100.0] + [1.0] * 8
        res_rb = [
            {"obs_ms": w_a, "total_obs": rb.summarize_ms(w_a), "stage_b_start_s": 0.0, "stage_b_end_s": 0.11},
            {"obs_ms": w_b, "total_obs": rb.summarize_ms(w_b), "stage_b_start_s": 0.0, "stage_b_end_s": 0.11},
        ]
        s_rb = rb.summarize_concurrency(res_rb, task="t0", cards=["0", "1"], wall_s=0.11)
        self.assertAlmostEqual(s_rb["lockstep_frame_max_p90_ms"], 100.0, places=3)
        self.assertAlmostEqual(s_rb["lockstep_obs_fps_p90"], 20.0, places=2)

        res_kp = [
            {"loop_total_ms": w_a, "closed_loop_total": kp.summarize_ms(w_a),
             "physics_step": kp.summarize_ms([0.3] * 10), "stage_b_start_s": 0.0, "stage_b_end_s": 0.11},
            {"loop_total_ms": w_b, "closed_loop_total": kp.summarize_ms(w_b),
             "physics_step": kp.summarize_ms([0.3] * 10), "stage_b_start_s": 0.0, "stage_b_end_s": 0.11},
        ]
        s_kp = kp.summarize_concurrency(res_kp, cards=["0", "1"])
        self.assertAlmostEqual(s_kp["lockstep_frame_max_p90_ms"], 100.0, places=3)
        self.assertAlmostEqual(s_kp["lockstep_closed_loop_fps_p90"], 20.0, places=2)

    def test_concurrent_workers_barrier_and_failure_semantics(self) -> None:
        res = rb.run_concurrent_workers(
            [{"id": 0}, {"id": 1}], barrier_timeout_s=5.0, worker_timeout_s=10.0, target_fn=_two_stage_barrier_worker
        )
        self.assertEqual(res, [{"ok": True, "worker": 0}, {"ok": True, "worker": 1}])

        with tempfile.TemporaryDirectory() as tmp:
            marker = str(Path(tmp) / "w1_sent")
            with self.assertRaises(RuntimeError) as ctx:
                kp.run_concurrent_workers(
                    [{"id": 0, "w1_sent_marker": marker}, {"id": 1, "w1_sent_marker": marker}],
                    barrier_timeout_s=5.0, worker_timeout_s=10.0, error_grace_s=1.0,
                    target_fn=_delayed_root_cause_worker,
                )
            self.assertIn("boom_during_init", str(ctx.exception))
            self.assertNotIn("BrokenBarrierError", str(ctx.exception))

        with self.assertRaises(RuntimeError) as ctx:
            kp.run_concurrent_workers(
                [{"id": 0}, {"id": 1}], barrier_timeout_s=5.0, worker_timeout_s=10.0,
                target_fn=_exit_nonzero_after_result_worker,
            )
        self.assertIn("non-zero exit codes", str(ctx.exception))

        with self.assertRaises(ValueError):
            kp.run_concurrent_workers([{"id": 0}], target_fn=_two_stage_barrier_worker, worker_timeout_s=math.nan)


if __name__ == "__main__":
    unittest.main()
