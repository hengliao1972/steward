"""Concise unit tests for World-ICL memory, linter, driver, SFT stripping, rehearsal, and S1 extraction."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from steward_rsi.bench_driver import DriverConfig, dry_run_plan
from steward_rsi.config import BUNDLED_LIBRARY
from steward_rsi.config import ConfigError, parse
from steward_rsi.distill import strip_world_icl_from_messages
from steward_rsi.openai_bridge import apply_system_overlay
from steward_rsi.world_icl import (
    EpisodeDiagnosis,
    PlaybookEntry,
    PlaybookStore,
    RoundDiagnosis,
    WorkflowCard,
    WorkflowLibrary,
    WorkflowLibraryStore,
    WorkflowStage,
    analyze_round,
    build_foundation_library,
    build_foundation_playbook,
    default_relative_params,
    diminishing_alpha,
    extract_bddl_s1_cards,
    extract_citations,
    extract_intent_terms,
    extract_relation_operators,
    extract_s1_cards,
    extract_semantic_tokens,
    infer_scopes,
    lint_entry,
    lint_library,
    lint_playbook,
    lint_workflow_card,
    make_card_id,
    merge_card_revision,
    parse_bddl_text,
    propose_revisions,
    run_world_rehearsal,
    synthesize_zero_demo_card_updates,
)
from steward_rsi.world_icl.linter import task_denylist
from steward_rsi.world_icl.reflect import _mine_episode_diagnostic_mode


def _minimal_cfg_dict(root: Path, **world_icl_overrides) -> dict:
    d: dict = {
        "advisor": {"provider": "claude"},
        "controller": {"provider": "openai_compat", "base_url": "http://127.0.0.1:8396/v1", "model": "test-model"},
        "machine": {"backend": "gpu", "devices": [0], "episodes_per_device": 1, "wall_minutes": 10},
        "task": {"backend": "benchmark", "name": "suite"},
        "benchmark": {"jobs": [
            {"benchmark": "metaworld", "task": "reach-v3", "seeds": [0, 1], "command": "true"},
        ]},
        "paths": {"repo_root": str(root), "output_dir": str(root / "runs")},
    }
    if world_icl_overrides:
        d["world_icl"] = world_icl_overrides
    return d


class WorldIclStageABTest(unittest.TestCase):
    def test_defaults_load_v0_and_activation_validation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = parse(_minimal_cfg_dict(root), root / "rsi.toml")
            self.assertTrue(cfg.world_icl.enabled)
            self.assertEqual(cfg.world_icl.activation, "always")
            self.assertEqual(cfg.world_icl.mode, "inject_only")
            self.assertEqual(cfg.world_icl.stage, "b")
            self.assertEqual(cfg.world_icl.library_path, BUNDLED_LIBRARY)
            self.assertFalse(cfg.world_icl.bootstrap_foundation)
            self.assertEqual(cfg.world_icl.ledger_env(True), "shadow")
            disabled = parse(_minimal_cfg_dict(root, enabled=False), root / "rsi.toml")
            self.assertFalse(disabled.world_icl.enabled)
            self.assertIsNone(disabled.world_icl.library_path)
            learning = parse(_minimal_cfg_dict(root, learn=True), root / "rsi.toml")
            self.assertEqual(learning.world_icl.mode, "full")
            bundled = WorkflowLibraryStore(BUNDLED_LIBRARY, bootstrap_foundation=False)
            with self.assertRaises(ConfigError):
                bundled.save(bundled.load())
            self.assertEqual(cfg.world_icl.ledger_env(False), "0")
            self.assertEqual(cfg.world_icl.activation_env(False), "off")

            cfg_on = parse(_minimal_cfg_dict(root, enabled=True, stage="b", activation="always", ego_ledger="shadow"), root / "rsi.toml")
            self.assertEqual(cfg_on.world_icl.ledger_env(True), "shadow")
            self.assertEqual(cfg_on.world_icl.activation_env(True), "always")

            with self.assertRaises(ConfigError):
                parse(_minimal_cfg_dict(root, enabled=True, activation="bogus"), root / "rsi.toml")

    def test_foundation_playbook_library_and_linter(self):
        pb = build_foundation_playbook()
        lib = build_foundation_library()
        self.assertEqual(lint_playbook(pb), [])
        self.assertEqual(lint_library(lib), [])

        # Anti-cheat linter rejects benchmark/task names, coordinates, seeds, and ground truth.
        task_re = task_denylist([("metaworld", "UnitreeG1PlaceAppleInBowl-v1")])
        bad = PlaybookEntry(
            id="G-99",
            scope="GLOBAL",
            kind="rule",
            when="On seed 7 in metaworld",
            do="Move to (0.12, -0.34, 0.56) and read world_state.json for PlaceAppleInBowl.",
            check="Done",
        )
        rules = {v.rule for v in lint_entry(bad, task_re=task_re)}
        self.assertTrue({"seed_or_episode_leak", "hardcoded_coordinates", "ground_truth_leak", "benchmark_or_task_hardcoding"} <= rules)

    def test_relation_operators_retrieval_and_alpha_k_update(self):
        ops = extract_relation_operators("open the top drawer and put the black bowl inside it")
        self.assertTrue({"open_enclosure", "drawer", "inside", "vertical_rank"} <= ops)

        lib = build_foundation_library()
        overlay, ids = lib.render_context("open the drawer and place the mug inside", ["GLOBAL", "SKILL:articulated"], top_k=2)
        self.assertTrue(overlay.startswith("[WORLD-ICL WORKFLOW LIBRARY"))
        self.assertTrue(ids)

        card = lib.cards[0]
        k = card.revisions + 1
        self.assertAlmostEqual(diminishing_alpha(k), max(0.2, 10.0 / (9.0 + k)))
        revised = merge_card_revision(card, proposed_params={"post_grasp_lift_m": 0.25})
        self.assertEqual(revised.revisions, card.revisions + 1)
        self.assertLessEqual(
            abs(revised.params["post_grasp_lift_m"].value - card.params["post_grasp_lift_m"].value),
            card.params["post_grasp_lift_m"].trust_radius + 1e-9,
        )

    def test_overlay_injection_citations_and_sft_stripping(self):
        pb = build_foundation_playbook()
        overlay, ids = pb.render_context(infer_scopes(embodiment="tabletop"))
        self.assertIn("[WORLD-ICL OPERATING PLAYBOOK wicl-v1]", overlay)
        lib = build_foundation_library()
        lib_overlay, lib_ids = lib.render_context("open the drawer and place the mug inside", ["GLOBAL", "SKILL:articulated"], top_k=1)
        self.assertIn("[WORLD-ICL WORKFLOW LIBRARY wicl-v1]", lib_overlay)
        self.assertTrue(all(cid.startswith("wicl-") for cid in lib_ids))
        base_sys = "You are a robot controller."
        msgs = [
            {"role": "system", "content": base_sys},
            {"role": "user", "content": "Pick the cup."},
            {"role": "assistant", "content": f"Applying [{ids[0]}] and [{lib_ids[0]}] and keeping [E-STOP-01]."},
        ]
        injected = apply_system_overlay(msgs, f"{overlay}\n\n{lib_overlay}")
        self.assertTrue(injected[0]["content"].startswith(base_sys))
        cited = extract_citations(injected[2]["content"])
        self.assertIn(ids[0], cited)
        self.assertIn(lib_ids[0], cited)
        # Legacy mem-<12hex> citations remain supported for backward compatibility.
        self.assertIn("mem-111122223333", extract_citations("legacy [mem-111122223333]"))

        stripped = strip_world_icl_from_messages(injected, allowed_ids=[*ids, *lib_ids])
        self.assertEqual(stripped[0]["content"], base_sys)
        self.assertNotIn(f"[{ids[0]}]", stripped[2]["content"])
        self.assertNotIn(f"[{lib_ids[0]}]", stripped[2]["content"])
        self.assertIn("[E-STOP-01]", stripped[2]["content"])

    def test_bench_driver_dry_run_and_suite_bodies(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dcfg = DriverConfig(
                bench="libero",
                task="libero_object:0",
                seed=0,
                out_dir=root / "ep",
                port=19000,
                repo_root=root,
                port_python=sys.executable,
                steward_python=sys.executable,
            )
            plan = dry_run_plan(dcfg)
            self.assertEqual(plan["portEnv"]["STEWARD_BODY"], "libero-mounted-panda-floor")
            self.assertIn("--task-id", plan["portCmd"])

    def test_playbook_and_library_store_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pb_store = PlaybookStore(root / "wicl_playbook.json", bootstrap_foundation=True)
            pb = pb_store.load()
            self.assertGreaterEqual(len(pb.entries), 5)
            self.assertEqual(pb.method, "wicl")
            self.assertEqual(pb.version_tag, "wicl-v1")
            self.assertTrue((root / "snapshots" / "wicl_playbook_v1.json").is_file())

            lib_store = WorkflowLibraryStore(root / "wicl_library.json", bootstrap_foundation=True)
            lib = lib_store.load()
            self.assertGreaterEqual(len(lib.cards), 4)
            self.assertEqual(lib.method, "wicl")
            self.assertEqual(lib.version_tag, "wicl-v1")
            self.assertTrue(all(c.card_id.startswith("wicl-") for c in lib.cards))
            self.assertTrue((root / "wicl_library.md").is_file())
            self.assertTrue((root / "snapshots" / "wicl_library_v1.json").is_file())

            manifest = json.loads((root / "wicl_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["method"], "wicl")
            self.assertEqual(manifest["playbook"]["versionTag"], "wicl-v1")
            self.assertEqual(manifest["library"]["versionTag"], "wicl-v1")

            # Bundled prebuilt universal library profile loads cleanly with wicl branding and zero lint issues.
            bundled_path = BUNDLED_LIBRARY
            bundled = WorkflowLibraryStore(bundled_path, bootstrap_foundation=False).load()
            self.assertEqual(bundled.method, "wicl")
            self.assertEqual(bundled.version_tag, "wicl-v3")
            self.assertEqual(len(bundled.cards), 15)
            self.assertTrue(all(c.card_id.startswith("wicl-") for c in bundled.cards))
            self.assertEqual(lint_library(bundled), [])

    def test_embodiment_specificity_ranking_and_unified_profile_parity(self):
        # 1. Specialized embodiment scopes (mobile, bimanual) strictly outrank generic tabletop-only cards
        #    even when the episode carries both EMBODIMENT:<specialized> and EMBODIMENT:tabletop.
        stages = [WorkflowStage("Pick and place target", "closer_free_arm", "place", "Settled cleanly")]
        tt_card = WorkflowCard(
            card_id=make_card_id(["pick", "place"], ["graspable", "container"], stages, operators=["inside"]),
            action_verbs=["pick", "place"],
            object_roles=["graspable", "container"],
            operators=["inside"],
            embodiment_tags=["tabletop"],
            stages=stages,
            params=default_relative_params(),
            status="active",
            source="s1_replay",
        )
        mob_card = WorkflowCard(
            card_id=make_card_id(["pick", "place", "open"], ["graspable", "container"], stages, operators=["inside", "drawer"]),
            action_verbs=["pick", "place", "open"],
            object_roles=["graspable", "container"],
            operators=["inside", "drawer"],
            embodiment_tags=["mobile"],
            stages=stages,
            params=default_relative_params(),
            status="active",
            source="zero_demo",
        )
        bim_card = WorkflowCard(
            card_id=make_card_id(["pick", "place", "handover"], ["graspable", "container"], stages, operators=["inside"]),
            action_verbs=["pick", "place", "handover"],
            object_roles=["graspable", "container"],
            operators=["inside"],
            embodiment_tags=["bimanual"],
            stages=stages,
            params=default_relative_params(),
            status="active",
            source="s1_replay",
        )
        lib = WorkflowLibrary(cards=[tt_card, mob_card, bim_card])
        q = "pick the apple and place it inside the bowl"

        # (a) Mobile + tabletop episode ranks mobile card first.
        mob_hits = lib.retrieve_cards(q, ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], top_k=2)
        self.assertEqual(mob_hits[0].card_id, mob_card.card_id)

        # (b) Bimanual + tabletop episode ranks bimanual card first.
        bim_hits = lib.retrieve_cards(q, ["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"], top_k=2)
        self.assertEqual(bim_hits[0].card_id, bim_card.card_id)

        # (c) Pure tabletop episode is unchanged and ranks tabletop card first.
        tt_hits = lib.retrieve_cards(q, ["GLOBAL", "EMBODIMENT:tabletop"], top_k=2)
        self.assertEqual(tt_hits[0].card_id, tt_card.card_id)

        # (d) Generic tabletop card still serves cleanly as fallback when no matching specialized card exists.
        fallback_lib = WorkflowLibrary(cards=[tt_card])
        fb_hits = fallback_lib.retrieve_cards(q, ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], top_k=1)
        self.assertEqual([c.card_id for c in fb_hits], [tt_card.card_id])

        # 2. Bundled 15-card v3_universal unified profile loads cleanly, passes linter with 0 violations,
        #    contains zero phantom tools/args or cameraViewAxes dogma, stays <= 280 total compact tokens,
        #    and achieves 14/14 (100%) cross-embodiment top-1 retrieval parity.
        import re
        from steward_rsi.world_icl.schema import approx_tokens

        unified_path = BUNDLED_LIBRARY
        raw_text = unified_path.read_text(encoding="utf-8")
        unified = WorkflowLibraryStore(unified_path, bootstrap_foundation=False).load()
        self.assertEqual(unified.method, "wicl")
        self.assertEqual(unified.version_tag, "wicl-v3")
        self.assertEqual(len(unified.cards), 15)
        self.assertTrue(all(c.card_id.startswith("wicl-") for c in unified.cards))
        self.assertEqual(lint_library(unified), [])
        allowed_runtime_params = {
            "approach_clearance_m",
            "grasp_height_frac",
            "post_grasp_lift_m",
            "release_height_margin_m",
            "articulation_step_m",
        }
        self.assertEqual(set(default_relative_params().keys()), allowed_runtime_params)
        for card in unified.cards:
            expected_id = make_card_id(
                card.action_verbs,
                card.object_roles,
                card.stages,
                operators=card.operators,
                intent_terms=card.intent_terms,
                source=card.source,
            )
            self.assertEqual(card.card_id, expected_id, f"card_id mismatch on {card.card_id}")
            self.assertTrue(
                set(card.params.keys()) <= allowed_runtime_params,
                f"unconsumed params on {card.card_id}: {set(card.params.keys()) - allowed_runtime_params}",
            )
        phantom_re = re.compile(
            r"skill_wait|timeoutS\s*[:=]\s*(?:85|90)|into\s*[:=]\s*true|"
            r"skill\s*[:=]\s*['\"](?:press|turn_on|turn_off)['\"]|arm\s*[:=]\s*['\"]auto['\"]|"
            r"cameraViewAxes|ego_inspect\(\)|arm=opposite|alignTo|at:\[x,y\]|"
            r"\b(?:microwave|stove|coffee|toaster|blender|dishwasher|bell|libero|metaworld|robotwin|robocasa)\b",
            re.I,
        )
        self.assertEqual(phantom_re.findall(raw_text), [])

        probes = [
            # Fixed single-arm tabletop (4)
            ("tabletop", ["GLOBAL", "EMBODIMENT:tabletop"], "put the black bowl in the bottom drawer of the cabinet and close it"),
            ("tabletop", ["GLOBAL", "EMBODIMENT:tabletop"], "turn on the stove and put the moka pot on it"),
            ("tabletop", ["GLOBAL", "EMBODIMENT:tabletop"], "put both the alphabet soup and the tomato sauce in the basket"),
            ("tabletop", ["GLOBAL", "EMBODIMENT:tabletop"], "push the red button on the desk"),
            # Bimanual dual-arm (5)
            ("bimanual", ["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"], "pick up the red block and place it on the pad"),
            ("bimanual", ["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"], "handover the block from one hand to the other"),
            ("bimanual", ["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"], "put the bottle inside the box"),
            ("bimanual", ["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"], "stack the two cubes on top of each other"),
            ("bimanual", ["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"], "open the laptop lid on the table"),
            # Mobile manipulator carrying mobile + tabletop (5)
            ("mobile", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "pick the apple from the counter and place it in the bowl"),
            ("mobile", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "open the dishwasher door"),
            ("mobile", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "close the drawer"),
            ("mobile", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "turn on the microwave"),
            ("mobile", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "turn on the stove and place the pan on the burner"),
        ]
        self.assertEqual(len(probes), 14)
        for expected_emb, scopes, instr in probes:
            top = unified.retrieve_cards(instr, scopes, top_k=1)
            self.assertEqual(len(top), 1, f"no card retrieved for {instr!r}")
            self.assertIn(
                expected_emb,
                top[0].embodiment_tags,
                f"expected {expected_emb} for {instr!r}, got {top[0].card_id} ({top[0].embodiment_tags})",
            )
            ov, ids = unified.render_context(instr, scopes, top_k=1, compact_only=True)
            self.assertEqual(len(ids), 1)
            self.assertLessEqual(approx_tokens(ov), 280, f"compact_only overlay exceeded 280 tokens for {instr!r}")

    def test_v3_universal_advisory_framing_abstention_negation_and_actuation(self):
        unified_path = BUNDLED_LIBRARY
        unified = WorkflowLibraryStore(unified_path, bootstrap_foundation=False).load()

        # 1. Advisory framing + embodiment 1-liner preserved in compact_only=True; dead params: omitted from prompt.
        ov_mob, ids_mob = unified.render_context(
            "open the dishwasher door",
            ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"],
            top_k=1,
            compact_only=True,
        )
        self.assertEqual(len(ids_mob), 1)
        self.assertIn("Optional prior", ov_mob)
        self.assertIn("Body(mobile):", ov_mob)
        self.assertNotIn("params:", ov_mob)
        self.assertNotIn("skill_wait", ov_mob)
        self.assertTrue(unified.by_id()[ids_mob[0]].params)  # still stored in JSON for Ego guidance

        # top_k=0 cleanly returns empty even when compact_only=True.
        self.assertEqual(
            unified.render_context("open the dishwasher door", ["GLOBAL", "EMBODIMENT:mobile"], top_k=0, compact_only=True),
            ("", []),
        )

        # 2. Observation-only abstention: zero manipulation cards injected.
        for obs_q in ("Inspect the container", "Look at the drawer", "Check the stove"):
            ov_obs, ids_obs = unified.render_context(
                obs_q, ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop", "SKILL:pick_place"], top_k=1, compact_only=True
            )
            self.assertEqual((ov_obs, ids_obs), ("", []), f"should abstain on observation-only {obs_q!r}")

        # 3. Negation suppression: pure prohibition abstains; partial prohibition suppresses negated verb.
        self.assertEqual(
            unified.render_context("Do not turn on the switch", ["GLOBAL", "EMBODIMENT:tabletop"], top_k=1, compact_only=True),
            ("", []),
        )
        self.assertEqual(
            unified.render_context("Never press the button", ["GLOBAL", "EMBODIMENT:mobile"], top_k=1, compact_only=True),
            ("", []),
        )
        hits_no_close = unified.retrieve_cards(
            "move the mug out of the drawer without closing the drawer",
            ["GLOBAL", "EMBODIMENT:tabletop"],
            top_k=1,
        )
        self.assertEqual(len(hits_no_close), 1)
        self.assertNotIn("close", hits_no_close[0].action_verbs)

        # 4. General actuation, push/wipe, determiner-free multi-object, and cross-body handover guardrail.
        for act_q in ("click the power switch on the table", "start the coffee machine", "lower the heat on the stove"):
            h = unified.retrieve_cards(act_q, ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], top_k=1)
            self.assertTrue(h and "press" in h[0].action_verbs, f"expected actuation card for {act_q!r}")

        # Pure placement onto stove must NOT retrieve control-actuation card; non-control "stop" must NOT match press.
        h_pan = unified.retrieve_cards("place the pan on the stove", ["GLOBAL", "EMBODIMENT:tabletop"], top_k=1)
        self.assertTrue(h_pan and "press" not in h_pan[0].action_verbs)
        v_stop, _, _ = extract_semantic_tokens("stop the robot near the shelf")
        self.assertNotIn("press", v_stop)

        ov_push, ids_push = unified.render_context("push the block to the goal", ["GLOBAL", "EMBODIMENT:tabletop"], top_k=1, compact_only=True)
        self.assertEqual(len(ids_push), 1)
        self.assertIn("push", unified.by_id()[ids_push[0]].action_verbs)

        ov_wipe, ids_wipe = unified.render_context("wipe the spill off the counter", ["GLOBAL", "EMBODIMENT:mobile"], top_k=1, compact_only=True)
        self.assertEqual(len(ids_wipe), 1)
        self.assertIn("wipe", unified.by_id()[ids_wipe[0]].action_verbs)

        # Dedicated handover card must not hijack ordinary bimanual pick-and-place,
        # while explicit handover/pass-to-other-arm requests still retrieve it.
        bim_scopes = ["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"]
        h_bim_pnp = unified.retrieve_cards("move the bottle to the pad", bim_scopes, top_k=1)
        self.assertEqual(len(h_bim_pnp), 1)
        self.assertNotEqual(h_bim_pnp[0].action_verbs[0], "handover")
        h_bim_basket = unified.retrieve_cards("place the can basket", bim_scopes, top_k=1)
        self.assertEqual(len(h_bim_basket), 1)
        self.assertIn("container", h_bim_basket[0].object_roles)
        h_bim_ho = unified.retrieve_cards("handover the block from one hand to the other", bim_scopes, top_k=1)
        self.assertEqual(len(h_bim_ho), 1)
        self.assertEqual(h_bim_ho[0].action_verbs[0], "handover")
        # False-positive handover regression guards (nouns/single-arm phrasing must NOT trigger handover).
        for non_ho_q in (
            "Use the right hand only to move the block",
            "Move the hand towel to the pad",
            "Use the left arm to transfer the cube to the plate",
        ):
            v_non_ho, _, _ = extract_semantic_tokens(non_ho_q)
            self.assertNotIn("handover", v_non_ho, f"unexpected handover verb for {non_ho_q!r}")
            h_non_ho = unified.retrieve_cards(non_ho_q, bim_scopes, top_k=1)
            self.assertTrue(h_non_ho and h_non_ho[0].action_verbs[0] != "handover", f"handover hijacked {non_ho_q!r}")
        for pos_ho_q in (
            "hand the block to the other arm",
            "pass the cube to the left hand",
            "Pass the block to your other hand",
            "Hand the cube to your left gripper",
            "transfer the block from the left arm to the right arm",
        ):
            v_pos_ho, _, _ = extract_semantic_tokens(pos_ho_q)
            self.assertIn("handover", v_pos_ho, f"missed handover verb for {pos_ho_q!r}")
            h_pos_ho = unified.retrieve_cards(pos_ho_q, bim_scopes, top_k=1)
            self.assertTrue(h_pos_ho and h_pos_ho[0].action_verbs[0] == "handover", f"missed handover card for {pos_ho_q!r}")

        h_multi = unified.retrieve_cards("put the cupcake and donut on the tray", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], top_k=1)
        self.assertTrue(h_multi and "multi_object" in h_multi[0].operators)

        # Single-arm mobile robot must NOT receive bimanual handover card.
        self.assertEqual(
            unified.render_context("hand the cube to the other gripper", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], top_k=1, compact_only=True),
            ("", []),
        )

        # Humanoid scope cleanly receives Body(humanoid) prior.
        ov_hum, ids_hum = unified.render_context("pick up the apple and place it in the bowl", ["GLOBAL", "EMBODIMENT:humanoid"], top_k=1, compact_only=True)
        self.assertEqual(len(ids_hum), 1)
        self.assertIn("Body(humanoid):", ov_hum)

    def test_expanded_general_manipulation_verb_and_role_coverage(self):
        """Domain-agnostic English manipulation verbs/roles retrieve the right universal cards while preserving abstention & negation."""
        from steward_rsi.world_icl.schema import approx_tokens

        unified_path = BUNDLED_LIBRARY
        unified = WorkflowLibraryStore(unified_path, bootstrap_foundation=False).load()

        positive_cases = [
            (["GLOBAL", "EMBODIMENT:tabletop"], "Insert the gripper into a hole", "mate"),
            (["GLOBAL", "EMBODIMENT:tabletop"], "Plug the peg into the socket", "mate"),
            (["GLOBAL", "EMBODIMENT:tabletop"], "Lock the door by rotating the lock", "press"),
            (["GLOBAL", "EMBODIMENT:tabletop"], "Unlatch the gate", "press"),
            (["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "Boil water", "press"),
            (["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "Warm the soup", "press"),
            (["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "Gather and arrange the items", "multi_object"),
            (["GLOBAL", "EMBODIMENT:bimanual", "EMBODIMENT:tabletop"], "Rank the three blocks by color", "multi_object"),
            (["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "Clear the workspace", "multi_object"),
            (["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "Pack the tools into the box", "multi_object"),
            (["GLOBAL", "EMBODIMENT:tabletop"], "Close the lid", "close"),
            (["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"], "Wash the bowl in the sink", "inside"),
        ]
        for scopes, instr, expected_tag in positive_cases:
            ov, ids = unified.render_context(instr, scopes, top_k=1, compact_only=True)
            self.assertEqual(len(ids), 1, f"expected 1 card for {instr!r}, got {ids}")
            card = unified.by_id()[ids[0]]
            self.assertTrue(
                expected_tag in card.action_verbs or expected_tag in card.operators,
                f"expected {expected_tag!r} in verbs={card.action_verbs} ops={card.operators} for {instr!r}",
            )
            self.assertLessEqual(approx_tokens(ov), 280, f"compact overlay exceeded 280 tokens for {instr!r}")

        # Noun uses of context-dependent verbs must still abstain on observation-only & negated instructions.
        for scopes, neg_q in (
            (["GLOBAL", "EMBODIMENT:tabletop"], "Inspect the lock"),
            (["GLOBAL", "EMBODIMENT:tabletop"], "Check the switch"),
            (["GLOBAL", "EMBODIMENT:tabletop"], "Look at the cover"),
            (["GLOBAL", "EMBODIMENT:tabletop"], "Do not lock the door"),
            (["GLOBAL", "EMBODIMENT:mobile"], "Avoid boiling water"),
        ):
            self.assertEqual(
                unified.render_context(neg_q, scopes, top_k=1, compact_only=True),
                ("", []),
                f"expected abstention for {neg_q!r}",
            )


class WorldIclRehearsalTest(unittest.TestCase):
    def _write_scored_round(self, round_dir: Path) -> None:
        (round_dir / "score").mkdir(parents=True, exist_ok=True)
        episodes = [
            {"episode": "ep00-fail0", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 0, "renderer": "native", "valid": True, "success": False, "official_comparable": True},
            {"episode": "ep01-fail1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": False, "official_comparable": True},
            {"episode": "ep02-pass", "benchmark": "metaworld", "task": "reach-v3", "seed": 2, "renderer": "native", "valid": True, "success": True, "official_comparable": True},
            {"episode": "ep03-holdout", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 10, "renderer": "native", "valid": True, "success": False, "official_comparable": True},
        ]
        for ep in episodes:
            ep_dir = round_dir / ep["episode"]
            ep_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / "eval.json").write_text(json.dumps({
                "success": ep["success"], "instruction": "pick the cube and place it on the plate",
                "message": "gripper empty after grasp" if not ep["success"] else "done",
            }), encoding="utf-8")
        (round_dir / "score" / "score.json").write_text(json.dumps({"episodes": episodes}), encoding="utf-8")

    def test_diagnosis_excludes_holdout_and_rehearsal_commits_or_rolls_back(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rdir = root / "r0"
            self._write_scored_round(rdir)
            diag = analyze_round(rdir, exclude_seeds={10})
            self.assertEqual([e.seed for e in diag.failing_episodes], [0, 1])

            cfg = parse(_minimal_cfg_dict(root, enabled=True, stage="b", activation="always"), root / "rsi.toml")
            pb_path = root / "pb.json"
            lib_path = root / "lib.json"

            # Anchor regression must roll back without advancing version.
            def regress_exec(_cfg_sub, _pb, _try_dir):
                return [
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 0, "renderer": "native", "valid": True, "success": True, "official_comparable": True},
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": True, "official_comparable": True},
                    {"benchmark": "metaworld", "task": "reach-v3", "seed": 2, "renderer": "native", "valid": True, "success": False, "official_comparable": True},
                ]

            rep_reg = run_world_rehearsal(
                cfg, rdir, root / "reh_reg", playbook_path=pb_path, library_path=lib_path,
                stage="b", max_tries=1, executor=regress_exec,
            )
            self.assertFalse(rep_reg.committed_any)
            self.assertEqual(rep_reg.final_version, rep_reg.initial_version)

            # >=2 flips with zero anchor regression commits atomically.
            def pass_exec(_cfg_sub, _pb, _try_dir):
                return [
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 0, "renderer": "native", "valid": True, "success": True, "official_comparable": True},
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": True, "official_comparable": True},
                    {"benchmark": "metaworld", "task": "reach-v3", "seed": 2, "renderer": "native", "valid": True, "success": True, "official_comparable": True},
                ]

            rep_ok = run_world_rehearsal(
                cfg, rdir, root / "reh_ok", playbook_path=pb_path, library_path=lib_path,
                stage="b", max_tries=1, executor=pass_exec,
            )
            self.assertTrue(rep_ok.committed_any)
            self.assertGreater(rep_ok.final_version, rep_ok.initial_version)
            self.assertEqual(rep_ok.excluded_holdout_seeds, sorted(cfg.gate.holdout_seeds))
            self.assertTrue((root / "reh_ok" / "wicl_rehearsal_report.json").is_file())
            rep_json = json.loads((root / "reh_ok" / "wicl_rehearsal_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_json["method"], "wicl")
            self.assertEqual(rep_json["finalVersionTag"], f"wicl-v{rep_ok.final_version}")

    def test_holdout_metadata_mismatch_and_invalid_score_rows_rejected(self):
        from steward_rsi.config import ConfigError

        # 1. Holdout seed 99 with broken episode.json is skipped BEFORE reading metadata,
        #    while dev seed 1 whose episode.json claims seed 99 (holdout mismatch) raises ConfigError.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rdir = root / "r_mismatch"
            (rdir / "score").mkdir(parents=True, exist_ok=True)
            episodes = [
                {"run": "ep1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
                {"run": "ep2", "benchmark": "metaworld", "task": "reach-v3", "seed": 2, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
                {"run": "ep99", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 99, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
            ]
            (rdir / "score" / "score.json").write_text(json.dumps({"episodes": episodes}), encoding="utf-8")
            (rdir / "ep99").mkdir()
            (rdir / "ep99" / "episode.json").write_text("{broken json", encoding="utf-8")
            # Holdout ep99 is never read when ep1 has matching metadata
            (rdir / "ep1").mkdir()
            (rdir / "ep1" / "episode.json").write_text(json.dumps({"seed": 1, "task": "pick-place-v3"}), encoding="utf-8")
            diag_ok = analyze_round(rdir, exclude_seeds={99})
            self.assertEqual(diag_ok.excluded_holdout, 1)
            self.assertEqual([e.seed for e in diag_ok.episodes], [1, 2])

            # Mismatched seed in ep1/episode.json must raise ConfigError
            (rdir / "ep1" / "episode.json").write_text(json.dumps({"seed": 99, "task": "pick-place-v3"}), encoding="utf-8")
            with self.assertRaises(ConfigError):
                analyze_round(rdir, exclude_seeds={99})

            # Mismatched task in ep1/episode.json must raise ConfigError
            (rdir / "ep1" / "episode.json").write_text(json.dumps({"seed": 1, "task": "other-task"}), encoding="utf-8")
            with self.assertRaises(ConfigError):
                analyze_round(rdir, exclude_seeds={99})

        # 1b. Duplicate run identity across holdout & dev rows (WITHOUT episode.json, WITH populated traces/receipts)
        #     MUST raise ConfigError in BOTH input orderings before reading any episode evidence!
        for ordering in (
            [
                {"run": "ep1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 99, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
                {"run": "ep1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
            ],
            [
                {"run": "ep1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
                {"run": "ep1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 99, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
            ],
        ):
            with tempfile.TemporaryDirectory() as td:
                rdir = Path(td) / "r_dup_holdout"
                (rdir / "score").mkdir(parents=True, exist_ok=True)
                (rdir / "score" / "score.json").write_text(json.dumps({"episodes": ordering}), encoding="utf-8")
                ep_dir = rdir / "ep1"
                (ep_dir / "receipts").mkdir(parents=True, exist_ok=True)
                (ep_dir / "trace.jsonl").write_text(
                    json.dumps({"cited_ids": ["G-99"], "assistant_message": {"role": "assistant", "content": "[G-99]"}}) + "\n",
                    encoding="utf-8",
                )
                (ep_dir / "receipts" / "r1.json").write_text(json.dumps({"skill": "pick", "state": "failed"}), encoding="utf-8")
                with self.assertRaises(ConfigError):
                    analyze_round(rdir, exclude_seeds={99}, valid_playbook_ids={"G-99"})

        # 2. Malformed score rows (missing/non-bool valid, bad seed, bad outcome, bad officialComparable, traversal, duplicates)
        base_row = {"run": "ep1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": False, "officialComparable": True}
        bad_cases = [
            [{k: v for k, v in base_row.items() if k != "valid"}],
            [{**base_row, "valid": "true"}],
            [{**base_row, "seed": None}],
            [{**base_row, "seed": True}],
            [{**base_row, "seed": "not-an-int"}],
            [{**base_row, "success": "false"}],
            [{**base_row, "officialComparable": "yes"}],
            [{**base_row, "run": "../escape"}],
            [base_row, {**base_row, "seed": 2}],  # duplicate run dir name
        ]
        for bad_eps in bad_cases:
            with tempfile.TemporaryDirectory() as td:
                rdir = Path(td) / "r_bad"
                (rdir / "score").mkdir(parents=True, exist_ok=True)
                (rdir / "score" / "score.json").write_text(json.dumps({"episodes": bad_eps}), encoding="utf-8")
                with self.assertRaises(ConfigError, msg=f"expected ConfigError for {bad_eps!r}"):
                    analyze_round(rdir, exclude_seeds={99})

        # 3. Trace attribution scopes citations to world_icl_ids supplied to that episode.
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "r_trace"
            (rdir / "score").mkdir(parents=True, exist_ok=True)
            (rdir / "score" / "score.json").write_text(json.dumps({"episodes": [base_row]}), encoding="utf-8")
            (rdir / "ep1").mkdir()
            (rdir / "ep1" / "trace.jsonl").write_text(
                json.dumps({"world_icl_ids": ["G-10"], "assistant_message": {"role": "assistant", "content": "[G-10] [G-11]"}}) + "\n",
                encoding="utf-8",
            )
            diag_t = analyze_round(rdir, exclude_seeds={99}, valid_playbook_ids={"G-10", "G-11"})
            self.assertEqual(diag_t.episodes[0].cited_ids, ["G-10"])

    def test_skips_learning_without_passing_controls_and_enforces_mandatory_anchors(self):
        from unittest import mock
        from steward_rsi.world_icl import rehearse as reh_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rdir = root / "r_no_pass"
            (rdir / "score").mkdir(parents=True, exist_ok=True)
            # Only failing dev episodes + passing holdout seed 10 -> 0 passing dev controls!
            episodes = [
                {"run": "ep0", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 0, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
                {"run": "ep1", "benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": False, "officialComparable": True},
                {"run": "ep10", "benchmark": "metaworld", "task": "reach-v3", "seed": 10, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
            ]
            (rdir / "score" / "score.json").write_text(json.dumps({"episodes": episodes}), encoding="utf-8")
            raw_no_pass = _minimal_cfg_dict(root, enabled=True, stage="b", activation="always")
            raw_no_pass["gate"] = {"holdout_seeds": [10]}
            cfg = parse(raw_no_pass, root / "rsi.toml")
            called = []
            rep = run_world_rehearsal(
                cfg, rdir, root / "reh_skip", playbook_path=root / "pb.json", library_path=root / "lib.json",
                stage="b", max_tries=1, executor=lambda *a: (called.append(True) or []),
            )
            self.assertFalse(rep.committed_any)
            self.assertEqual(rep.tries, [])
            self.assertEqual(called, [])

            # Configured mandatory_anchor_benchmarks not covered by passing controls must block GLOBAL commit
            rdir2 = root / "r_mand"
            self._write_scored_round(rdir2)
            raw_cfg = _minimal_cfg_dict(root, enabled=True, stage="b", activation="always")
            raw_cfg["gate"] = {"holdout_seeds": [10]}
            raw_cfg["world_icl"]["mandatory_anchor_benchmarks"] = ["other_anchor_bench"]
            cfg_m = parse(raw_cfg, root / "rsi_mand.toml")

            global_entry = PlaybookEntry(
                id="G-99", scope="GLOBAL", kind="rule",
                when="Grasp check fails after lift",
                do="Re-observe target pose before lowering gripper.",
                check="Confirm live holding after lift.",
            )
            global_batch = reh_mod.ProposalBatch(accepted=[global_entry], rejected=[], source="test", edit_budget=1)

            def pass_exec(_cfg_sub, _pb, _try_dir):
                return [
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 0, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
                    {"benchmark": "metaworld", "task": "reach-v3", "seed": 2, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
                ]

            with mock.patch.object(reh_mod, "propose_revisions", return_value=global_batch):
                rep_m = run_world_rehearsal(
                    cfg_m, rdir2, root / "reh_mand", playbook_path=root / "pb_m.json", library_path=root / "lib_m.json",
                    stage="b", max_tries=1, executor=pass_exec,
                )
            self.assertFalse(rep_m.committed_any)
            self.assertIn("other_anchor_bench", rep_m.tries[0].reason)

    def test_stage_b_atomic_publication_rollback_and_readonly_profile_protection(self):
        from unittest import mock
        from steward_rsi.world_icl import rehearse as reh_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rdir = root / "r0"
            self._write_scored_round(rdir)

            # 1. Seed library inside a bundled profiles/ dir outside output_dir must NEVER be overwritten in place.
            prof_dir = root / "profiles"
            prof_dir.mkdir(parents=True, exist_ok=True)
            seed_lib = prof_dir / "seed_library.json"
            WorkflowLibraryStore(seed_lib, bootstrap_foundation=True).load()
            seed_before = seed_lib.read_text(encoding="utf-8")

            raw_cfg = _minimal_cfg_dict(root, enabled=True, stage="b", activation="always")
            raw_cfg["world_icl"]["library_path"] = str(seed_lib)
            cfg = parse(raw_cfg, root / "rsi.toml")

            def pass_exec(_cfg_sub, _pb, _try_dir):
                return [
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 0, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
                    {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 1, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
                    {"benchmark": "metaworld", "task": "reach-v3", "seed": 2, "renderer": "native", "valid": True, "success": True, "officialComparable": True},
                ]

            rep_ok = run_world_rehearsal(
                cfg, rdir, root / "reh_prof", stage="b", max_tries=1, executor=pass_exec,
            )
            self.assertTrue(rep_ok.committed_any)
            self.assertEqual(seed_lib.read_text(encoding="utf-8"), seed_before)
            pub_lib = Path(rep_ok.library_path)
            self.assertTrue(pub_lib.resolve().is_relative_to(cfg.output_dir.resolve()))
            self.assertNotEqual(pub_lib.resolve(), seed_lib.resolve())
            manifest = json.loads((cfg.output_dir / "wicl" / "wicl_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("publication", manifest)
            self.assertEqual(manifest["publication"]["playbookVersion"], rep_ok.final_version)
            self.assertEqual(manifest["publication"]["libraryVersion"], rep_ok.final_library_version)

            # 2. Simulated I/O failure mid-publication rolls back manifest, playbook, and library cleanly.
            pb_path = Path(rep_ok.playbook_path)
            pb_before = pb_path.read_text(encoding="utf-8")
            lib_before = pub_lib.read_text(encoding="utf-8")
            man_path = cfg.output_dir / "wicl" / "wicl_manifest.json"
            man_before = man_path.read_text(encoding="utf-8")

            real_write = reh_mod._atomic_write_text

            def failing_write(target: Path, text: str) -> None:
                if target.resolve() == pub_lib.resolve():
                    raise OSError("simulated mid-publication disk failure")
                real_write(target, text)

            with mock.patch.object(reh_mod, "_atomic_write_text", side_effect=failing_write):
                with self.assertRaises(OSError):
                    run_world_rehearsal(
                        cfg, rdir, root / "reh_fail", stage="b", max_tries=1, executor=pass_exec,
                    )

            self.assertEqual(pb_path.read_text(encoding="utf-8"), pb_before)
            self.assertEqual(pub_lib.read_text(encoding="utf-8"), lib_before)
            self.assertEqual(man_path.read_text(encoding="utf-8"), man_before)

            # 3. Coherent reader verification on protected seed profile: load_published_wicl_pair(cfg)
            #    resolves BOTH revised playbook AND revised library while seed_lib stays untouched!
            from steward_rsi.world_icl.store import load_published_wicl_pair

            loaded_pb, loaded_lib = load_published_wicl_pair(cfg, include_library=True)
            self.assertEqual(loaded_pb.version, rep_ok.final_version)
            self.assertIsNotNone(loaded_lib)
            self.assertEqual(loaded_lib.version, rep_ok.final_library_version)
            self.assertEqual(seed_lib.read_text(encoding="utf-8"), seed_before)

            # 4. Deterministic reader-interleaving test: invoke BOTH load_published_wicl_pair AND direct
            #    PlaybookStore/WorkflowLibraryStore loaders after EVERY SINGLE file write during publication.
            #    Every single intermediate observation MUST be (1, 1) or (2, 2) — NEVER (2, 1) or (1, 2)!
            rdir_i = root / "r_interleave"
            self._write_scored_round(rdir_i)
            wicl_dir = root / "interleave_out" / "wicl"
            pb_i = wicl_dir / "wicl_playbook.json"
            lib_i = wicl_dir / "wicl_library.json"
            raw_i = _minimal_cfg_dict(root, enabled=True, stage="b", activation="always", bootstrap_foundation=True)
            raw_i["paths"]["output_dir"] = str(root / "interleave_out")
            raw_i["gate"] = {"holdout_seeds": [10]}
            cfg_i = parse(raw_i, root / "rsi_i.toml")
            # Bootstrap v1 pair on disk
            pb0, lib0 = load_published_wicl_pair(cfg_i, include_library=True)
            self.assertEqual((pb0.version, lib0.version), (1, 1))

            observed_pair_loader: list[tuple[int, int]] = []
            observed_direct_stores: list[tuple[int, int]] = []

            def _sample_readers() -> None:
                p_cur, l_cur = load_published_wicl_pair(cfg_i, include_library=True)
                observed_pair_loader.append((p_cur.version, l_cur.version))
                dp = PlaybookStore(pb_i, bootstrap_foundation=False).load()
                dl = WorkflowLibraryStore(lib_i, bootstrap_foundation=False).load()
                observed_direct_stores.append((dp.version, dl.version))

            real_atomic = reh_mod._atomic_write_text
            real_manifest = reh_mod.update_wicl_manifest_sections

            def _spied_atomic(target: Path, text: str) -> None:
                real_atomic(target, text)
                _sample_readers()

            def _spied_manifest(*a, **kw):
                res = real_manifest(*a, **kw)
                _sample_readers()
                return res

            with (
                mock.patch.object(reh_mod, "_atomic_write_text", side_effect=_spied_atomic),
                mock.patch.object(reh_mod, "update_wicl_manifest_sections", side_effect=_spied_manifest),
            ):
                rep_i = run_world_rehearsal(
                    cfg_i, rdir_i, root / "reh_i", stage="b", max_tries=1, executor=pass_exec,
                )
            self.assertTrue(rep_i.committed_any)
            self.assertGreaterEqual(len(observed_pair_loader), 5)
            for obs_name, obs_list in (
                ("load_published_wicl_pair", observed_pair_loader),
                ("direct_stores", observed_direct_stores),
            ):
                self.assertTrue(
                    all(pair in ((1, 1), (2, 2)) for pair in obs_list),
                    f"{obs_name} observed mixed revision pair: {obs_list}",
                )
                self.assertIn((1, 1), obs_list, f"{obs_name} never observed pre-switch (1, 1)")
                self.assertEqual(obs_list[-1], (2, 2), f"{obs_name} did not land on (2, 2)")
                # Monotonic single transition: once (2, 2) appears, never reverts to (1, 1)
                first_v2 = obs_list.index((2, 2))
                self.assertTrue(all(pair == (2, 2) for pair in obs_list[first_v2:]))

            # 5. Counterexample A (seqlock): reader paused between PlaybookStore.load() and
            #    WorkflowLibraryStore.load() during a real first _publish_atomic_revision() on bare v1 files
            #    (no pre-existing wicl_manifest.json) MUST return coherent (2, 2) — NEVER (1, 2)!
            bare_a = root / "bare_a"
            bare_a.mkdir(parents=True, exist_ok=True)
            pb_a = bare_a / "wicl_playbook.json"
            lib_a = bare_a / "wicl_library.json"
            pb_v1_a = build_foundation_playbook()
            lib_v1_a = build_foundation_library()
            pb_a.write_text(json.dumps(pb_v1_a.to_dict(), indent=2) + "\n", encoding="utf-8")
            lib_a.write_text(json.dumps(lib_v1_a.to_dict(), indent=2) + "\n", encoding="utf-8")
            raw_a = _minimal_cfg_dict(root, enabled=True, stage="b", activation="always")
            raw_a["world_icl"]["playbook_path"] = str(pb_a)
            raw_a["world_icl"]["library_path"] = str(lib_a)
            cfg_a = parse(raw_a, root / "rsi_a.toml")

            pb_store_a = PlaybookStore(pb_a, bootstrap_foundation=False)
            lib_store_a = WorkflowLibraryStore(lib_a, bootstrap_foundation=False)
            real_pb_load = PlaybookStore.load
            triggered_publish = {"done": False}

            def _paused_pb_load(self_store):
                res = real_pb_load(self_store)
                if not triggered_publish["done"] and self_store.path.resolve() == pb_a.resolve():
                    triggered_publish["done"] = True
                    # Real concurrent first publication runs RIGHT between PlaybookStore.load() and WorkflowLibraryStore.load()!
                    reh_mod._publish_atomic_revision(
                        store=pb_store_a,
                        base_playbook=pb_v1_a,
                        cand_playbook=pb_v1_a.clone(),
                        playbook_summary={"event": "concurrent_first_pub"},
                        lib_store=lib_store_a,
                        base_library=lib_v1_a,
                        cand_library=lib_v1_a.clone(),
                        library_summary={"event": "concurrent_first_pub"},
                        strict_lint=False,
                        global_token_budget=cfg_a.world_icl.global_token_budget,
                        scoped_token_budget=cfg_a.world_icl.scoped_token_budget,
                    )
                return res

            with mock.patch.object(PlaybookStore, "load", _paused_pb_load):
                pair_pb, pair_lib = load_published_wicl_pair(cfg_a, include_library=True)
            self.assertTrue(triggered_publish["done"])
            self.assertEqual((pair_pb.version, pair_lib.version), (2, 2))

            # 6. Counterexample B (no pre-existing manifest): instrument EVERY Path.replace() during
            #    real _publish_atomic_revision() starting from bare v1 JSON files -> every intermediate
            #    observation by BOTH pair loader AND direct stores is strictly (1, 1) or (2, 2), NEVER (2, 1)!
            bare_b = root / "bare_b"
            bare_b.mkdir(parents=True, exist_ok=True)
            pb_b = bare_b / "wicl_playbook.json"
            lib_b = bare_b / "wicl_library.json"
            pb_v1_b = build_foundation_playbook()
            lib_v1_b = build_foundation_library()
            pb_b.write_text(json.dumps(pb_v1_b.to_dict(), indent=2) + "\n", encoding="utf-8")
            lib_b.write_text(json.dumps(lib_v1_b.to_dict(), indent=2) + "\n", encoding="utf-8")
            raw_b = _minimal_cfg_dict(root, enabled=True, stage="b", activation="always")
            raw_b["world_icl"]["playbook_path"] = str(pb_b)
            raw_b["world_icl"]["library_path"] = str(lib_b)
            cfg_b = parse(raw_b, root / "rsi_b.toml")

            obs_b_pair: list[tuple[int, int]] = []
            obs_b_direct: list[tuple[int, int]] = []
            real_path_replace = Path.replace
            sampling_b = {"active": False}

            def _spied_replace(self_p: Path, target: Path):
                ret = real_path_replace(self_p, target)
                if not sampling_b["active"] and Path(target).resolve().is_relative_to(bare_b.resolve()):
                    sampling_b["active"] = True
                    try:
                        p_p, l_p = load_published_wicl_pair(cfg_b, include_library=True)
                        obs_b_pair.append((p_p.version, l_p.version))
                        dp = PlaybookStore(pb_b, bootstrap_foundation=False).load()
                        dl = WorkflowLibraryStore(lib_b, bootstrap_foundation=False).load()
                        obs_b_direct.append((dp.version, dl.version))
                    finally:
                        sampling_b["active"] = False
                return ret

            with mock.patch.object(Path, "replace", _spied_replace):
                reh_mod._publish_atomic_revision(
                    store=PlaybookStore(pb_b, bootstrap_foundation=False),
                    base_playbook=pb_v1_b,
                    cand_playbook=pb_v1_b.clone(),
                    playbook_summary={"event": "bare_first_pub"},
                    lib_store=WorkflowLibraryStore(lib_b, bootstrap_foundation=False),
                    base_library=lib_v1_b,
                    cand_library=lib_v1_b.clone(),
                    library_summary={"event": "bare_first_pub"},
                    strict_lint=False,
                    global_token_budget=cfg_b.world_icl.global_token_budget,
                    scoped_token_budget=cfg_b.world_icl.scoped_token_budget,
                )
            self.assertGreaterEqual(len(obs_b_pair), 7)
            for tag, seq in (("bare_pair", obs_b_pair), ("bare_direct", obs_b_direct)):
                self.assertTrue(all(x in ((1, 1), (2, 2)) for x in seq), f"{tag} observed mixed pair: {seq}")
                self.assertIn((1, 1), seq)
                self.assertEqual(seq[-1], (2, 2))
                first2 = seq.index((2, 2))
                self.assertTrue(all(x == (2, 2) for x in seq[first2:]))

            # 7. Counterexample C (separate directories): after publication, BOTH load_published_wicl_pair()
            #    AND direct PlaybookStore.load() / WorkflowLibraryStore.load() observe (2, 2)!
            sep_pb_dir = root / "sep_pb"
            sep_lib_dir = root / "sep_lib"
            sep_pb = sep_pb_dir / "wicl_playbook.json"
            sep_lib = sep_lib_dir / "wicl_library.json"
            sep_pb_store = PlaybookStore(sep_pb, bootstrap_foundation=True)
            sep_lib_store = WorkflowLibraryStore(sep_lib, bootstrap_foundation=True)
            sep_pb_v1 = sep_pb_store.load()
            sep_lib_v1 = sep_lib_store.load()
            raw_c = _minimal_cfg_dict(root, enabled=True, stage="b", activation="always")
            raw_c["world_icl"]["playbook_path"] = str(sep_pb)
            raw_c["world_icl"]["library_path"] = str(sep_lib)
            cfg_c = parse(raw_c, root / "rsi_c.toml")

            reh_mod._publish_atomic_revision(
                store=sep_pb_store,
                base_playbook=sep_pb_v1,
                cand_playbook=sep_pb_v1.clone(),
                playbook_summary={"event": "sep_dir_pub"},
                lib_store=sep_lib_store,
                base_library=sep_lib_v1,
                cand_library=sep_lib_v1.clone(),
                library_summary={"event": "sep_dir_pub"},
                strict_lint=False,
                global_token_budget=cfg_c.world_icl.global_token_budget,
                scoped_token_budget=cfg_c.world_icl.scoped_token_budget,
            )
            c_pair_pb, c_pair_lib = load_published_wicl_pair(cfg_c, include_library=True)
            self.assertEqual((c_pair_pb.version, c_pair_lib.version), (2, 2))
            self.assertEqual(
                (PlaybookStore(sep_pb, bootstrap_foundation=False).load().version,
                 WorkflowLibraryStore(sep_lib, bootstrap_foundation=False).load().version),
                (2, 2),
            )

    def test_bench_runner_guidance_eligibility_parity_and_clean_instruction(self):
        from steward_rsi.bench_runner import BenchmarkEpisodePlan, _episode_instruction, build_world_icl_guidance_payload

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = parse(_minimal_cfg_dict(root, enabled=True, stage="b", activation="always"), root / "rsi.toml")
            unified_path = BUNDLED_LIBRARY
            unified = WorkflowLibraryStore(unified_path, bootstrap_foundation=False).load()

            # 1. Explicit STEWARD_RSI_INSTRUCTION must NOT have task ID appended.
            plan = BenchmarkEpisodePlan(
                index=0, slot=0, device="0", benchmark="metaworld", task="turn_on_microwave_v3",
                seed=0, renderer="native", dir=root / "ep0", port=8000,
                env_set={"STEWARD_RSI_INSTRUCTION": "Inspect the container"},
                command="true",
            )
            self.assertEqual(_episode_instruction(plan), "Inspect the container")

            # 2. Runtime guidance payload matches prompt render_context eligibility gating.
            abstain_cases = [
                ("Inspect the container", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"]),
                ("Never press the button", ["GLOBAL", "EMBODIMENT:tabletop"]),
                ("hand the cube to the other gripper", ["GLOBAL", "EMBODIMENT:mobile", "EMBODIMENT:tabletop"]),
            ]
            for instr, scopes in abstain_cases:
                ov, ids = unified.render_context(
                    instr, scopes, top_k=cfg.world_icl.library_top_k,
                    compact_only=cfg.world_icl.compact_card_only,
                    min_match_score=cfg.world_icl.library_min_match_score,
                )
                self.assertEqual((ov, ids), ("", []))
                payload = build_world_icl_guidance_payload(cfg, scopes, None, unified, instruction=instr)
                self.assertEqual(payload["cards"], [], f"runtime guidance leaked card on {instr!r}")
                self.assertIsNone(payload["topCardId"])
                self.assertEqual(payload["active_params"], {})

            # Eligible manipulation instruction gets the exact same top card in both prompt and runtime guidance.
            elig_instr = "pick up the apple and place it in the bowl"
            elig_scopes = ["GLOBAL", "EMBODIMENT:tabletop"]
            _, prompt_ids = unified.render_context(
                elig_instr, elig_scopes, top_k=cfg.world_icl.library_top_k,
                compact_only=cfg.world_icl.compact_card_only,
                min_match_score=cfg.world_icl.library_min_match_score,
            )
            payload_ok = build_world_icl_guidance_payload(cfg, elig_scopes, None, unified, instruction=elig_instr)
            self.assertEqual([c["card_id"] for c in payload_ok["cards"]], prompt_ids)
            self.assertEqual(payload_ok["topCardId"], prompt_ids[0])


class WorldIclS1ExtractorTest(unittest.TestCase):
    def test_s1_replay_and_bddl_extract_with_fail_closed_quarantine(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Passing Dev episode (seed 0) vs holdout episode (seed 10) vs unknown seed (must quarantine).
            for name, ep_meta in (
                ("ep_ok_s0", {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 0}),
                ("ep_holdout_s10", {"benchmark": "metaworld", "task": "pick-place-v3", "seed": 10}),
                ("ep_unknown", {"benchmark": "metaworld", "task": "pick-place-v3"}),
            ):
                d = root / "runs" / name
                d.mkdir(parents=True, exist_ok=True)
                (d / "episode.json").write_text(json.dumps(ep_meta), encoding="utf-8")
                (d / "eval.json").write_text(json.dumps({
                    "success": True, "instruction": "pick the bowl and place it on the plate",
                }), encoding="utf-8")
            cards, rejected = extract_s1_cards([root / "runs"], exclude_seeds={10})
            self.assertGreaterEqual(len(cards), 1)
            self.assertEqual(sum(1 for r in rejected if r.get("quarantined")), 2)

            # General BDDL extraction: valid train file vs quarantined test/val split file, plus custom embodiment.
            bddl_dir = root / "bddl"
            bddl_dir.mkdir(parents=True, exist_ok=True)
            sample_bddl = """(define (problem tabletop_task)
              (:language open the top drawer and put the bowl inside it)
              (:fixtures wooden_cabinet - wooden_cabinet)
              (:objects black_bowl_1 - black_bowl)
              (:init (Close wooden_cabinet_top_region))
              (:goal (And (In black_bowl_1 wooden_cabinet_top_region)))
            )\n"""
            (bddl_dir / "train").mkdir(parents=True, exist_ok=True)
            (bddl_dir / "val").mkdir(parents=True, exist_ok=True)
            (bddl_dir / "train" / "open_place.bddl").write_text(sample_bddl, encoding="utf-8")
            (bddl_dir / "val" / "open_place.bddl").write_text(sample_bddl, encoding="utf-8")
            bddl_cards, bddl_rej = extract_bddl_s1_cards([bddl_dir], track="b", embodiment_tags=["mobile", "tabletop"])
            self.assertEqual(len(bddl_cards), 1)
            self.assertEqual(bddl_cards[0].embodiment_tags, ["mobile", "tabletop"])
            self.assertTrue({"open_enclosure", "inside", "vertical_rank"} <= set(bddl_cards[0].operators))
            self.assertTrue(any(r.get("quarantined") for r in bddl_rej))
            self.assertFalse(any("Dark matte" in l for l in bddl_cards[0].lessons))

            # Structure-driven stack and :init elevated-support detection work for arbitrary object names.
            elev_bddl = """(define (problem general_elevated)
              (:language pick up the sensor and place it on the cube)
              (:fixtures workbench - table)
              (:objects sensor_1 - sensor pedestal_1 - pedestal cube_1 - cube)
              (:init (On sensor_1 pedestal_1) (On cube_1 workbench))
              (:goal (And (On sensor_1 cube_1)))
            )\n"""
            spec = parse_bddl_text(elev_bddl)
            self.assertTrue(spec.has_elevated_support)
            self.assertIn("stack", spec.operators)
            self.assertIn("graspable", spec.roles)

    def test_push_vs_press_drawer_guard_and_intent_scoped_rehearsal(self):
        # 1. Push object separates cleanly from press actuator; drawer interior avoids cabinet-top cards.
        v_push, _, ops_push = extract_semantic_tokens("push the plate to the front of the stove")
        self.assertIn("push", v_push)
        self.assertNotIn("press", v_push)
        self.assertNotIn("turn_on", ops_push)
        v_btn, _, _ = extract_semantic_tokens("push the red button")
        self.assertIn("press", v_btn)
        self.assertNotIn("push", v_btn)

        press_card = WorkflowCard(
            card_id="mem-aaaa11112222",
            action_verbs=["press"],
            object_roles=["control_actuator"],
            operators=["turn_on"],
            embodiment_tags=["tabletop"],
            stages=[WorkflowStage("Actuate switch", "empty_gripper", "press", "Activated")],
            params=default_relative_params(),
            status="active",
        )
        cab_top = WorkflowCard(
            card_id="mem-bbbb11112222",
            action_verbs=["pick", "place"],
            object_roles=["graspable", "support_surface"],
            operators=["cabinet", "on_top_of"],
            embodiment_tags=["tabletop"],
            stages=[WorkflowStage("Place on cabinet", "closer_free_arm", "place", "On top")],
            params=default_relative_params(),
            status="active",
        )
        guard_lib = WorkflowLibrary(cards=[press_card, cab_top])
        self.assertEqual(guard_lib.retrieve_cards("push the plate to the front of the stove", ["GLOBAL"]), [])
        self.assertEqual(guard_lib.retrieve_cards("put the bowl in the top drawer and close it", ["GLOBAL"]), [])

        # 2. Track A intent_terms isolate retrieval & revisions without affecting Track B digests.
        stages = [WorkflowStage("Pick target", "closer_free_arm", "pick", "Holding")]
        id_b = make_card_id(["pick", "place"], ["graspable"], stages, operators=["on_top_of"])
        intent_a1 = extract_intent_terms("pick up the bowl on the cookie box and place it on the plate")
        intent_a2 = extract_intent_terms("pick up the bowl next to the ramekin and place it on the plate")
        self.assertTrue({"cookie", "box", "plate"} <= set(intent_a1))
        id_a1 = make_card_id(["pick", "place"], ["graspable"], stages, operators=["on_top_of"], intent_terms=intent_a1)
        id_a2 = make_card_id(["pick", "place"], ["graspable"], stages, operators=["on_top_of"], intent_terms=intent_a2)
        self.assertEqual(len({id_b, id_a1, id_a2}), 3)

        c1 = WorkflowCard(
            card_id=id_a1, action_verbs=["pick", "place"], object_roles=["graspable", "support_surface"],
            operators=["on_top_of"], embodiment_tags=["tabletop"], stages=stages,
            params=default_relative_params(), intent_terms=intent_a1, status="active", source="s1_replay",
        )
        c2 = WorkflowCard(
            card_id=id_a2, action_verbs=["pick", "place"], object_roles=["graspable", "support_surface"],
            operators=["on_top_of"], embodiment_tags=["tabletop"], stages=stages,
            params=default_relative_params(), intent_terms=intent_a2, status="active", source="s1_replay",
        )
        self.assertEqual(lint_workflow_card(c1), [])
        lib_a = WorkflowLibrary(cards=[c1, c2])
        hits = lib_a.retrieve_cards("pick up the bowl on the cookie box and place it on the plate", ["GLOBAL"], top_k=1)
        self.assertEqual([c.card_id for c in hits], [id_a1])

        # 3. Trace-mined diagnostic mode classifies pick+place ok -> wrong_peer_picked and revises only c1.
        ep = EpisodeDiagnosis(
            run="ep00", benchmark="tabletop", task="t0", seed=0, renderer="native",
            valid=True, success=False, steps=10, horizon_steps=40, stage="place",
            turns=4, failure_mode="incomplete_execution", cited_ids=[],
            repeated_failures=0, ptc_errors=0, timeout_errors=0, recent_failures=[],
            scopes=["GLOBAL", "BODY:tabletop"],
            skill_outcomes={"pick:succeeded": 1, "place:succeeded": 1},
            lang="pick up the bowl on the cookie box and place it on the plate",
        )
        self.assertEqual(_mine_episode_diagnostic_mode(ep, None), "wrong_peer_picked")
        diag = RoundDiagnosis(
            round_dir="", total_episodes=1, excluded_holdout=0,
            valid_dev=1, passed_dev=0, failed_dev=1,
            episodes=[ep], groups=[], failure_counts={"incomplete_execution": 1},
        )
        updates = synthesize_zero_demo_card_updates(diag, [c1, c2], allow_stage_edits=True, max_updates=2)
        self.assertEqual([u[0].card_id for u in updates], [id_a1])
        self.assertTrue(updates[0][0].lessons[0].startswith("Wrong peer picked"))

        # 4. Track A BDDL extraction writes intent_terms; Track B keeps intent_terms empty.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "train" / "push_plate.bddl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                "(define (problem t)\n"
                "  (:language push the plate to the front of the stove)\n"
                "  (:fixtures flat_stove - flat_stove)\n"
                "  (:objects plate_1 - plate)\n"
                "  (:init (On plate_1 table))\n"
                "  (:goal (In plate_1 table_front_region))\n"
                ")\n",
                encoding="utf-8",
            )
            cards_a, _ = extract_bddl_s1_cards([p], track="a")
            cards_b, _ = extract_bddl_s1_cards([p], track="b")
            self.assertEqual(len(cards_a), 1)
            self.assertTrue(cards_a[0].intent_terms)
            self.assertEqual(cards_b[0].intent_terms, ())
            self.assertIn("push", cards_a[0].action_verbs)
            self.assertNotIn("press", cards_a[0].action_verbs)

        # 5. Rehearsal exclude_seeds strictly quarantines explicit evaluation seeds.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rdir = root / "r0"
            WorldIclRehearsalTest()._write_scored_round(rdir)
            cfg = parse(_minimal_cfg_dict(root, enabled=True, stage="b", activation="always"), root / "rsi.toml")
            rep = run_world_rehearsal(
                cfg, rdir, root / "reh", playbook_path=root / "pb.json", library_path=root / "lib.json",
                stage="b", max_tries=1, exclude_seeds={0, 1, 10},
            )
            self.assertEqual(rep.diagnosis.failing_episodes, [])
            self.assertTrue({0, 1, 10} <= set(rep.excluded_holdout_seeds))

    def test_v2_split_manifest_libero_zero_leakage_dir_and_suite_map(self):
        from steward_rsi.world_icl.s1_bddl import _load_allowed_train_stems

        v2_val_pairs = [
            ("libero_10", 3), ("libero_10", 8),
            ("libero_90", 4), ("libero_90", 5), ("libero_90", 13), ("libero_90", 15),
            ("libero_90", 18), ("libero_90", 20), ("libero_90", 22), ("libero_90", 29),
            ("libero_90", 36), ("libero_90", 39), ("libero_90", 41), ("libero_90", 43),
            ("libero_90", 57), ("libero_90", 66), ("libero_90", 69), ("libero_90", 70),
            ("libero_90", 78), ("libero_90", 89),
            ("libero_goal", 3), ("libero_goal", 7),
            ("libero_object", 7), ("libero_object", 9),
            ("libero_spatial", 0), ("libero_spatial", 2),
        ]
        self.assertEqual(len(v2_val_pairs), 26)
        val_set = set(v2_val_pairs)
        suite_sizes = {
            "libero_10": 10, "libero_90": 90, "libero_goal": 10,
            "libero_object": 10, "libero_spatial": 10,
        }
        train_entries = []
        val_entries = []
        for suite, n in suite_sizes.items():
            for tid in range(n):
                if (suite, tid) in val_set:
                    val_entries.append({"suite": suite, "task-id": str(tid)})
                else:
                    # Mix hyphenated task-id (v2 official) and underscored task_id (v1/alt)
                    key = "task-id" if tid % 2 == 0 else "task_id"
                    train_entries.append({"suite": suite, key: str(tid) if tid % 2 == 0 else tid})
        self.assertEqual(len(train_entries), 104)
        self.assertEqual(len(val_entries), 26)

        manifest_obj = {
            "version": "2.0",
            "holdouts": ["libero-plus", "libero-pro"],
            "benchmarks": {
                "libero": {"train": train_entries, "validation": val_entries, "test": []},
                # Holdout benchmark reusing the same suite:task-id keys must NOT poison libero.train.
                "libero-plus": {
                    "train": [], "validation": [],
                    "test": [{"suite": "libero_10", "task-id": "0"}, {"suite": "libero_spatial", "task-id": "1"}],
                },
            },
        }
        train_bddl = (
            "(define (problem train_task)\n"
            "  (:language pick up the mug and place it on the tray)\n"
            "  (:fixtures table - table)\n"
            "  (:objects mug_1 - mug tray_1 - tray)\n"
            "  (:init (On mug_1 table) (On tray_1 table))\n"
            "  (:goal (And (On mug_1 tray_1)))\n"
            ")\n"
        )
        # Distinct operator signature (microwave + turn_on) ONLY on validation files to prove zero leakage.
        val_bddl = (
            "(define (problem val_only_task)\n"
            "  (:language close the microwave and turn on the stove)\n"
            "  (:fixtures microwave_1 - microwave flat_stove_1 - flat_stove)\n"
            "  (:objects)\n"
            "  (:init (Open microwave_1))\n"
            "  (:goal (And (Close microwave_1) (Turnon flat_stove_1)))\n"
            ")\n"
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest_path = root / "benchmark-splits.v2.json"
            manifest_path.write_text(json.dumps(manifest_obj), encoding="utf-8")

            parsed_train, parsed_eval = _load_allowed_train_stems(manifest_path)
            self.assertEqual(len(parsed_train or set()), 104)
            self.assertEqual(len(parsed_eval), 26)
            self.assertIn("libero_10:0", parsed_train)
            self.assertIn("libero_10:3", parsed_eval)
            self.assertNotIn("libero_10:0", parsed_eval)

            # Case A: BDDL suite directory layout (<root>/<suite>/t<NNN>.bddl)
            bddl_root = root / "bddl_files"
            for suite, n in suite_sizes.items():
                sdir = bddl_root / suite
                sdir.mkdir(parents=True, exist_ok=True)
                for tid in range(n):
                    body = val_bddl if (suite, tid) in val_set else train_bddl
                    (sdir / f"t{tid:03d}.bddl").write_text(body, encoding="utf-8")

            cards_dir, rej_dir = extract_bddl_s1_cards([bddl_root], track="b", split_manifest=manifest_path)
            quarantined_val = [r for r in rej_dir if r.get("reason") == "eval_split_manifest"]
            self.assertEqual(len(quarantined_val), 26)
            self.assertEqual(len(cards_dir), 1)
            self.assertEqual(cards_dir[0].helpful, 104)
            self.assertNotIn("turn_on", cards_dir[0].operators)

            # Case B: Flat directory resolved strictly via explicit suite_task_map (non-alphabetical order)
            flat_root = root / "flat_bddl"
            flat_root.mkdir(parents=True, exist_ok=True)
            suite_task_map: dict[str, dict[int, str]] = {}
            for suite, n in suite_sizes.items():
                suite_task_map[suite] = {}
                for tid in range(n):
                    # Deliberately reverse-sort filename relative to tid to prove suite_task_map wins.
                    stem = f"{suite}_rev_{999 - tid:03d}"
                    suite_task_map[suite][tid] = stem
                    body = val_bddl if (suite, tid) in val_set else train_bddl
                    (flat_root / f"{stem}.bddl").write_text(body, encoding="utf-8")

            cards_map, rej_map = extract_bddl_s1_cards(
                [flat_root], track="b", split_manifest=manifest_path, suite_task_map=suite_task_map,
            )
            quarantined_map = [r for r in rej_map if r.get("reason") == "eval_split_manifest"]
            self.assertEqual(len(quarantined_map), 26)
            self.assertEqual(len(cards_map), 1)
            self.assertEqual(cards_map[0].helpful, 104)
            self.assertNotIn("turn_on", cards_map[0].operators)

    def test_bddl_appliance_invariance_open_vs_close_holding_only_deep_holdout_and_cli_union(self):
        from types import SimpleNamespace
        from steward_rsi import __main__ as cli_mod

        def _make_enclosure_bddl(fixture_sym: str, init_pred: str) -> str:
            return (
                f"(define (problem enc_test)\n"
                f"  (:language put the apple inside the box)\n"
                f"  (:fixtures {fixture_sym} - {fixture_sym})\n"
                f"  (:objects apple_1 - apple)\n"
                f"  (:init ({init_pred} {fixture_sym}))\n"
                f"  (:goal (And (In apple_1 {fixture_sym})))\n"
                f")\n"
            )

        # 1. Symbol-renaming invariance: microwave_1 == locker_1 == chest_1 for identical predicates,
        #    and Open vs Close in :init strictly controls whether `open` is included.
        for init_pred, expect_open in (("Open", False), ("Close", True)):
            specs = [parse_bddl_text(_make_enclosure_bddl(sym, init_pred)) for sym in ("microwave_1", "locker_1", "chest_1")]
            for sp in specs:
                self.assertEqual("open" in sp.subgoals, expect_open, f"init={init_pred} subgoals={sp.subgoals}")
                self.assertNotIn("microwave", sp.operators)
                self.assertNotIn("stove", sp.operators)
                self.assertIn("articulated_enclosure", sp.roles)
            base_sig = (specs[0].verbs, specs[0].roles, specs[0].operators, specs[0].subgoals, specs[0].goal_place_kind)
            for sp in specs[1:]:
                self.assertEqual((sp.verbs, sp.roles, sp.operators, sp.subgoals, sp.goal_place_kind), base_sig)

        # 2. Holding-only goal must NOT invent a place/release stage.
        hold_bddl = (
            "(define (problem hold_only)\n"
            "  (:language pick up the cube)\n"
            "  (:fixtures workbench - table)\n"
            "  (:objects cube_1 - cube)\n"
            "  (:init (On cube_1 workbench))\n"
            "  (:goal (Holding cube_1))\n"
            ")\n"
        )
        hold_spec = parse_bddl_text(hold_bddl)
        self.assertEqual(hold_spec.subgoals, ["observe", "pick", "verify"])
        self.assertNotIn("place", hold_spec.verbs)
        self.assertEqual(hold_spec.goal_place_kind, "none")

        # 3. Consistent Track B holdout path filtering across ALL 4 extraction cases + fail-closed manifest!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bddl_root = root / "dataset"
            nested_holdout_dir = bddl_root / "holdout" / "a" / "b"
            deep_holdout_file = nested_holdout_dir / "task.bddl"
            deep_val_file = bddl_root / "val" / "sub1" / "sub2" / "task.bddl"
            good_train = bddl_root / "train" / "sub1" / "sub2" / "task.bddl"
            for p in (deep_holdout_file, deep_val_file, good_train):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(hold_bddl, encoding="utf-8")

            # Case 1: dataset root -> extracts only train, quarantines both holdout & val
            cards_root, rej_root = extract_bddl_s1_cards([bddl_root], track="b")
            self.assertEqual(len(cards_root), 1)
            self.assertEqual(cards_root[0].helpful, 1)
            self.assertEqual(sum(1 for r in rej_root if r.get("reason") == "eval_split_path"), 2)

            # Case 2: individual held-out file -> 0 extracted, 1 quarantined
            cards_file, rej_file = extract_bddl_s1_cards([deep_holdout_file], track="b")
            self.assertEqual(cards_file, [])
            self.assertEqual(len(rej_file), 1)
            self.assertEqual(rej_file[0]["reason"], "eval_split_path")

            # Case 3: nested `holdout/a/b/` directory -> 0 extracted, 1 quarantined (ancestors inspected!)
            cards_nested, rej_nested = extract_bddl_s1_cards([nested_holdout_dir], track="b")
            self.assertEqual(cards_nested, [])
            self.assertEqual(len(rej_nested), 1)
            self.assertEqual(rej_nested[0]["reason"], "eval_split_path")

            # Case 4: nonexistent or unreadable/empty split_manifest -> fail closed with ConfigError!
            with self.assertRaises(ConfigError):
                extract_bddl_s1_cards([bddl_root], track="b", split_manifest=root / "nonexistent_manifest.json")
            bad_manifest = root / "empty_manifest.json"
            bad_manifest.write_text("{}", encoding="utf-8")
            with self.assertRaises(ConfigError):
                extract_bddl_s1_cards([bddl_root], track="b", split_manifest=bad_manifest)

            # 4. CLI `extract-bddl-s1 --exclude-seeds` unions with configured holdout seeds (never replaces them).
            cfg_path = root / "rsi.toml"
            cfg_path.write_text(
                '[paths]\nrepo_root = "."\noutput_dir = "out"\n'
                '[gate]\nholdout_seeds = [99]\n',
                encoding="utf-8",
            )
            demo_json = root / "demos.json"
            demo_json.write_text(
                json.dumps([
                    {"bddl_stem": "task", "seed": 99, "relative_params": {"grasp_height_frac": 0.90}},
                    {"bddl_stem": "task", "seed": 7, "relative_params": {"grasp_height_frac": 0.85}},
                    {"bddl_stem": "task", "seed": 0, "relative_params": {"grasp_height_frac": 0.42}},
                ]),
                encoding="utf-8",
            )
            out_lib = root / "out_lib.json"
            args = SimpleNamespace(
                config=str(cfg_path),
                sources=[str(good_train)],
                demo_json=[str(demo_json)],
                split_manifest=None,
                exclude_seeds="7",
                allowed_inits=None,
                embodiment="tabletop",
                track="b",
                library=str(out_lib),
                no_bootstrap_foundation=True,
                dry_run=False,
            )
            self.assertEqual(cli_mod.cmd_extract_bddl_s1(args), 0)
            loaded = WorkflowLibraryStore(out_lib, bootstrap_foundation=False).load()
            self.assertEqual(len(loaded.cards), 1)
            # Only seed 0 (0.42) survived; both configured holdout 99 (0.90) and CLI --exclude-seeds 7 (0.85) were quarantined!
            self.assertAlmostEqual(loaded.cards[0].params["grasp_height_frac"].value, 0.42, places=3)


if __name__ == "__main__":
    unittest.main()
