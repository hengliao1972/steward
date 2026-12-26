"""Replay a paired RSI policy comparison from a recorded operator-visible transcript."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def rsi_round(tmp_path, monkeypatch):
    from steward import cli

    checkout = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(checkout / "rsi/src"))
    from steward_rsi import policy as rsi

    home = tmp_path / "rsi-home"
    profile = home / "profiles/rsi/package.json"
    profile.parent.mkdir(parents=True)
    profile.write_text("{}")
    monkeypatch.setattr(cli, "STEWARD_DIR", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    args = SimpleNamespace(scenario="test-size-select", seeds=[1, 7], output=tmp_path / "out",
                           timeout_s=90, policy=None, experience=None, harness=home, publish_home=None)
    return rsi, args


def test_camera_instances_and_tracked_objects_stay_separate_in_assembly_feedback(rsi_round):
    rsi, _ = rsi_round
    face = {"id": "head:1", "regionIndex": 0, "sizeM": [.1, .07, .03], "rimPair": [0, 1]}
    exposure = {"camera": "head", "objects": [dict(face, category="panel")]}
    rsi._toy_feedback(exposure)
    assert exposure == {"camera": "head", "visibleCategories": ["panel"], "measuredFaces": [face]}
    state = {"cameraSnapshot": {"t": 1}, "objects": [{"id": "track2", "category": "panel", "observedAt": 1}]}
    rsi._toy_feedback(state)
    assert state == {"cameraSnapshot": {"t": 1}, "observedTracks": {"track2": ["panel", None]}}


def test_same_seeds_use_fresh_episodes_and_revised_text(rsi_round, monkeypatch):
    rsi, args = rsi_round
    calls = []
    with (Path(__file__).parent / "expected/doro-episode.json").open(encoding="utf-8") as stream:
        recorded = json.load(stream)

    def episode(directory, policy, home, scenario, seed, timeout):
        directory.mkdir()
        calls.append((directory.name, policy.read_text(), seed))
        memory = directory / "task.jsonl"
        memory.write_text(json.dumps({"type": "decision", "step": 1, "content": [{"type": "tool-call", "name": "Observe"}]}) + "\n")
        return {**recorded, "seed": seed, "rsiOutcome": {**recorded["doroOutcome"], "memoryFile": str(memory)}}

    def review(system, prompt):
        evidence = json.loads(prompt)["episodes"]
        assert [row["seed"] for row in evidence] == args.seeds
        assert all(row["scenarioTask"] == row["task"] and row["initialGoal"] is None for row in evidence)
        assert all(row["trajectory"][0]["content"][0]["name"] == "Observe" for row in evidence)
        return SimpleNamespace(text=json.dumps({"policy": "Verify the release.",
                                               "experience": "Reobserve occluded supports from another angle."}))

    monkeypatch.setattr(rsi, "_episode", episode)
    monkeypatch.setattr(rsi, "make", lambda *a: SimpleNamespace(complete=review))
    assert rsi.run_round(args) == 0
    result = json.loads(next(args.output.glob("*/comparison.json")).read_text())
    assert [seed for _, _, seed in calls] == [1, 7, 1, 7]
    assert len({directory for directory, _, _ in calls}) == 4
    assert calls[0][1] != calls[2][1] == calls[3][1]
    assert result["status"] == "complete"
    assert result["phase"] == "phase1-sam"
    assert [r["changeInSatisfiedChecks"] for r in result["pairedResults"]] == [0, 0]
    assert result["versions"]["v1"]["sha256"] != result["versions"]["v0"]["sha256"]
    archives = next(args.output.iterdir())
    assert (archives / "v0.experience.txt").read_text() == ""
    assert "occluded" in (archives / "v1.experience.txt").read_text()
    from steward.rsi import experience_options
    followed = experience_options(args.harness)["default"]
    assert str(followed.path) == result["consoleExperience"]
    assert followed.text() == (archives / "v1.experience.txt").read_text()
    assert rsi.run_round(args) == 0
    following, = (path for path in args.output.iterdir() if path != archives)
    assert (following / "v0.experience.txt").read_text() == followed.text()
    assert experience_options(args.harness)["default"].path.name == following.name + ".txt"


def test_infrastructure_error_preserves_the_baseline_and_stops_review(rsi_round, monkeypatch):
    rsi, args = rsi_round
    monkeypatch.setattr(rsi, "_episode", lambda *a: {"seed": 1, "status": "timeout"})
    with pytest.raises(rsi.ConfigError, match="timeout"):
        rsi.run_round(args)
    result = json.loads(next(args.output.glob("*/comparison.json")).read_text())
    assert result["status"] == "error"
    assert list(result["versions"]) == ["v0"]
    assert "pairedResults" not in result


@pytest.mark.parametrize("model,key_var,base_var,base,endpoint,header,key", [
    ("gemini-4-carbon", "GOOGLE_API_KEY", "RSI_GEMINI_BASE_URL", "http://localhost:9999/v1beta/",
     "http://localhost:9999/v1beta/openai/chat/completions", "Authorization", "Bearer verifier-test"),
    ("deepseek-flash", "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "http://localhost:9999/anthropic/v1/",
     "http://localhost:9999/anthropic/v1/messages", "x-api-key", "verifier-test"),
])
def test_round_uses_the_selected_provider_key_and_endpoint(rsi_round, monkeypatch, model, key_var, base_var, base, endpoint, header, key):
    rsi, args = rsi_round
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    monkeypatch.setenv(key_var, "verifier-test")
    monkeypatch.setenv("RSI_MODEL", model)
    monkeypatch.setenv(base_var, base)
    requested = []
    make = rsi.make

    def verifier(config, key):
        provider = make(config, key)
        requested.append((provider.url(), provider.headers()[header], config.model))
        return provider

    monkeypatch.setattr(rsi, "make", verifier)
    monkeypatch.setattr(rsi, "_episode", lambda *args: {"seed": 1, "status": "timeout"})
    with pytest.raises(rsi.ConfigError, match="timeout"):
        rsi.run_round(args)
    assert requested == [(endpoint, key, model)]


def test_archived_review_matches_terminal_memory_and_preserves_previous_experience(rsi_round, tmp_path, monkeypatch):
    from steward.rsi import task_outcome

    rsi, args = rsi_round
    memory = tmp_path / "turn.jsonl"
    memory.write_text(json.dumps({"type": "exit", "reason": "gave_up", "summary": "No contact feedback.", "modelCalls": 1}) + "\n")
    row = {"controller": "rsi", "status": "incomplete", "sample": "turn_end", "task": "Open the hand",
           "scenarioTask": "Move the cup", "initialGoal": {"complete": False},
           "goal": {"checks": [{"id": "cup-on-plate", "role": "outcome", "status": "pending"}]},
           "rsiOutcome": task_outcome(memory)}
    episode = tmp_path / "verdict.json"
    episode.write_text(json.dumps(row))
    args.episodes = [episode]
    args.experience = tmp_path / "old.txt"
    args.experience.write_text("Existing lesson.")
    def review(system, prompt):
        inputs = json.loads(prompt)
        evidence, = inputs["episodes"]
        assert evidence["sample"] == "turn_end" and evidence["initialGoal"] == {"complete": False}
        assert evidence["task"] == "Open the hand" and evidence["scenarioTask"] == "Move the cup"
        assert inputs["experience"] == "Existing lesson."
        return SimpleNamespace(text="Use a visible pose when contact feedback is unavailable.")
    monkeypatch.setattr(rsi, "_verifier", lambda _: ("model", SimpleNamespace(complete=review)))
    assert rsi.review_experience(args) == 0
    candidate, = args.output.glob("*/candidate.experience.txt")
    assert "visible pose" in candidate.read_text()
    from steward.rsi import experience_options
    assert experience_options(args.harness)["default"].text() == candidate.read_text()
    assert args.experience.read_text() == "Existing lesson."
    from steward.rsi import published_experience, publish_experience
    args.publish_home, args.experience = args.harness, None
    original = publish_experience(args.harness, 0, "Existing lesson.")
    assert rsi.review_experience(args) == 0
    shared = published_experience(args.harness)
    assert shared.revision == 2 and shared.text() == candidate.read_text()
    assert original.text() == "Existing lesson."
    with pytest.raises(FileExistsError):
        publish_experience(args.harness, 1, "Late concurrent review.")
    assert published_experience(args.harness) == shared
    row["rsiOutcome"]["summary"] = "different terminal result"
    episode.write_text(json.dumps(row))
    with pytest.raises(rsi.ConfigError, match="does not match Memory"):
        rsi.review_experience(args)


def test_reporting_task_scores_coordinates_independently_of_visibility(rsi_round, tmp_path):
    from steward_rsi.evaluation import REPORT_TASK, goal_groups, prepare_report_task, score_report
    from steward.authoring.service import AuthoringService

    world = tmp_path / "world"
    prepare_report_task(world)
    author = AuthoringService(world)
    scene = author.load_scene(author.load_scenario(REPORT_TASK)["scene"])
    reference = next(e["pose"]["value"]["p"][:2] for e in scene["entities"] if e["id"] == "w:test-marker")
    for summary, expected in [(json.dumps(reference), "passed"), ("[99,99]", "incomplete"), ("[true,1]", "incomplete")]:
        row = {"status": "passed", "rsiOutcome": {"reason": "completed", "summary": summary},
               "goal": {"complete": True, "total": 1, "satisfied": 1, "checks": [{"id": "unedited-world", "status": "met"}]}}
        score_report(row, world)
        assert row["status"] == expected
        groups = goal_groups(row["goal"])
        assert groups["constraint"][0]["status"] == "met"
        assert (groups["outcome"][0]["status"] == "met") == (expected == "passed")


def test_comparison_crosses_versions_at_fixed_policy_model_seed_and_budget(rsi_round, tmp_path, monkeypatch):
    rsi, args = rsi_round
    old, new = tmp_path / "old", tmp_path / "new"
    for installation in (old, new):
        for filename in ("src/steward/cli.py", "var/dsh/rsi/profiles/rsi/package.json"):
            file = installation / filename
            file.parent.mkdir(parents=True)
            file.write_text("{}")
        (installation / "var/dsh/rsi/profiles/rsi/node_modules/@steward/dsh-bundle-rsi").mkdir(parents=True)
    args.baseline_steward, args.candidate_steward = old, new
    args.seeds, args.scenarios, args.max_model_calls, args.model = [17], ["report-blue-bowl"], 32, "one-model"
    args.experience = tmp_path / "candidate.txt"
    args.experience.write_text("conditional lesson")
    args.baseline_experience = None
    choices = []
    def episode(directory, policy, home, scenario, seed, timeout, *, environment, prepare_world):
        directory.mkdir()
        choices.append((home, policy.with_suffix(".experience.txt").read_text(), policy.read_text(), environment))
        prepare_world(directory / "world")
        memory = directory / "turn.jsonl"
        memory.write_text("")
        return {"status": "passed", "seed": seed, "goal": {"complete": True, "total": 0, "satisfied": 0, "checks": []},
                "rsiOutcome": {"modelCalls": 1, "reason": "completed", "summary": "[99,99]", "memoryFile": str(memory)}}
    monkeypatch.setattr(rsi, "_episode", episode)
    assert rsi.run_comparison(args) == 0
    assert {(str(home), exp) for home, exp, _, _ in choices} == {
        (str(install / "var/dsh/rsi"), exp) for install in (old, new) for exp in ("", "conditional lesson")}
    assert len({policy for _, _, policy, _ in choices}) == 1
    assert all(env["RSI_MODEL"] == "one-model" and env["RSI_MAX_MODEL_CALLS"] == "32" for *_, env in choices)
    summary = json.loads(next(args.output.glob("*/comparison.json")).read_text())
    assert summary["status"] == "complete"
    assert all(group["episodes"][0]["status"] == "incomplete" for group in summary["groups"].values())


def test_goals_and_trajectory_distinguish_navigation_from_measured_approach(rsi_round):
    from steward_rsi.evaluation import goal_groups, trajectory_metrics

    rows = [{"type": "decision", "step": 1, "content": [{"type": "tool-call", "id": "run", "name": "Execute",
             "arguments": json.dumps({"actions": [{"action": "navigate"}]})}]}]
    result = {"postcondition": {"completed": 1}}
    def metrics():
        return trajectory_metrics([*rows, {"type": "feedback", "call": "run", "status": "completed", "step": 1,
                                           "content": [{"type": "text", "text": json.dumps(result)}]}])
    assert metrics()["furthestConfirmedStage"] == "navigated"
    assert metrics()["blocksWithoutNewEvidence"] is None
    result.update(verify={"kind": "closer"}, evidence={"status": "met"}, remainingModelCalls=3)
    assert metrics()["furthestConfirmedStage"] == "approached"
    groups = goal_groups({"checks": [{"id": "unchanged", "status": "met"}, {"id": "on-plate", "status": "pending"}]},
                         {"protect": [{"id": "unchanged"}], "outcomes": [{"id": "on-plate"}]})
    assert groups["outcome"][0]["status"] == "pending"
    assert groups["constraint"][0]["status"] == "met"


def _step(step, tool, args, result):
    call = {"type": "tool-call", "id": str(step), "name": tool, "arguments": json.dumps(args)}
    return [{"type": "decision", "step": step, "content": [call]},
            {"type": "feedback", "step": step, "call": str(step), "status": "completed",
             "content": [{"type": "text", "text": json.dumps(result)}]}]


def test_execution_continuation_is_distinct_from_the_block_just_completed(rsi_round):
    rsi, _ = rsi_round
    first = {"action": "navigate"}
    second = {"action": "gripper", "mode": "close"}
    ready = {"step": 2, "actions": [second]}
    run = {"state": "succeeded", "postcondition": {"completed": 1}}
    rows = [*_step(1, "Plan", {}, {"feasible": True, "actions": [first]}),
            *_step(2, "Execute", {"planStep": 1}, {**run, "readyPlan": ready})]
    assert rsi.trajectory_metrics(rows)["firstCloseStep"] is None
    assert rsi.trajectory_metrics(rows)["executionContinuations"] == {"proposed": 1, "withMotion": 0}
    rows += _step(3, "Execute", {"planStep": 2}, {**run, "planStep": 2})
    progress = rsi.trajectory_metrics(rows)
    assert progress["executionContinuations"] == {"proposed": 1, "withMotion": 1}
    assert progress["firstCloseStep"] == 3
    assert progress["unresolvedBlocks"] == 0
    for invalid in ({"state": "failed"}, {"readyPlan": {**ready, "step": 1}}):
        bad = rows[:2] + _step(2, "Execute", {"planStep": 1}, {**run, "readyPlan": ready, **invalid}) + rows[4:]
        assert rsi.trajectory_metrics(bad)["unresolvedBlocks"] == 1
        assert rsi.trajectory_metrics(bad)["firstCloseStep"] is None


def test_review_counts_motion_only_for_acknowledged_continuations(rsi_round):
    rsi, _ = rsi_round
    move = {"action": "navigate"}
    offer = {"step": 1, "actions": [move, {"action": "extend"}]}
    rows = _step(1, "Execute", {"actions": [move]}, {"state": "succeeded", "readyPlan": offer,
                                                    "postcondition": {"completed": 1}})
    outcome = {"state": "failed", "planStep": 1, "postcondition": {"completed": 1}}
    for args, result, count in [
        ({"planStep": 1}, outcome, 1),
        ({"planStep": 1}, {**outcome, "postcondition": {"completed": 0}}, 0),
        ({"planStep": 1}, {**outcome, "planStep": 9}, 0),
        ({"actions": [{"action": "extend"}]}, outcome, 0),
        ({"actions": offer["actions"]}, outcome, 1),
    ]:
        progress = rsi.trajectory_metrics(rows + _step(2, "Execute", args, result))
        assert progress["executionContinuations"] == {"proposed": 1, "withMotion": count}


def test_review_resolves_checked_stages_and_credits_only_completed_actions(rsi_round, tmp_path):
    rsi, _ = rsi_round
    close = {"action": "gripper", "mode": "close"}
    actions = [{"action": "extend", "metres": .5}, close]
    rows = [
        *_step(1, "Plan", {}, {"feasible": True, "actions": actions}),
        *_step(2, "Execute", {"planStep": 1}, {"postcondition": {"completed": 1}}),
        *_step(3, "Reflect", {}, {"readyPlan": {"step": 3, "actions": [close]}}),
        *_step(4, "Execute", {"planStep": 3}, {"postcondition": {"completed": 1, "handSamples": [
            {"grippers": {"hand": {"holding": True}}}]}}),
        *_step(5, "Observe", {}, {"verify": {"kind": "placed"}, "evidence": {"status": "met"},
                                 "objects": [], "fromMemory": {"tool": "Execute"}}),
    ]
    memory = tmp_path / "memory.jsonl"
    memory.write_text("".join(json.dumps(r) + "\n" for r in rows))
    row = {"rsiOutcome": {"memoryFile": str(memory), "reason": "gave_up"}, "scenario": "toy-assembly",
           "task": "Fit a part", "status": "incomplete", "goal": {"kind": "relative-poses"}}
    evidence = rsi._verifier_evidence(row, tmp_path)
    assert evidence["assemblySnapshots"] is None
    assert evidence["progress"] == {"firstCloseStep": 4, "firstHoldingStep": 4, "jointOnlyBlocks": 1,
                                    "unresolvedBlocks": 0, "blocksWithoutNewEvidence": None,
                                    "furthestConfirmedStage": "placement-observed"}
    assert "fromMemory" not in evidence["trajectory"][-1]["content"][0]["text"]
    assert "fromMemory" in memory.read_text()


def test_review_marks_spilled_telemetry_unavailable_and_preserves_other_evidence(rsi_round, tmp_path):
    rsi, _ = rsi_round
    close = {"action": "gripper", "mode": "close"}
    rows = [*_step(1, "Plan", {}, {"feasible": True, "actions": [close]}),
            *_step(2, "Execute", {"planStep": 1}, {}),
            *_step(3, "Observe", {}, {}),
            *_step(4, "Execute", {"planStep": 1}, {"postcondition": {"completed": 1}}),
            *_step(5, "Observe", {}, {"visible": [{"category": "part"}]})]
    preview = ('{"postcondition":{"completed":1,\n\n[...]\n\ntail"}\n\n'
               '(Omitted 2636 bytes. Full formatted result stored at: /tmp/result.txt. Use read with offset/limit.)')
    for index in (3, 5):
        rows[index]["content"][0]["text"] = preview
    memory = tmp_path / "memory.jsonl"
    memory.write_text("".join(json.dumps(r) + "\n" for r in rows))
    row = {"rsiOutcome": {"memoryFile": str(memory), "reason": "gave_up"}, "scenario": "toy-assembly",
           "task": "Fit a part", "status": "incomplete", "goal": {"kind": "relative-poses"}}
    review = rsi._verifier_evidence(row, tmp_path)
    progress = review["progress"]
    assert progress["omittedFeedbackSteps"] == [2, 3]
    assert progress["unresolvedBlocks"] == 2
    assert progress["firstCloseStep"] is None
    assert progress["furthestConfirmedStage"] == "observed"
    for index in (3, 5):
        text = review["trajectory"][index]["content"][0]["text"]
        assert "feedbackUnavailable" in json.loads(text)
        assert "/tmp/result.txt" not in text
    with pytest.raises(json.JSONDecodeError):
        rsi.feedback_json('{"partial":')
    with pytest.raises(ValueError, match="JSON object"):
        rsi.feedback_json("null")


@pytest.mark.parametrize("args", [{"planStep": 1}, {"planStep": 4}, {"planStep": []}, {}, {"actions": "navigate"}])
def test_unresolved_blocks_preserve_hand_samples_without_inventing_motion(rsi_round, args):
    rsi, _ = rsi_round
    rows = [*_step(1, "Plan", {}, {"feasible": False, "actions": [{"action": "gripper", "mode": "close"}]}),
            *_step(2, "Execute", args, {"postcondition": {"completed": 1,
                "bodyFeedback": {"grippers": {"hand": {"holding": True}}}}})]
    progress = rsi.trajectory_metrics(rows)
    assert progress["unresolvedBlocks"] == 1
    assert progress["firstCloseStep"] is None
    assert progress["firstHoldingStep"] == 2


def test_release_reviews_count_only_a_matching_terminal_observation(rsi_round):
    rsi, _ = rsi_round
    check = {"verify": {"kind": "placed"}, "evidence": {"status": "met"}, "releaseStep": 5}
    rows = [*_step(6, "Observe", {}, check | {"releaseReview": {"status": "unverified"}})]
    assert rsi.trajectory_metrics(rows)["furthestConfirmedStage"] == "no-observation"
    rows.extend(_step(7, "Observe", {}, check | {"releaseReview": {"status": "confirmed"}}))
    assert rsi.trajectory_metrics(rows)["furthestConfirmedStage"] == "placement-observed"


def test_toy_archive_reports_per_kit_measurements_apart_from_the_scenario(rsi_round, tmp_path):
    from steward_rsi.scene import load_goal

    rsi, _ = rsi_round
    fixture = Path(__file__).resolve().parents[1] / "rsi/tests/fixtures/airplane_success"
    for name in ("world_initial.json", "world_state.json"):
        (tmp_path / name).write_bytes((fixture / name).read_bytes())
    scenario = tmp_path / "world/scenarios/toy-assembly.json"
    scenario.parent.mkdir(parents=True)
    scenario.write_text(json.dumps({"goal": load_goal(None)[0]}))
    evidence = rsi.toy_evidence(tmp_path)
    assert evidence["poseGoal"] == {"entities": 8, "groupSizes": [5, 3], "largestPossibleGroup": 5}
    initial = evidence["initial"]["kits"]["w:plane-fuselage"]
    final = evidence["final"]["kits"]["w:plane-fuselage"]
    assert initial["bodyTiltDeg"] < 1 and initial["bodyTouchesTable"]
    assert initial["attachedPartsTouchingTable"] == []
    assert final["bodyTiltDeg"] > 175 and not final["bodyTouchesTable"]
    assert final["attachedPartsTouchingTable"] == ["w:plane-wing"]
    before, after = initial["holes"], final["holes"]
    assert len(before) == len(after) == 4
    assert not any(h["authorizedConnection"] for h in before)
    assert all(h["authorizedConnection"] for h in after)
    assert {h["hole"] for h in after if h["aligned6mm"]} == {"wing_0", "wing_1"}
    assert all(h["lateralMm"] > 6 for h in after if h["part"] == "w:plane-gear")
    assert not any(h["authorizedConnection"] for h in evidence["final"]["kits"]["w:car-body"]["holes"])

    single, _ = load_goal(None)
    single["constraints"] = [c for c in single["constraints"] if c["a"] == "w:plane-fuselage"]
    scenario.write_text(json.dumps({"goal": single}))
    assert rsi.toy_evidence(tmp_path)["poseGoal"]["groupSizes"] == [3, 1, 1, 1, 1, 1]
    single["entities"] = [eid for eid in single["entities"] if eid.startswith("w:plane-")]
    scenario.write_text(json.dumps({"goal": single}))
    assert rsi.toy_evidence(tmp_path)["poseGoal"] == {"entities": 3, "groupSizes": [3], "largestPossibleGroup": 3}


def test_review_counts_net_aligned_connections_and_all_model_calls(rsi_round, tmp_path, monkeypatch):
    rsi, _ = rsi_round
    memory = tmp_path / "task.jsonl"
    memory.write_text("")
    row = {"scenario": "toy-assembly", "task": "Check both kits", "goal": {}, "status": "incomplete",
           "rsiOutcome": {"memoryFile": str(memory), "reason": "gave_up", "modelCalls": 80}}

    def view(car, plane):
        def kit(values):
            return {"holes": [{"authorizedConnection": v > 0, "aligned6mm": v == 2} for v in values]}
        return {"kits": {"car": kit(car), "plane": kit(plane)}}

    snapshots = {"initial": view([2, 1, 0, 0], [0, 0, 0, 0]), "final": view([2, 0, 0, 0], [2, 2, 1, 1])}
    monkeypatch.setattr(rsi, "toy_evidence", lambda directory: snapshots)
    assert rsi._verifier_evidence(row, tmp_path)["progress"]["assemblyEfficiency"] == {
        "modelCalls": 80, "netConnections": 3, "netAligned6mm": 2, "netConnectionsPer100Calls": 3.75,
        "netAligned6mmPer100Calls": 2.5, "kits": {
            "car": {"netConnections": -1, "netAligned6mm": 0}, "plane": {"netConnections": 4, "netAligned6mm": 2}
        }}
    for calls in (None, 0, True):
        row["rsiOutcome"]["modelCalls"] = calls
        assert "assemblyEfficiency" not in rsi._verifier_evidence(row, tmp_path)["progress"]


@pytest.mark.parametrize("passes", [False, True])
def test_cross_body_round_uses_one_revision_and_only_registers_all_passes(rsi_round, monkeypatch, passes):
    rsi, args = rsi_round
    args.bodies, args.max_model_calls = ["alpha", "beta"], 200
    calls = []
    registered = []

    def episode(directory, policy, home, scenario, seed, timeout, *, environment, body, limit):
        assert environment["RSI_VERSION"] == "v9" and limit == 200
        directory.mkdir()
        calls.append((policy.read_text(), body, seed))
        memory = directory / "memory.jsonl"
        header = {"type": "task", "capabilities": {"embodiment": body, "decisions": {"Plan": ["actions"]}},
                  "version": "v9", "maxModelCalls": limit}
        block = _step(1, "Plan", {"actions": [{"action": "navigate"}]}, {"feasible": False, "reason": "blocked"})
        memory.write_text("".join(json.dumps(e) + "\n" for e in [header, *block]))
        passed = body == "alpha" or (policy.stem == "v1" and (passes or seed == 1))
        return {"status": "passed" if passed else "incomplete", "seed": seed, "task": "Place the cup",
                "goal": {"satisfied": int(passed), "total": 1, "complete": passed},
                "rsiOutcome": {"memoryFile": str(memory), "reason": "completed" if passed else "gave_up", "modelCalls": 2}}

    def review(system, prompt):
        assert "lowest World pass rate" in system
        rows = json.loads(prompt)["episodes"]
        assert [(r["capabilities"]["embodiment"], r["seed"]) for r in rows] == [(b, s) for b in args.bodies for s in args.seeds]
        assert all(r["trajectory"][0]["feedback"]["reason"] == "blocked" for r in rows)
        return SimpleNamespace(text=json.dumps({"policy": "Check reach.", "experience": "Reobserve before retrying."}))

    monkeypatch.setattr(rsi, "_verifier", lambda _: ("one-model", SimpleNamespace(complete=review)))
    monkeypatch.setattr(rsi, "_episode", episode)
    monkeypatch.setattr("steward.rsi.register_candidate", lambda home, path: registered.append(path) or path)
    assert rsi.run_round(args) == 0
    result = json.loads(next(args.output.glob("*/comparison.json")).read_text())
    score = result["crossBody"]
    assert score["minPassRateBefore"] == 0
    assert score["minPassRateAfter"] == (1 if passes else .5)
    assert score["accepted"] is passes
    assert bool(registered) is passes and ("consoleExperience" in result) is passes
    assert len(calls) == 8 and {policy.strip() for policy, _, _ in calls[4:]} == {"Check reach."}
    assert len(result["pairedResults"]) == 4


def test_cross_body_verdict_rejects_incomplete_unmatched_or_over_budget_evidence(rsi_round):
    rsi, _ = rsi_round
    rows = [dict(body=body, seed=17, status="passed", rsiOutcome={"modelCalls": 200}) for body in ["A", "B"]]

    def compare(after):
        return rsi.cross_body_verdict(rows, after, ["A", "B"], [17], 200)

    regressed = compare([rows[1], rows[0] | {"status": "violated"}])
    assert not regressed["accepted"] and regressed["perBody"]["A"]["regressedSeeds"] == [17]
    for after in (rows[:1], rows * 2, [rows[0], rows[1] | {"seed": 22}], [rows[0], rows[1] | {"status": "timeout"}],
                  [rows[1], rows[0] | {"rsiOutcome": {"modelCalls": 201}}]):
        with pytest.raises(rsi.ConfigError):
            compare(after)


def test_cross_body_review_retains_hand_and_reobservation_signals(rsi_round):
    rsi, _ = rsi_round
    steps = [
        *_step(1, "Plan", {"transfer": {"operation": "next"}},
               {"feasible": True, "actions": [{"action": "move_tcp"}, {"action": "gripper"}]}),
        *_step(2, "Execute", {"planStep": 1}, {"state": "succeeded", "postcondition": {"completed": 2,
               "handSamples": [{"grippers": {"left": {"holding": False}, "right": {"holding": True}}}]}}),
        *_step(3, "Reflect", {"prepareNext": True}, {"placement": "unconfirmed", "board": {
               "aligned": 1, "visible": 3, "required": 4, "tiles": [{"source": [.5, .6, .7]}]}}),
    ]
    record = rsi._cross_body_evidence({"body": "test", "trajectory": steps})
    plan, execute, check = record["trajectory"]
    assert plan["feedback"]["actions"] == ["move_tcp", "gripper"]
    assert execute["feedback"]["hands"] == [{"left": False, "right": True}]
    assert check["feedback"]["placement"] == "unconfirmed"
    assert check["feedback"]["board"] == {"aligned": 1, "visible": 3, "required": 4}


def test_cross_body_round_stops_before_review_on_wrong_live_body(rsi_round, monkeypatch):
    rsi, args = rsi_round
    args.bodies = ["alpha", "beta"]
    args.max_model_calls = 200

    def episode(directory, *params, **options):
        directory.mkdir()
        memory = directory / "task.jsonl"
        memory.write_text(json.dumps({"type": "task", "capabilities": {"embodiment": "other"},
                                      "maxModelCalls": 200, "version": "v9"}) + "\n")
        return {"seed": 1, "status": "passed", "rsiOutcome": {"memoryFile": str(memory)}}

    monkeypatch.setattr(rsi, "_verifier", lambda _: ("model", SimpleNamespace(complete=pytest.fail)))
    monkeypatch.setattr(rsi, "_episode", episode)
    with pytest.raises(rsi.ConfigError, match="unexpected RSI body"):
        rsi.run_round(args)
    assert json.loads(next(args.output.glob("*/comparison.json")).read_text())["status"] == "error"
