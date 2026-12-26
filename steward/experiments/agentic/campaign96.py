"""Refine candidates against one frozen baseline. Open the private panel at most once."""

import os
from actors96 import final
from experiment96 import (
    collect,
    compare,
    controls_private,
    delta,
    files,
    catalog,
    paired,
    panel,
    policysha,
    summarize,
)
from link96 import HOSTS, STATE, call, endpoint, load, save
from pilot96 import pilot
from roles96 import base, model, note, path, propose
from promotion96 import (
    RULESET,
    pilot_stage,
    transfer,
    shareable,
    skill,
    no_exposure,
    reassess,
    private_totals,
)
import traceback
from contextlib import contextmanager


@contextmanager
def exclusive():
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "campaign.lock", "a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def choose(baseline, history):
    """Pair an observed failure with successful controls, without hardcoded task IDs."""
    used = {tuple(k) for h in history for k in h["targets"]}
    losses = [k for k, row in baseline.items() if not row["success"]]
    target = min(losses, key=lambda k: (k in used, baseline[k].get("category") != "false_completion"))
    controls = [k for k in baseline if baseline[k]["success"]]
    return [target] + sorted(controls, key=lambda k: (k in used, k[0] != target[0]))[:2]


def repeat(n, version, cand, change, paired_rows, *, private=False):
    keys = change["gains"] + change["losses"]
    if not keys:
        return {}, {}, set()
    label = "独立终审复测" if private else "新增与退步对称复测"
    measured = collect(n, {version: cand}, keys, label, repeat=True, private=private)[version]
    for k in keys:
        compare(paired_rows[version][k], measured[k])
    results = {k: r["success"] for k, r in measured.items()}
    excluded = no_exposure(base, cand, paired_rows["base"], paired_rows[version], measured)
    return measured, results, excluded


def checkpoint(file, expected):
    """Do not silently resume a different evaluation protocol or proposal."""
    if file.exists():
        if load(file) != expected:
            raise RuntimeError(f"Changed evaluation inputs in {file.name}. Use fresh RSI state.")
    else:
        save(file, expected)


def artifact(version, candidate, stage):
    return dict(
        version=version,
        stage=stage,
        policy=files(candidate),
        sha256=policysha(candidate),
        baseline=policysha(base),
        rules=RULESET,
    )


def public_history(item):
    # No holdout scores, task IDs, or gate outcomes go to a role.
    fields = (
        "round",
        "targets",
        "candidate",
        "review",
        "verdict",
        "comparison",
        "replicated",
        "confirmation",
        "transfer",
        "stage",
    )
    public = {k: item[k] for k in fields if k in item}
    if item.get("closed") or item.get("stage") == "shared":
        public["stage"] = "candidate"
    return public


def round_limit():
    """Resume from the recorded round, without adding another extension on restart."""
    file = STATE / "continuation.json"
    if not file.exists():
        return 3
    plan = load(file)
    start, extra = plan["resume_round"], plan["additional_rounds"]
    if (type(start) is not int or type(extra) is not int or min(start, extra) < 1
            or start + extra > 99 or start + extra < 3
            or plan["baseline"] != policysha(base) or not path(start, "input").exists()):
        raise ValueError("Continuation does not match the frozen campaign")
    return start + extra


def terminal_used(n):
    # Never open another evaluation after the first terminal audit. A restart of
    # the same round uses the same tags and pinned candidates.
    return any(path(i, "private").exists() for i in range(1, n))


def public_behavior(rows):
    """Expose matched decision evidence, including failures where the score did not change."""
    summaries = summarize(rows)
    traces = {}
    for k, row in rows.items():
        summary = summaries[row["tag"]]
        shared = summary.get("shared", {})
        trace = {
            field: summary[field]
            for field in (
                "reason",
                "steps",
                "limit",
                "false_completion",
                "commands",
                "locate_calls",
                "location_results",
                "native_core",
                "source_hits",
                "interventions",
                "partial_log",
                "truncated",
            )
            if field in summary
        }
        trace["shared"] = {
            field: shared[field]
            for field in ("references", "helper_cells_ok", "helper_cells_failed", "advice")
            if field in shared
        }
        traces[k] = trace
    return traces


def decision(n, history, baseline):
    version = f"r{n:02d}"
    # A new draft can improve the previous nomination. Only the frozen baseline
    # supplies the actual arm of the paired experiment.
    prior = history[-1] if history else None
    parent = files(prior["candidate"]) if prior and prior["stage"] != "rejected" else base
    targets = choose(baseline, history)
    checkpoint(path(n, "input"), dict(targets=[list(k) for k in targets], parent=policysha(parent)))
    if not path(n, "evidence").exists():
        save(path(n, "evidence"), summarize({k: baseline[k] for k in targets}))
    cand, review = propose(n, parent, history, targets, {k: r["success"] for k, r in baseline.items()})
    checks = review["checks"]
    item = dict(
        round=n,
        targets=targets,
        candidate=cand,
        review=review,
        promoted=False,
        stage="draft",
        checks=checks,
        parent=policysha(parent),
    )
    if review["decision"] in ("keep","rollback"):
        return dict(item, stage=review["decision"], outcome=review["feedback"])
    if review["decision"] == "reject":
        return dict(item, stage="rejected", outcome="违规提案退回")
    save(path(n, "draft"), artifact(version, cand, "draft"))
    if review["decision"] != "trial":
        return dict(item, outcome="保留草稿，继续抽象与修订")

    versions = {"base": base, version: cand}
    pair = pilot(n, "base", base, checks, cand, targets)
    keys = list(pair["base"])
    changed = delta(pair, keys)
    again, results, excluded = repeat(n, version, cand, changed, pair)
    pilot_check = reassess(changed, results, unexposed=excluded)
    replicated = pilot_check["repeated"]
    data = dict(
        candidate_policy=cand,
        training=paired(pair, keys),
        comparison=changed,
        repeat=summarize(again),
        recheck=pilot_check,
    )
    save(path(n, "pilot-results"), data)
    note(n, f"第 {n} 轮 · Verifier 评估迁移实效并给出下一版修改建议")
    judged = model(n, "verdict", final, (review, data), history)
    item.update(
        verdict=judged,
        comparison=changed,
        replicated=replicated,
        stage=pilot_stage(changed, replicated, unexposed=excluded),
    )
    if item["stage"] == "draft":
        return dict(item, outcome="保留草稿，尚无接触改动的新增成功")
    save(
        path(n, "candidate"),
        dict(
            artifact(version, cand, "candidate"),
            comparison=changed,
            replicated=replicated,
            guidance_for_revision=judged["improvement"],
        ),
    )
    if not replicated:
        return dict(item, outcome="保留候选，试点新增成功尚未复现")

    wide = collect(n, versions, list(panel), "候选全量配对")
    delta48 = delta(wide, panel)
    repeats, results, excluded = repeat(n, version, cand, delta48, wide)
    examples = targets + [k for old in history for k in old["targets"]]
    score = transfer(delta48, results, examples, panel, unexposed=excluded)
    item.update(public48=delta48, transfer=score)
    # Keep the 48-task denominator fixed. No extra credit for selected pilot
    # counterexamples, repeat runs or infrastructure retries.
    control_trace = public_behavior(wide["base"])
    candidate_trace = public_behavior(wide[version])
    repeat_trace = public_behavior(repeats)
    measured = [
        dict(
            benchmark=k[0],
            index=k[1],
            skill=skill(panel[k]),
            instruction=catalog[k]["instruction"],
            baseline=wide["base"][k]["success"],
            candidate=wide[version][k]["success"],
            repeated=repeats[k]["success"] if k in repeats else None,
            behavior=dict(
                baseline=control_trace[k], candidate=candidate_trace[k], repeated=repeat_trace.get(k)
            ),
        )
        for k in panel
    ]
    full = dict(data, public_panel=measured, transfer=score)
    save(path(n, "transfer"), dict(score=score, pairs=measured))
    note(n, f"第 {n} 轮 · Verifier 复核跨技能收益和适用边界")
    item["confirmation"] = model(n, "confirmation", final, (review, full), history)
    if not score["eligible"]:
        return dict(item, outcome="保留候选，" + "，".join(score["reasons"]))

    if terminal_used(n):
        return dict(item, outcome="保留候选，本批独立终审已使用，本轮仅报告公开结果")
    private = controls_private()
    pairs = collect(n, versions, list(private), "独立终审", private=True)
    raw = delta(pairs, private)
    _, results, excluded = repeat(n, version, cand, raw, pairs, private=True)
    audit = private_totals(raw, results, unexposed=excluded)
    save(path(n, "private"), audit)
    if not shareable(score, audit):
        return dict(item, outcome="保留候选，独立留出复现退步超过复现收益", closed=True)
    save(
        STATE / "approved.json",
        dict(
            artifact(version, cand, "shared"),
            transfer=score,
            checks=checks,
            diagnostics=item["confirmation"],
        ),
    )
    return dict(item, promoted=True, stage="shared", outcome="晋升共享基线", closed=True)


def discovery(n):
    """Pin each discovery snapshot for deterministic recovery while lanes keep running."""
    f = path(n, "discovery")
    if os.getenv("RSI_LITE_BIDIRECTIONAL") != "1":
        return collect(n, {"base":base}, list(panel), "冻结基线")["base"]
    keys = list(panel)
    if f.exists():
        keys = [tuple(x["key"]) for x in load(f)]
        if len(keys) != len(set(keys)) or not set(keys) <= panel.keys():
            raise ValueError("Discovery must contain only public panel tasks")
    rows = collect(n, {"base": base}, keys, "首批有效成败样本" if n == 1 else "刷新已完成基线",
                   early=not f.exists())["base"]
    checkpoint(f, [dict(key=list(k), tag=r["tag"], success=r["success"],
                        sources=r["sources"], case=r["caseSha256"], policy=r["policySha256"])
                   for k, r in rows.items()])
    return rows


def campaign():
    status = STATE / "progress.json"
    if status.exists() and load(status).get("complete"):
        print("Campaign is complete. Use fresh state and worker directories for a new run.")
        return
    for role in HOSTS:
        endpoint(role)
    manifest = STATE / "protocol.json"
    if not manifest.exists() and (any(STATE.glob("r??-*.json")) or (STATE / "approved.json").exists()):
        raise RuntimeError("Unversioned campaign, use fresh state and worker directories.")
    spec = dict(rules=RULESET, baseline=policysha(base), engine=os.getenv("STEWARD_EGO_ENGINE","bridge"))
    if "robot" in base:
        spec.update(research=True, probes_per_draft=min(2,max(0,int(os.getenv("RSI_RESEARCH_PROBES","1")))),
                    source_exposure="same-function-twice-or-control-deleted-line-and-function-twice",
                    public_probes="xNNNN")
    if "core" in base:
        spec.update(native_core=True, native_exposure="same-function-effective-output-both-attempts")
    checkpoint(manifest, spec)
    # Allow discovery on the earliest validated successes and failures.
    # The shared gate still requires every matched baseline and candidate.
    limit = round_limit()
    baseline = discovery(1)
    history = []
    n = 0
    outcome = "基线已全部通过"
    if not all(r["success"] for r in baseline.values()):
        for n in range(1, limit + 1):
            f = path(n, "decision")
            if not f.exists():
                if n > 1:
                    baseline = discovery(n)
                save(f, decision(n, history, baseline))
            item = load(f)
            outcome = item["outcome"]
            note(n, f"第 {n} 轮 · {outcome}")
            if item.get("closed") and not (STATE / "continuation.json").exists():
                break
            history.append(public_history(item))
    if len(baseline) != len(panel):
        baseline = collect(n, {"base": base}, list(panel), "完整基线收尾")["base"]
    checkpoint(
        STATE / "baseline.json",
        dict(
            count=len(baseline),
            passed=sum(v["success"] for v in baseline.values()),
            scores=[dict(benchmark=g, index=i, success=r["success"]) for (g, i), r in baseline.items()],
        ),
    )
    for h in HOSTS:
        call(h, "drain")
    note(n, f"本批已结束 · {n} 轮，{outcome}", True)


if __name__ == "__main__":
    with exclusive():
        try:
            campaign()
        except Exception:
            traceback.print_exc()
            current = STATE / "progress.json"
            note(load(current)["round"] if current.exists() else 0, "控制器已暂停，请核对运行日志")
            raise
