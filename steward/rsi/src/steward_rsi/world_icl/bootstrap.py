"""General Tier-D World-ICL Foundation Playbook (zero task/seed hardcoding).

Lean 11-entry macro-first core (`G-10..G-20`): lists only valid DSH ``ego_predict`` skills
(``pick``, ``place``, ``open``, ``close``, ``navigate``, ``assemble_onto``) with ``arm`` omitted (or
``"L"``/``"R"`` for dual-arm), routes visible buttons/pads via ``pick`` on the control and levers via ``open``/``close``,
waits until terminal before finishing, treats a ``succeeded`` skill as action-level
only (verifying every requested relation and resolving ``partial_warning``, off-target placement,
unverified actuation, or incomplete retract), encodes two-arm transfer and short-horizon surface
transport rules, and preserves persistent-REPL async-IIFE hygiene. Passes ``linter.py`` and
``gate.py`` with 0 violations.
"""

from __future__ import annotations

from .schema import PLAYBOOK_FORMAT, SCOPE_GLOBAL, WICL_METHOD, Playbook, PlaybookEntry, wicl_version_tag


def build_foundation_playbook() -> Playbook:
    """Return the verified 11-entry macro-first Tier-D foundation playbook."""
    rows: list[tuple[str, str, str, str, str]] = [
        (
            "G-10",
            "rule",
            "Planning",
            "Prefer macro pick/place/open/close/navigate/assemble_onto with arm omitted (or 'L'/'R' for dual-arm). "
            "Match category, color, and spatial relation via ego_query before acting; use surfaced atomicApi only after macro failure.",
            "Use macro results.",
        ),
        (
            "G-11",
            "trap",
            "run_code",
            "Use the mandatory async IIFE (`await (async () => { const s = await tools.ego_state({}); "
            "console.log(s); return s; })()`); log or return output. No python3, shell-outs, or raw image decoders.",
            "No redeclarations or CLI errors.",
        ),
        (
            "G-12",
            "recovery",
            "Empty query or timeout",
            "Use one ego_observe with short noun prompts; never loop on a timed-out query endpoint.",
            "Requery fresh detections.",
        ),
        (
            "G-13",
            "rule",
            "Buttons, switches, levers, or doors",
            "For a visible button or control pad, use pick or close on that control element, not its enclosure body. "
            "For a lever, open activates and close deactivates. For an articulated mechanism or enclosure, "
            "target the main hinged/sliding panel or its attached front, never a loose flat slab.",
            "Check control response from observed actuation; contact alone is insufficient.",
        ),
        (
            "G-14",
            "rule",
            "Enclosed destination",
            "Open before pick or place; keep macro transfer.",
            "Opening clears passage.",
        ),
        (
            "G-15",
            "recovery",
            "Actual skill failure",
            "Reobserve; change one grasp or approach parameter before retry.",
            "Avoid identical retries.",
        ),
        (
            "G-16",
            "recovery",
            "Missing visual goal",
            "Use surfaced atomicApi after actual macro failure or while holding with an absent goal. "
            "Search one camera only when the goal is visibly rendered; stop if no goal pixels exist. "
            "Resolve depth before motion.",
            "Exclude robot links; absent visual evidence remains unknown.",
        ),
        (
            "G-17",
            "postcondition",
            "Coaxial mate only",
            "Verify live holding and axial seating; correct observed underseating with bounded strokes.",
            "Parts remain seated.",
        ),
        (
            "G-18",
            "rule",
            "Macro running or succeeded",
            "NEVER finish or send a final reply while a macro runs; wait until terminal. "
            "A succeeded skill confirms only its action. Resolve partial_warning, off-target placement, "
            "unverified actuation, or incomplete retract; finish only after every requested relation is observed.",
            "Terminal wait; retry only partial_warning or a newly localized failed relation; verify task completion.",
        ),
        (
            "G-19",
            "rule",
            "Physical transfer",
            "For an explicit transfer between arms, pick with the source arm, then pick the held entity "
            "with the opposite free arm. If a final support is requested, place from the receiving arm. "
            "A source grasp alone is incomplete.",
            "Confirm receiving-arm possession and each requested final support relation.",
        ),
        (
            "G-20",
            "rule",
            "Physical transfer",
            "For short-horizon transport to a visible destination within arm reach on the same support, "
            "execute macro pick and place directly without intermediate navigate. Reserve navigate for "
            "out-of-reach goals.",
            "Keep the object supported; confirm its observed final position in the region.",
        ),
    ]
    entries = [
        PlaybookEntry(
            id=eid,
            scope=SCOPE_GLOBAL,
            kind=kind,
            when=when,
            do=action,
            check=check,
            status="active",
            evidence=["foundation:macro_first"],
        )
        for eid, kind, when, action, check in rows
    ]
    return Playbook(
        version=1,
        format=PLAYBOOK_FORMAT,
        entries=entries,
        params={
            "max_consecutive_repeat_attempts": 1,
            "reobserve_after_failure": True,
            "macro_first": True,
        },
        history=[{
            "event": "bootstrap_foundation",
            "method": WICL_METHOD,
            "version": 1,
            "version_tag": wicl_version_tag(1),
            "entries": len(entries),
        }],
    )
