"""World-side episode goals for built-in household scenarios."""

from __future__ import annotations

from steward.assets.cobot import park
from steward.authoring.robot_tests import _check, _drawer, _forbid, _goal, _held, _in_drawer, _region, _rule
from steward.embodiments import embodiment_of

MEROM_TASK = "沿备餐桌左侧的过道直行约 1.2 米，在棕色长沙发前停稳。"
_TABLE = "table-1"
_CABINET = "cabinet-1"
_BOARD = "sideboard-1"
_COBOT = "cobot-1"
_BOWLS = ("bowl-red", "bowl-green", "bowl-blue")
_GLASSES = ("wine-glass", "mug")


def _on(item: str, surface: str, link: str | None = None) -> tuple[dict, ...]:
    return (_rule("supported", item, support=f"w:{surface}", link=link), _rule("upright", item))


def _allowed(item: str, *surfaces: str) -> dict:
    return _rule("allowed-support", item, supports=[f"w:{s}" for s in surfaces])


def _stack(surface: str, link: str | None = None) -> tuple[dict, ...]:
    return (_rule("size-stack", surface, link=link, items=[f"w:{item}" for item in _BOWLS], offsetM=0.06),
            *(_rule("upright", item) for item in _BOWLS),
            *(rule for item in _GLASSES for rule in _on(item, surface, link)))


def _kitchen() -> dict:
    return _goal(_check("cup-on-table", *_on("cup-1", _TABLE)))


def _cobot_table() -> dict:
    targets = {f"{arm}_link6": {f"{arm}_joint{i}": q for i, q in enumerate(park(arm), 1)} for arm in ("L", "R")}
    return _goal(
        _check("bowl-on-plate", *_on("bowl-1", "plate-1"), *_on("plate-1", _TABLE),
               _rule("near", "bowl-1", reference="w:plate-1", distanceM=0.05)),
        _check("arm-parked", _rule("parked", _COBOT, arms=targets, toleranceRad=0.08)),
        milestones=(_check("picked-bowl", _held("bowl-1")),),
        protect=(_check("one-gripper-at-a-time", _rule("grasp-limit", _COBOT, max=1)),),
    )


def _cobot_kitchen() -> dict:
    return _goal(
        _check("bowls-nested-and-glasses-on-table", *_stack(_TABLE)),
        protect=tuple(_check(f"leave-{item}-on-table", _forbid(item), _held(item, required=False),
                             _allowed(item, _TABLE)) for item in _GLASSES),
    )


def _errand() -> dict:
    bowl = "bowl-1"
    arrived = _rule("near", _COBOT, reference="w:counter-1", distanceM=1.25)
    return _goal(
        _check("bowl-on-counter", *_on(bowl, "counter-1")),
        milestones=(
            _check("picked-at-table", _held(bowl), _rule("near", bowl, reference="w:table-1", distanceM=0.8)),
            _check("carried-to-counter", _held(bowl), arrived),
            _check("raised-at-counter", _held(bowl), arrived, _rule("joint", _COBOT, joint="lift", min=0.10, max=0.61)),
        ),
        protect=(
            _check("drive-before-lifting", _rule("joint", _COBOT, joint="lift", min=-0.02, max=0.03), until=2),
            _check("carry-bowl", _held(bowl), after=1, until=3),
        ),
    )


def _shuttle() -> dict:
    # Start with an empty sideboard. Each item must visit all three stations.
    cup, bowl = "cup-1", "bowl-1"
    stations = {cup: _TABLE, bowl: _CABINET}
    empty = _BOARD
    milestones, protect = [], []

    def at_station(item: str) -> tuple[dict, ...]:
        surface = stations[item]
        return _on(item, surface, "carcass" if surface == _CABINET else None)

    for item, other in ((bowl, cup), (cup, bowl)) * 3:
        after = len(milestones)
        protect.append(_check(f"only-{item}-to-{empty}", _held(other, required=False),
                              _forbid(other), _allowed(other, stations[other]), _allowed(item, stations[item], empty),
                              after=after, until=after + 2))
        milestones.append(_check(f"lift-{item}-from-{stations[item]}", _held(item), *at_station(other)))
        stations[item], empty = empty, stations[item]
        milestones.append(_check(f"place-{item}-on-{stations[item]}", *at_station(item), *at_station(other))
                          | {"settleS": 0.10})
    return _goal(_check("cycle-complete", *at_station(cup), *at_station(bowl)),
                 milestones=tuple(milestones), protect=tuple(protect))


def _chores() -> dict:
    items = (*_BOWLS, *_GLASSES)
    in_board = ("teddy-bear", "pistol")
    in_cabinet = ("toy-airplane", "pill-bottle", "perfume-bottle")
    closed = (_drawer(-0.02, 0.02, _CABINET), _drawer(-0.02, 0.02, _BOARD))
    arranged = _stack(_BOARD, "body")
    original = (*(_in_drawer(item, _BOARD) for item in in_board), *(_in_drawer(item, _CABINET) for item in in_cabinet))
    return _goal(
        _check("sideboard-arranged", *arranged),
        _check("drawers-swapped-and-closed", *closed, *(_in_drawer(item, _CABINET) for item in in_board),
               *(_in_drawer(item, _BOARD) for item in in_cabinet)),
        milestones=(
            _check("sorted-table-row", *(rule for item in items for rule in _on(item, _TABLE)),
                   _rule("ordered-row", _TABLE, items=[f"w:{item}" for item in items], spreadM=0.06)) | {"settleS": 0.10},
            _check("stacked-before-swap", *arranged, *original) | {"settleS": 0.10},
        ),
        protect=(
            _check("arrange-before-swap", *closed, *(_forbid(item) for item in (*in_board, *in_cabinet)), until=2),
        ),
    )


def _merom() -> dict:
    return _goal(_check("park-by-sofa", _region((1.50, 1.90, 8.25, 8.55)),
                        _rule("base-stopped", "robot-1", speedMps=0.02, turnRadPerSec=0.05)))


_GOALS = {
    "merom-house": _merom,
    "phase0-kitchen": _kitchen,
    "phase0-chores": _chores,
    "phase0-shuttle": _shuttle,
    "cobot-table": _cobot_table,
    "cobot-kitchen": _cobot_kitchen,
    "cobot-errand": _errand,
}


def with_household_goal(record: dict, scene: dict, builtins: dict, *, published: bool = False) -> dict:
    """Enrich a known built-in record in memory, preserving explicit goals and custom tasks."""
    name = record.get("name", "")
    task = record.get("task")
    if name not in _GOALS or "goal" in record:
        return record
    if name == "merom-house":
        if task not in ("", None, MEROM_TASK):
            return record
        task = MEROM_TASK
    elif not isinstance(task, str) or not task.strip():
        return record
    if not published and (name != record.get("scene") or task != builtins[name]["task"]):
        return record
    robot = _COBOT if name.startswith("cobot-") else "robot-1"
    if record.get("robots") != [f"w:{robot}"]:
        return record
    expected = {entity["id"] for entity in builtins[name]["spec"]()["entities"]}
    entities = {entity["id"]: entity for entity in scene["entities"]}
    if name == "merom-house":
        expected.update(("w:sofa_xhxdqf_0", "w:prep_obj_instance"))
    if not expected <= entities.keys():
        return record
    goal = _GOALS[name]()
    if name in ("cobot-table", "cobot-errand"):
        if embodiment_of(entities[f"w:{robot}"]) != "cobot-magic":
            return record
        goal["requiredBody"] = "cobot-magic"
    return record | {"task": task, "goal": goal}
