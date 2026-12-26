"""Reversible reductions of optional Lite guidance. Motion checks always stay enabled."""

OPTIONAL = {
    "inspect": "，ego_estimator_inspect 核对接口",
    "review": "直到有充分证据为止，继续观测、验证和改进。",
}
BEHAVIOR = {"recent": "省去 ego_state 每次构造和附带的 recent_programs 列表。执行单元仍返回 program_id，旧回执强制撤销。"}
LOCATION = (
    "可按需调用 ego_locate(target,camera?)，用当前 RGB 让 VLM 和 SAM 3 定位。"
    "confirmed 是候选证据，mixed 或 relative 要用 RGB-D 复核，abstain 没有坐标。"
    "它不代替在线 Python 的 sam=true，不写入跟踪，不能直接执行。"
)


def split_guidance(text):
    first, _, rest = text.partition("\n")
    if not first.startswith("@omit="):
        if "@omit" in text:
            raise ValueError("An optional reduction must be on the first line")
        return set(), text
    items = first[6:].split(",")
    if (not set(items) <= (OPTIONAL.keys() | BEHAVIOR.keys()) or len(items) != len(set(items))
            or "@omit" in rest or items != sorted(items)):
        raise ValueError("Expected a sorted, unique subset of optional guidance")
    return set(items), rest


def compose(instructions, guidance):
    omitted, body = split_guidance(guidance)
    for name in omitted.intersection(OPTIONAL):
        if instructions.count(OPTIONAL[name]) != 1:
            raise ValueError(f"Changed Lite prompt atom: {name}")
        instructions = instructions.replace(OPTIONAL[name], "")
    return instructions + "\n" + LOCATION + "\n" + body
