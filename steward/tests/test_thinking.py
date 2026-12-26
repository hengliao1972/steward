"""The console's live robot thinking, read from the robot's DSH session file."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import zstandard

from steward.net import HttpError
from steward.world.console import _thinking, _thinking_homes, console_rsi_outputs, console_thinking_text
from steward.world.thinking import session_files, thinking_state, thinking_text

pytestmark = pytest.mark.steward_extension


def _row(kind: str, time: int, data: dict | None = None) -> bytes:
    return (json.dumps({"type": kind, "time": time, "data": data or {}}, ensure_ascii=False) + "\n").encode("utf-8")


def test_reasoning_spread_over_several_zstd_frames_is_read_with_its_tool_calls(tmp_path):
    session = tmp_path / "sessions" / "workspace" / "session-1"
    session.mkdir(parents=True)
    message = {"content": [{"type": "reasoning", "text": "先看清桌面上的拼图块"},
                           {"type": "tool-call", "name": "run_code"}]}
    frames = [_row("step/start", 1), _row("assistant/message", 2, {"step": 1, "message": message})]
    compressor = zstandard.ZstdCompressor()
    (session / "session.v4.jsonl.zstd").write_bytes(b"".join(compressor.compress(f) for f in frames))

    state = thinking_state({"robot-1": str(tmp_path)})

    entry = state["robot-1"]["entries"][0]
    assert entry["id"].endswith(":1")
    assert state["robot-1"] == {"entries": [{"id": entry["id"], "step": 1, "active": True, "text": "先看清桌面上的拼图块",
                                             "truncated": False, "totalChars": 10,
                                             "conclusion": ["run_code"]}], "error": None}


def test_a_corrupt_session_file_is_reported_not_raised(tmp_path):
    session = tmp_path / "sessions" / "workspace" / "session-1"
    session.mkdir(parents=True)
    (session / "session.v4.jsonl.zstd").write_bytes(b"not zstd")

    state = thinking_state({"robot-1": str(tmp_path)})

    assert state["robot-1"]["entries"] == [] and "zstd failed to decode" in state["robot-1"]["error"]


def test_the_sessions_of_a_reset_episode_are_no_longer_read(tmp_path):
    session = tmp_path / "sessions" / "workspace" / "session-1"
    session.mkdir(parents=True)
    message = {"content": [{"type": "reasoning", "text": "上一轮的思考"}]}
    (session / "session.v4.jsonl.zstd").write_bytes(
        zstandard.ZstdCompressor().compress(_row("assistant/message", 1, {"step": 1, "message": message})))

    state = thinking_state({"robot-1": str(tmp_path)}, exclude=frozenset(session_files(str(tmp_path))))

    assert state == {}


@pytest.mark.parametrize("length", [1999, 2000, 2001, 8000])
def test_preview_marks_only_truncated_text_and_full_read_retains_the_start(tmp_path, length):
    session = tmp_path / "sessions/workspace/session-1"
    session.mkdir(parents=True)
    text = "开头" + "想" * (length - 4) + "结尾"
    message = {"content": [{"type": "reasoning", "text": text}]}
    path = session / "session.v4.jsonl.zstd"
    path.write_bytes(zstandard.ZstdCompressor().compress(_row("assistant/message", 1, {"step": 1, "message": message})))

    homes = {"robot-1": str(tmp_path)}
    entry = thinking_state(homes)["robot-1"]["entries"][0]
    assert entry["text"] == text[-2000:]
    assert entry["totalChars"] == length
    assert entry["truncated"] == (length > 2000)
    assert "fullText" not in entry
    assert thinking_text(homes, "robot-1", entry["id"]) == {"id": entry["id"], "text": text}

    with pytest.raises(KeyError):
        thinking_text(homes, "robot-1", entry["id"], exclude=frozenset(session_files(str(tmp_path))))
    with pytest.raises(KeyError):
        thinking_text(homes, "other-robot", entry["id"])
    with pytest.raises(KeyError):
        thinking_text(homes, "robot-1", "../../arbitrary-file")


@pytest.mark.parametrize("robot", ["w:robot-1", "w:cobot-1"])
def test_full_text_route_rejects_missing_ids_and_excluded_sessions(tmp_path, robot):
    session = tmp_path / "sessions/workspace/session-1"
    session.mkdir(parents=True)
    path = session / "session.v4.jsonl.zstd"
    message = {"content": [{"type": "reasoning", "text": "完整思考"}]}
    path.write_bytes(zstandard.ZstdCompressor().compress(_row("assistant/message", 1, {"step": 1, "message": message})))
    host = SimpleNamespace(chat=SimpleNamespace(config=SimpleNamespace(robot_home=tmp_path)), stale_sessions=frozenset(),
                           scenario={"robots": [robot, "w:other"]})
    state = _thinking(host)
    assert list(state) == [robot]
    entry = state[robot]["entries"][0]
    assert console_thinking_text(host, robot, entry["id"])["text"] == "完整思考"
    with pytest.raises(HttpError) as missing:
        console_thinking_text(host, "", "")
    assert missing.value.status == 400
    host.stale_sessions = frozenset(session_files(str(tmp_path)))
    with pytest.raises(HttpError) as excluded:
        console_thinking_text(host, robot, entry["id"])
    assert excluded.value.status == 404
    host.stale_sessions = frozenset()
    path.write_bytes(b"invalid compressed session")
    with pytest.raises(HttpError) as unreadable:
        console_thinking_text(host, robot, entry["id"])
    assert unreadable.value.status == 503


def test_entry_ids_survive_appends_but_do_not_alias_other_sessions(tmp_path):
    homes = {}
    for name in ["first", "second"]:
        home = tmp_path / name
        path = home / "sessions/workspace/session-1/session.v4.jsonl.zstd"
        path.parent.mkdir(parents=True)
        message = {"content": [{"type": "reasoning", "text": name}]}
        path.write_bytes(zstandard.ZstdCompressor().compress(_row("assistant/message", 1, {"step": 1, "message": message})))
        homes[name] = str(home)
    before = thinking_state(homes)
    first_id = before["first"]["entries"][0]["id"]
    second_id = before["second"]["entries"][0]["id"]
    assert first_id != second_id
    with pytest.raises(KeyError):
        thinking_text(homes, "second", first_id)
    path = tmp_path / "first/sessions/workspace/session-1/session.v4.jsonl.zstd"
    with path.open("ab") as stream:
        stream.write(zstandard.ZstdCompressor().compress(_row("step/start", 2, {"step": 2})))
    assert thinking_state(homes)["first"]["entries"][0]["id"] == first_id
    assert thinking_text(homes, "first", first_id)["text"] == "first"


@pytest.mark.parametrize("scenario", [None, {"robots": []}])
def test_thinking_without_a_loaded_robot_does_not_assign_a_session(tmp_path, scenario):
    host = SimpleNamespace(chat=SimpleNamespace(config=SimpleNamespace(robot_home=tmp_path)), scenario=scenario)
    assert _thinking_homes(host) == {}


def test_rsi_console_replays_every_public_call_in_order_and_resumes_from_cursor(tmp_path):
    session = tmp_path / "sessions/workspace/session-1/session.v4.jsonl.zstd"
    session.parent.mkdir(parents=True)
    fixture = Path(__file__).parents[1] / "dsh/test/snapshots/doro-decisions/session.v4.jsonl"
    compressor = zstandard.ZstdCompressor()
    session.write_bytes(compressor.compress(fixture.read_bytes()))
    robot = "w:robot-1"
    chat = SimpleNamespace(controller="rsi", config=SimpleNamespace(rsi_home=tmp_path),
                           turn_status=lambda _: (False, None, session.parent.name))
    host = SimpleNamespace(chat=chat, scenario={"robots": [robot]}, stale_sessions=frozenset())

    first = console_rsi_outputs(host, robot, "", "0")
    assert [entry["step"] for entry in first["entries"]] == list(range(1, 12))
    assert [b["name"] for b in first["entries"][1]["blocks"]] == ["Observe", "Exit"]
    assert first["entries"][-1]["blocks"][0]["name"] == "Exit"
    assert _thinking(host) == {}
    assert console_rsi_outputs(host, robot, first["session"], str(first["next"]))["entries"] == []

    text = "开头" + "正文" * 3000 + "结尾"
    arguments = '{"text":"<a>","precision":12345678901234567890}'
    blocks = [{"type": "text", "text": text}, {"type": "reasoning", "text": "private marker"},
              {"type": "tool-call", "name": "Execute", "arguments": arguments}]
    with session.open("ab") as stream:
        stream.write(compressor.compress(_row("assistant/attempt", 10, {"turn": 2, "step": 1, "stream": [
            {"type": "text-chunks", "index": 0, "texts": ["部分", "输出"]},
            {"type": "reasoning-chunks", "index": 1, "texts": ["private marker"]}]})))
        stream.write(compressor.compress(_row("assistant/message", 11, {"turn": 2, "step": 1, "interrupted": True,
            "message": {"source": {"model": "test-model"}, "content": blocks}})))
    page = console_rsi_outputs(host, robot, first["session"], str(first["next"]))
    assert page["entries"] == [
        {"turn": 2, "step": 1, "status": "incomplete", "blocks": [{"type": "text", "text": "部分输出"}]},
        {"turn": 2, "step": 1, "status": "interrupted", "model": "test-model", "blocks": [blocks[0], blocks[2]]}]
    assert console_rsi_outputs(host, robot, "another-session", str(first["next"]))["start"] == 0
    host.stale_sessions = frozenset(session_files(str(tmp_path)))
    assert console_rsi_outputs(host, robot, first["session"], "0")["session"] is None
    with pytest.raises(HttpError) as unknown:
        console_rsi_outputs(host, "w:other", "", "0")
    assert unknown.value.status == 404
