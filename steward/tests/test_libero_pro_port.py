"""Unit tests for LIBERO-PRO robot port instruction resolution."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

PORTS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports"
if str(PORTS_DIR) not in sys.path:
    sys.path.insert(0, str(PORTS_DIR))

from libero_pro_port import _resolve_instruction


def test_resolve_instruction_prefers_bddl_language_over_filename_task_language():
    # libero_10_task T0: BDDL goal/language is cream cheese, filename is alphabet soup.
    env_task0 = SimpleNamespace(language_instruction="put both the cream cheese and the tomato sauce in the basket")
    task_task0 = SimpleNamespace(language="put both the alphabet soup and the tomato sauce in the basket")
    assert _resolve_instruction(env_task0, task_task0) == (
        "put both the cream cheese and the tomato sauce in the basket"
    )

    # libero_spatial_lan T0: paraphrased language instruction must not be shadowed by filename.
    env_lan0 = SimpleNamespace(language_instruction="lift the black bowl between the plate and ramekin and set it on the plate")
    task_lan0 = SimpleNamespace(language="pick up the black bowl between the plate and the ramekin and place it on the plate")
    assert _resolve_instruction(env_lan0, task_lan0) == (
        "lift the black bowl between the plate and ramekin and set it on the plate"
    )


def test_resolve_instruction_falls_back_to_task_language_when_env_lang_missing():
    task = SimpleNamespace(language="  put the bowl on the plate  ")
    for env in (
        SimpleNamespace(),
        SimpleNamespace(language_instruction=None),
        SimpleNamespace(language_instruction=""),
        SimpleNamespace(language_instruction="   \n\t  "),
    ):
        assert _resolve_instruction(env, task) == "put the bowl on the plate"


def test_resolve_instruction_returns_empty_when_both_missing():
    assert _resolve_instruction(SimpleNamespace(), SimpleNamespace()) == ""
    assert _resolve_instruction(SimpleNamespace(language_instruction=" "), SimpleNamespace(language=None)) == ""
