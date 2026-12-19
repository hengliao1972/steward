"""Regression checks for robosuite's Windows-only DLL load and LIBERO arena style paths."""

import ctypes
from importlib.machinery import ModuleSpec
from pathlib import PureWindowsPath
import sys
from types import ModuleType
from xml.etree import ElementTree

import pytest

from steward import windows_libero


@pytest.mark.parametrize("failure", [False, True])
def test_libero_resolves_only_robosuites_mujoco_dll(monkeypatch, tmp_path, failure):
    """The private selector takes effect before import and the normal DLL loader is restored."""
    class Model:
        def resolve_asset_dependency(self):
            self.asset = ElementTree.fromstring(r'<asset><texture file="C:\cache\table.png"/></asset>')

    class Models(ModuleType):
        def __getattr__(self, name):
            if name != "MujocoXML":
                raise AttributeError(name)
            assert not sys.modules["robosuite.macros_private"].MUJOCO_GPU_RENDERING
            ctypes.WinDLL(str(tmp_path / "utils" / "mujoco.dll"))
            ctypes.WinDLL(str(tmp_path / "other.dll"))
            if failure:
                raise OSError("DLL load failed")
            return Model

    spec = ModuleSpec("robosuite", None, origin=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(windows_libero, "find_spec", lambda name: spec)
    monkeypatch.setattr(windows_libero, "Path", PureWindowsPath)
    monkeypatch.setitem(sys.modules, "robosuite.models.base", Models("robosuite.models.base"))
    monkeypatch.setitem(sys.modules, "robosuite.macros_private", None)
    mujoco = ModuleType("mujoco")
    mujoco.__file__ = str(tmp_path / "mujoco" / "__init__.py")
    monkeypatch.setitem(sys.modules, "mujoco", mujoco)
    loaded = []

    def original(path):
        loaded.append(PureWindowsPath(path))

    monkeypatch.setattr(ctypes, "WinDLL", original, raising=False)
    if failure:
        with pytest.raises(OSError, match="DLL load failed"):
            windows_libero.prepare("libero", tmp_path)
    else:
        windows_libero.prepare("libero", tmp_path)
        model = Model()
        model.resolve_asset_dependency()
        assert model.asset[0].get("file") == "C:/cache/table.png"
    assert ctypes.WinDLL is original
    assert loaded == [PureWindowsPath(tmp_path, "mujoco/mujoco.dll"), PureWindowsPath(tmp_path, "other.dll")]
