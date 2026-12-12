"""Load the plugin exactly as Binary Ninja does: the repository folder imported as a package.

Vector35 chooses the install folder name, so the entry point is imported under a
random package name here; an absolute import of the inner package would either
fail or load a second copy under the plain name, which the tests detect.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = next(
    entry.name
    for entry in os.scandir(ROOT)
    if entry.is_dir() and os.path.isfile(os.path.join(entry.path, "plugin.py"))
)


def _load_entry(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _unload(name: str) -> None:
    for module_name in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module_name]


def _plain_package_modules():
    return {m for m in sys.modules if m == PACKAGE_DIR or m.startswith(PACKAGE_DIR + ".")}


def test_package_directory_name():
    assert PACKAGE_DIR == "upx_unpacker"


def test_entry_point_registers_under_a_random_package_name():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    before = _plain_package_modules()
    try:
        _load_entry(name)
        plugin = sys.modules[f"{name}.{PACKAGE_DIR}.plugin"]
        for sub in ("bn_adapter", "core.nrv", "core.detect", "core.unpack", "core.filters", "core.imports"):
            assert f"{name}.{PACKAGE_DIR}.{sub}" in sys.modules, sub
        assert _plain_package_modules() == before

        names = [command.name for command in bn.PluginCommand.registered]
        assert names == [entry[0] for entry in plugin.COMMANDS]
        assert names == [
            "UPX Unpacker\\Detect UPX",
            "UPX Unpacker\\Unpack to File...",
            "UPX Unpacker\\Unpack and Open...",
            "UPX Unpacker\\Mark Original Entry Point",
            "UPX Unpacker\\Clear Annotations",
        ]
        assert all(command.kind == "view" and command.description for command in bn.PluginCommand.registered)
        assert bn.Settings.groups == {"upx_unpacker": "UPX Unpacker"}
        assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
        assert bn.Settings.rejected == []
        assert [t.name for t in bn.Transform._registered] == ["UPX"]

        # A second call is a no-op.
        assert plugin.register() is False
        assert len(bn.PluginCommand.registered) == 5
        assert len(bn.Transform._registered) == 1
    finally:
        _unload(name)


def test_every_registered_command_has_a_safe_validity_check():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    try:
        _load_entry(name)
        plain = bn.FakeBinaryView(b"\x00" * 16)
        packed = bn.FakeBinaryView(b"\x00" * 16 + b"UPX!" + b"\x00" * 16)
        valid = {
            command.name.split("\\", 1)[1]: (command.is_valid(plain), command.is_valid(packed))
            for command in bn.PluginCommand.registered
        }
        # Detect works on anything; the unpack commands only appear for files that look packed;
        # Clear only once this plugin stored something in the view.
        assert valid == {
            "Detect UPX": (True, True),
            "Unpack to File...": (False, True),
            "Unpack and Open...": (False, True),
            "Mark Original Entry Point": (False, True),
            "Clear Annotations": (False, False),
        }
        for command in bn.PluginCommand.registered:
            assert command.is_valid(None) is False
    finally:
        _unload(name)


def test_entry_point_swallows_import_error_without_binary_ninja(monkeypatch):
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # makes "import binaryninja" raise ImportError
    try:
        module = _load_entry(name)
        assert module.__name__ == name
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)


def test_entry_point_reports_other_import_errors(monkeypatch):
    """A broken dependency must not make the plugin vanish silently (bn_adapter imports tempfile)."""
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, "tempfile", None)
    try:
        with pytest.raises(ImportError) as info:
            _load_entry(name)
        assert info.value.name == "tempfile"
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)
