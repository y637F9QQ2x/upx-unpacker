"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_DIR`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "upx_unpacker"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_DIR"):
        yield Path(os.environ["BN_PYTHON_DIR"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

#: (real module, fake owner, function name)
MODULE_FUNCTIONS = [
    ("log.py", fake, "log_info"),
    ("log.py", fake, "log_warn"),
    ("log.py", fake, "log_error"),
    ("__init__.py", fake, "core_ui_enabled"),
    ("mainthread.py", fake, "execute_on_main_thread"),
    ("mainthread.py", fake, "is_main_thread"),
    ("interaction.py", fake.interaction, "get_save_filename_input"),
    ("interaction.py", fake.interaction, "show_message_box"),
    ("interaction.py", fake.interaction, "show_markdown_report"),
]
#: (real module, real class, fake class name): methods the plugin or the fakes rely on.
CLASS_METHODS = {
    ("settings.py", "Settings", "Settings"): ["__init__", "register_group", "register_setting", "contains", "get_bool",
                                              "get_integer", "get_string", "set_bool", "set_integer", "set_string"],
    ("plugin.py", "PluginCommand", "PluginCommand"): ["register", "register_for_address", "register_for_function"],
    ("plugin.py", "BackgroundTaskThread", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("plugin.py", "BackgroundTask", "BackgroundTaskThread"): ["finish", "cancel"],
    ("transform.py", "Transform", "Transform"): ["register", "perform_decode", "decode"],
    ("binaryview.py", "BinaryView", "BinaryView"): [
        "is_valid_offset", "read", "write", "get_comment_at", "set_comment_at", "get_symbol_at", "define_user_symbol",
        "define_auto_symbol", "undefine_user_symbol", "store_metadata", "query_metadata", "remove_metadata",
        "get_functions_at", "create_tag_type", "get_tag_type", "add_tag", "get_tags", "get_tags_at",
        "remove_user_data_tag", "remove_user_data_tags_of_type", "navigate", "undoable_transaction",
        "begin_undo_actions", "commit_undo_actions",
    ],
    ("filemetadata.py", "FileMetadata", "FileMetadata"): ["navigate"],
    ("types.py", "Symbol", "Symbol"): ["__init__"],
}
#: (real module, real class): properties and class attributes the plugin reads.
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "length", "entry_point", "view_type", "parent_view", "symbols",
                                      "file", "tags"],
    ("filemetadata.py", "FileMetadata"): ["filename", "original_filename", "raw", "session_id", "view"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
    ("transform.py", "Transform"): ["transform_type", "name", "long_name", "group"],
    ("binaryview.py", "Tag"): ["type", "data"],
    ("binaryview.py", "TagType"): ["name"],
    ("types.py", "CoreSymbol"): ["name", "address", "auto"],
}
ENUMS = ["TransformType", "MessageBoxButtonSet", "MessageBoxIcon", "MessageBoxButtonResult", "SymbolType"]
#: Optional APIs looked up with ``getattr`` as fallbacks for older releases; absent from BN 6.0 by design.
LEGACY_BV_MEMBERS = {"create_user_data_tag"}


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return [n for n in names + [a.arg for a in args.kwonlyargs] if n != "handle"]


def _fake_params(func):
    params = [p.name for p in inspect.signature(func).parameters.values()
              if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    return params


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _function(body, name):
    return next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)


def _members(cls_node):
    names = {n.name for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    names |= {n.target.id for n in cls_node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    for node in cls_node.body:
        if isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


@pytest.mark.parametrize("module, owner, name", MODULE_FUNCTIONS, ids=[n for _, _, n in MODULE_FUNCTIONS])
def test_module_functions(module, owner, name):
    real = _function(_tree(module).body, name)
    assert _fake_params(getattr(owner, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, fake_cls, name",
                         [(m, c, f, n) for (m, c, f), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, fake_cls, name):
    # Every parameter the fake accepts lines up, by position and name, with the real one.
    real = _real_params(_function(_class(_tree(module), cls).body, name))
    method = inspect.getattr_static(getattr(fake, fake_cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    assert params == real[: len(params)], (params, real)


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    assert name in _members(_class(_tree(module), cls)), f"{cls}.{name} is not defined by the real API"


def test_the_fake_view_and_file_have_the_attributes_the_plugin_reads():
    view = fake.make_view(b"\x00" * 16)
    for name in CLASS_ATTRIBUTES[("binaryview.py", "BinaryView")]:
        assert hasattr(view, name), name
    for name in CLASS_ATTRIBUTES[("filemetadata.py", "FileMetadata")]:
        assert hasattr(view.file, name), name
    task = fake.BackgroundTaskThread("x", True)
    assert hasattr(task, "progress") and hasattr(task, "cancelled")
    for name in CLASS_ATTRIBUTES[("transform.py", "Transform")]:
        assert hasattr(fake.Transform, name), name


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def _parsed_sources():
    return [ast.parse(source.read_text(encoding="utf-8")) for source in SOURCES]


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = set()
    for tree in _parsed_sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "binaryninja":
                used.add(node.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == "binaryninja" \
                    and isinstance(node.args[1], ast.Constant):
                used.add(node.args[1].value)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Transform", "TransformType", "log_info",
                    "interaction", "execute_on_main_thread"}
    submodules = {name for name in used if (API / f"{name}.py").is_file()}  # e.g. binaryninja.interaction
    assert used - submodules <= _exported_names(), (used - submodules) - _exported_names()
    assert used <= set(dir(fake)), used - set(dir(fake))


def _bv_members_used():
    used = set()
    for tree in _parsed_sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bv":
                used.add(node.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == "bv" and \
                    isinstance(node.args[1], ast.Constant):
                used.add(node.args[1].value)
    return used


def test_bv_members_the_plugin_uses_exist_in_the_real_api():
    """Every ``bv.<member>`` (also through ``getattr(bv, "...")``) is a real BinaryView member."""
    used = _bv_members_used()
    defined = _members(_class(_tree("binaryview.py"), "BinaryView"))
    assert {"get_tags", "remove_user_data_tag", "add_tag", "get_tags_at", "store_metadata"} <= used
    assert used - LEGACY_BV_MEMBERS <= defined, (used - LEGACY_BV_MEMBERS) - defined
    assert LEGACY_BV_MEMBERS.isdisjoint(defined), "a legacy fallback is in the real API now: check it"


def test_bv_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of direct ``bv.<method>(...)`` calls fit the real parameter lists."""
    real = _class(_tree("binaryview.py"), "BinaryView")
    seen = set()
    for tree in _parsed_sources():
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bv"):
                continue
            name = node.func.attr
            params = _real_params(_function(real.body, name))
            seen.add(name)
            assert len(node.args) <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"set_comment_at", "store_metadata", "define_user_symbol"} <= seen


def test_binaryninja_call_sites_fit_the_real_signatures():
    targets = {
        ("log_info",): ("log.py", None, "log_info"),
        ("log_warn",): ("log.py", None, "log_warn"),
        ("log_error",): ("log.py", None, "log_error"),
        ("interaction", "show_message_box"): ("interaction.py", None, "show_message_box"),
        ("interaction", "show_markdown_report"): ("interaction.py", None, "show_markdown_report"),
        ("interaction", "get_save_filename_input"): ("interaction.py", None, "get_save_filename_input"),
        ("PluginCommand", "register"): ("plugin.py", "PluginCommand", "register"),
        ("Settings",): ("settings.py", "Settings", "__init__"),
    }
    seen = set()
    for tree in _parsed_sources():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            parts = []
            func = node.func
            while isinstance(func, ast.Attribute):
                parts.insert(0, func.attr)
                func = func.value
            if not (isinstance(func, ast.Name) and func.id == "binaryninja") or tuple(parts) not in targets:
                continue
            module, cls, function = targets[tuple(parts)]
            seen.add(tuple(parts))
            body = _class(_tree(module), cls).body if cls else _tree(module).body
            params = _real_params(_function(body, function))
            assert len(node.args) <= len(params), (parts, params)
            assert all(k.arg in params for k in node.keywords), (parts, params)
    assert set(targets) <= seen, set(targets) - seen


def test_the_tag_api_clear_annotations_relies_on():
    real = _class(_tree("binaryview.py"), "BinaryView")
    assert _real_params(_function(real.body, "get_tags")) == ["auto"]
    assert _real_params(_function(real.body, "remove_user_data_tag")) == ["addr", "tag"]
    assert _real_params(_function(real.body, "add_tag")) == ["addr", "tag_type_name", "data", "user"]
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert "getter(auto=False)" in adapter and "remover(address, tag)" in adapter


def test_the_transform_subclass_matches_the_real_base():
    real = _class(_tree("transform.py"), "Transform")
    assert _real_params(_function(real.body, "perform_decode")) == ["data", "params"]
    assert "DecodeTransform" in {t.targets[0].id for t in _class(_tree("enums.py"), "TransformType").body
                                 if isinstance(t, ast.Assign)}
