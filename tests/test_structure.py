"""Static checks on the package layout and the source code itself."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "upx_unpacker")
CORE = os.path.join(PACKAGE, "core")
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__"}
FORBIDDEN_MODULES = {"subprocess", "socket", "urllib", "http", "requests", "ftplib", "smtplib", "telnetlib", "tomllib"}
FORBIDDEN_NAMES = {"Self", "override", "ExceptionGroup", "UTC"}


def _sources(directory):
    for base, _, files in os.walk(directory):
        for name in sorted(files):
            if name.endswith(".py"):
                path = os.path.join(base, name)
                with open(path, encoding="utf-8") as handle:
                    yield path, handle.read()


PACKAGE_SOURCES = list(_sources(PACKAGE))
CORE_SOURCES = [(p, s) for p, s in PACKAGE_SOURCES if p.startswith(CORE + os.sep)]


def _ids(sources):
    return [os.path.relpath(path, ROOT) for path, _ in sources]


def test_layout():
    for rel in ("__init__.py", "plugin.json", "LICENSE", "README.md", "pyproject.toml", ".gitignore",
                "upx_unpacker/__init__.py", "upx_unpacker/plugin.py", "upx_unpacker/bn_adapter.py",
                "upx_unpacker/core/__init__.py", "tests/conftest.py",
                "tests/fake_binaryninja/binaryninja/__init__.py"):
        assert os.path.isfile(os.path.join(ROOT, rel)), rel
    for module in ("detect", "nrv", "filters", "pe_rebuild", "elf_rebuild", "imports"):
        assert os.path.isfile(os.path.join(CORE, module + ".py")), module


def test_entry_point_is_minimal():
    with open(os.path.join(ROOT, "__init__.py"), encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    (node,) = tree.body
    assert isinstance(node, ast.Try)
    imp = node.body[0]
    assert isinstance(imp, ast.ImportFrom) and imp.level == 1 and imp.module == "upx_unpacker.plugin"
    assert [h.type.id for h in node.handlers] == ["ImportError"]
    # Only a missing Binary Ninja is swallowed; every other import error is re-raised.
    (handler,) = node.handlers
    assert handler.name == "_exc"
    (check,) = handler.body
    assert isinstance(check, ast.If) and [type(n) for n in check.body] == [ast.Raise]
    assert "binaryninja" in ast.unparse(check.test) and "__package__" in ast.unparse(check.test)


@pytest.mark.parametrize("path,source", PACKAGE_SOURCES, ids=_ids(PACKAGE_SOURCES))
def test_sources_parse_as_python_310(path, source):
    ast.parse(source, filename=path, feature_version=(3, 10))


@pytest.mark.parametrize("path,source", PACKAGE_SOURCES, ids=_ids(PACKAGE_SOURCES))
def test_imports_are_relative_and_safe(path, source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top != "upx_unpacker", f"absolute import in {path}"
                assert top not in FORBIDDEN_MODULES, f"{top} imported in {path}"
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top = (node.module or "").split(".")[0]
            assert top != "upx_unpacker", f"absolute import in {path}"
            assert top not in FORBIDDEN_MODULES, f"{top} imported in {path}"
            if top == "typing":
                assert not {a.name for a in node.names} & FORBIDDEN_NAMES, path
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in FORBIDDEN_CALLS, f"{node.func.id}() in {path}"
        elif isinstance(node, ast.Attribute) and node.attr == "system" and isinstance(node.value, ast.Name):
            assert node.value.id != "os", f"os.system in {path}"


@pytest.mark.parametrize("path,source", CORE_SOURCES, ids=_ids(CORE_SOURCES))
def test_core_is_stdlib_only(path, source):
    tree = ast.parse(source)
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        for name in names:
            top = name.split(".")[0]
            assert top in stdlib and top != "binaryninja", f"{name} imported in {path}"
    assert "binaryninja" not in source


@pytest.mark.parametrize("path,source", PACKAGE_SOURCES, ids=_ids(PACKAGE_SOURCES))
def test_future_annotations(path, source):
    tree = ast.parse(source)
    body = [n for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    trivial = all(isinstance(n, ast.Assign) for n in body)
    if not trivial:
        assert "from __future__ import annotations" in source, path


def test_core_has_no_mutable_module_state():
    """Module-level tables are bound once to immutable values (tuples, frozensets, MappingProxyType)."""
    for path, source in CORE_SOURCES:
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                    continue
                value = node.value
                assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (
                    f"mutable module-level container in {path}:{node.lineno}"
                )
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                    assert value.func.id not in ("list", "dict", "set", "bytearray", "defaultdict"), (
                        f"{path}:{node.lineno}"
                    )
            assert not isinstance(node, (ast.For, ast.While)), f"import-time loop building state in {path}:{node.lineno}"
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Global), f"{path}:{node.lineno} uses global state"
