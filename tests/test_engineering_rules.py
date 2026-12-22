"""Static checks of the suite's engineering rules (no plugin code is executed).

The layout, Python 3.10 grammar, relative imports and core purity are checked
in ``test_structure.py``; this module adds the forbidden calls and modules,
the one allowed file deletion, the core's no-file-I/O rule and the opt-in
rule for elapsed-time asserts in the tests.
"""

from __future__ import annotations

import ast
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "upx_unpacker")


def _python_files(base: str) -> list:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(name for name in subdirectories if name not in ("__pycache__", ".pytest_cache"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return found


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list:
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or ""))
    return result


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {"subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc",
                     "requests", "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio"}
#: os functions that start or replace processes, or delete files.
DANGEROUS_OS = {"system", "popen", "startfile", "fork", "forkpty", "posix_spawn", "posix_spawnp",
                "remove", "unlink", "rmdir", "removedirs"}
DANGEROUS_OS_PREFIXES = ("spawn", "exec")
"""os.spawn* and os.exec* in all their variants."""
DELETE_ALLOWED = {(os.path.join(PACKAGE, "bn_adapter.py"), "_discard_temporary")}
"""The one function that may delete a file: the temporary file write_output itself created."""


def _calls_by_function(tree: ast.AST) -> list:
    """``(name of the innermost enclosing function or None, call)`` for every call."""
    found = []

    def visit(node: ast.AST, function) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            if isinstance(child, ast.Call):
                found.append((function, child))
            visit(child, function)

    visit(tree, None)
    return found


def test_the_checked_files_exist():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {"__init__.py", "upx_unpacker/bn_adapter.py", "upx_unpacker/plugin.py",
            "upx_unpacker/core/unpack.py"} <= names
    assert len(CORE_FILES) >= 10


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_or_network(path):
    tree = _tree(path)
    for level, module in _imports(tree):
        assert level or module.split(".")[0] not in DANGEROUS_MODULES, f"{_rel(path)} imports {module}"
    for function, node in _calls_by_function(tree):
        func = node.func
        if isinstance(func, ast.Name):
            assert func.id not in DANGEROUS_CALLS, f"{_rel(path)}:{node.lineno} calls {func.id}"
        if not isinstance(func, ast.Attribute):
            continue
        is_os = isinstance(func.value, ast.Name) and func.value.id == "os"
        if is_os and (func.attr in DANGEROUS_OS or func.attr.startswith(DANGEROUS_OS_PREFIXES)):
            assert (path, function) in DELETE_ALLOWED and func.attr == "unlink", (
                f"{_rel(path)}:{node.lineno} calls os.{func.attr} in {function}"
            )
        if not is_os:  # pathlib.Path.unlink, shutil.rmtree and the like
            assert func.attr not in ("unlink", "rmtree", "rmdir"), f"{_rel(path)}:{node.lineno} deletes files"
        if isinstance(func.value, ast.Name) and func.value.id == "importlib":
            assert func.attr != "import_module", f"{_rel(path)}:{node.lineno}"


def test_the_delete_allowlist_is_used():
    """The allowed deletion exists, is os.unlink, and sits in the allowlisted function only."""
    ((path, name),) = DELETE_ALLOWED
    calls = [
        (function, node.func.attr)
        for function, node in _calls_by_function(_tree(path))
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "os"
    ]
    assert (name, "unlink") in calls
    assert [entry for entry in calls if entry[1] in DANGEROUS_OS] == [(name, "unlink")]


def test_the_deletion_rule_rejects_deletions_elsewhere():
    """The check above really sees deletions outside the allowlisted function."""
    tree = ast.parse("import os\ndef write_output(p):\n    os.unlink(p)\n")
    offending = [
        (function, node.func.attr)
        for function, node in _calls_by_function(tree)
        if isinstance(node.func, ast.Attribute) and node.func.attr in DANGEROUS_OS
    ]
    assert offending == [("write_output", "unlink")]
    assert (os.path.join(PACKAGE, "bn_adapter.py"), "write_output") not in DELETE_ALLOWED


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    tree = _tree(path)
    for level, module in _imports(tree):
        if not level:
            assert module.split(".")[0] not in ("os", "io", "pathlib", "shutil", "tempfile", "glob"), (
                f"{_rel(path)} imports {module}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open", f"{_rel(path)}:{node.lineno} opens a file"
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("write_text", "write_bytes", "read_text", "read_bytes", "mkdir"), _rel(path)


TEST_FILES = _python_files(os.path.dirname(os.path.abspath(__file__)))
_CLOCKS = {"monotonic", "process_time", "perf_counter", "time", "monotonic_ns", "process_time_ns", "perf_counter_ns"}
#: Names that hold a measured duration or a seconds budget in this suite's tests.
_TIMING_NAMES = {"elapsed", "slowest", "BOUND"}


def _unguarded_clock_asserts(tree: ast.AST) -> list:
    """Lines of asserts on a clock or a duration outside an ``UPX_UNPACKER_PERF`` guard."""
    found = []

    def timing(node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and sub.attr in _CLOCKS and isinstance(sub.value, ast.Name) \
                    and sub.value.id == "time":
                return True
            if isinstance(sub, ast.Attribute) and sub.attr in _TIMING_NAMES:
                return True
            if isinstance(sub, ast.Name) and sub.id in _TIMING_NAMES:
                return True
        return False

    def is_guard(test: ast.AST) -> bool:
        dump = ast.dump(test)
        return "UPX_UNPACKER_PERF" in dump or any(isinstance(n, ast.Name) and n.id == "PERF" for n in ast.walk(test))

    def visit(node: ast.AST, guarded: bool) -> None:
        if isinstance(node, ast.Assert) and not guarded and timing(node):
            found.append(node.lineno)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(is_guard(d) for d in node.decorator_list):
            guarded = True  # skipif(not os.environ.get("UPX_UNPACKER_PERF"))
        if isinstance(node, ast.If) and is_guard(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, guarded)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    visit(tree, False)
    return found


def test_the_guard_check_finds_clock_and_duration_asserts():
    bare = ast.parse("import time\nstarted = time.process_time()\nassert time.process_time() - started < 30\n")
    duration = ast.parse("assert timer.elapsed < BOUND\nassert peak < 8 and elapsed < BOUND\nassert slowest < 5.0\n")
    gated = ast.parse('import os, time\nif os.environ.get("UPX_UNPACKER_PERF"):\n    assert time.process_time() < 30\n'
                      "if PERF:\n    assert timer.elapsed < BOUND\n")
    skipped = ast.parse('@pytest.mark.skipif(not os.environ.get("UPX_UNPACKER_PERF"), reason="perf")\n'
                        "def test_x():\n    assert timer.elapsed < 5.0\n")
    assert _unguarded_clock_asserts(bare) == [3] and _unguarded_clock_asserts(duration) == [1, 2, 3]
    assert _unguarded_clock_asserts(gated) == [] and _unguarded_clock_asserts(skipped) == []


@pytest.mark.parametrize("path", TEST_FILES, ids=_rel)
def test_no_elapsed_time_assert_runs_by_default(path):
    # Shared CI runners under coverage are several times slower: timing checks are opt-in (UPX_UNPACKER_PERF).
    assert _unguarded_clock_asserts(_tree(path)) == [], _rel(path)
