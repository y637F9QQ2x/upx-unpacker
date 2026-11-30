"""Test bootstrap.

The fake ``binaryninja`` package must win every import, so any real
``binaryninja`` modules are evicted from ``sys.modules`` and the fake package
directory is put at the front of ``sys.path`` before anything else is
imported.  The repository root (for ``upx_unpacker``) and this directory (for
the fixture helpers) follow.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAKE_BN = os.path.join(HERE, "fake_binaryninja")

for _name in [m for m in list(sys.modules) if m.split(".", 1)[0] in ("binaryninja", "binaryninjaui")]:
    del sys.modules[_name]
for _path in (HERE, ROOT, FAKE_BN):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import binaryninja  # noqa: E402  (must resolve to the fake package)
import pytest  # noqa: E402

assert os.path.dirname(os.path.dirname(os.path.abspath(binaryninja.__file__))) == FAKE_BN, (
    "tests must run against the fake binaryninja package"
)


@pytest.fixture(autouse=True)
def _fresh_fake_binaryninja():
    """Reset all recorded fake-BN state around every test."""
    binaryninja._reset()
    yield
    binaryninja._reset()


@pytest.fixture
def bn():
    return binaryninja


@pytest.fixture
def plugin(monkeypatch):
    """The plugin module, freshly registered against the fake API."""
    from upx_unpacker import plugin as module

    monkeypatch.setattr(module, "_REGISTERED", False)
    assert module.register() is True
    return module
