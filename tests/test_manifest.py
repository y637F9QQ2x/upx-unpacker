from __future__ import annotations

import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
SERVER_VERSION_RE = re.compile(r"^v?(\d+)([.-](\d+))?([.-](\d+))?$")
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}


@pytest.fixture(scope="module")
def manifest():
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8") as handle:
        return handle.read()


def test_required_keys_and_types(manifest):
    for key, expected in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], expected), key
        assert not isinstance(manifest[key], bool), key
    assert manifest["pluginmetadataversion"] == 2


def test_name(manifest):
    name = manifest["name"]
    assert name == "UPX Unpacker"
    assert 0 < len(name) <= 64
    assert not any(word in name.lower() for word in FORBIDDEN_NAME_WORDS)


def test_type_api_and_platforms(manifest):
    assert manifest["type"] and set(manifest["type"]) <= ALLOWED_TYPES
    assert manifest["type"] == ["helper"]
    assert manifest["api"] == ["python3"]
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["installinstructions"]) == {"Darwin", "Linux", "Windows"}
    assert all(isinstance(text, str) and text for text in manifest["installinstructions"].values())
    assert set(manifest["installinstructions"].values()) == {
        "Install via the Extension Manager (Plugins > Manage Extensions)."
    }


def test_descriptions(manifest):
    assert manifest["description"] == "Unpack UPX-packed PE and ELF binaries"
    assert 0 < len(manifest["description"]) <= 50
    long = manifest["longdescription"]
    for command in ("Detect UPX", "Unpack to File...", "Unpack and Open...", "Mark Original Entry Point",
                    "Clear Annotations"):
        assert command in long
    assert "Not supported" in long and "CL1B" in long and "upx -d" in long
    # Shown by the Extension Manager instead of the README (whose relative links would break there).
    assert "## Features" in long and "## Usage" in long and 100 <= len(long) < 4000
    assert "Plugins > UPX Unpacker" in long and "Settings > UPX Unpacker" in long
    assert "No UPX code is used" in long and "not affiliated with or endorsed by" in long
    assert "Windows CE (arm/pe)" in long


def test_version(manifest):
    from upx_unpacker import __version__

    version = manifest["version"]
    assert version == "1.0.1" == __version__
    assert VERSION_RE.match(version) and SERVER_VERSION_RE.match(version)
    assert len(version) <= 16


def test_author_and_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert len(manifest["author"]) <= 128
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["dependencies"] == {}


def test_license_matches_file(manifest):
    text = _read("LICENSE")
    assert manifest["license"] == {"name": "MIT", "text": text}
    assert text.startswith("MIT License\n\nCopyright (c) 2026 Kazuma Matsumoto\n\nPermission is hereby granted")
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text
    assert text.rstrip().endswith("SOFTWARE.")


def test_root_files_exist():
    for name in ("plugin.json", "LICENSE", "README.md", "__init__.py", "pyproject.toml", ".gitignore",
                 ".gitattributes", ".github/workflows/ci.yml", ".github/workflows/release.yml",
                 "tests/corpus/PROVENANCE.md", "tests/corpus/manifest.json"):
        assert os.path.isfile(os.path.join(ROOT, name)), name


def _repository_files():
    skip = {".git", "__pycache__", ".pytest_cache", "htmlcov"}
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = sorted(name for name in subdirectories if name not in skip)
        for name in sorted(files):
            if name != ".coverage" and not name.endswith(".pyc"):
                yield os.path.join(directory, name)


def test_no_binary_fixtures_are_shipped():
    """The real-UPX corpus contains UPX's GPL loader code: it is opt-in and never part of the repository."""
    assert not os.path.exists(os.path.join(ROOT, "tests", "corpus", "samples"))
    for path in _repository_files():
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        assert os.path.getsize(path) <= 1 << 20, f"{rel} is larger than 1 MiB"
        if rel.startswith("tests/") and not rel.endswith(".py"):
            assert os.path.getsize(path) <= 64 * 1024, f"{rel} is a fixture larger than 64 KiB"
        with open(path, "rb") as handle:
            head = handle.read(8)
        assert not head.startswith((b"MZ", b"\x7fELF", b"\xfd7zXZ")), f"{rel} is a binary or packed file"
        if rel.endswith((".py", ".md", ".json", ".toml", ".yml", ".sh", ".txt", "LICENSE")):
            with open(path, "rb") as handle:
                assert b"\x00" not in handle.read(), f"{rel} contains NUL bytes"


PERSONAL_PATHS = re.compile(r"(?i)[a-z]:[\\/]+(users|tools|documents and settings)[\\/]|/home/[a-z]|/Users/[A-Za-z]")


def test_no_personal_or_machine_paths_are_shipped():
    for path in _repository_files():
        with open(path, "rb") as handle:
            text = handle.read().decode("utf-8", "replace")
        assert not PERSONAL_PATHS.search(text), os.path.relpath(path, ROOT)


def test_gitattributes_forces_lf():
    assert _read(".gitattributes").split() == ["*", "text=auto", "eol=lf"]


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage",
            "htmlcov/"} <= entries


def test_pytest_configuration():
    text = _read("pyproject.toml")
    assert text.split("\n")[0] == "# UPX Unpacker is a Binary Ninja plugin, not an installable Python distribution."
    assert "[project]" not in text
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text
    assert "branch = true" in text and "fail_under = 90" in text


def test_ci_runs_the_full_matrix_with_coverage():
    ci = _read(os.path.join(".github", "workflows", "ci.yml"))
    for needle in ("ubuntu-latest", "windows-latest", "macos-latest", '"3.10"', '"3.11"', '"3.12"', '"3.13"',
                   "coverage run", "coverage report"):
        assert needle in ci, needle
    release = _read(os.path.join(".github", "workflows", "release.yml"))
    assert "Vector35/plugin_actions@v1" in release and "workflow_dispatch" in release


def test_readme_mentions_only_supported_methods():
    readme = _read("README.md")
    for claim in ("NRV2B", "NRV2D", "NRV2E", "LZMA", "PE", "ELF"):
        assert claim in readme
    assert "CL1B" in readme  # documented as not supported


def test_readme_documents_commands_settings_and_limits():
    readme = _read("README.md")
    from upx_unpacker.plugin import COMMANDS, SETTINGS

    for name, *_ in COMMANDS:
        assert f"`{name.split(chr(92), 1)[1]}`" in readme
    for key, schema in SETTINGS:
        assert f"`{key}`" in readme and schema["title"] in readme
    for topic in ("## Limitations", "## Installation", "Transform", "INCOMPLETE", "tests/corpus", "android-shlib",
                  "arm/pe", "DT_INIT_ARRAY", "filter guessed"):
        assert topic in readme
    assert "clean-room" not in readme
    assert "loader code where" not in readme  # the filter is not read from UPX's loader code


def test_readme_gives_menu_paths_and_test_options():
    readme = _read("README.md")
    from upx_unpacker.plugin import COMMANDS

    assert "Plugins > UPX Unpacker" in readme
    for name, *_ in COMMANDS:
        assert f"Plugins > UPX Unpacker > `{name.split(chr(92), 1)[1]}`" in readme
    assert "All work runs in a cancellable" not in readme  # the Transform and Clear Annotations do not
    assert "UPX_UNPACKER_REAL_BINARIES" in readme and "UPX_UNPACKER_PERF" in readme
    assert "UPX_UNPACKER_CORPUS" in readme
    assert "python -m coverage run -m pytest tests/ -v" in readme and "python -m coverage report" in readme
    assert "tests/corpus/PROVENANCE.md" in readme


def test_readme_credits_the_prior_art():
    readme = _read("README.md")
    assert "## Prior art" in readme
    assert readme.index("## Limitations") < readme.index("## Prior art") < readme.index("## Development")
    prior_art = readme[readme.index("## Prior art") : readme.index("## Development")]
    for credit in ("github.com/upx/upx", "Oberhumer", "Molnar", "Reiser", "GPL-2.0-or-later", "UCL",
                   "LZMA SDK", "Igor Pavlov", "github.com/Vector35/unpacme", "github.com/unipacker/unipacker",
                   "No code from these projects is used; this implementation follows the public",
                   "not affiliated with or endorsed by"):
        assert credit in " ".join(prior_art.split()), credit


def test_readme_makes_no_superiority_claims():
    readme = " ".join(_read("README.md").lower().split())
    for claim in ("the first", "the only", "best", "better than", "faster than", "superior", "unlike other",
                  "clean-room", "clean room"):
        assert claim not in readme, claim


def test_readme_license_section_and_ending():
    readme = _read("README.md")
    assert readme.endswith("\n\nMIT, see [LICENSE](LICENSE).\n")
    assert "Kazuma Matsumoto" not in readme
    license_section = readme[readme.index("## License") :]
    assert "bundles no third-party code or data" in license_section and "tests/corpus/PROVENANCE.md" in license_section


def test_corpus_provenance_is_clean():
    text = _read(os.path.join("tests", "corpus", "PROVENANCE.md"))
    assert "not distributed" in text and "GPL-2.0-or-later" in text and "UPX_UNPACKER_CORPUS" in text
    manifest = json.loads(_read(os.path.join("tests", "corpus", "manifest.json")))
    assert len(manifest["samples"]) == 42 and "not distributed" in manifest["about"]
    assert all("/" not in entry["file"] and entry["file"].endswith(".xz") for entry in manifest["samples"])
