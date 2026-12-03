# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""The version shown to operators comes from the code that runs: the
checkout's pyproject.toml (an editable install's metadata goes stale after
a pull across a release), plus the commit."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from vistlabel import __version__, version


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    # Held here: a test may monkeypatch the module attributes away.
    cached = (version.package_version, version.source_revision)
    for function in cached:
        function.cache_clear()
    yield
    for function in cached:
        function.cache_clear()


def _pyproject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(version, "_CHECKOUT_PYPROJECT", path)


def test_package_version_reads_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pyproject(tmp_path, monkeypatch, '[project]\nname = "vistlabel"\nversion = "7.8.9"\n')

    assert version.package_version() == "7.8.9"


@pytest.mark.parametrize(
    "text",
    [
        '[project]\nname = "something-else"\nversion = "7.8.9"\n',
        "[project\nbroken",
        '[tool.other]\nversion = "7.8.9"\n',
    ],
)
def test_package_version_falls_back_to_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    _pyproject(tmp_path, monkeypatch, text)

    assert version.package_version() == __version__


def test_package_version_without_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(version, "_CHECKOUT_PYPROJECT", tmp_path / "missing.toml")

    assert version.package_version() == __version__


def test_label_adds_the_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(version, "package_version", lambda: "1.2.3")
    monkeypatch.setattr(version, "source_revision", lambda: "abc1234-dirty")
    assert version.version_label() == "1.2.3 (abc1234-dirty)"

    monkeypatch.setattr(version, "source_revision", lambda: None)
    assert version.version_label() == "1.2.3"


def test_source_revision_is_none_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(version, "_git", lambda *args: None)

    assert version.source_revision() is None
