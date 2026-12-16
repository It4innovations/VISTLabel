# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""The installation check run when VISTLabel starts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vistlabel.diagnostics import startup
from vistlabel.diagnostics.system import CheckResult
from vistlabel.segmentation.registry import build_registry
from vistlabel.settings import AppSettings


@pytest.fixture(autouse=True)
def _ffmpeg_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whether this machine has FFmpeg must not decide the tests below."""
    monkeypatch.setattr(
        startup, "check_ffmpeg", lambda ffmpeg_dir: CheckResult(status="ok", detail="ffmpeg")
    )
    monkeypatch.setattr(startup, "_check_torch_device", lambda settings: None)


def _settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    return AppSettings(workspace={"root": tmp_path / "workspace"}, **overrides)


def _check(settings: AppSettings) -> list[startup.StartupProblem]:
    return startup.check_startup(settings, build_registry(settings))


def _titles(problems: list[startup.StartupProblem]) -> list[str]:
    return [problem.title for problem in problems]


@pytest.mark.parametrize(
    ("installed", "minimum", "expected"),
    [
        ("2.5.1+cu121", "2.5", True),
        ("2.5", "2.5.0", True),
        ("5.13.9", "5.14", False),
        ("5.14.0rc1", "5.14", True),
        ("10.0", "9.9", True),
    ],
)
def test_version_at_least(installed: str, minimum: str, expected: bool) -> None:
    assert startup.version_at_least(installed, minimum) is expected


def test_parse_requirement_reads_name_and_minimum() -> None:
    requirement = startup.parse_requirement("uvicorn[standard]>=0.32")
    assert requirement == startup.Requirement(name="uvicorn", minimum="0.32")
    assert startup.parse_requirement("types-pycocotools") == startup.Requirement(
        name="types-pycocotools"
    )


def test_requirement_problems_names_missing_and_outdated_packages() -> None:
    problems = startup.requirement_problems(
        ["surely-not-an-installed-package>=1.0", "pydantic>=999", "pydantic>=2.0"]
    )
    assert problems == [
        "surely-not-an-installed-package>=1.0 is not installed",
        f"pydantic {startup._installed_version('pydantic')} is installed, >=999 is needed",
    ]


def test_the_core_requirements_of_this_checkout_are_met() -> None:
    assert startup.requirement_problems(startup._project_requirements()[None]) == []


def test_a_fresh_installation_without_models_is_an_error(tmp_path: Path) -> None:
    """The defaults: no model enabled, the fake backend off, SAM 3 default."""
    problems = _check(_settings(tmp_path))
    assert _titles(problems) == [
        "No segmentation backend can be used",
        "The default backend, SAM 3, cannot be used",
    ]
    assert problems[0].severity == "error"
    assert "models.sam3.enabled: false" in problems[1].detail


def test_no_problems_when_the_default_backend_works(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path, runtime={"enable_fake_backend": True, "default_backend": "fake"}
    )
    assert _check(settings) == []


def test_a_default_backend_that_is_not_offered(tmp_path: Path) -> None:
    """``default_backend: fake`` left in a config from before the fake
    backend became opt-in."""
    settings = _settings(
        tmp_path,
        runtime={"enable_fake_backend": False, "default_backend": "fake"},
        models={"sam21": {"enabled": True}},
    )
    titles = _titles(_check(settings))
    assert "runtime.default_backend 'fake' is not offered" in titles


def test_an_enabled_model_without_its_checkpoint(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        runtime={"default_backend": "sam21"},
        models={"sam21": {"enabled": True, "checkpoint": str(tmp_path / "missing")}},
    )
    problems = {p.title: p for p in _check(settings)}
    problem = problems["SAM 2.1 is enabled but cannot be used"]
    assert problem.severity == "warning"
    assert "download_models.py" in problem.detail
    # Enabled, so reported once as such -- not again as the default.
    assert not any("default backend" in title for title in problems)


def test_model_libraries_are_checked_only_with_a_model_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        startup,
        "_project_requirements",
        lambda: {None: [], "gpu": ["surely-not-an-installed-package>=1.0"]},
    )
    title = "Libraries for the segmentation models are missing or too old"
    fake = {"enable_fake_backend": True, "default_backend": "fake"}
    assert title not in _titles(_check(_settings(tmp_path, runtime=fake)))

    with_model = _check(_settings(tmp_path, runtime=fake, models={"sam3": {"enabled": True}}))
    problem = next(p for p in with_model if p.title == title)
    assert problem.detail == (
        "surely-not-an-installed-package>=1.0 is not installed. Run: pip install -e '.[gpu]'"
    )


def test_missing_ffmpeg_is_an_error_listed_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        startup,
        "check_ffmpeg",
        lambda ffmpeg_dir: CheckResult(status="missing", detail="ffmpeg not found on PATH"),
    )
    settings = _settings(tmp_path, runtime={"default_backend": "sam21"})
    problems = _check(settings)
    assert [p.severity for p in problems] == ["error", "error", "warning"]
    assert problems[0].title == "FFmpeg is not available: no project can be created from a video"
    assert problems[0].detail.startswith("ffmpeg not found on PATH.")
