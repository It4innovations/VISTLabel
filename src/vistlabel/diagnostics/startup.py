# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""What is wrong with this installation, checked once when VISTLabel starts.

A missing library or model otherwise surfaces only when someone uses it --
a segmentation that fails, a backend greyed out in a list -- or, worse, not
at all. These checks run when the server starts; the result is logged and
shown at the top of the Projects page, so a broken installation is noticed
before anyone annotates with it.

Every check reports, none raises: the application must start either way.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import os
import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from vistlabel.diagnostics.system import check_ffmpeg, check_filesystem, check_python

if TYPE_CHECKING:
    from fastapi import FastAPI

    from vistlabel.segmentation.registry import BackendRegistry
    from vistlabel.settings import AppSettings

logger = logging.getLogger(__name__)

Severity = Literal["error", "warning"]

#: The backends that need the 'gpu' extra (PyTorch, transformers, ...).
MODEL_BACKEND_IDS = ("sam21", "sam3", "yolo_sam")

#: Distributions that provide the same import as a requirement and are as
#: good as it (OpenCV ships as several wheels, all installing ``cv2``).
_EQUIVALENT_DISTRIBUTIONS = {
    "opencv-python-headless": (
        "opencv-python",
        "opencv-contrib-python",
        "opencv-contrib-python-headless",
    ),
}

_REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*"
    r"(?:>=\s*(?P<minimum>[0-9][^\s,;]*))?"
)
_EXTRA_MARKER = re.compile(r"""extra\s*==\s*["']([^"']+)["']""")
_RELEASE = re.compile(r"\d+(?:\.\d+)*")


class StartupProblem(BaseModel):
    severity: Severity
    #: What is wrong, in a few words.
    title: str
    #: Why, and what to do about it.
    detail: str


class Requirement(BaseModel):
    name: str
    minimum: str | None = None


def _project_requirements() -> dict[str | None, list[str]]:
    """The requirement strings by extra (``None`` for the core ones). From
    ``pyproject.toml`` when running from a checkout -- a ``git pull`` can
    raise a minimum without anyone reinstalling, and the installed metadata
    would still state the old one -- else from the installed package."""
    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    try:
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        if project.get("name") == "vistlabel":
            groups: dict[str | None, list[str]] = {None: list(project.get("dependencies", []))}
            for extra, requirements in project.get("optional-dependencies", {}).items():
                groups[extra] = list(requirements)
            return groups
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    groups = {}
    for requirement in importlib.metadata.requires("vistlabel") or []:
        specification, _, marker = requirement.partition(";")
        extra = _EXTRA_MARKER.search(marker)
        groups.setdefault(extra.group(1) if extra else None, []).append(specification)
    return groups


def parse_requirement(text: str) -> Requirement | None:
    """Name and ``>=`` minimum of a requirement string; other specifiers
    (none are used today) are checked for presence only."""
    match = _REQUIREMENT.match(text)
    if match is None:
        return None
    return Requirement(name=match["name"], minimum=match["minimum"])


def _release(version: str) -> tuple[int, ...]:
    """``2.5.1+cu121`` -> ``(2, 5, 1)``: the numeric release only, enough
    to compare against a ``>=`` minimum."""
    match = _RELEASE.match(version)
    return tuple(int(part) for part in match.group().split(".")) if match else ()


def version_at_least(installed: str, minimum: str) -> bool:
    have, need = _release(installed), _release(minimum)
    width = max(len(have), len(need))
    return have + (0,) * (width - len(have)) >= need + (0,) * (width - len(need))


def _installed_version(name: str) -> str | None:
    for candidate in (name, *_EQUIVALENT_DISTRIBUTIONS.get(name.lower(), ())):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def requirement_problems(requirements: list[str]) -> list[str]:
    """One line per requirement that is not installed or is too old."""
    problems = []
    for text in requirements:
        requirement = parse_requirement(text)
        if requirement is None:
            continue
        installed = _installed_version(requirement.name)
        needed = f">={requirement.minimum}" if requirement.minimum else ""
        if installed is None:
            problems.append(f"{requirement.name}{needed} is not installed")
        elif requirement.minimum and not version_at_least(installed, requirement.minimum):
            problems.append(f"{requirement.name} {installed} is installed, {needed} is needed")
    return problems


def _model_backends_enabled(settings: AppSettings) -> list[str]:
    models = settings.models
    enabled = {
        "sam21": models.sam21.enabled,
        "sam3": models.sam3.enabled,
        "yolo_sam": models.yolo_sam.enabled,
    }
    return [backend_id for backend_id in MODEL_BACKEND_IDS if enabled[backend_id]]


def _check_torch_device(settings: AppSettings) -> StartupProblem | None:
    """Only once the 'gpu' extra is in place: a PyTorch that fails to load
    (a broken CUDA DLL, say) or sees no GPU."""
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - a broken install raises anything
        return StartupProblem(
            severity="error",
            title="PyTorch is installed but fails to load",
            detail=f"{type(exc).__name__}: {exc}. Reinstall it: pip install -e '.[gpu]'",
        )
    if torch.cuda.is_available():
        return None
    cuda_device = settings.runtime.cuda_device
    build = (
        f"a CUDA {torch.version.cuda} build"
        if torch.version.cuda
        else "a CPU-only build -- install a CUDA build of PyTorch for this GPU"
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = f"; CUDA_VISIBLE_DEVICES={visible!r}" if visible is not None else ""
    if cuda_device == "auto":
        return StartupProblem(
            severity="warning",
            title="No CUDA GPU is visible: the models will run on the CPU, very slowly",
            detail=f"PyTorch {torch.__version__} is {build}{devices}.",
        )
    if cuda_device.startswith("cuda"):
        return StartupProblem(
            severity="error",
            title=f"runtime.cuda_device is {cuda_device!r}, but no CUDA GPU is visible",
            detail=f"The models cannot load. PyTorch {torch.__version__} is {build}{devices}.",
        )
    return None


def _check_backends(settings: AppSettings, registry: BackendRegistry) -> list[StartupProblem]:
    problems = []
    descriptors = {d.backend_id: d for d in registry.list_descriptors()}
    enabled = _model_backends_enabled(settings)
    for backend_id in enabled:
        descriptor = descriptors.get(backend_id)
        if descriptor is not None and not descriptor.available:
            problems.append(
                StartupProblem(
                    severity="warning",
                    title=f"{descriptor.display_name} is enabled but cannot be used",
                    detail=descriptor.unavailable_reason or "unknown reason",
                )
            )

    default = settings.runtime.default_backend
    if default not in descriptors:
        problems.append(
            StartupProblem(
                severity="warning",
                title=f"runtime.default_backend {default!r} is not offered",
                detail=(
                    "Projects open on another backend instead. Offered: "
                    f"{', '.join(descriptors)}."
                ),
            )
        )
    elif not descriptors[default].available and default not in enabled:
        descriptor = descriptors[default]
        problems.append(
            StartupProblem(
                severity="warning",
                title=f"The default backend, {descriptor.display_name}, cannot be used",
                detail=(
                    f"{descriptor.unavailable_reason or 'unknown reason'}. New projects open "
                    "on it; enable it or set runtime.default_backend to another one."
                ),
            )
        )

    if not any(d.available for d in descriptors.values()):
        remedy = (
            "Fix one of the backends listed here."
            if enabled
            else "Enable SAM 2.1 or SAM 3 under models: in the configuration, download its "
            "checkpoint (scripts/download_models.py) and install the 'gpu' extra."
        )
        problems.insert(
            0,
            StartupProblem(
                severity="error",
                title="No segmentation backend can be used",
                detail=f"Point prompts, text search and propagation will all fail. {remedy}",
            ),
        )
    return problems


def check_startup(settings: AppSettings, registry: BackendRegistry) -> list[StartupProblem]:
    """Every problem found, errors first."""
    problems: list[StartupProblem] = []

    filesystem = check_filesystem(settings.workspace.root)
    if filesystem.status != "ok":
        problems.append(
            StartupProblem(
                severity="error",
                title="The workspace folder cannot be written",
                detail=f"{filesystem.detail}. Nothing can be saved; check workspace.root.",
            )
        )

    ffmpeg = check_ffmpeg(settings.runtime.ffmpeg_dir)
    if ffmpeg.status != "ok":
        problems.append(
            StartupProblem(
                severity="error",
                title="FFmpeg is not available: no project can be created from a video",
                detail=f"{ffmpeg.detail}. Install FFmpeg or set runtime.ffmpeg_dir.",
            )
        )

    groups = _project_requirements()
    core = requirement_problems(groups.get(None, []))
    if core:
        problems.append(
            StartupProblem(
                severity="error",
                title="Libraries VISTLabel needs are missing or too old",
                detail=f"{'; '.join(core)}. Run: pip install -e .",
            )
        )

    model_backends = _model_backends_enabled(settings)
    if model_backends:
        gpu = requirement_problems(groups.get("gpu", []))
        if gpu:
            problems.append(
                StartupProblem(
                    severity="warning",
                    title="Libraries for the segmentation models are missing or too old",
                    detail=f"{'; '.join(gpu)}. Run: pip install -e '.[gpu]'",
                )
            )
        python = check_python()
        if python.status != "ok":
            problems.append(
                StartupProblem(severity="warning", title="Unsupported Python", detail=python.detail)
            )
        device = _check_torch_device(settings)
        if device is not None:
            problems.append(device)

    problems += _check_backends(settings, registry)
    return sorted(problems, key=lambda problem: problem.severity != "error")


def startup_problems(app: FastAPI) -> list[StartupProblem]:
    """The problems found when ``app`` started (see the lifespan in
    :func:`vistlabel.main.create_app`); checked and logged now if it never
    went through startup, as with a plain ``TestClient``."""
    if app.state.startup_problems is None:
        app.state.startup_problems = check_startup(app.state.settings, app.state.registry)
        log_startup_problems(app.state.startup_problems)
    problems: list[StartupProblem] = app.state.startup_problems
    return problems


def log_startup_problems(problems: list[StartupProblem]) -> None:
    if not problems:
        logger.info("startup check: no problems found")
        return
    for problem in problems:
        log = logger.error if problem.severity == "error" else logger.warning
        log("startup check: %s -- %s", problem.title, problem.detail)
