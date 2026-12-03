# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Which VISTLabel a server runs: the package version plus, for a git
checkout (the documented ``pip install -e`` install), the commit.

The package version alone says little -- every checkout reports the same
``pyproject.toml`` version between releases -- so the commit is what tells
two installations apart, e.g. a colleague's that a project archive came from.

Use :func:`package_version`, not ``vistlabel.__version__``, for what the
running code is: an editable install's metadata keeps the version of the
last ``pip install``, so after a ``git pull`` across a release it is stale.
"""

from __future__ import annotations

import subprocess
import tomllib
from functools import lru_cache
from pathlib import Path

from vistlabel import __version__

_GIT_TIMEOUT_SECONDS = 5

#: ``pyproject.toml`` of the source checkout, when the package runs from one
#: (``src/vistlabel/version.py`` -> repository root).
_CHECKOUT_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


@lru_cache(maxsize=1)
def package_version() -> str:
    """The version of the code that runs: the checkout's ``pyproject.toml``
    when running from a source checkout, else the installed metadata."""
    try:
        project = tomllib.loads(_CHECKOUT_PYPROJECT.read_text(encoding="utf-8")).get("project")
    except (OSError, tomllib.TOMLDecodeError):
        return __version__
    if isinstance(project, dict) and project.get("name") == "vistlabel":
        version = project.get("version")
        if isinstance(version, str):
            return version
    return __version__


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
            # No console window flashing up on Windows.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


@lru_cache(maxsize=1)
def source_revision() -> str | None:
    """Short commit hash of the checkout the code runs from, with
    ``-dirty`` when tracked files have local changes; ``None`` outside a
    git checkout or without git. Read once per process."""
    commit = _git("rev-parse", "--short=7", "HEAD")
    if not commit:
        return None
    changes = _git("status", "--porcelain", "--untracked-files=no")
    return f"{commit}-dirty" if changes else commit


def version_label() -> str:
    """``1.0.0 (0fe2702)``, or just ``1.0.0`` without a git checkout."""
    version, revision = package_version(), source_revision()
    return f"{version} ({revision})" if revision else version
