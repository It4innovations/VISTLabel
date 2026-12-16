# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Is there a newer VISTLabel release than the one running?

A background thread asks the public GitHub API for the repository's latest
release (drafts and pre-releases excluded) once at startup and then every
``updates.interval_hours``. A newer one is logged and shown on the Projects
page. Without network access the check fails quietly: it is logged, and the
page shows nothing.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import urllib.request
from collections.abc import Callable

from pydantic import BaseModel

from vistlabel.diagnostics.startup import version_at_least
from vistlabel.settings import UpdatesSettings
from vistlabel.version import package_version

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 10
_VERSION = re.compile(r"\d+(?:\.\d+)*")


class Release(BaseModel):
    version: str
    url: str
    published_at: str | None = None


class AvailableUpdate(BaseModel):
    current_version: str
    latest_version: str
    #: The release's page on GitHub, with its notes.
    url: str
    published_at: str | None = None


def fetch_latest_release(repository: str) -> Release:
    """The latest published release of ``owner/name`` on GitHub. Raises
    ``OSError`` (no network, HTTP error) or ``ValueError`` (an answer that
    names no version)."""
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repository}/releases/latest",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"VISTLabel/{package_version()}",
        },
    )
    with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
        body = json.load(response)
    match = _VERSION.search(str(body.get("tag_name") or body.get("name") or ""))
    if match is None:
        raise ValueError(f"the latest release of {repository} names no version")
    return Release(
        version=match.group(),
        url=str(body.get("html_url") or f"https://github.com/{repository}/releases/latest"),
        published_at=body.get("published_at"),
    )


def check_for_update(
    repository: str,
    current_version: str,
    fetch: Callable[[str], Release] = fetch_latest_release,
) -> AvailableUpdate | None:
    """The newer release, or ``None`` when the running version is as new or
    newer (a development checkout can be ahead of the last release)."""
    release = fetch(repository)
    if version_at_least(current_version, release.version):
        return None
    return AvailableUpdate(
        current_version=current_version,
        latest_version=release.version,
        url=release.url,
        published_at=release.published_at,
    )


class UpdateChecker:
    """Runs :func:`check_for_update` now and then every interval in a daemon
    thread; :attr:`available` holds the latest answer."""

    def __init__(
        self,
        settings: UpdatesSettings,
        fetch: Callable[[str], Release] = fetch_latest_release,
    ) -> None:
        self._settings = settings
        self._fetch = fetch
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available: AvailableUpdate | None = None

    def check_once(self) -> None:
        current = package_version()
        try:
            update = check_for_update(self._settings.repository, current, self._fetch)
        except (OSError, ValueError) as exc:
            # Offline, behind a firewall, rate-limited: keep the last answer.
            logger.info("update check: could not reach %s: %s", self._settings.repository, exc)
            return
        if update is not None and update != self.available:
            logger.warning(
                "update check: VISTLabel %s is available (this is %s): %s",
                update.latest_version,
                update.current_version,
                update.url,
            )
        self.available = update

    def _run(self) -> None:
        while True:
            self.check_once()
            if self._stop.wait(self._settings.interval_hours * 3600):
                return

    def start(self) -> None:
        if not self._settings.check or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="update-check", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
