# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Looking for a newer VISTLabel release -- without the network."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from vistlabel import updates
from vistlabel.settings import AppSettings, UpdatesSettings
from vistlabel.updates import AvailableUpdate, Release, UpdateChecker, check_for_update

RELEASE_URL = "https://github.com/It4innovations/VISTLabel/releases/tag/v1.2.0"


def _release(version: str = "1.2.0") -> Release:
    return Release(version=version, url=RELEASE_URL, published_at="2026-12-20T10:00:00Z")


def _github_answers(monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]) -> list[Any]:
    requests: list[Any] = []

    def urlopen(request: Any, timeout: float) -> io.BytesIO:
        requests.append(request)
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(updates.urllib.request, "urlopen", urlopen)
    return requests


def test_the_check_is_on_by_default_and_asks_it4innovations() -> None:
    settings = AppSettings().updates
    assert settings.check is True
    assert settings.repository == "It4innovations/VISTLabel"


def test_fetch_reads_the_latest_release(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _github_answers(
        monkeypatch,
        {"tag_name": "v1.2.0", "html_url": RELEASE_URL, "published_at": "2026-12-20T10:00:00Z"},
    )
    assert updates.fetch_latest_release("It4innovations/VISTLabel") == _release()
    assert requests[0].full_url == (
        "https://api.github.com/repos/It4innovations/VISTLabel/releases/latest"
    )


def test_fetch_takes_the_version_out_of_a_component_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    _github_answers(monkeypatch, {"tag_name": "vistlabel-v1.10.0", "html_url": RELEASE_URL})
    assert updates.fetch_latest_release("It4innovations/VISTLabel").version == "1.10.0"


def test_fetch_refuses_an_answer_without_a_version(monkeypatch: pytest.MonkeyPatch) -> None:
    _github_answers(monkeypatch, {"message": "Not Found"})
    with pytest.raises(ValueError, match="names no version"):
        updates.fetch_latest_release("It4innovations/VISTLabel")


@pytest.mark.parametrize(
    ("current", "latest", "newer"),
    [("1.1.1", "1.2.0", True), ("1.2.0", "1.2.0", False), ("1.3.0", "1.2.0", False)],
)
def test_check_for_update_reports_only_a_newer_release(
    current: str, latest: str, newer: bool
) -> None:
    update = check_for_update("It4innovations/VISTLabel", current, lambda _: _release(latest))
    if newer:
        assert update == AvailableUpdate(
            current_version=current,
            latest_version=latest,
            url=RELEASE_URL,
            published_at="2026-12-20T10:00:00Z",
        )
    else:
        assert update is None


def test_a_failed_check_keeps_the_last_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "package_version", lambda: "1.1.1")
    answers: list[Release | Exception] = [_release(), OSError("no network")]

    def fetch(repository: str) -> Release:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    checker = UpdateChecker(UpdatesSettings(), fetch)
    checker.check_once()
    assert checker.available is not None
    checker.check_once()  # offline now
    assert checker.available is not None
    assert checker.available.latest_version == "1.2.0"


def test_start_runs_the_check_in_the_background(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "package_version", lambda: "1.1.1")
    checker = UpdateChecker(UpdatesSettings(), lambda _: _release())
    checker.start()
    checker.stop()
    assert checker._thread is not None
    checker._thread.join(timeout=5)
    assert checker.available is not None


def test_start_does_nothing_when_switched_off() -> None:
    def fetch(repository: str) -> Release:
        raise AssertionError("must not be called")

    checker = UpdateChecker(UpdatesSettings(check=False), fetch)
    checker.start()
    assert checker._thread is None
