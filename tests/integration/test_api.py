# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import TEST_RUNTIME, TEST_UPDATES, authenticated_client
from vistlabel.diagnostics import startup
from vistlabel.diagnostics.system import CheckResult
from vistlabel.main import create_app
from vistlabel.settings import AppSettings
from vistlabel.updates import AvailableUpdate
from vistlabel.version import package_version, source_revision, version_label


def test_health_reports_expected_sections(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in ("ok", "degraded", "error")
    assert set(body) >= {"status", "package_version", "filesystem", "ffmpeg", "python", "cuda"}
    # The workspace fixture points at a fresh tmp_path, so it must be writable.
    assert body["filesystem"]["status"] == "ok"


def test_version_reports_package_version(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/version")

    assert response.status_code == 200
    assert response.json() == {"version": package_version(), "revision": source_revision()}


def test_projects_page_shows_the_version(api_client: TestClient) -> None:
    page = api_client.get("/")

    assert 'id="app-version"' in page.text
    assert f">v{version_label()}</span>" in page.text


def test_models_lists_the_fake_backend(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/models")

    assert response.status_code == 200
    body = response.json()
    backend_ids = {backend["backend_id"] for backend in body["backends"]}
    assert "fake" in backend_ids
    fake_backend = next(b for b in body["backends"] if b["backend_id"] == "fake")
    assert fake_backend["available"] is True
    assert "video_propagation" in fake_backend["capabilities"]


def test_metrics_reports_operational_counters(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/metrics")

    assert response.status_code == 200
    body = response.json()
    assert body["uptime_seconds"] >= 0.0
    assert body["project_count"] == 0
    assert body["total_annotated_frame_count"] == 0
    assert body["jobs_by_status"]["succeeded"] == 0
    assert body["backend_availability"]["fake"] is True


def test_javascript_is_served_with_an_executable_mime_type(api_client: TestClient) -> None:
    """Browsers enforce strict MIME checking on ES modules: a .js served as
    text/plain is refused and the whole frontend dies silently. On Windows
    the stdlib mimetypes module seeds from the registry, where .js is often
    mapped to text/plain, so main.py pins the type explicitly."""
    response = api_client.get("/static/js/upload.js")

    assert response.status_code == 200
    media_type = response.headers["content-type"].split(";")[0].strip()
    assert media_type in {"text/javascript", "application/javascript"}


def test_stylesheets_are_served_as_css(api_client: TestClient) -> None:
    response = api_client.get("/static/css/app.css")

    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0].strip() == "text/css"



@pytest.fixture
def _ffmpeg_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        startup, "check_ffmpeg", lambda ffmpeg_dir: CheckResult(status="ok", detail="ffmpeg")
    )


@pytest.mark.usefixtures("_ffmpeg_found")
def test_projects_page_lists_the_problems_found_at_startup(tmp_path: Path) -> None:
    settings = AppSettings(
        workspace={"root": tmp_path / "workspace"},
        runtime={**TEST_RUNTIME, "default_backend": "sam3"},
        updates=TEST_UPDATES,
    )
    with TestClient(create_app(settings)) as started:  # runs the startup check
        problems = started.app.state.startup_problems  # type: ignore[attr-defined]
        assert [p.title for p in problems] == ["The default backend, SAM 3, cannot be used"]
        page = authenticated_client(started.app).get("/").text  # type: ignore[arg-type]

    assert 'id="startup-problems"' in page
    assert "1 problem found when VISTLabel started" in page
    assert "The default backend, SAM 3, cannot be used" in page
    assert "models.sam3.enabled: false" in page


@pytest.mark.usefixtures("_ffmpeg_found")
def test_projects_page_shows_no_problems_when_there_are_none(api_client: TestClient) -> None:
    assert 'id="startup-problems"' not in api_client.get("/").text



def test_projects_page_announces_a_newer_release(api_client: TestClient) -> None:
    checker = api_client.app.state.update_checker  # type: ignore[attr-defined]
    assert 'id="update-notice"' not in api_client.get("/").text

    checker.available = AvailableUpdate(
        current_version="1.1.1",
        latest_version="1.2.0",
        url="https://github.com/It4innovations/VISTLabel/releases/tag/v1.2.0",
    )
    page = api_client.get("/").text

    assert "VISTLabel 1.2.0 is available" in page
    assert "This is 1.1.1." in page
    assert 'href="https://github.com/It4innovations/VISTLabel/releases/tag/v1.2.0"' in page
