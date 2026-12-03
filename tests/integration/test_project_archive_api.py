# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Downloading a whole project as a ZIP and importing it into a VISTLabel
through the real API: everything the project held comes back under a new
project id, and nothing outside the archive's known files is ever written."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import create_project_with_video
from tests.integration.test_exports_api import _create_object, _seed_and_review
from vistlabel.domain.frames import FrameAnnotation
from vistlabel.domain.tracking import TrackingRunStatus
from vistlabel.persistence.atomic import load_model
from vistlabel.persistence.paths import (
    frame_annotation_path,
    project_dir,
    projects_root,
)
from vistlabel.projects.archive import MANIFEST_NAME
from vistlabel.tracking import manifests
from vistlabel.video.ffmpeg import FfmpegBinaries


def _workspace(api_client: TestClient) -> Path:
    return api_client.app.state.settings.workspace.root  # type: ignore[attr-defined]


def _annotated_project(api_client: TestClient, name: str = "pipette run") -> dict:
    project = create_project_with_video(api_client, name)
    project_id = project["project_id"]
    object_id = _create_object(api_client, project_id)
    _seed_and_review(api_client, project_id, object_id, 0, [{"x": 10, "y": 10, "positive": True}])
    splits = api_client.put(
        f"/api/v1/projects/{project_id}/split-assignments",
        json={
            "expected_revision": api_client.get(f"/api/v1/projects/{project_id}").json()[
                "revision"
            ],
            "split_assignments": [{"start_frame": 0, "end_frame": 4, "label": "train"}],
        },
    )
    assert splits.status_code == 200, splits.text
    # Touch the frame cache, which must stay behind.
    assert api_client.get(f"/api/v1/projects/{project_id}/frames/0").status_code == 200
    return api_client.get(f"/api/v1/projects/{project_id}").json()


def _download(api_client: TestClient, project_id: str) -> bytes:
    response = api_client.get(f"/api/v1/projects/{project_id}/archive")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    return response.content


def _import(api_client: TestClient, data: bytes, **form: str) -> dict:
    response = api_client.post(
        "/api/v1/projects/import-project",
        data=form,
        files={"project_file": ("project.vistlabel.zip", data, "application/zip")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _rewrite(data: bytes, replace: dict[str, bytes | None]) -> bytes:
    """``data`` with members replaced (``None`` removes one) or added."""
    source = zipfile.ZipFile(io.BytesIO(data))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as target:
        for info in source.infolist():
            if info.filename in replace:
                continue
            target.writestr(info.filename, source.read(info))
        for name, content in replace.items():
            if content is not None:
                target.writestr(name, content)
    return buffer.getvalue()


def _staging_dirs(api_client: TestClient) -> list[Path]:
    return [p for p in projects_root(_workspace(api_client)).iterdir() if p.name.startswith(".")]


def test_round_trip_keeps_everything_under_a_new_id(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    original = _annotated_project(api_client)
    data = _download(api_client, original["project_id"])

    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert MANIFEST_NAME in names
    assert "project/source/video.mp4" in names
    assert "project/cache/frame_timestamps.json" in names
    assert "project/annotations/frames/000/000000.json" in names
    assert not any(name.startswith("project/cache/frames/") for name in names)
    assert not any(name.startswith(("project/jobs/", "project/locks/")) for name in names)

    body = _import(api_client, data)
    imported, report = body["project"], body["report"]

    assert imported["project_id"] != original["project_id"]
    assert imported["name"] == original["name"]
    assert imported["source"] == original["source"]
    assert imported["split_assignments"] == original["split_assignments"]
    assert report["source_project_id"] == original["project_id"]
    assert report["source_project_exists"] is True
    assert report["annotated_frame_file_count"] == 1
    assert report["warnings"] == []

    new_id = imported["project_id"]
    for path in ("labels", "objects"):
        assert (
            api_client.get(f"/api/v1/projects/{new_id}/{path}").json()
            == api_client.get(f"/api/v1/projects/{original['project_id']}/{path}").json()
        )
    workspace = _workspace(api_client)
    assert load_model(
        frame_annotation_path(project_dir(workspace, new_id), 0), FrameAnnotation
    ) == load_model(
        frame_annotation_path(project_dir(workspace, original["project_id"]), 0), FrameAnnotation
    )
    progress = api_client.get(f"/api/v1/projects/{new_id}/progress").json()
    assert progress["annotated_frame_count"] == 1
    assert progress["reviewed_frame_count"] == 1
    # The frame cache was left behind and is rebuilt on demand.
    assert api_client.get(f"/api/v1/projects/{new_id}/frames/3").status_code == 200
    assert api_client.get(f"/api/v1/projects/{new_id}/frames/0/thumbnail").status_code == 200
    assert _staging_dirs(api_client) == []


def test_import_elsewhere_reports_no_existing_project_and_renames(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    original = _annotated_project(api_client)
    data = _download(api_client, original["project_id"])
    api_client.delete(f"/api/v1/projects/{original['project_id']}")

    body = _import(api_client, data, project_name="  for review  ")

    assert body["project"]["name"] == "for review"
    assert body["report"]["source_project_exists"] is False


def test_download_names_the_file_after_the_project(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project = create_project_with_video(api_client, "Pipeta: červená")
    response = api_client.get(f"/api/v1/projects/{project['project_id']}/archive")

    disposition = response.headers["content-disposition"]
    assert 'filename="Pipeta_ cervena.vistlabel.zip"' in disposition
    assert "filename*=UTF-8''Pipeta_%20%C4%8Derven%C3%A1.vistlabel.zip" in disposition


def test_download_of_unknown_project_is_404(api_client: TestClient) -> None:
    assert api_client.get("/api/v1/projects/prj_unknown/archive").status_code == 404


def test_running_propagation_arrives_interrupted(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    original = _annotated_project(api_client)
    pdir = project_dir(_workspace(api_client), original["project_id"])
    manifests.create_run(
        pdir,
        run_id="run_000000000001",
        job_id="job_000000000001",
        backend_id="fake",
        object_ids=[],
        start_frame=0,
        end_frame=9,
        direction="forward",
        chunk_frames=4,
        overwrite_manual_masks=False,
    )
    manifests.update_run(pdir, "run_000000000001", status=TrackingRunStatus.RUNNING)

    body = _import(api_client, _download(api_client, original["project_id"]))

    assert body["report"]["interrupted_run_count"] == 1
    new_dir = project_dir(_workspace(api_client), body["project"]["project_id"])
    assert manifests.get_run(new_dir, "run_000000000001").status is TrackingRunStatus.INTERRUPTED


def test_unknown_and_traversing_members_are_never_written(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries, tmp_path: Path
) -> None:
    original = _annotated_project(api_client)
    data = _rewrite(
        _download(api_client, original["project_id"]),
        {
            "../escaped.txt": b"x",
            "project/../../escaped.txt": b"x",
            "project/annotations/frames/../../../escaped.json": b"{}",
            "project/cache/frames/000000.jpg": b"x",
            "elsewhere.txt": b"x",
        },
    )

    body = _import(api_client, data)

    warnings = " ".join(body["report"]["warnings"])
    assert "Left out 5 unknown file(s)" in warnings
    new_dir = project_dir(_workspace(api_client), body["project"]["project_id"])
    assert not (new_dir / "cache" / "frames" / "000000.jpg").exists()
    workspace = _workspace(api_client)
    assert not any(p.name.startswith("escaped") for p in workspace.rglob("*"))
    assert not any(p.name.startswith("escaped") for p in workspace.parent.glob("*"))


def test_damaged_video_is_refused_and_leaves_nothing(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    original = _annotated_project(api_client)
    data = _rewrite(
        _download(api_client, original["project_id"]),
        {"project/source/video.mp4": b"not the video"},
    )

    response = api_client.post(
        "/api/v1/projects/import-project",
        files={"project_file": ("p.zip", data, "application/zip")},
    )

    assert response.status_code == 422
    assert "SHA-256" in response.json()["detail"]
    assert len(api_client.get("/api/v1/projects").json()) == 1
    assert _staging_dirs(api_client) == []


def test_invalid_document_is_refused(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    original = _annotated_project(api_client)
    data = _rewrite(
        _download(api_client, original["project_id"]),
        {"project/annotations/frames/000/000000.json": b'{"frame_index": "zero"}'},
    )

    response = api_client.post(
        "/api/v1/projects/import-project",
        files={"project_file": ("p.zip", data, "application/zip")},
    )

    assert response.status_code == 422
    assert "annotations/frames/000/000000.json is not valid" in response.json()["detail"]
    assert len(api_client.get("/api/v1/projects").json()) == 1


def test_archive_from_a_newer_vistlabel_is_refused(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    original = _annotated_project(api_client)
    data = _download(api_client, original["project_id"])
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(data)).read(MANIFEST_NAME))
    manifest.update(format_version=99, vistlabel_version="9.0.0")

    response = api_client.post(
        "/api/v1/projects/import-project",
        files={
            "project_file": (
                "p.zip",
                _rewrite(data, {MANIFEST_NAME: json.dumps(manifest).encode()}),
                "application/zip",
            )
        },
    )

    assert response.status_code == 422
    assert "newer VISTLabel (9.0.0" in response.json()["detail"]


def test_other_version_is_reported(api_client: TestClient, ffmpeg_binaries: FfmpegBinaries) -> None:
    original = _annotated_project(api_client)
    data = _download(api_client, original["project_id"])
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(data)).read(MANIFEST_NAME))
    manifest.update(vistlabel_version="0.9.0", vistlabel_revision="abc1234")

    body = _import(api_client, _rewrite(data, {MANIFEST_NAME: json.dumps(manifest).encode()}))

    assert "exported by VISTLabel 0.9.0 (abc1234)" in " ".join(body["report"]["warnings"])


def test_dataset_zip_and_garbage_are_refused(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    dataset = io.BytesIO()
    with zipfile.ZipFile(dataset, "w") as archive:
        archive.writestr("train/_annotations.coco.json", "{}")
    for payload, message in (
        (dataset.getvalue(), "not a VISTLabel project archive"),
        (b"plain text", "not a valid ZIP archive"),
    ):
        response = api_client.post(
            "/api/v1/projects/import-project",
            files={"project_file": ("p.zip", payload, "application/zip")},
        )
        assert response.status_code == 422
        assert message in response.json()["detail"]
    assert api_client.get("/api/v1/projects").json() == []
    assert _staging_dirs(api_client) == []
