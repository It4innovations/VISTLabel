# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Move a whole project between VISTLabel installations as one ZIP.

Not a training dataset (that is ``vistlabel.exports``): the archive carries
the project itself -- video, frame index, classes, objects, every frame's
masks and review state, splits and propagation runs -- so another
installation opens it exactly as it was.

Layout::

    vistlabel-project.json      ProjectArchiveManifest
    project/project.json        the project directory, restricted to
    project/source/video.mp4    ARCHIVED_MEMBERS
    project/...

Left out, because they belong to one machine or are rebuilt on demand: the
decoded frame and thumbnail cache, model sessions, job records, locks and
dataset exports.

Export streams the ZIP as it is written -- a project can hold a video of
tens of gigabytes, so it is never assembled on disk first. Import trusts
nothing in the archive: only members matching :data:`ARCHIVED_MEMBERS` are
written (their patterns cannot express ``..`` or an absolute path), every
JSON document is validated against its model, the video must match the
SHA-256 recorded in ``project.json`` and pass the same ffprobe validation as
an upload, and the result always becomes a *new* project with a new id, so
an import never overwrites anything.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import time
import unicodedata
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from vistlabel.domain.frames import FrameAnnotation
from vistlabel.domain.labels import LabelsFile
from vistlabel.domain.objects import DeletedObject, ObjectsFile
from vistlabel.domain.project import ProjectState
from vistlabel.domain.tracking import TrackingRunManifest
from vistlabel.persistence.atomic import save_model
from vistlabel.persistence.migrations import (
    CURRENT_SCHEMA_VERSIONS,
    UnsupportedSchemaVersionError,
    migrate,
)
from vistlabel.persistence.paths import PROJECT_SUBDIRS, project_dir, project_json_path
from vistlabel.projects.ids import new_project_id
from vistlabel.projects.sanitize import sanitize_project_name
from vistlabel.tracking.manifests import recover_interrupted_runs
from vistlabel.version import package_version, source_revision
from vistlabel.video.ffmpeg import FfmpegBinaries
from vistlabel.video.validation import VideoValidationError, validate_video

ARCHIVE_FORMAT: Literal["vistlabel-project"] = "vistlabel-project"
#: Bumped only when an older VISTLabel could no longer read the archive.
ARCHIVE_FORMAT_VERSION = 1
MANIFEST_NAME = "vistlabel-project.json"
PROJECT_PREFIX = "project/"

VIDEO_MEMBER = "source/video.mp4"
FRAME_TIMESTAMPS_MEMBER = "cache/frame_timestamps.json"

#: Every file of a project directory that travels, relative to it.
ARCHIVED_MEMBERS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"project\.json",
        r"labels\.json",
        r"source/video\.mp4",
        r"cache/frame_timestamps\.json",
        r"annotations/objects\.json",
        r"annotations/frames/[0-9]{3,6}/[0-9]{6,9}\.json",
        r"annotations/deleted_objects/[A-Za-z0-9_-]{1,100}\.json",
        r"tracking/runs/[A-Za-z0-9_-]{1,100}\.json",
        r"logs/events\.jsonl",
    )
)

REQUIRED_MEMBERS = (
    "project.json",
    "labels.json",
    "annotations/objects.json",
    VIDEO_MEMBER,
    FRAME_TIMESTAMPS_MEMBER,
)

#: A JSON or log member larger than this is refused unread -- a guard
#: against a ZIP bomb exhausting memory, far above any real document.
MAX_DOCUMENT_BYTES = 1024**3

_COPY_CHUNK_BYTES = 8 * 1024 * 1024
_READ_RETRY_ATTEMPTS = 5
_READ_RETRY_DELAY_SECONDS = 0.01
#: At most this many skipped member names are listed in a report.
_MAX_LISTED_SKIPPED = 20


class ProjectArchiveError(Exception):
    """The upload is not an importable project archive; the message says
    why and is shown to the operator as-is."""


class ProjectArchiveManifest(BaseModel):
    format: Literal["vistlabel-project"] = ARCHIVE_FORMAT
    format_version: int = ARCHIVE_FORMAT_VERSION
    vistlabel_version: str
    #: Commit of the exporting checkout, when it was one.
    vistlabel_revision: str | None = None
    exported_at: datetime
    project_id: str
    project_name: str
    schema_versions: dict[str, int] = Field(default_factory=dict)


class ProjectImportReport(BaseModel):
    source_project_id: str
    source_project_name: str
    exported_by_version: str
    exported_by_revision: str | None = None
    exported_at: datetime
    annotated_frame_file_count: int
    #: Propagation runs that were running at export; they can be resumed.
    interrupted_run_count: int = 0
    #: True when this installation already has the project the archive was
    #: made from -- e.g. the copy sent away now coming back finished.
    source_project_exists: bool = False
    warnings: list[str] = Field(default_factory=list)


def is_archived_member(relative_path: str) -> bool:
    return any(pattern.fullmatch(relative_path) for pattern in ARCHIVED_MEMBERS)


# --------------------------------------------------------------- export


def build_manifest(project: ProjectState) -> ProjectArchiveManifest:
    return ProjectArchiveManifest(
        vistlabel_version=package_version(),
        vistlabel_revision=source_revision(),
        exported_at=datetime.now(UTC),
        project_id=project.project_id,
        project_name=project.name,
        schema_versions=dict(CURRENT_SCHEMA_VERSIONS),
    )


def archive_file_names(project: ProjectState) -> tuple[str, str]:
    """``(ascii_fallback, utf8_name)`` for the download: the project name,
    so a colleague sees what they were sent."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "_", project.name).strip(" .")[:100]
    name = name or project.project_id
    ascii_name = (
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").strip(" .")
        or project.project_id
    )
    suffix = ".vistlabel.zip"
    return ascii_name.replace('"', "_") + suffix, name + suffix


def content_disposition(project: ProjectState) -> str:
    ascii_name, utf8_name = archive_file_names(project)
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(utf8_name)}"


def archive_members(pdir: Path) -> list[str]:
    """The project's files that go into the archive, relative and sorted."""
    members = []
    for path in pdir.rglob("*"):
        if path.is_file():
            relative = path.relative_to(pdir).as_posix()
            if is_archived_member(relative):
                members.append(relative)
    return sorted(members)


def _read_bytes_with_retry(path: Path) -> bytes:
    # Documents are replaced atomically while the project is in use; on
    # Windows a read can hit the replace and fail with PermissionError.
    for attempt in range(_READ_RETRY_ATTEMPTS):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == _READ_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(_READ_RETRY_DELAY_SECONDS)
    raise AssertionError("unreachable")  # pragma: no cover


class _ChunkSink(io.RawIOBase):
    """Write-only, unseekable target for :class:`zipfile.ZipFile`: it
    collects what the ZIP writer produced until the generator yields it.
    Unseekable makes zipfile write data descriptors, so nothing has to be
    patched up afterwards."""

    def __init__(self) -> None:
        super().__init__()
        self._buffer = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, data: bytes) -> int:  # type: ignore[override]
        self._buffer += data
        return len(data)

    def __len__(self) -> int:
        return len(self._buffer)

    def take(self) -> bytes:
        data = bytes(self._buffer)
        self._buffer.clear()
        return data


def iter_project_archive(pdir: Path, manifest: ProjectArchiveManifest) -> Iterator[bytes]:
    """The archive of ``pdir`` as a stream of chunks. The video is stored
    as is (it is compressed already); documents are deflated. A document
    that disappears while the archive is written (an undo snapshot being
    pruned) is left out."""
    sink = _ChunkSink()
    with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST_NAME, manifest.model_dump_json(indent=2))
        for relative in archive_members(pdir):
            path = pdir / relative
            arcname = PROJECT_PREFIX + relative
            if relative == VIDEO_MEMBER:
                info = zipfile.ZipInfo.from_file(path, arcname)
                info.compress_type = zipfile.ZIP_STORED
                with path.open("rb") as source, archive.open(info, "w") as target:
                    while chunk := source.read(_COPY_CHUNK_BYTES):
                        target.write(chunk)
                        if len(sink) >= _COPY_CHUNK_BYTES:
                            yield sink.take()
            else:
                try:
                    data = _read_bytes_with_retry(path)
                except FileNotFoundError:
                    continue
                archive.writestr(arcname, data)
            if len(sink) >= _COPY_CHUNK_BYTES:
                yield sink.take()
    yield sink.take()


# --------------------------------------------------------------- import


def _version_text(version: str, revision: str | None) -> str:
    return f"{version} ({revision})" if revision else version


def _first_error(exc: ValidationError) -> str:
    error = exc.errors()[0]
    location = ".".join(str(part) for part in error["loc"])
    return f"{location}: {error['msg']}" if location else str(error["msg"])


def _parse_document(relative: str, data: bytes) -> object:
    """Validates one archived document; returns the model (or list) it
    holds. Unknown fields are ignored, so a document from a newer VISTLabel
    of the same schema version still loads."""
    try:
        raw = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProjectArchiveError(f"{relative} is not valid JSON: {exc}") from exc
    try:
        if relative == "project.json":
            return ProjectState.model_validate(migrate("project", raw))
        if relative == "labels.json":
            return LabelsFile.model_validate(migrate("labels", raw))
        if relative == "annotations/objects.json":
            return ObjectsFile.model_validate(migrate("objects", raw))
        if relative.startswith("annotations/frames/"):
            return FrameAnnotation.model_validate(migrate("frame_annotation", raw))
        if relative.startswith("annotations/deleted_objects/"):
            return DeletedObject.model_validate(raw)
        if relative.startswith("tracking/runs/"):
            return TrackingRunManifest.model_validate(raw)
        if relative == FRAME_TIMESTAMPS_MEMBER:
            return TypeAdapter(list[float]).validate_python(raw)
    except UnsupportedSchemaVersionError as exc:
        raise ProjectArchiveError(
            f"{relative} was written by a newer VISTLabel than this one ({exc}); "
            "update VISTLabel to open this project"
        ) from exc
    except ValidationError as exc:
        raise ProjectArchiveError(f"{relative} is not valid: {_first_error(exc)}") from exc
    raise AssertionError(f"no parser for {relative}")  # pragma: no cover


def _read_manifest(archive: zipfile.ZipFile) -> ProjectArchiveManifest:
    try:
        info = archive.getinfo(MANIFEST_NAME)
    except KeyError:
        raise ProjectArchiveError(
            "this is not a VISTLabel project archive (it has no "
            f"{MANIFEST_NAME}); to create a project from a COCO or YOLO "
            "dataset, choose that source instead"
        ) from None
    if info.file_size > MAX_DOCUMENT_BYTES:
        raise ProjectArchiveError(f"{MANIFEST_NAME} is too large")
    try:
        raw = json.loads(archive.read(info).decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProjectArchiveError(f"{MANIFEST_NAME} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("format") != ARCHIVE_FORMAT:
        raise ProjectArchiveError(f"{MANIFEST_NAME} does not describe a VISTLabel project")
    format_version = raw.get("format_version")
    if isinstance(format_version, int) and format_version > ARCHIVE_FORMAT_VERSION:
        raise ProjectArchiveError(
            f"the project was exported by a newer VISTLabel "
            f"({raw.get('vistlabel_version', 'unknown version')}, archive format "
            f"{format_version}); update VISTLabel to open it"
        )
    try:
        return ProjectArchiveManifest.model_validate(raw)
    except ValidationError as exc:
        raise ProjectArchiveError(f"{MANIFEST_NAME} is not valid: {_first_error(exc)}") from exc


def _select_members(
    archive: zipfile.ZipFile,
) -> tuple[dict[str, zipfile.ZipInfo], list[str]]:
    """``(members by project-relative path, skipped names)``."""
    members: dict[str, zipfile.ZipInfo] = {}
    skipped: list[str] = []
    for info in archive.infolist():
        if info.is_dir() or info.filename == MANIFEST_NAME:
            continue
        name = info.filename
        relative = name[len(PROJECT_PREFIX) :] if name.startswith(PROJECT_PREFIX) else None
        if relative is None or not is_archived_member(relative):
            skipped.append(name)
            continue
        if relative in members:
            raise ProjectArchiveError(f"the archive holds {name} twice")
        members[relative] = info
    missing = [member for member in REQUIRED_MEMBERS if member not in members]
    if missing:
        raise ProjectArchiveError(
            "the archive is incomplete, it lacks " + ", ".join(PROJECT_PREFIX + m for m in missing)
        )
    return members, skipped


def _extract_video(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path, expected_sha256: str
) -> None:
    hasher = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with archive.open(info) as source, target.open("wb") as handle:
            while chunk := source.read(_COPY_CHUNK_BYTES):
                hasher.update(chunk)
                handle.write(chunk)
    except (zipfile.BadZipFile, EOFError) as exc:
        raise ProjectArchiveError(f"the video in the archive is damaged: {exc}") from exc
    if hasher.hexdigest() != expected_sha256:
        raise ProjectArchiveError(
            "the video in the archive does not match the one the project was "
            "made with (SHA-256 differs); the archive is damaged"
        )


def import_project_archive(
    workspace_root: Path,
    archive_path: Path,
    staging_dir: Path,
    binaries: FfmpegBinaries,
    *,
    project_name: str | None = None,
    min_free_disk_bytes: int = 0,
) -> tuple[ProjectState, ProjectImportReport]:
    """Unpacks ``archive_path`` into ``staging_dir / "project"`` (which must
    be a ``.tmp-*`` directory under ``projects/``, so a crash leaves only
    what start-up recovery removes) and promotes it to a new project with
    one rename. ``project_name`` overrides the archived name."""
    try:
        archive = zipfile.ZipFile(archive_path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ProjectArchiveError("the uploaded file is not a valid ZIP archive") from exc

    with archive:
        manifest = _read_manifest(archive)
        members, skipped = _select_members(archive)

        unpacked_bytes = sum(info.file_size for info in members.values())
        free_bytes = shutil.disk_usage(staging_dir).free
        if free_bytes - unpacked_bytes < min_free_disk_bytes:
            raise ProjectArchiveError(
                f"insufficient free disk space: the project needs {unpacked_bytes} bytes, "
                f"{free_bytes} are available and {min_free_disk_bytes} must stay free"
            )

        target = staging_dir / "project"
        for subdir in PROJECT_SUBDIRS:
            (target / subdir).mkdir(parents=True, exist_ok=True)

        # Documents first: project.json says which video to expect.
        project: ProjectState | None = None
        for relative, info in sorted(members.items()):
            if relative == VIDEO_MEMBER:
                continue
            if info.file_size > MAX_DOCUMENT_BYTES:
                raise ProjectArchiveError(f"{PROJECT_PREFIX}{relative} is too large")
            try:
                data = archive.read(info)
            except (zipfile.BadZipFile, EOFError) as exc:
                raise ProjectArchiveError(f"{PROJECT_PREFIX}{relative} is damaged: {exc}") from exc
            if relative != "logs/events.jsonl":
                parsed = _parse_document(relative, data)
                if relative == "project.json":
                    assert isinstance(parsed, ProjectState)
                    project = parsed
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)

        assert project is not None  # project.json is a required member
        if project.source is None:
            raise ProjectArchiveError("the archived project has no video")
        if project.source.stored_path != VIDEO_MEMBER:
            raise ProjectArchiveError(
                f"the archived project's video is at {project.source.stored_path!r}, "
                f"expected {VIDEO_MEMBER!r}"
            )
        video_path = target / VIDEO_MEMBER
        _extract_video(archive, members[VIDEO_MEMBER], video_path, project.source.sha256)

    try:
        validate_video(binaries, video_path)
    except VideoValidationError as exc:
        raise ProjectArchiveError(f"the video in the archive is not usable: {exc}") from exc

    interrupted_runs = recover_interrupted_runs(target)
    annotated_frame_files = len(list((target / "annotations" / "frames").glob("*/*.json")))

    imported = project.model_copy(
        update={
            "project_id": new_project_id(),
            "name": sanitize_project_name(project_name) if project_name else project.name,
        }
    )
    save_model(project_json_path(target), imported)

    warnings: list[str] = []
    exported_by = _version_text(manifest.vistlabel_version, manifest.vistlabel_revision)
    running = _version_text(package_version(), source_revision())
    if exported_by != running:
        warnings.append(f"The project was exported by VISTLabel {exported_by}; this is {running}.")
    if interrupted_runs:
        warnings.append(
            f"{len(interrupted_runs)} propagation run(s) were still running when the "
            "project was exported; they are marked interrupted and can be resumed."
        )
    if skipped:
        listed = ", ".join(skipped[:_MAX_LISTED_SKIPPED])
        hidden = len(skipped) - _MAX_LISTED_SKIPPED
        more = f" and {hidden} more" if hidden > 0 else ""
        warnings.append(f"Left out {len(skipped)} unknown file(s): {listed}{more}.")

    final_dir = project_dir(workspace_root, imported.project_id)
    os.replace(target, final_dir)

    report = ProjectImportReport(
        source_project_id=manifest.project_id,
        source_project_name=manifest.project_name,
        exported_by_version=manifest.vistlabel_version,
        exported_by_revision=manifest.vistlabel_revision,
        exported_at=manifest.exported_at,
        annotated_frame_file_count=annotated_frame_files,
        interrupted_run_count=len(interrupted_runs),
        warnings=warnings,
    )
    return imported, report
