# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Create a project from any mix of videos and standalone images, with its
classes defined up front, and add more videos or images to a project later.

Like the MP4 and dataset routes this is a browser upload that ends in one
finalized ``source/video.mp4`` (see :mod:`vistlabel.video.compose`), so
everything downstream works unchanged. A single video with nothing else
takes exactly the MP4 path (validation, optional re-encode, frame index).
Any failure while creating deletes the just-created project; a failed
append leaves the project as it was.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
from collections.abc import Iterator
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel, ValidationError

from vistlabel.api.deps import require_project_with_video
from vistlabel.domain.jobs import JobRecord, JobStatus
from vistlabel.domain.labels import LabelDefinition
from vistlabel.domain.project import (
    ProjectState,
    ProjectStatus,
    SourceVideoInfo,
    VideoImportOptions,
)
from vistlabel.persistence.atomic import load_model
from vistlabel.persistence.jsonl import append_jsonl
from vistlabel.persistence.paths import events_log_path, jobs_dir, project_dir, source_video_path
from vistlabel.video.compose import (
    DEFAULT_IMAGE_FRAME_RATE,
    MediaComposeError,
    MediaItem,
    encode_frames,
    iter_media_frames,
    media_kind,
    plan_canvas,
    plan_frame_rate,
)
from vistlabel.video.ffmpeg import FfmpegBinaries, FfmpegNotFoundError, find_ffmpeg_binaries
from vistlabel.video.frames import VideoFrameError, iter_decoded_frames, load_frame_timestamps
from vistlabel.video.upload import (
    FinalizedVideo,
    UploadRejectedError,
    finalize_video,
    save_upload_streaming,
)
from vistlabel.video.validation import VideoValidationError

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])

#: The palette a class gets when the operator picks no color (as in Segmenta).
DEFAULT_CLASS_COLORS = (
    "#ef4444", "#3b82f6", "#22c55e", "#f59e0b", "#a855f7",
    "#06b6d4", "#ec4899", "#84cc16", "#f97316", "#14b8a6",
)  # fmt: skip

_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
MAX_FILES = 10_000


class ClassIn(BaseModel):
    name: str
    color: str | None = None


class MediaReport(BaseModel):
    video_count: int
    image_count: int
    #: Frames added by this upload.
    frame_count: int
    width: int
    height: int


class ImportMediaResponse(BaseModel):
    project: ProjectState
    report: MediaReport


def parse_classes(raw: str | None) -> list[LabelDefinition]:
    """``classes`` form field: a JSON list of ``{"name", "color"}``. The list
    order is the exported class number; colors default to the palette."""
    if raw is None or not raw.strip():
        return []
    try:
        entries = [ClassIn.model_validate(entry) for entry in json.loads(raw)]
    except (ValueError, TypeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"classes: {exc}") from exc
    labels: list[LabelDefinition] = []
    for index, entry in enumerate(entries):
        name = entry.name.strip()[:200] or f"class {index + 1}"
        color = entry.color if entry.color and _HEX_COLOR.fullmatch(entry.color) else None
        labels.append(
            LabelDefinition(
                label_id=index,
                name=name,
                color=(color or DEFAULT_CLASS_COLORS[index % len(DEFAULT_CLASS_COLORS)]).lower(),
            )
        )
    names = [label.name for label in labels]
    if len(names) != len(set(names)):
        raise HTTPException(status_code=422, detail="class names must be unique")
    return labels


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


async def _save_uploads(
    request: Request, files: list[UploadFile], staging: Path
) -> list[MediaItem]:
    """Stream every upload to ``staging``; refuse anything that is neither a
    video nor an image before writing it."""
    settings = request.app.state.settings
    if not files:
        raise HTTPException(status_code=422, detail="choose at least one video or image")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=422, detail=f"at most {MAX_FILES} files at once")
    kinds = []
    for upload in files:
        name = Path(upload.filename or "").name
        kind = media_kind(name)
        if kind is None:
            raise HTTPException(
                status_code=422, detail=f"{name or 'a file'}: not a supported video or image"
            )
        kinds.append((upload, name, kind))
    staging.mkdir(parents=True, exist_ok=True)
    items: list[MediaItem] = []
    for index, (upload, name, kind) in enumerate(kinds):
        # Never a client-supplied name in a path: a counter and the suffix only.
        path = staging / f"{index:05d}{Path(name).suffix.lower()}"
        try:
            await save_upload_streaming(
                upload,
                path,
                chunk_size_bytes=settings.upload.chunk_size_mb * 1024 * 1024,
                max_size_bytes=int(settings.upload.maximum_file_size_gb * 1024**3),
                min_free_disk_bytes=int(settings.upload.minimum_free_disk_space_gb * 1024**3),
            )
        except UploadRejectedError as exc:
            raise HTTPException(status_code=422, detail=f"{name}: {exc.reason}") from exc
        items.append(MediaItem(path=path, kind=kind, name=name))
    return items


def _report(items: list[MediaItem], frame_count: int, width: int, height: int) -> MediaReport:
    return MediaReport(
        video_count=sum(1 for item in items if item.kind == "video"),
        image_count=sum(1 for item in items if item.kind == "image"),
        frame_count=frame_count,
        width=width,
        height=height,
    )


def _compose_new_project(
    pdir: Path,
    items: list[MediaItem],
    binaries: FfmpegBinaries,
    options: VideoImportOptions,
    image_frame_rate: float,
) -> FinalizedVideo:
    keep_every_nth = options.keep_every_nth or 1
    canvas = plan_canvas(items, options.max_width, options.max_height)
    frame_rate = plan_frame_rate(
        items, keep_every_nth=keep_every_nth, image_frame_rate=image_frame_rate
    )
    part_path = pdir / "source" / "video.mp4.part"
    written = encode_frames(
        iter_media_frames(items, canvas, keep_every_nth), canvas, frame_rate, binaries, part_path
    )
    finalized = finalize_video(
        pdir,
        part_path,
        binaries,
        size_bytes=part_path.stat().st_size,
        sha256=_sha256_file(part_path),
        normalize_vfr=False,
    )
    if finalized.frame_count != written:
        raise MediaComposeError(
            f"the stitched video has {finalized.frame_count} frames for {written} written"
        )
    return finalized


@router.post("/import-media", status_code=201)
async def import_media_project(
    request: Request,
    project_name: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
    classes: Annotated[str | None, Form()] = None,
    max_width: Annotated[int | None, Form()] = None,
    max_height: Annotated[int | None, Form()] = None,
    target_fps: Annotated[float | None, Form()] = None,
    keep_every_nth: Annotated[int | None, Form()] = None,
    image_frame_rate: Annotated[float, Form()] = DEFAULT_IMAGE_FRAME_RATE,
) -> ImportMediaResponse:
    """``files``: videos and/or images, in the order they become frames.
    ``classes``: JSON list of ``{"name", "color"}`` -- the project's classes,
    in export order. ``target_fps`` only applies to a single video (the MP4
    path); stitched sources take every n-th frame of each video instead."""
    settings = request.app.state.settings
    store = request.app.state.project_store
    labels = parse_classes(classes)
    if not 0 < image_frame_rate <= 240:
        raise HTTPException(status_code=422, detail="image_frame_rate must be in (0, 240]")
    try:
        import_options = VideoImportOptions(
            max_width=max_width,
            max_height=max_height,
            target_fps=target_fps,
            keep_every_nth=keep_every_nth,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=422, detail="; ".join(str(e["msg"]) for e in exc.errors())
        ) from exc
    try:
        binaries = find_ffmpeg_binaries(settings.runtime.ffmpeg_dir)
    except FfmpegNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        project = store.create(project_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pdir = project_dir(settings.workspace.root, project.project_id)
    staging = pdir / "source" / "uploads"
    try:
        items = await _save_uploads(request, files, staging)
        if len(items) == 1 and items[0].kind == "video":
            # One video alone: exactly the MP4 upload path.
            part_path = pdir / "source" / "video.mp4.part"
            items[0].path.replace(part_path)
            finalized = await asyncio.to_thread(
                finalize_video,
                pdir,
                part_path,
                binaries,
                size_bytes=part_path.stat().st_size,
                sha256=_sha256_file(part_path),
                normalize_vfr=settings.upload.normalize_variable_frame_rate,
                normalized_frame_rate=settings.upload.normalized_frame_rate,
                import_options=import_options,
            )
        else:
            if import_options.target_fps is not None:
                raise HTTPException(
                    status_code=422,
                    detail="a target frame rate only applies to a single video; "
                    "use 'keep every nth frame' when combining files",
                )
            finalized = await asyncio.to_thread(
                _compose_new_project, pdir, items, binaries, import_options, image_frame_rate
            )
        if labels:
            store.set_labels(project.project_id, labels)
    except HTTPException:
        store.delete(project.project_id)
        raise
    except (MediaComposeError, VideoValidationError, VideoFrameError) as exc:
        store.delete(project.project_id)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except BaseException:
        store.delete(project.project_id)
        raise
    shutil.rmtree(staging, ignore_errors=True)

    original_filename = (
        items[0].name if len(items) == 1 else f"{items[0].name} + {len(items) - 1} more"
    )
    append_jsonl(
        events_log_path(pdir),
        {"event": "media_imported", "files": [item.name for item in items]},
    )

    def _attach_video(state: ProjectState) -> ProjectState:
        return state.model_copy(
            update={
                "status": ProjectStatus.NEW,
                "source": SourceVideoInfo(
                    original_filename=original_filename,
                    stored_path=finalized.stored_path,
                    sha256=finalized.sha256,
                    size_bytes=finalized.size_bytes,
                    video_codec=finalized.probed.video_codec,
                    pixel_format=finalized.probed.pixel_format,
                    width=finalized.probed.width,
                    height=finalized.probed.height,
                    nominal_fps=finalized.probed.nominal_fps,
                    duration_seconds=finalized.probed.duration_seconds,
                    frame_count=finalized.frame_count,
                    variable_frame_rate=finalized.variable_frame_rate,
                    import_options=import_options,
                    original=finalized.original,
                ),
                "progress": state.progress.model_copy(
                    update={"total_frame_count": finalized.frame_count}
                ),
            }
        )

    updated = store.update(
        project.project_id, expected_revision=project.revision, mutate=_attach_video
    )
    return ImportMediaResponse(
        project=updated,
        report=_report(
            items, finalized.frame_count, finalized.probed.width, finalized.probed.height
        ),
    )


def _busy_job(pdir: Path) -> JobRecord | None:
    directory = jobs_dir(pdir)
    if not directory.is_dir():
        return None
    for path in directory.glob("*.json"):
        try:
            record = load_model(path, JobRecord)
        except Exception:  # noqa: BLE001 - an unreadable job file blocks nothing
            continue
        if record.status in (JobStatus.PENDING, JobStatus.RUNNING):
            return record
    return None


def _append_to_project(
    pdir: Path,
    items: list[MediaItem],
    binaries: FfmpegBinaries,
    canvas: tuple[int, int],
    frame_rate_fps: float,
    keep_every_nth: int,
    existing_count: int,
) -> tuple[FinalizedVideo, int]:
    """Re-encode existing frames followed by the new ones into one video,
    then finalize it in place of the old one. Frame ``i`` stays frame ``i``."""
    video_path = source_video_path(pdir)
    part_path = pdir / "source" / "video.mp4.part"
    added = 0

    def new_frames() -> Iterator[Image.Image]:
        nonlocal added
        for frame in iter_media_frames(items, canvas, keep_every_nth):
            added += 1
            yield frame

    written = encode_frames(
        chain(iter_decoded_frames(video_path), new_frames()),
        canvas,
        Fraction(frame_rate_fps).limit_denominator(1001),
        binaries,
        part_path,
    )
    if added == 0:
        part_path.unlink(missing_ok=True)
        raise MediaComposeError("the uploaded files held no frames")
    if written - added != existing_count:
        part_path.unlink(missing_ok=True)
        raise MediaComposeError(
            f"the project video decoded to {written - added} frames, expected {existing_count}"
        )
    finalized = finalize_video(
        pdir,
        part_path,
        binaries,
        size_bytes=part_path.stat().st_size,
        sha256=_sha256_file(part_path),
        normalize_vfr=False,
    )
    # Cached JPEGs and thumbnails come from the old encode: drop them.
    for cache in ("frames", "thumbnails"):
        shutil.rmtree(pdir / "cache" / cache, ignore_errors=True)
    return finalized, added


@router.post("/{project_id}/media")
async def add_media(
    project_id: str,
    request: Request,
    files: Annotated[list[UploadFile], File()],
    keep_every_nth: Annotated[int | None, Form()] = None,
) -> ImportMediaResponse:
    """Append videos and/or images after the project's last frame. New items
    are fitted onto the project's frame size; existing frames, masks and
    reviews are unchanged."""
    settings = request.app.state.settings
    store = request.app.state.project_store
    project, pdir, timestamps = require_project_with_video(request, project_id)
    assert project.source is not None
    if keep_every_nth is not None and not 1 <= keep_every_nth <= 1000:
        raise HTTPException(status_code=422, detail="keep_every_nth must be in [1, 1000]")
    busy = _busy_job(pdir)
    if busy is not None:
        raise HTTPException(
            status_code=409,
            detail=f"a {busy.job_type} job is still {busy.status.value}; wait for it to finish",
        )
    try:
        binaries = find_ffmpeg_binaries(settings.runtime.ffmpeg_dir)
    except FfmpegNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    staging = pdir / "source" / "uploads"
    shutil.rmtree(staging, ignore_errors=True)
    # Open model sessions hold the old video's frames; the new one replaces it.
    request.app.state.backend_sessions.close_project_sessions(
        project_id, request.app.state.registry
    )
    try:
        items = await _save_uploads(request, files, staging)
        finalized, added = await asyncio.to_thread(
            _append_to_project,
            pdir,
            items,
            binaries,
            (project.source.width, project.source.height),
            project.source.nominal_fps,
            keep_every_nth or 1,
            len(timestamps),
        )
    except (MediaComposeError, VideoValidationError, VideoFrameError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        (pdir / "source" / "video.mp4.part").unlink(missing_ok=True)

    new_timestamps = load_frame_timestamps(pdir / "cache" / "frame_timestamps.json")
    append_jsonl(
        events_log_path(pdir),
        {
            "event": "media_appended",
            "files": [item.name for item in items],
            "first_new_frame": len(timestamps),
            "frame_count": len(new_timestamps),
        },
    )

    def _mutate(state: ProjectState) -> ProjectState:
        assert state.source is not None
        return state.model_copy(
            update={
                "source": state.source.model_copy(
                    update={
                        "sha256": finalized.sha256,
                        "size_bytes": finalized.size_bytes,
                        "video_codec": finalized.probed.video_codec,
                        "pixel_format": finalized.probed.pixel_format,
                        "nominal_fps": finalized.probed.nominal_fps,
                        "duration_seconds": finalized.probed.duration_seconds,
                        "frame_count": finalized.frame_count,
                        "variable_frame_rate": finalized.variable_frame_rate,
                    }
                ),
                "progress": state.progress.model_copy(
                    update={"total_frame_count": finalized.frame_count}
                ),
            }
        )

    current = store.get(project_id)
    updated = store.update(project_id, expected_revision=current.revision, mutate=_mutate)
    return ImportMediaResponse(
        project=updated,
        report=_report(items, added, project.source.width, project.source.height),
    )
