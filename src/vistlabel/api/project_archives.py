# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Download a whole project as one ZIP, and create a project from such a
ZIP -- to hand a project to a colleague's VISTLabel and take it back.

See ``vistlabel.projects.archive`` for what the archive holds and how an
import is checked. An import always creates a new project; it never
replaces one, not even the project the archive was made from.
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from vistlabel.api.deps import require_project_with_video
from vistlabel.domain.project import ProjectState
from vistlabel.persistence.paths import projects_root
from vistlabel.projects.archive import (
    ProjectArchiveError,
    ProjectImportReport,
    build_manifest,
    content_disposition,
    import_project_archive,
    iter_project_archive,
)
from vistlabel.projects.errors import ProjectNotFoundError
from vistlabel.projects.ids import is_valid_project_id
from vistlabel.video.ffmpeg import FfmpegNotFoundError, find_ffmpeg_binaries
from vistlabel.video.upload import UploadRejectedError, save_upload_streaming

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])

#: The archive carries the video -- itself within the upload limit -- plus
#: the masks, which on a long video with many objects can rival it in size.
_ARCHIVE_SIZE_FACTOR = 2


class ImportProjectResponse(BaseModel):
    project: ProjectState
    report: ProjectImportReport


@router.get("/{project_id}/archive")
def download_project_archive(project_id: str, request: Request) -> StreamingResponse:
    """The project as a ``.vistlabel.zip``, streamed while it is written.
    It is a snapshot of the files at that moment; a propagation still
    running arrives as an interrupted run that can be resumed."""
    project, pdir, _timestamps = require_project_with_video(request, project_id)
    return StreamingResponse(
        iter_project_archive(pdir, build_manifest(project)),
        media_type="application/zip",
        headers={"Content-Disposition": content_disposition(project)},
    )


@router.post("/import-project", status_code=201)
async def import_project(
    request: Request,
    project_file: Annotated[UploadFile, File()],
    project_name: Annotated[str, Form()] = "",
) -> ImportProjectResponse:
    """``project_name`` empty keeps the name the project was exported with."""
    settings = request.app.state.settings
    store = request.app.state.project_store
    try:
        binaries = find_ffmpeg_binaries(settings.runtime.ffmpeg_dir)
    except FfmpegNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # A `.tmp-*` directory: start-up recovery removes it after a crash.
    staging_dir = projects_root(settings.workspace.root) / f".tmp-{uuid.uuid4().hex}"
    min_free_disk_bytes = int(settings.upload.minimum_free_disk_space_gb * 1024**3)
    try:
        await save_upload_streaming(
            project_file,
            staging_dir / "upload.zip",
            chunk_size_bytes=settings.upload.chunk_size_mb * 1024 * 1024,
            max_size_bytes=int(
                settings.upload.maximum_file_size_gb * 1024**3 * _ARCHIVE_SIZE_FACTOR
            ),
            min_free_disk_bytes=min_free_disk_bytes,
        )
        project, report = await asyncio.to_thread(
            import_project_archive,
            settings.workspace.root,
            staging_dir / "upload.zip",
            staging_dir,
            binaries,
            project_name=project_name.strip() or None,
            min_free_disk_bytes=min_free_disk_bytes,
        )
    except UploadRejectedError as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from exc
    except (ProjectArchiveError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    # The id comes from the archive: checked for shape before it names a path.
    if is_valid_project_id(report.source_project_id):
        try:
            store.get(report.source_project_id)
        except ProjectNotFoundError:
            pass
        else:
            report.source_project_exists = True
    return ImportProjectResponse(project=project, report=report)
