# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Mixed media sources: any number of videos and single images become one
project video.

The project model stays one video per project -- frame access, the model
backends, propagation, exports and project archives all read
``source/video.mp4`` -- so videos and standalone frames are stitched into
it here, in upload order. Every item is scaled to fit the project canvas
(keeping its aspect ratio) and centred on black, so frames of different
sizes line up; a video contributes its frames 0, n, 2n, ... and an image
exactly one frame.

Adding data to an existing project appends the new frames after the last
one: existing frame indices -- and with them every saved mask, review state
and split -- stay valid. The stored video is re-encoded once for that
(visually lossless, 4:4:4, the same settings the dataset import uses).
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
from PIL import Image, ImageOps

from vistlabel.video.ffmpeg import FfmpegBinaries
from vistlabel.video.frames import iter_decoded_frames

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"})

#: H.264's own ceiling on either frame dimension.
MAX_CANVAS_DIMENSION = 16384

#: Playback rate of a project built from images only.
DEFAULT_IMAGE_FRAME_RATE = 10.0

#: Same as the dataset import: 4:4:4 keeps thin colored edges that 4:2:0
#: would smear (and allows odd frame sizes); CRF 12 is visually lossless.
#: Short GOPs keep seeking to any one frame cheap.
_ENCODER_ARGS = (
    "-c:v", "libx264", "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv444p", "-g", "30",
)  # fmt: skip

MediaKind = Literal["image", "video"]


class MediaComposeError(Exception):
    pass


@dataclass(frozen=True)
class MediaItem:
    path: Path
    kind: MediaKind
    #: The name the operator uploaded it as, for messages.
    name: str


def media_kind(filename: str) -> MediaKind | None:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    return None


def _open_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        # Phone photos store their orientation in EXIF; show them upright.
        return ImageOps.exif_transpose(image).convert("RGB")


def _video_stream_info(path: Path) -> tuple[int, int, float]:
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise MediaComposeError(f"{path.name}: no video stream")
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate or 0
            return int(stream.width), int(stream.height), float(rate)
    except av.error.FFmpegError as exc:
        raise MediaComposeError(f"{path.name}: not a readable video ({exc})") from exc


def item_size(item: MediaItem) -> tuple[int, int]:
    if item.kind == "image":
        try:
            return _open_image(item.path).size
        except OSError as exc:
            raise MediaComposeError(f"{item.name}: not a readable image ({exc})") from exc
    width, height, _ = _video_stream_info(item.path)
    return width, height


def _fit_within(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    scale = min(max_width / width, max_height / height, 1.0)
    return max(2, int(width * scale)), max(2, int(height * scale))


def plan_canvas(
    items: list[MediaItem], max_width: int | None = None, max_height: int | None = None
) -> tuple[int, int]:
    """The first item's size, fitted into the operator's box if one was
    chosen (never upscaled). Every other item is fitted onto this canvas."""
    if not items:
        raise MediaComposeError("no videos or images were uploaded")
    width, height = item_size(items[0])
    if max_width is not None and max_height is not None:
        width, height = _fit_within(width, height, max_width, max_height)
    if max(width, height) > MAX_CANVAS_DIMENSION:
        raise MediaComposeError(
            f"{width}x{height} exceeds the {MAX_CANVAS_DIMENSION} px video limit"
        )
    return width, height


def plan_frame_rate(
    items: list[MediaItem],
    *,
    keep_every_nth: int = 1,
    image_frame_rate: float = DEFAULT_IMAGE_FRAME_RATE,
) -> Fraction:
    """Playback rate of the stitched video: the first video's own rate
    (divided by ``keep_every_nth``), or ``image_frame_rate`` for images only.
    It only sets playback speed -- each kept frame is one frame either way."""
    for item in items:
        if item.kind == "video":
            _, _, rate = _video_stream_info(item.path)
            if rate > 0:
                return Fraction(rate / max(1, keep_every_nth)).limit_denominator(1001)
    return Fraction(image_frame_rate).limit_denominator(1001)


def fit_onto_canvas(image: Image.Image, canvas: tuple[int, int]) -> Image.Image:
    """Scale to fit (keeping the aspect ratio) and centre on black."""
    image = image.convert("RGB")
    if image.size == canvas:
        return image
    width, height = image.size
    scale = min(canvas[0] / width, canvas[1] / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(size, Image.Resampling.LANCZOS)
    out = Image.new("RGB", canvas)
    out.paste(resized, ((canvas[0] - size[0]) // 2, (canvas[1] - size[1]) // 2))
    return out


def iter_item_frames(item: MediaItem, keep_every_nth: int = 1) -> Iterator[Image.Image]:
    if item.kind == "image":
        try:
            yield _open_image(item.path)
        except OSError as exc:
            raise MediaComposeError(f"{item.name}: not a readable image ({exc})") from exc
        return
    step = max(1, keep_every_nth)
    try:
        for index, frame in enumerate(iter_decoded_frames(item.path)):
            if index % step == 0:
                yield frame
    except av.error.FFmpegError as exc:
        raise MediaComposeError(f"{item.name}: could not decode the video ({exc})") from exc


def iter_media_frames(
    items: Iterable[MediaItem], canvas: tuple[int, int], keep_every_nth: int = 1
) -> Iterator[Image.Image]:
    for item in items:
        for frame in iter_item_frames(item, keep_every_nth):
            yield fit_onto_canvas(frame, canvas)


def encode_frames(
    frames: Iterable[Image.Image],
    canvas: tuple[int, int],
    frame_rate: Fraction,
    binaries: FfmpegBinaries,
    output_path: Path,
) -> int:
    """Pipe RGB frames into one H.264 encode; returns how many were written."""
    canvas_width, canvas_height = canvas
    command = [
        str(binaries.ffmpeg), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{canvas_width}x{canvas_height}",
        "-framerate", str(frame_rate), "-i", "-",
        *_ENCODER_ARGS, "-f", "mp4", str(output_path),
    ]  # fmt: skip
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    # stderr goes to a file: a pipe nobody drains while frames are written
    # can fill up and deadlock ffmpeg.
    with tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr
        )
        assert process.stdin is not None
        try:
            for frame in frames:
                if frame.size != canvas:
                    frame = fit_onto_canvas(frame, canvas)
                process.stdin.write(frame.convert("RGB").tobytes())
                written += 1
            process.stdin.close()
            process.wait(timeout=6 * 3600)
        except BrokenPipeError:
            process.wait(timeout=60)
        except BaseException:
            process.kill()
            process.wait()
            output_path.unlink(missing_ok=True)
            raise
        if process.returncode != 0:
            stderr.seek(0)
            message = stderr.read().decode("utf-8", "replace").strip()
            output_path.unlink(missing_ok=True)
            raise MediaComposeError(f"FFmpeg could not encode the frames: {message}")
    if written == 0:
        output_path.unlink(missing_ok=True)
        raise MediaComposeError("the uploaded files held no frames")
    return written
