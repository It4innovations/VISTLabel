# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Projects from mixed videos and images with predefined classes, adding
data later, merging objects of one class, and splitting/cutting a mask."""

from __future__ import annotations

import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from tests.conftest import TINY_TEST_VIDEO, create_project_with_video
from vistlabel.annotations.png_mask import decode_mask_png_base64, encode_mask_png_base64
from vistlabel.video.ffmpeg import FfmpegBinaries


def _png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _video_bytes() -> bytes:
    return TINY_TEST_VIDEO.read_bytes()


CLASSES = [
    {"name": "pipette", "color": "#FF0000"},
    {"name": "tube"},
]


def _import_media(api_client: TestClient, files: list, **data: str) -> object:
    return api_client.post(
        "/api/v1/projects/import-media",
        data={"project_name": "mixed", "classes": json.dumps(CLASSES), **data},
        files=[("files", entry) for entry in files],
    )


def test_videos_and_images_become_one_project_with_its_classes(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    response = _import_media(
        api_client,
        [
            ("clip.mp4", _video_bytes(), "video/mp4"),
            ("a.png", _png(128, 32, (0, 255, 0)), "image/png"),
            ("b.jpg", _png(20, 20, (0, 0, 255)), "image/jpeg"),
        ],
    )
    assert response.status_code == 201, response.text
    body = response.json()
    project = body["project"]
    assert project["source"]["frame_count"] == 12  # 10 video frames + 2 images
    assert (project["source"]["width"], project["source"]["height"]) == (64, 64)
    assert body["report"] == {
        "video_count": 1,
        "image_count": 2,
        "frame_count": 12,
        "width": 64,
        "height": 64,
    }
    project_id = project["project_id"]
    labels = api_client.get(f"/api/v1/projects/{project_id}/labels").json()["labels"]
    assert [(label["label_id"], label["name"], label["color"]) for label in labels] == [
        (0, "pipette", "#ff0000"),
        (1, "tube", "#3b82f6"),
    ]
    # The 128x32 image is fitted into 64x64, centred on black.
    frame = api_client.get(f"/api/v1/projects/{project_id}/frames/10")
    assert frame.status_code == 200
    image = np.asarray(Image.open(io.BytesIO(frame.content)).convert("RGB"))
    assert image.shape == (64, 64, 3)
    assert image[32, 32, 1] > 200  # green in the middle
    assert image[2, 32].max() < 40  # black bar on top


def test_images_only_and_a_bad_file(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    response = _import_media(
        api_client,
        [("x.png", _png(30, 20, (9, 9, 9)), "image/png")] * 3,
        image_frame_rate="5",
    )
    assert response.status_code == 201, response.text
    source = response.json()["project"]["source"]
    assert (source["frame_count"], source["width"], source["height"]) == (3, 30, 20)
    assert round(source["nominal_fps"]) == 5

    before = len(api_client.get("/api/v1/projects").json())
    bad = _import_media(api_client, [("notes.txt", b"hello", "text/plain")])
    assert bad.status_code == 422
    assert len(api_client.get("/api/v1/projects").json()) == before


def test_adding_data_appends_frames_and_keeps_masks(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_with_video(api_client, "append")["project_id"]
    obj = api_client.post(
        f"/api/v1/projects/{project_id}/objects", json={"label_id": 0, "label_name": "a"}
    ).json()["object_id"]
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:20, 10:30] = True
    url = f"/api/v1/projects/{project_id}/frames/3/annotations"
    saved = api_client.patch(
        url,
        json={
            "expected_revision": 0,
            "upsert_object": {
                "object_id": obj,
                "label_id": 0,
                "visible_mask_png_base64": encode_mask_png_base64(mask),
                "source": "manual_brush",
            },
        },
    )
    assert saved.status_code == 200, saved.text

    response = api_client.post(
        f"/api/v1/projects/{project_id}/media",
        files=[
            ("files", ("more.png", _png(64, 64, (255, 255, 255)), "image/png")),
            ("files", ("more.mp4", _video_bytes(), "video/mp4")),
        ],
        data={"keep_every_nth": "5"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["report"]["frame_count"] == 3  # 1 image + frames 0 and 5
    assert response.json()["project"]["source"]["frame_count"] == 13
    assert api_client.get(f"/api/v1/projects/{project_id}/frames/12").status_code == 200
    frame = api_client.get(url).json()
    assert [o["object_id"] for o in frame["objects"]] == [obj]
    png = api_client.get(f"/api/v1/projects/{project_id}/frames/3/objects/{obj}/mask.png")
    assert (np.asarray(Image.open(io.BytesIO(png.content))) > 0).sum() == mask.sum()


def _save_mask(api_client: TestClient, project_id: str, frame: int, obj: str, mask: np.ndarray):
    url = f"/api/v1/projects/{project_id}/frames/{frame}/annotations"
    revision = api_client.get(url).json()["revision"]
    response = api_client.patch(
        url,
        json={
            "expected_revision": revision,
            "upsert_object": {
                "object_id": obj,
                "label_id": 0,
                "visible_mask_png_base64": encode_mask_png_base64(mask),
                "source": "manual_brush",
            },
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _mask_of(api_client: TestClient, project_id: str, frame: int, obj: str) -> np.ndarray:
    png = api_client.get(f"/api/v1/projects/{project_id}/frames/{frame}/objects/{obj}/mask.png")
    assert png.status_code == 200, png.text
    return np.asarray(Image.open(io.BytesIO(png.content))) > 0


def test_merge_objects_of_one_class(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_with_video(api_client, "merge")["project_id"]
    api_client.put(
        f"/api/v1/projects/{project_id}/labels",
        json={"labels": [{"label_id": 0, "name": "a"}, {"label_id": 1, "name": "b"}]},
    )
    first, second = (
        api_client.post(
            f"/api/v1/projects/{project_id}/objects", json={"label_id": 0, "label_name": "a"}
        ).json()["object_id"]
        for _ in range(2)
    )
    other = api_client.post(
        f"/api/v1/projects/{project_id}/objects", json={"label_id": 1, "label_name": "b"}
    ).json()["object_id"]
    left = np.zeros((64, 64), dtype=bool)
    left[5:15, 5:15] = True
    right = np.zeros((64, 64), dtype=bool)
    right[40:50, 40:50] = True
    _save_mask(api_client, project_id, 0, first, left)
    _save_mask(api_client, project_id, 0, second, right)
    _save_mask(api_client, project_id, 1, second, right)

    def revision() -> int:
        return api_client.get(f"/api/v1/projects/{project_id}/objects").json()["revision"]

    refused = api_client.post(
        f"/api/v1/projects/{project_id}/objects/merge",
        json={"expected_revision": revision(), "object_ids": [first, other]},
    )
    assert refused.status_code == 422

    merged = api_client.post(
        f"/api/v1/projects/{project_id}/objects/merge",
        json={"expected_revision": revision(), "object_ids": [first, second]},
    )
    assert merged.status_code == 200, merged.text
    assert merged.json()["frame_count"] == 2
    ids = [
        o["object_id"]
        for o in api_client.get(f"/api/v1/projects/{project_id}/objects").json()["objects"]
    ]
    assert second not in ids and first in ids
    assert (_mask_of(api_client, project_id, 0, first) == (left | right)).all()
    assert (_mask_of(api_client, project_id, 1, first) == right).all()
    frame0 = api_client.get(f"/api/v1/projects/{project_id}/frames/0/annotations").json()
    assert [o["object_id"] for o in frame0["objects"]] == [first]
    assert frame0["objects"][0]["connected_component_count"] == 2


def test_split_into_parts_and_cut(api_client: TestClient, ffmpeg_binaries: FfmpegBinaries) -> None:
    project_id = create_project_with_video(api_client, "split")["project_id"]
    obj = api_client.post(
        f"/api/v1/projects/{project_id}/objects", json={"label_id": 0, "label_name": "a"}
    ).json()["object_id"]
    mask = np.zeros((64, 64), dtype=bool)
    mask[5:15, 5:15] = True
    mask[30:60, 30:40] = True
    frame = _save_mask(api_client, project_id, 2, obj, mask)
    split_url = f"/api/v1/projects/{project_id}/frames/2/objects/{obj}/split"

    parts = api_client.post(split_url, json={"expected_revision": frame["revision"]})
    assert parts.status_code == 200, parts.text
    new_objects = parts.json()["new_objects"]
    assert len(new_objects) == 1 and new_objects[0]["label_id"] == 0
    assert _mask_of(api_client, project_id, 2, obj).sum() == 300  # the larger part stays
    assert _mask_of(api_client, project_id, 2, new_objects[0]["object_id"]).sum() == 100

    # Cut the 10x30 bar in two with a horizontal line through its middle.
    cut = api_client.post(
        split_url,
        json={
            "expected_revision": parts.json()["frame"]["revision"],
            "mode": "cut",
            "line": [[20, 45], [50, 45]],
            "thickness": 2,
        },
    )
    assert cut.status_code == 200, cut.text
    assert len(cut.json()["new_objects"]) == 1
    frame_objects = cut.json()["frame"]["objects"]
    assert len(frame_objects) == 3
    for entry in frame_objects:
        assert entry["source"] == "manual_split"

    # Nothing to split any more: the small square is one piece.
    small = new_objects[0]["object_id"]
    refused = api_client.post(
        f"/api/v1/projects/{project_id}/frames/2/objects/{small}/split",
        json={"expected_revision": cut.json()["frame"]["revision"]},
    )
    assert refused.status_code == 422


def test_undo_a_merge_brings_the_objects_and_their_masks_back(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_with_video(api_client, "undo merge")["project_id"]
    objects_url = f"/api/v1/projects/{project_id}/objects"
    first, second, other = (
        api_client.post(objects_url, json={"label_id": 0, "label_name": "a"}).json()["object_id"]
        for _ in range(3)
    )
    left = np.zeros((64, 64), dtype=bool)
    left[5:15, 5:15] = True
    right = np.zeros((64, 64), dtype=bool)
    right[40:50, 40:50] = True
    middle = np.zeros((64, 64), dtype=bool)
    middle[20:30, 20:30] = True
    _save_mask(api_client, project_id, 0, first, left)
    _save_mask(api_client, project_id, 0, second, right)
    _save_mask(api_client, project_id, 1, second, right)
    order = [o["object_id"] for o in api_client.get(objects_url).json()["objects"]]

    merged = api_client.post(
        f"{objects_url}/merge",
        json={
            "expected_revision": api_client.get(objects_url).json()["revision"],
            "object_ids": [first, second],
        },
    )
    assert merged.status_code == 200, merged.text
    # Another object edited meanwhile, on a frame the merge touched: kept.
    _save_mask(api_client, project_id, 0, other, middle)

    undo_url = f"/api/v1/projects/{project_id}/edits/{merged.json()['undo_id']}/undo"
    undone = api_client.post(undo_url)
    assert undone.status_code == 200, undone.text
    assert [o["object_id"] for o in api_client.get(objects_url).json()["objects"]] == order
    assert (_mask_of(api_client, project_id, 0, first) == left).all()
    assert (_mask_of(api_client, project_id, 0, second) == right).all()
    assert (_mask_of(api_client, project_id, 1, second) == right).all()
    assert (_mask_of(api_client, project_id, 0, other) == middle).all()
    frame1 = api_client.get(f"/api/v1/projects/{project_id}/frames/1/annotations").json()
    assert [o["object_id"] for o in frame1["objects"]] == [second]

    # Undone already: nothing left to undo.
    assert api_client.post(undo_url).status_code == 404


def test_undo_a_split_and_a_cut(api_client: TestClient, ffmpeg_binaries: FfmpegBinaries) -> None:
    project_id = create_project_with_video(api_client, "undo split")["project_id"]
    objects_url = f"/api/v1/projects/{project_id}/objects"
    obj = api_client.post(objects_url, json={"label_id": 0, "label_name": "a"}).json()["object_id"]
    mask = np.zeros((64, 64), dtype=bool)
    mask[5:15, 5:15] = True
    mask[30:60, 30:40] = True
    frame = _save_mask(api_client, project_id, 2, obj, mask)
    split_url = f"/api/v1/projects/{project_id}/frames/2/objects/{obj}/split"

    parts = api_client.post(split_url, json={"expected_revision": frame["revision"]})
    assert parts.status_code == 200, parts.text
    cut = api_client.post(
        split_url,
        json={
            "expected_revision": parts.json()["frame"]["revision"],
            "mode": "cut",
            "line": [[20, 45], [50, 45]],
            "thickness": 2,
        },
    )
    assert cut.status_code == 200, cut.text
    assert len(api_client.get(objects_url).json()["objects"]) == 3

    # Newest first, like Ctrl+Z: the cut, then the split.
    for result in (cut, parts):
        undo_url = f"/api/v1/projects/{project_id}/edits/{result.json()['undo_id']}/undo"
        assert api_client.post(undo_url).status_code == 200
    assert [o["object_id"] for o in api_client.get(objects_url).json()["objects"]] == [obj]
    assert (_mask_of(api_client, project_id, 2, obj) == mask).all()


def test_undo_is_refused_once_the_objects_changed(
    api_client: TestClient, ffmpeg_binaries: FfmpegBinaries
) -> None:
    """Undoing would throw away later work on those objects, so it's refused."""
    project_id = create_project_with_video(api_client, "undo refused")["project_id"]
    objects_url = f"/api/v1/projects/{project_id}/objects"
    obj = api_client.post(objects_url, json={"label_id": 0, "label_name": "a"}).json()["object_id"]
    mask = np.zeros((64, 64), dtype=bool)
    mask[5:15, 5:15] = True
    mask[30:40, 30:40] = True
    frame = _save_mask(api_client, project_id, 2, obj, mask)
    split = api_client.post(
        f"/api/v1/projects/{project_id}/frames/2/objects/{obj}/split",
        json={"expected_revision": frame["revision"]},
    )
    assert split.status_code == 200, split.text
    painted = np.zeros((64, 64), dtype=bool)
    painted[0:20, 0:20] = True
    _save_mask(api_client, project_id, 2, obj, painted)

    undo_url = f"/api/v1/projects/{project_id}/edits/{split.json()['undo_id']}/undo"
    refused = api_client.post(undo_url)
    assert refused.status_code == 409
    assert "changed since" in refused.json()["detail"]
    assert (_mask_of(api_client, project_id, 2, obj) == painted).all()
    assert api_client.post(f"/api/v1/projects/{project_id}/edits/not-an-id/undo").status_code == 404


def test_recolor_a_class(api_client: TestClient, ffmpeg_binaries: FfmpegBinaries) -> None:
    project_id = create_project_with_video(api_client, "colors")["project_id"]
    api_client.put(
        f"/api/v1/projects/{project_id}/labels", json={"labels": [{"label_id": 0, "name": "a"}]}
    )
    response = api_client.patch(
        f"/api/v1/projects/{project_id}/labels/0", json={"color": "#00FF00"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["labels"]["labels"][0] == {
        "label_id": 0,
        "name": "a",
        "color": "#00ff00",
    }
    bad = api_client.patch(f"/api/v1/projects/{project_id}/labels/0", json={"color": "green"})
    assert bad.status_code == 422


def test_png_helpers_round_trip() -> None:
    mask = np.zeros((4, 5), dtype=bool)
    mask[1, 2] = True
    assert (
        decode_mask_png_base64(encode_mask_png_base64(mask), expected_shape=(4, 5)) == mask
    ).all()
