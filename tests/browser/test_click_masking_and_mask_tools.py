# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""The workspace's click-to-mask flow and mask tools: left/right clicks
refine one object and save at once, Enter starts the next one, objects of
one class merge, a cut line splits a mask, propagation runs N frames
forward, and more videos or images can be added to a project."""

from __future__ import annotations

import io

import httpx
import pytest
from PIL import Image
from playwright.sync_api import Page, expect

from tests.browser.workspace_helpers import add_class, mask_object, open_workspace
from tests.conftest import create_project_via_requests
from vistlabel.video.ffmpeg import FfmpegBinaries

pytestmark = pytest.mark.browser


def _objects(base_url: str, project_id: str) -> list[dict]:
    return httpx.get(f"{base_url}/api/v1/projects/{project_id}/objects", timeout=10).json()[
        "objects"
    ]


def _frame(base_url: str, project_id: str, index: int = 0) -> dict:
    return httpx.get(
        f"{base_url}/api/v1/projects/{project_id}/frames/{index}/annotations", timeout=10
    ).json()


def test_clicks_refine_one_object_and_enter_starts_the_next(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "click flow test")
    open_workspace(page, live_server_url, project_id)
    add_class(page, "tube")
    canvas = page.locator("#frame-canvas")
    status = page.locator("#status-line")

    canvas.click(position={"x": 20, "y": 20})
    expect(status).to_contain_text("Saved tube", timeout=10_000)
    expect(page.locator("#finish-object-button")).to_be_enabled()
    first_mask = _frame(live_server_url, project_id)["objects"][0]["visible_mask_rle"]

    # Another left click adds to the same object, saved without accepting.
    with page.expect_response(
        lambda r: r.url.endswith("/annotations") and r.request.method == "PATCH"
    ):
        canvas.click(position={"x": 40, "y": 20})
    expect(page.locator("#point-layer .prompt-point")).to_have_count(2)
    frame = _frame(live_server_url, project_id)
    assert len(frame["objects"]) == 1
    assert frame["objects"][0]["visible_mask_rle"] != first_mask
    assert frame["objects"][0]["connected_component_count"] == 2

    page.keyboard.press("Enter")
    expect(page.locator("#point-layer .prompt-point")).to_have_count(0)
    mask_object(page, 50, 50)
    objects = _objects(live_server_url, project_id)
    assert [o["label_name"] for o in objects] == ["tube", "tube"]
    assert len(_frame(live_server_url, project_id)["objects"]) == 2

    # A right click alone starts nothing: it removes from an object.
    canvas.click(position={"x": 30, "y": 50}, button="right")
    expect(status).to_contain_text("Left-click an object")
    assert len(_objects(live_server_url, project_id)) == 2


def test_merge_two_objects_of_one_class(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "merge objects test")
    open_workspace(page, live_server_url, project_id)
    add_class(page, "glove")
    mask_object(page, 15, 15)
    mask_object(page, 45, 45)
    items = page.locator("#object-list li")
    expect(items).to_have_count(2)
    merge = page.locator("#merge-objects-button")
    expect(merge).to_be_disabled()

    # The second is selected; Shift+click adds the first.
    items.nth(0).locator("span:not(.object-swatch)").first.click(modifiers=["Shift"])
    expect(page.locator("#object-list li.selected")).to_have_count(2)
    expect(merge).to_be_enabled()
    page.keyboard.press("j")
    expect(page.locator("#status-line")).to_contain_text("Merged 2 objects", timeout=10_000)
    expect(items).to_have_count(1)
    frame = _frame(live_server_url, project_id)
    assert len(frame["objects"]) == 1
    assert frame["objects"][0]["connected_component_count"] == 2

    # Two parts again with "Split into parts".
    page.click("#split-object-button")
    expect(page.locator("#status-line")).to_contain_text("Split into 2 objects", timeout=10_000)
    expect(items).to_have_count(2)


def test_cut_line_splits_a_mask_into_two_objects(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "cut test")
    open_workspace(page, live_server_url, project_id)
    add_class(page, "bar")
    box = page.locator("#frame-canvas").bounding_box()
    assert box is not None

    # A horizontal bar painted with the brush (nothing selected: new object).
    page.keyboard.press("b")
    page.mouse.move(box["x"] + 8, box["y"] + 30)
    page.mouse.down()
    page.mouse.move(box["x"] + 56, box["y"] + 30, steps=8)
    page.mouse.up()
    expect(page.locator("#status-line")).to_contain_text("Saved", timeout=10_000)
    expect(page.locator("#object-list li")).to_have_count(1)

    page.keyboard.press("x")
    page.mouse.move(box["x"] + 32, box["y"] + 5)
    page.mouse.down()
    page.mouse.move(box["x"] + 32, box["y"] + 60, steps=6)
    page.mouse.up()
    expect(page.locator("#status-line")).to_contain_text("Split into 2 objects", timeout=10_000)
    frame = _frame(live_server_url, project_id)
    assert len(frame["objects"]) == 2
    assert {o["source"] for o in frame["objects"]} == {"manual_split"}


def test_propagate_backward_to_the_chosen_end_frame(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "propagate backward test")
    open_workspace(page, live_server_url, project_id)
    add_class(page, "pipette")
    page.fill("#frame-number-input", "5")
    page.locator("#frame-number-input").press("Enter")
    expect(page.locator("#frame-slider")).to_have_value("5", timeout=10_000)
    mask_object(page)

    # An end frame before the current one means propagating backward; the
    # first-frame button fills in 0, typing narrows the range.
    expect(page.locator("#propagation-end-frame")).to_have_value("9")
    page.click("#propagation-first-frame-button")
    expect(page.locator("#propagation-end-frame")).to_have_value("0")
    page.fill("#propagation-end-frame", "2")
    page.click("#propagate-button")
    expect(page.locator("#status-line")).to_contain_text("Propagation complete", timeout=20_000)
    assert len(_frame(live_server_url, project_id, 2)["objects"]) == 1
    assert _frame(live_server_url, project_id, 1)["objects"] == []
    assert _frame(live_server_url, project_id, 6)["objects"] == []  # never forward


def test_brush_size_slider_shows_its_value_and_is_remembered(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "brush slider test")
    open_workspace(page, live_server_url, project_id)
    page.locator("#brush-radius").fill("37")
    expect(page.locator("#brush-radius-value")).to_have_text("37")
    page.reload()
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)
    expect(page.locator("#brush-radius")).to_have_value("37")


def test_class_color_change_is_saved(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "class color test")
    open_workspace(page, live_server_url, project_id)
    add_class(page, "tube")
    color = page.locator("#class-list li .class-color")
    color.evaluate(
        "input => { input.value = '#12ab34'; input.dispatchEvent(new Event('change')); }"
    )
    expect(page.locator("#status-line")).to_contain_text("is now drawn in #12ab34")
    labels = httpx.get(f"{live_server_url}/api/v1/projects/{project_id}/labels").json()
    assert labels["labels"][0]["color"] == "#12ab34"


def test_add_data_appends_frames(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "add data test")
    open_workspace(page, live_server_url, project_id)
    expect(page.locator("#frame-count-label")).to_have_text("/ 10")

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 10, 10)).save(buffer, format="PNG")
    page.click("#open-add-media-button")
    page.set_input_files(
        "#add-media-files",
        [{"name": "extra.png", "mimeType": "image/png", "buffer": buffer.getvalue()}],
    )
    page.click("#add-media-submit")
    expect(page.locator("#frame-count-label")).to_have_text("/ 11", timeout=30_000)


def test_right_click_on_a_mask_picks_its_class(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "class menu test")
    open_workspace(page, live_server_url, project_id)
    add_class(page, "glove")
    add_class(page, "tube")
    page.keyboard.press("Digit1")
    mask_object(page, 20, 20)  # a glove, finished with Enter
    canvas = page.locator("#frame-canvas")

    canvas.click(position={"x": 20, "y": 20}, button="right")
    menu = page.locator("#class-menu")
    expect(menu).to_be_visible()
    expect(menu.locator("button")).to_have_count(2)
    expect(menu.locator("button.current")).to_contain_text("glove")
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)

    canvas.click(position={"x": 20, "y": 20}, button="right")
    menu.get_by_role("menuitemradio", name="tube").click()
    expect(page.locator("#status-line")).to_contain_text("is now tube", timeout=10_000)
    expect(menu).to_have_count(0)
    labels = {
        label["name"]: label["label_id"]
        for label in httpx.get(f"{live_server_url}/api/v1/projects/{project_id}/labels").json()[
            "labels"
        ]
    }
    assert [o["label_id"] for o in _frame(live_server_url, project_id)["objects"]] == [
        labels["tube"]
    ]

    # Right click off any mask opens nothing.
    canvas.click(position={"x": 60, "y": 60}, button="right")
    expect(menu).to_have_count(0)
