# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Tracking controls, exercised through the real annotation page's
"Propagate" control."""

from __future__ import annotations

import httpx
import pytest
from playwright.sync_api import Page, expect

from tests.browser.workspace_helpers import add_class, mask_object
from tests.conftest import create_project_via_requests
from vistlabel.video.ffmpeg import FfmpegBinaries

pytestmark = pytest.mark.browser


def test_propagate_button_tracks_the_seeded_object_forward(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "propagate ui test")

    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)

    add_class(page, "pipette")
    mask_object(page)

    # tiny_test_video.mp4 has 10 frames; the end-frame field defaults to
    # the last one.
    expect(page.locator("#propagation-end-frame")).to_have_value("9")
    page.click("#propagate-button")

    expect(page.locator("#status-line")).to_contain_text("Propagation complete", timeout=20_000)
    expect(page.locator("#propagate-button")).to_be_enabled()
    expect(page.locator("#cancel-propagation-button")).to_be_disabled()

    # Verify server-side, not just the UI's own optimistic status text: the
    # last frame really was tracked, not silently skipped.
    annotation = httpx.get(
        f"{live_server_url}/api/v1/projects/{project_id}/frames/9/annotations"
    ).json()
    assert len(annotation["objects"]) == 1


def test_repropagating_refetches_masks_of_frames_already_shown(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    """A frame visited after one run keeps its masks in the page's cache;
    a second run rewrites them server-side, so showing the frame again must
    fetch the new mask instead of drawing the cached old one."""
    project_id = create_project_via_requests(live_server_url, "repropagate test")

    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)
    add_class(page, "pipette")
    mask_object(page)

    def run_propagation() -> None:
        page.click("#propagate-button")
        expect(page.locator("#propagate-button")).to_be_enabled(timeout=20_000)
        expect(page.locator("#status-line")).to_contain_text("Propagation complete")

    def is_frame_1_mask(request) -> bool:
        return "/frames/1/objects/" in request.url and request.url.endswith("/mask.png")

    def show_frame(index: int) -> None:
        page.fill("#frame-number-input", str(index))
        page.locator("#frame-number-input").press("Enter")

    run_propagation()
    with page.expect_request(is_frame_1_mask):
        show_frame(1)
    show_frame(0)
    expect(page.locator("#object-list li")).to_have_count(1)

    run_propagation()
    with page.expect_request(is_frame_1_mask, timeout=10_000):
        show_frame(1)


def test_propagate_covers_active_objects_and_skips_deactivated_ones(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    """Run submits every object with a saved mask on the current frame in
    one job; deactivating an object on that frame takes its mask out of
    the frame, so the run doesn't propagate it."""
    project_id = create_project_via_requests(live_server_url, "propagate deactivated test")

    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)

    # Two objects, each masked and saved on frame 0.
    add_class(page, "glove")
    mask_object(page, 15, 15)
    add_class(page, "tube")
    mask_object(page, 45, 45)
    expect(page.locator("#object-list li")).to_have_count(2)

    objects = httpx.get(f"{live_server_url}/api/v1/projects/{project_id}/objects").json()["objects"]
    object_id_by_label = {o["label_name"]: o["object_id"] for o in objects}

    glove_item = page.locator("#object-list li", has_text="glove")
    glove_item.get_by_role("button", name="Deactivate", exact=True).click()
    expect(glove_item.get_by_role("button", name="Activate", exact=True)).to_be_visible(
        timeout=10_000
    )

    page.click("#propagate-button")
    expect(page.locator("#status-line")).to_contain_text("Propagation complete", timeout=20_000)

    annotation = httpx.get(
        f"{live_server_url}/api/v1/projects/{project_id}/frames/9/annotations"
    ).json()
    propagated_ids = {o["object_id"] for o in annotation["objects"]}
    assert object_id_by_label["tube"] in propagated_ids
    assert object_id_by_label["glove"] not in propagated_ids


def test_propagate_requires_an_object_with_a_saved_mask(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    """Run covers every object with a saved mask on the current frame; with
    none of those, it refuses with a status message instead of submitting
    a job that would only fail server-side."""
    project_id = create_project_via_requests(live_server_url, "propagate no object test")

    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)

    page.click("#propagate-button")
    expect(page.locator("#status-line")).to_contain_text(
        "No object has a saved mask on this frame", timeout=10_000
    )


# Records what the page asks the browser for instead of really prompting,
# playing audio or showing OS notifications; hasFocus() -> false stands in
# for the user having switched to another tab.
_NOTICE_STUBS = """
window.__notices = [];
window.__chimeNotes = 0;
class FakeNotification {
  constructor(title, options) { window.__notices.push({ title, body: options.body }); }
  close() {}
}
FakeNotification.permission = "granted";
FakeNotification.requestPermission = () => Promise.resolve("granted");
window.Notification = FakeNotification;
class FakeAudioContext {
  constructor() { this.state = "running"; this.currentTime = 0; this.destination = {}; }
  resume() { return Promise.resolve(); }
  createOscillator() {
    return {
      frequency: {}, connect: (node) => node,
      start: () => { window.__chimeNotes += 1; }, stop: () => {},
    };
  }
  createGain() {
    const param = { setValueAtTime() {}, exponentialRampToValueAtTime() {} };
    return { gain: param, connect: (node) => node };
  }
}
window.AudioContext = FakeAudioContext;
document.hasFocus = () => false;
"""


def test_finished_propagation_chimes_and_notifies_when_the_tab_is_unfocused(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "propagate notify test")
    page.add_init_script(_NOTICE_STUBS)

    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)
    expect(page.locator("#propagation-notify")).to_be_checked()

    add_class(page, "pipette")
    mask_object(page)

    page.click("#propagate-button")
    expect(page.locator("#status-line")).to_contain_text("Propagation complete", timeout=20_000)

    notices = page.evaluate("window.__notices")
    assert notices == [
        {"title": "VISTLabel — propagate notify test", "body": "Propagation complete"}
    ]
    assert page.evaluate("window.__chimeNotes") == 3  # the success chime
    assert page.title().startswith("✓ ")

    # Unticking Notify silences the next run entirely.
    page.uncheck("#propagation-notify")
    page.click("#propagate-button")  # disables the button before returning
    expect(page.locator("#propagate-button")).to_be_enabled(timeout=20_000)
    assert len(page.evaluate("window.__notices")) == 1
    assert page.evaluate("window.__chimeNotes") == 3


def test_delete_removes_a_locked_propagated_mask_from_one_frame_only(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = create_project_via_requests(live_server_url, "propagate lock test")
    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)
    add_class(page, "pipette")
    mask_object(page)

    page.click("#propagate-button")
    expect(page.locator("#status-line")).to_have_text("Propagation complete", timeout=20_000)
    # A run doesn't lock its objects.
    objects_url = f"{live_server_url}/api/v1/projects/{project_id}/objects"
    objects = httpx.get(objects_url).json()
    assert [o["locked"] for o in objects["objects"]] == [False]

    object_id = objects["objects"][0]["object_id"]
    httpx.patch(
        f"{objects_url}/{object_id}",
        json={"expected_revision": objects["revision"], "locked": True},
    ).raise_for_status()
    page.reload()
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)

    def objects_on(frame: int) -> int:
        url = f"{live_server_url}/api/v1/projects/{project_id}/frames/{frame}/annotations"
        return len(httpx.get(url).json()["objects"])

    # On the last frame, Delete takes the locked mask off that frame only.
    page.fill("#frame-number-input", "9")
    page.locator("#frame-number-input").press("Enter")
    expect(page.locator("#frame-slider")).to_have_value("9", timeout=10_000)
    # Select it in the object list (clicking its name, not one of its buttons).
    page.locator("#object-list li span", has_text="pipette").click()
    page.once("dialog", lambda dialog: dialog.accept())
    page.keyboard.press("Delete")
    expect(page.locator("#status-line")).to_contain_text("from frame 9 only", timeout=10_000)
    assert objects_on(9) == 0
    assert objects_on(8) == 1
    assert (
        len(httpx.get(f"{live_server_url}/api/v1/projects/{project_id}/objects").json()["objects"])
        == 1
    )

    # "Remove here" in the list does the same on another frame.
    page.fill("#frame-number-input", "5")
    page.locator("#frame-number-input").press("Enter")
    expect(page.locator("#frame-slider")).to_have_value("5", timeout=10_000)
    page.locator("#object-list li .object-remove-here").click()
    expect(page.locator("#status-line")).to_contain_text("from frame 5 only", timeout=10_000)
    assert objects_on(5) == 0
    assert objects_on(4) == 1


def _seed_object_on_frame(page: Page, live_server_url: str, name: str, frame: int) -> str:
    project_id = create_project_via_requests(live_server_url, name)
    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)

    page.fill("#frame-number-input", str(frame))
    page.press("#frame-number-input", "Enter")
    expect(page.locator("#frame-slider")).to_have_value(str(frame))
    add_class(page, "pipette")
    mask_object(page)
    return project_id


def test_propagate_to_an_earlier_frame_runs_backward(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    """There is no direction to pick: an end frame before the current one
    means propagating back to it."""
    project_id = _seed_object_on_frame(page, live_server_url, "propagate backward ui", 5)

    page.fill("#propagation-end-frame", "2")
    page.click("#propagate-button")

    expect(page.locator("#status-line")).to_contain_text(
        "Propagation complete", timeout=20_000
    )
    runs = httpx.get(f"{live_server_url}/api/v1/projects/{project_id}/tracking-runs").json()
    assert [run["direction"] for run in runs] == ["backward"]
    for frame_index in (2, 3, 4):
        annotation = httpx.get(
            f"{live_server_url}/api/v1/projects/{project_id}/frames/{frame_index}/annotations"
        ).json()
        assert len(annotation["objects"]) == 1, frame_index


def test_propagate_to_the_current_frame_starts_nothing(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    project_id = _seed_object_on_frame(page, live_server_url, "propagate same frame ui", 5)

    page.fill("#propagation-end-frame", "5")
    page.click("#propagate-button")

    expect(page.locator("#status-line")).to_contain_text(
        "Frame 5 is the current frame -- pick another frame to propagate to"
    )
    runs = httpx.get(f"{live_server_url}/api/v1/projects/{project_id}/tracking-runs").json()
    assert runs == []


def test_propagate_to_box_keeps_a_frame_of_the_video(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    """tiny_test_video.mp4 has 10 frames: typed values are clamped to 0..9,
    an emptied box gets its last value back, and the two buttons fill in
    the first and the last frame."""
    project_id = create_project_via_requests(live_server_url, "propagate to box ui")
    page.goto(f"{live_server_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)
    end_frame = page.locator("#propagation-end-frame")

    for typed, shown in [("-4", "0"), ("25", "9"), ("3.7", "3"), ("", "3")]:
        end_frame.fill(typed)
        end_frame.press("Enter")
        expect(end_frame).to_have_value(shown)

    page.click("#propagation-last-frame-button")
    expect(end_frame).to_have_value("9")
    page.click("#propagation-first-frame-button")
    expect(end_frame).to_have_value("0")


def test_refused_propagation_request_clears_the_starting_text(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries
) -> None:
    """A request the server refuses (here: backend unavailable) starts no
    job, so the run status must not keep saying "starting..."."""
    _seed_object_on_frame(page, live_server_url, "propagate refused ui", 0)
    page.route(
        "**/propagate",
        lambda route: route.fulfill(
            status=409,
            content_type="application/json",
            body='{"detail": "backend \'sam3\' is unavailable: disabled in configuration"}',
        ),
    )

    page.click("#propagate-button")

    expect(page.locator("#status-line")).to_contain_text(
        "Propagation request failed: backend 'sam3' is unavailable"
    )
    expect(page.locator("#propagation-status")).to_have_text("")
    expect(page.locator("#propagate-button")).to_be_enabled()
