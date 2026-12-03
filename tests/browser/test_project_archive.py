# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Handing a project over through the projects page: Download saves the
whole project as a ZIP, Import project adds it back as a new project and
says that the original is still there."""

from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Dialog, Page, expect

from tests.conftest import create_project_via_requests
from vistlabel.video.ffmpeg import FfmpegBinaries

pytestmark = pytest.mark.browser


def test_download_then_import_a_project(
    page: Page, live_server_url: str, ffmpeg_binaries: FfmpegBinaries, tmp_path: Path
) -> None:
    create_project_via_requests(live_server_url, "handover")
    page.goto(live_server_url)
    expect(page.locator("#app-version")).to_contain_text("v")

    card = page.locator(".lv-card", has_text="handover")
    with page.expect_download() as download_info:
        card.locator(".lv-download-button").click()
    download = download_info.value
    assert download.suggested_filename == "handover.vistlabel.zip"
    archive = tmp_path / download.suggested_filename
    download.save_as(archive)

    page.click("#import-project-button")
    expect(page.locator("#create-source")).to_have_value("project")
    expect(page.locator("#project-source-fields")).to_be_visible()
    expect(page.locator("#video-source-fields")).to_be_hidden()
    expect(page.locator("#project_name")).not_to_have_attribute("required", "")

    messages: list[str] = []

    def accept(dialog: Dialog) -> None:
        messages.append(dialog.message)
        dialog.accept()

    page.on("dialog", accept)
    page.set_input_files("#project_file", str(archive))
    page.click("#submit-button")

    expect(page.locator(".lv-card", has_text="handover")).to_have_count(2, timeout=15_000)
    assert len(messages) == 1
    assert '"handover" is already in this VISTLabel' in messages[0]
