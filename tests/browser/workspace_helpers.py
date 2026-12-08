# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Steps shared by the annotation workspace browser tests."""

from __future__ import annotations

from playwright.sync_api import Page, expect


def add_class(page: Page, name: str) -> None:
    """Add a class in the side panel; it becomes the active class."""
    page.fill("#new-class-name", name)
    page.click("#add-class-button")
    expect(page.locator("#status-line")).to_contain_text(f"Active class: {name}")


def mask_object(page: Page, x: int = 20, y: int = 20) -> None:
    """Left-click with the segment tool: a new object of the active class is
    masked and saved at once. Enter then finishes it, so the next click
    starts another object."""
    page.locator("#frame-canvas").click(position={"x": x, "y": y})
    expect(page.locator("#status-line")).to_contain_text("Saved", timeout=10_000)
    page.keyboard.press("Enter")
    expect(page.locator("#finish-object-button")).to_be_disabled()


def open_workspace(page: Page, base_url: str, project_id: str) -> None:
    page.goto(f"{base_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)
