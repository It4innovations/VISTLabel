# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Steps shared by the annotation workspace browser tests."""

from __future__ import annotations

import re

from playwright.sync_api import Page, expect


def add_class(page: Page, name: str) -> None:
    """Add a class in the side panel."""
    page.fill("#new-class-name", name)
    page.click("#add-class-button")
    expect(page.locator("#status-line")).to_contain_text(f"Added class {name}")


def add_object(page: Page, class_name: str | None = None) -> None:
    """Press Add next to the class (the last one by default): a new object of
    it, selected and ready for clicks."""
    buttons = page.locator("#class-list button.class-add")
    button = (
        buttons.last
        if class_name is None
        else page.locator(f'#class-list button.class-add[aria-label$=": {class_name}"]')
    )
    button.click()
    expect(page.locator("#status-line")).to_contain_text("object -- click it in the frame")


def mask_object(page: Page, x: int = 20, y: int = 20, class_name: str | None = None) -> None:
    """Add an object of the class (the last one by default), left-click it
    with the +/- tool, and save the mask with Confirm Mask (Enter); the
    object stays selected."""
    add_object(page, class_name)
    page.locator("#frame-canvas").click(position={"x": x, "y": y})
    expect(page.locator("#status-line")).to_contain_text("not saved yet", timeout=10_000)
    page.keyboard.press("Enter")
    expect(page.locator("#status-line")).to_contain_text("Saved", timeout=10_000)
    expect(page.locator("#confirm-mask-button")).to_be_disabled()


def select_object(page: Page, index: int = 0) -> None:
    """Click an object's name in the object list (not one of its buttons)."""
    page.locator("#object-list li").nth(index).locator("span:not(.object-swatch)").first.click()
    expect(page.locator("#object-list li").nth(index)).to_have_class(re.compile(r"\bselected\b"))


def open_workspace(page: Page, base_url: str, project_id: str) -> None:
    page.goto(f"{base_url}/projects/{project_id}")
    expect(page.locator("#status-line")).to_contain_text("Ready", timeout=10_000)
