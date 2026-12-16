# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from vistlabel.api.pages import initial_backend_id
from vistlabel.segmentation.registry import build_registry
from vistlabel.settings import AppSettings


def test_fake_backend_is_not_registered_by_default() -> None:
    registry = build_registry(AppSettings())

    assert "fake" not in registry
    assert [d.backend_id for d in registry.list_descriptors()] == ["sam21", "sam3", "yolo_sam"]


def test_fake_backend_is_registered_last_when_enabled() -> None:
    registry = build_registry(AppSettings(runtime={"enable_fake_backend": True}))

    assert [d.backend_id for d in registry.list_descriptors()][-1] == "fake"


@pytest.mark.parametrize(
    ("enable_fake", "selected", "default", "expected"),
    [
        (False, "sam21", "sam3", "sam21"),  # the project's own choice wins
        (False, None, "sam3", "sam3"),  # no choice yet: the configured default
        # A project left on fake by an older version opens on the default
        # once fake is off, not on a backend every request would 404 on.
        (False, "fake", "sam3", "sam3"),
        (True, "fake", "sam3", "fake"),
        # An unregistered default (an old config still saying fake) falls
        # back to the first registered backend.
        (False, None, "fake", "sam21"),
    ],
)
def test_initial_backend_id(
    enable_fake: bool, selected: str | None, default: str, expected: str
) -> None:
    registry = build_registry(AppSettings(runtime={"enable_fake_backend": enable_fake}))

    assert initial_backend_id(registry, selected, default) == expected
