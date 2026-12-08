# Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
# SPDX-License-Identifier: MIT

"""Mask editing operations behind Merge, "Split into parts" and the Cut
tool: union of masks, connected parts, and cutting a mask along a drawn
polyline. All work on 2D boolean masks of the frame size."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

#: Parts smaller than this (in pixels) after a split or cut are crumbs left
#: by the cut line, not objects of their own; they are dropped.
MIN_PART_AREA = 25


def union_masks(masks: Sequence[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("union of no masks")
    out = np.zeros(masks[0].shape, dtype=bool)
    for mask in masks:
        out |= mask.astype(bool)
    return out


def split_components(mask: np.ndarray, min_area: int = MIN_PART_AREA) -> list[np.ndarray]:
    """8-connected parts of ``mask``, largest first, crumbs dropped."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    parts = [labels == index for index in range(1, count)]
    parts = [part for part in parts if int(part.sum()) >= min_area]
    parts.sort(key=lambda part: int(part.sum()), reverse=True)
    return parts


def cut_mask(
    mask: np.ndarray, line: Sequence[Sequence[float]], thickness: int = 3
) -> list[np.ndarray]:
    """Cut ``mask`` along the polyline ``line`` (frame pixel coordinates) and
    return the parts it falls into, largest first. The pixels under the line
    belong to no part."""
    cut = mask.astype(np.uint8).copy()
    points = np.array(line, dtype=np.float64).reshape(-1, 2).round().astype(np.int32)
    if len(points) >= 2:
        cv2.polylines(cut, [points], False, 0, thickness=max(1, int(thickness)))
    return split_components(cut.astype(bool))
