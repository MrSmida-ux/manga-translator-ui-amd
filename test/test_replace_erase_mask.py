# -*- coding: utf-8 -*-
"""Tests for the replace-translation dedicated erase mask & eraser path."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from manga_translator.inpainting import inpainting_lama_manga as lama_manga_mod
from manga_translator.inpainting.inpainting_lama_manga import LamaMangaInpainter
from manga_translator.utils import replace_erase
from manga_translator.utils.replace_erase import (
    build_replace_erase_mask,
    filter_components_by_gate,
    hysteresis_threshold,
)
from manga_translator.utils.screentone_restore import restore_screentone
from manga_translator.utils.textblock import TextBlock


def _region(x0, y0, x1, y1, font_size=24.0):
    return TextBlock(
        lines=[np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)],
        texts=['text'],
        font_size=font_size,
    )


def test_mask_is_gated_to_matched_regions_only():
    image = np.full((200, 220, 3), 255, dtype=np.uint8)
    raw_mask = np.zeros((200, 220), dtype=np.uint8)
    # Two text blocks, raw detector sees both.
    raw_mask[20:45, 20:70] = 255
    raw_mask[120:145, 140:190] = 255

    region_a = _region(15, 15, 75, 50)
    mask, info = build_replace_erase_mask(image, raw_mask, [region_a])

    assert info['source'] == 'detector_mask'
    assert np.any(mask[15:55, 15:80] > 0)
    # The second block is outside the matched-region gate and must stay untouched.
    assert not np.any(mask[110:155, 130:200] > 0)
    assert int(info['final_mask_px']) > 0


def test_fallback_to_region_box_when_detector_mask_is_empty():
    image = np.full((120, 140, 3), 255, dtype=np.uint8)
    region = _region(30, 40, 90, 80)
    mask, info = build_replace_erase_mask(image, np.zeros((120, 140), np.uint8), [region])

    assert info['source'] == 'region_fallback'
    assert mask[60, 60] == 255
    # Base dilate (2px) + grow in eraser are expected; nearby region box is covered.
    assert np.any(mask[35:85, 25:95] > 0)


def test_hysteresis_keeps_connected_weak_pixels_and_drops_isolated_speck():
    prob = np.zeros((60, 60), dtype=np.float32)
    prob[20:30, 20:30] = 0.8
    prob[28:35, 20:30] = 0.35          # connected weak stroke tail
    prob[50:52, 50:52] = 0.35          # isolated weak speck
    mask = hysteresis_threshold(prob, hi=0.55, lo=0.3)

    assert mask[25, 25] == 255
    assert mask[33, 25] == 255
    assert mask[51, 51] == 0


def test_soft_detector_mask_is_thresholded_and_holes_filled():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    prob = np.zeros((100, 100), dtype=np.float32)
    # A hollow box: hole at center must be filled by _fill_holes.
    prob[20:60, 20:60] = 0.8
    prob[30:50, 30:50] = 0.0
    region = _region(15, 15, 65, 65)
    mask, info = build_replace_erase_mask(image, prob, [region], text_threshold=0.3)

    assert info['source'] == 'detector_mask'
    assert mask[40, 40] == 255


def test_ink_snap_recovers_nearby_stroke_edge():
    image = np.full((80, 100, 3), 255, dtype=np.uint8)
    # Black horizontal stroke x=20..50 at y=38..43.
    image[38:43, 20:50] = 0
    raw_mask = np.zeros((80, 100), dtype=np.uint8)
    # Detector mask stops slightly before the stroke end.
    raw_mask[38:43, 20:47] = 255
    region = _region(15, 30, 60, 50)

    mask, _ = build_replace_erase_mask(image, raw_mask, [region])
    # The dark pixels just beyond the raw mask are picked up by snap_to_ink
    # (then slightly expanded by final dilation).
    assert mask[40, 49] == 255


def test_dilation_offset_expands_mask_within_bounds():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    raw_mask = np.zeros((100, 100), dtype=np.uint8)
    raw_mask[45:55, 45:55] = 255
    region = _region(35, 35, 65, 65)

    mask0, _ = build_replace_erase_mask(image, raw_mask, [region], dilation_offset=0)
    mask10, _ = build_replace_erase_mask(image, raw_mask, [region], dilation_offset=10)

    assert int(np.count_nonzero(mask10)) > int(np.count_nonzero(mask0))
    # Offset is capped (0.3x, max 20px) and remains ~3px bigger here.
    ys0, xs0 = np.nonzero(mask0)
    ys10, xs10 = np.nonzero(mask10)
    assert ys0.min() - ys10.min() == 3
    assert xs0.min() - xs10.min() == 3


def test_component_gate_keeps_full_component_touching_gate():
    mask = np.zeros((60, 100), np.uint8)
    mask[10:20, 10:35] = 255
    mask[10:20, 70:90] = 255
    gate = np.zeros((60, 100), np.uint8)
    gate[5:25, 5:35] = 255

    out = filter_components_by_gate(mask, gate)
    assert np.any(out[10:20, 10:35] > 0)
    assert not np.any(out[10:20, 70:90] > 0)


def test_lama_manga_erase_rgb_runs_plain_fill_and_screentone_restore(monkeypatch):
    info_calls = []
    restore_calls = []

    def fake_erase(image_bgr, mask_u8, net=None, device=None, grow=2, plain_fill=True, log=None):
        info_calls.append({
            'shape': image_bgr.shape,
            'mask_px': int(np.count_nonzero(mask_u8)),
            'grow': grow,
            'plain_fill': plain_fill,
        })
        out = image_bgr.copy()
        out[mask_u8 > 0] = 255
        return out, {'mask_px': int(np.count_nonzero(mask_u8)), 'plain_px': 0, 'lama_px': 0, 'windows': 1}

    def fake_restore(bg, erased, mask, log=None):
        restore_calls.append(mask.copy())
        return erased.copy(), {'pixels': 7}

    monkeypatch.setattr(lama_manga_mod, 'erase_text_image', fake_erase)
    monkeypatch.setattr(lama_manga_mod, 'restore_screentone', fake_restore)
    monkeypatch.setattr(lama_manga_mod, 'enabled_by_env', lambda: True)

    dummy = SimpleNamespace(
        model=None,
        device='cpu',
        logger=SimpleNamespace(info=lambda *a, **k: None),
    )
    image = np.zeros((60, 70, 3), dtype=np.uint8)
    mask = np.zeros((60, 70), dtype=np.uint8)
    mask[20:30, 20:30] = 255

    out = LamaMangaInpainter.erase_rgb(dummy, image, mask, grow=2, plain_fill=True)

    assert out.shape == image.shape
    assert len(info_calls) == 1
    assert info_calls[0]['grow'] == 2
    assert info_calls[0]['plain_fill'] is True
    assert info_calls[0]['mask_px'] == 100
    assert len(restore_calls) == 1
    # restore_screentone receives the grow-expanded mask actually erased.
    assert int(np.count_nonzero(restore_calls[0])) > 100
    assert restore_calls[0][18, 25] == 255


def test_screentone_restore_early_exit_on_empty_mask():
    bg = np.zeros((80, 80, 3), dtype=np.uint8)
    erased = np.full((80, 80, 3), 255, dtype=np.uint8)
    mask = np.zeros((80, 80), dtype=np.uint8)
    out, stats = restore_screentone(bg, erased, mask, log=None)
    assert np.array_equal(out, erased)
    assert stats['filled_components'] == 0
    assert stats['pixels'] == 0