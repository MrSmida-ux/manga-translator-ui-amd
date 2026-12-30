# -*- coding: utf-8 -*-
"""Dedicated mask post-processing for the replace-translation erasure path.

This module intentionally does **not** reuse MTU's ``fit_text`` mask refinement
(CRF + polygon rasterisation).  Replace-translation already has matched OCR
regions, so we start from the detector's pixel mask (Koharu layout masks are
already cleaned glyph masks) and apply the mask cleanup steps used by
manga-remake's ``textdet.merge_masks``:

    threshold / close -> dilate -> ink snap -> fill holes / small boxes
    -> drop speck components / page-edge slivers -> bounded extra dilation

All steps are pure OpenCV/NumPy and operate on the original-resolution image,
so they are independent of the generic MTU pipeline and limited to the raw
regions that actually matched a translated region.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Constants mirrored from manga-remake textdet/detector.py and erase_worker.py.
_MASK_DILATE_PX = 2
_INK_SNAP_RADIUS = 2
_INK_SNAP_CONTRAST = 16
_FILL_BOX_MAX_SIDE = 220
_FILL_BOX_MAX_AREA = 24000
_FILL_BOX_MIN_RATIO = 0.06
_MIN_COMPONENT_AREA = 12


def _as_2d_mask(arr) -> Optional[np.ndarray]:
    if arr is None:
        return None
    out = np.asarray(arr)
    if out.size == 0:
        return None
    if out.ndim == 3:
        out = out[..., 0]
    if out.ndim != 2:
        return None
    return out


def hysteresis_threshold(prob: np.ndarray, hi: float = 0.55, lo: float = 0.3) -> np.ndarray:
    """Keep weak pixels only when connected to a strong text core.

    Same idea as remake's ``hysteresis_threshold``: avoids cutting thin strokes
    while rejecting isolated low-confidence speckles.
    """
    strong = (prob >= hi).astype(np.uint8)
    weak = (prob >= lo).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak, connectivity=8)
    if n <= 1:
        return np.zeros(prob.shape, dtype=np.uint8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(labels[strong > 0])] = True
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


def _binarize_raw_mask(raw_mask, image_shape: Tuple[int, int], threshold: float = 0.3) -> Optional[np.ndarray]:
    """Normalise detector output to a same-size 0/255 mask.

    Koharu layout detectors already return a cleaned binary glyph mask; other
    detectors may return a 0..1 probability map, which goes through hysteresis
    thresholding before cleanup.
    """
    arr = _as_2d_mask(raw_mask)
    if arr is None:
        return None
    h, w = int(image_shape[0]), int(image_shape[1])
    if arr.shape[:2] != (h, w):
        is_float = arr.dtype.kind == 'f'
        max_val = float(np.nanmax(arr)) if arr.size else 0.0
        interp = cv2.INTER_LINEAR if (is_float or max_val <= 1.5) else cv2.INTER_NEAREST
        arr = cv2.resize(arr.astype(np.float32 if interp == cv2.INTER_LINEAR else arr.dtype),
                         (w, h), interpolation=interp)

    max_val = float(np.nanmax(arr)) if arr.size else 0.0
    min_val = float(np.nanmin(arr)) if arr.size else 0.0
    is_soft = arr.dtype.kind == 'f' or max_val <= 1.5
    if not is_soft and arr.dtype.kind in 'ui' and 1.5 < max_val <= 255.0:
        # Some detectors return an 8-bit probability map instead of 0/255.
        try:
            unique_count = int(np.unique(arr).size)
        except Exception:
            unique_count = 0
        if unique_count > 8:
            arr = arr.astype(np.float32) / 255.0
            max_val = 1.0
            is_soft = True
    if is_soft:
        prob = arr.astype(np.float32)
        if max_val > 1.5:
            prob = prob / 255.0
            is_soft = True
        if max_val <= 1.5 and max_val > 1.0 and min_val >= 0.0:
            prob = np.clip(prob / max(max_val, 1.0), 0.0, 1.0)
        hi = max(0.55, float(threshold))
        mask = hysteresis_threshold(prob, hi=hi, lo=float(threshold))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        return np.where(mask > 0, 255, 0).astype(np.uint8)

    mask = np.where(arr > 0, 255, 0).astype(np.uint8)
    return mask


def _iter_region_lines(region) -> Iterable[np.ndarray]:
    lines = getattr(region, 'lines', None)
    if lines is None:
        return
    try:
        arr = np.asarray(lines, dtype=np.float32)
    except Exception:
        return
    if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 2:
        yield arr.reshape(-1, 2)
    elif arr.ndim == 3 and arr.shape[1] >= 3:
        for line in arr:
            pts = np.asarray(line, dtype=np.float32).reshape(-1, 2)
            if pts.shape[0] >= 3:
                yield pts


def build_region_gate(
    image_shape: Tuple[int, int],
    regions: Optional[Sequence],
    margin_px: Optional[int] = None,
) -> np.ndarray:
    """Build the allowed area from the raw regions being replaced.

    The mask is later limited to connected components that overlap this gate,
    so text/SFX outside the matched regions is left untouched.  The gate uses
    an expanded bounding rectangle rather than an exact polygon so stroke
    tails and anti-aliased edges are not clipped.
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    gate = np.zeros((h, w), dtype=np.uint8)
    if not regions:
        return gate
    for region in regions:
        font_size = float(getattr(region, 'font_size', 0) or 0)
        if margin_px is not None:
            margin = max(0, int(margin_px))
        elif font_size > 0:
            margin = max(4, min(12, int(round(font_size * 0.25))))
        else:
            margin = 6
        for pts in _iter_region_lines(region):
            x, y, bw, bh = cv2.boundingRect(pts.astype(np.float32))
            x0 = max(0, x - margin)
            y0 = max(0, y - margin)
            x1 = min(w - 1, x + bw - 1 + margin)
            y1 = min(h - 1, y + bh - 1 + margin)
            if x1 >= x0 and y1 >= y0:
                cv2.rectangle(gate, (x0, y0), (x1, y1), 255, -1)
    return gate


def fallback_mask_from_regions(
    image_shape: Tuple[int, int],
    regions: Optional[Sequence],
    margin_px: int = 1,
) -> np.ndarray:
    """Conservative fallback when no usable detector pixel mask exists."""
    h, w = int(image_shape[0]), int(image_shape[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    if not regions:
        return mask
    for region in regions:
        for pts in _iter_region_lines(region):
            x, y, bw, bh = cv2.boundingRect(pts.astype(np.float32))
            x0 = max(0, x - margin_px)
            y0 = max(0, y - margin_px)
            x1 = min(w - 1, x + bw - 1 + margin_px)
            y1 = min(h - 1, y + bh - 1 + margin_px)
            if x1 >= x0 and y1 >= y0:
                cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    return mask


def filter_components_by_gate(mask: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """Keep whole connected components that overlap the matched-region gate.

    Keeping the full component (rather than pixelwise AND with the gate) avoids
    cutting anti-aliased stroke ends at the bbox boundary; components wholly
    outside the matched regions are removed.
    """
    if mask is None or mask.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if gate is None or gate.size == 0 or not np.any(gate > 0):
        return np.where(mask > 0, 255, 0).astype(np.uint8)

    binary = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return np.zeros_like(binary, dtype=np.uint8)

    keep = np.zeros(n, dtype=bool)
    h, w = binary.shape[:2]
    gate_bin = gate > 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        x1 = min(w, x + bw)
        y1 = min(h, y + bh)
        comp = labels[y:y1, x:x1] == i
        comp_area = int(area) or int(comp.sum())
        if comp_area <= 0:
            continue
        overlap = int(np.count_nonzero(comp & gate_bin[y:y1, x:x1]))
        if overlap > 0:
            keep[i] = True
    if not np.any(keep):
        return np.zeros_like(binary, dtype=np.uint8)
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _drop_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


def _fill_text_boxes(
    mask: np.ndarray,
    max_side: int = _FILL_BOX_MAX_SIDE,
    max_area: int = _FILL_BOX_MAX_AREA,
    min_ratio: float = _FILL_BOX_MIN_RATIO,
) -> np.ndarray:
    """Fill the bounding rectangle of small glyph-like components.

    Ported from remake's ``_fill_text_boxes``: the detector may only cover part
    of a character on faint ink / screentone noise, leaving visible residue.
    Only small, reasonably dense components are filled; large artwork/text
    blocks are left alone.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    out = mask.copy()
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w > max_side or h > max_side:
            continue
        box = int(w) * int(h)
        if box <= 0 or box > max_area or area / float(box) < min_ratio:
            continue
        out[y:y + h, x:x + w] = 255
    return out


def _drop_border_slivers(mask: np.ndarray, edge: int = 3, max_area: int = 400) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    h, w = mask.shape[:2]
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touch = x <= edge or y <= edge or x + bw >= w - edge or y + bh >= h - edge
        keep[i] = not (touch and area < max_area)
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def snap_to_ink(
    mask: np.ndarray,
    image_rgb: Optional[np.ndarray],
    radius: int = _INK_SNAP_RADIUS,
    contrast: int = _INK_SNAP_CONTRAST,
    connected: bool = True,
) -> np.ndarray:
    """Pull mask edges onto actual dark strokes at original resolution.

    Ported from remake's ``snap_to_ink``.  Only darker pixels within ``radius``
    of the existing mask are added, and only if connected to the mask, which
    catches anti-aliased stroke edges without growing into background art.
    """
    if mask is None or image_rgb is None:
        return mask
    img = np.asarray(image_rgb)
    if img.ndim == 2:
        gray = img.astype(np.uint8)
    elif img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    elif img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        return mask
    if gray.shape[:2] != mask.shape[:2]:
        return mask
    # medianBlur needs odd kernel; 31 is remake's default and works for normal pages.
    k = 31 if min(gray.shape[:2]) >= 31 else max(3, (min(gray.shape[:2]) // 2) * 2 - 1)
    bg = cv2.medianBlur(gray, k)
    ink = ((bg.astype(np.int16) - gray.astype(np.int16)) > int(contrast)).astype(np.uint8) * 255
    r = max(1, int(radius))
    near = cv2.dilate(
        mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1)),
    )
    merged = cv2.bitwise_or(mask, cv2.bitwise_and(ink, near))
    if connected:
        n, labels = cv2.connectedComponents((merged > 0).astype(np.uint8), connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[np.unique(labels[mask > 0])] = True
        keep[0] = False
        merged = np.where(keep[labels], 255, 0).astype(np.uint8)
    return merged


def _dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    px = int(px)
    if px <= 0 or mask is None or not np.any(mask > 0):
        return mask
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    return cv2.dilate(mask, kern)


def build_replace_erase_mask(
    image_rgb: np.ndarray,
    raw_mask,
    regions: Optional[Sequence],
    *,
    text_threshold: float = 0.3,
    dilation_offset: int = 0,
    logger=None,
) -> Tuple[np.ndarray, dict]:
    """Build the erasure mask for replace-translation from detector pixels.

    Parameters
    ----------
    image_rgb:
        Original raw page, RGB, used for ink snapping.
    raw_mask:
        Detector pixel mask (Koharu layout mask preferred; soft probability maps
        also accepted).
    regions:
        The raw ``TextBlock`` objects matched to a translated region (the
        regions that will be erased).  Their expanded boxes act as a gate so
        unmatched text / SFX is never touched.
    text_threshold:
        Low threshold used when ``raw_mask`` is a probability map.
    dilation_offset:
        MTU's existing "mask dilation offset" setting.  It is folded into a
        bounded extra ellipse dilation on the remake-style base dilation so
        existing tuning keeps affecting replace mode without exploding masks.

    Returns
    -------
    (mask, info)
        uint8 0/255 mask and diagnostics for logging/tests.
    """
    if image_rgb is None:
        return np.zeros((1, 1), dtype=np.uint8), {'source': 'missing_image'}
    img = np.asarray(image_rgb)
    h, w = img.shape[:2]
    stats = {
        'source': 'none',
        'raw_mask_px': 0,
        'gated_mask_px': 0,
        'final_mask_px': 0,
        'base_dilate_px': _MASK_DILATE_PX,
        'extra_dilate_px': 0,
    }

    raw = _binarize_raw_mask(raw_mask, (h, w), threshold=text_threshold)
    if raw is not None and np.any(raw > 0):
        mask = raw
        stats['source'] = 'detector_mask'
        stats['raw_mask_px'] = int(np.count_nonzero(mask))
    else:
        mask = fallback_mask_from_regions((h, w), regions)
        stats['source'] = 'region_fallback'

    gate = None
    if regions is not None:
        gate = build_region_gate((h, w), regions)
    if gate is not None and np.any(gate > 0):
        if np.any(mask > 0):
            mask = filter_components_by_gate(mask, gate)
        if not np.any(mask > 0):
            # Detector mask missed this matched block entirely: fall back to
            # its region boxes rather than leaving the original text behind.
            mask = fallback_mask_from_regions((h, w), regions)
            stats['source'] = 'region_fallback'
    stats['gated_mask_px'] = int(np.count_nonzero(mask))
    if not np.any(mask > 0):
        stats['final_mask_px'] = 0
        return np.zeros((h, w), dtype=np.uint8), stats

    # Remake merge_masks post-processing (pure pixel cleanup, no CRF).
    mask = snap_to_ink(mask, img)
    mask = _fill_holes(mask)
    mask = _fill_text_boxes(mask)
    mask = _drop_small(mask, _MIN_COMPONENT_AREA)
    mask = _drop_border_slivers(mask)

    extra = 0
    try:
        offset = int(dilation_offset)
        if offset > 0:
            # Legacy scale: MTU's offset was relative to glyph size, roughly 0.3x.
            extra = max(0, min(20, int(round(offset * 0.3))))
    except Exception:
        extra = 0
    stats['extra_dilate_px'] = extra
    mask = _dilate_mask(mask, _MASK_DILATE_PX + extra)
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    # Re-apply component gate after dilation only by intersecting with a slightly
    # larger gate?  Dilation is only a few px and region margin >= 4px, so keep it.

    stats['final_mask_px'] = int(np.count_nonzero(mask))
    if logger is not None:
        try:
            logger(
                "[ReplaceMask] source=%s raw=%spx gated=%spx final=%spx "
                "base_dilate=%spx extra=%spx",
                stats['source'], stats['raw_mask_px'], stats['gated_mask_px'],
                stats['final_mask_px'], stats['base_dilate_px'], stats['extra_dilate_px'],
            )
        except Exception:
            pass
    return mask, stats