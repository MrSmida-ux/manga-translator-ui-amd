"""Geometry and unchanged-region helpers for replace-translation mode.

The replace-translation workflow reads text from an already translated page and
applies it to a raw page.  Those two pages often come from different scans:
different resolution, crop, or a small rotation/perspective difference.  A plain
scale + IoU match breaks in those cases.

The algorithms here are a focused port of the ones already validated in
``E:\\project\\manga-remake``:

* ``find_good_matches`` / ``_refine_alignment`` / ``align_layer_to_base``
  (AKAZE + FLANN/LSH + RANSAC homography + ECC refinement);
* ``filter_unchanged_blocks`` (ink-map mismatch check used to skip areas that
  were not translated, such as kept sound effects or logo art).

Only the parts needed by manga-translator are ported.  Nothing here changes the
old scale-based fallback: callers decide when to use these helpers and fall back
when ``estimate_replacement_alignment`` returns ``None``.
"""

from __future__ import annotations

import copy
import logging
import unicodedata
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .textblock import TextBlock

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature alignment
# ---------------------------------------------------------------------------


def _to_gray(image: np.ndarray) -> Optional[np.ndarray]:
    """Return a single-channel image; callers pass the RGB ``img_rgb`` arrays."""
    if image is None or getattr(image, 'size', 0) == 0:
        return None
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        return None
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.shape[2] == 1:
        return image[:, :, 0]
    return None


def _resize_for_features(gray: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    h, w = gray.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w))) if max_side and max_side > 0 else 1.0
    if scale >= 1.0:
        return gray, 1.0
    small = cv2.resize(
        gray,
        (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return small, scale


def _create_feature_backend():
    """Return ``(name, detector, is_binary)`` using the best available backend.

    AKAZE is the reference implementation's choice.  Some OpenCV builds ship
    without it (for example OpenCV 5 wheels without contrib); ORB and SIFT are
    equivalent fallbacks and are only used to keep the feature alive on those
    builds.  The geometry checks below are independent of the detector.
    """
    if hasattr(cv2, 'AKAZE_create'):
        try:
            return 'AKAZE', cv2.AKAZE_create(), True
        except cv2.error:
            pass
    if hasattr(cv2, 'ORB_create'):
        try:
            return 'ORB', cv2.ORB_create(nfeatures=5000), True
        except cv2.error:
            pass
    if hasattr(cv2, 'SIFT_create'):
        try:
            return 'SIFT', cv2.SIFT_create(), False
        except cv2.error:
            pass
    return None, None, False


def _feature_flann_matcher(is_binary: bool):
    if is_binary:
        # LSH parameters mirror manga-remake's tested AKAZE setup.
        index_params = dict(
            algorithm=6,  # FLANN_INDEX_LSH
            table_number=12,
            key_size=20,
            multi_probe_level=2,
        )
        search_params = dict(checks=50)
    else:
        index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
        search_params = dict(checks=100)
    return cv2.FlannBasedMatcher(index_params, search_params)


def find_good_matches(
    ref_gray: np.ndarray,
    img_gray: np.ndarray,
    min_good_matches: int = 100,
    ratio_thresh: float = 0.75,
    max_side: int = 2048,
):
    """Find feature matches between the raw page and translated page.

    Returns ``(ok, good_matches, src_pts, dst_pts)``.  ``src_pts`` are in the
    translated image coordinate space and ``dst_pts`` are in the raw image
    space, so the resulting homography maps translated -> raw.
    """
    if ref_gray is None or ref_gray.size == 0 or img_gray is None or img_gray.size == 0:
        return False, None, None, None

    ref_small, ref_scale = _resize_for_features(ref_gray, max_side)
    img_small, img_scale = _resize_for_features(img_gray, max_side)

    _, detector, is_binary = _create_feature_backend()
    if detector is None:
        return False, None, None, None
    kp_ref, des_ref = detector.detectAndCompute(ref_small, None)
    kp_img, des_img = detector.detectAndCompute(img_small, None)

    if des_ref is None or des_img is None or len(kp_ref) < 30 or len(kp_img) < 30:
        return False, None, None, None

    matcher = _feature_flann_matcher(is_binary)
    try:
        matches = matcher.knnMatch(des_img, des_ref, k=2)
    except cv2.error:
        return False, None, None, None

    good = []
    for match_pair in matches:
        if len(match_pair) != 2:
            continue
        m, n = match_pair
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    if len(good) < min_good_matches:
        return False, None, None, None

    src_pts = np.float32([kp_img[m.queryIdx].pt for m in good]) / img_scale
    dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good]) / ref_scale
    return True, good, src_pts, dst_pts


def _edge_map(gray: np.ndarray) -> np.ndarray:
    """Gradient magnitude map: robust against paper tone / overall brightness."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return mag / (float(mag.max()) + 1e-6)


def _refine_alignment(
    ref_gray: np.ndarray,
    img_gray: np.ndarray,
    homography: np.ndarray,
    max_correction: float = 4.0,
    min_cc: float = 0.2,
    ecc_max_side: int = 720,
) -> np.ndarray:
    """Refine a coarse homography with ECC on small edge maps (sub-pixel fix)."""
    if homography is None:
        return homography
    h, w = ref_gray.shape[:2]
    try:
        coarse = cv2.warpPerspective(
            img_gray,
            homography,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        scale = min(1.0, float(ecc_max_side) / float(max(h, w)))
        ws, hs = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
        if scale < 1.0:
            ref_small = cv2.resize(ref_gray, (ws, hs), interpolation=cv2.INTER_AREA)
            coarse_small = cv2.resize(coarse, (ws, hs), interpolation=cv2.INTER_AREA)
        else:
            ref_small, coarse_small = ref_gray, coarse

        edge_ref = _edge_map(ref_small)
        edge_coarse = _edge_map(coarse_small)
        if float(edge_ref.std()) < 1e-4 or float(edge_coarse.std()) < 1e-4:
            return homography

        warp = np.eye(3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5)
        cc, warp = cv2.findTransformECC(
            edge_ref, edge_coarse, warp, cv2.MOTION_HOMOGRAPHY, criteria, None, 5
        )
        if cc < min_cc:
            return homography

        # Invert and scale the small-image correction back into full-page space.
        s = np.array(
            [[ws / float(w), 0, 0], [0, hs / float(h), 0], [0, 0, 1]],
            dtype=np.float64,
        )
        warp_full = np.linalg.inv(s) @ np.linalg.inv(warp.astype(np.float64)) @ s
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        moved = cv2.perspectiveTransform(corners, warp_full) - corners
        if float(np.linalg.norm(moved.reshape(-1, 2), axis=1).mean()) > max_correction:
            return homography
        return (warp_full @ homography).astype(np.float64)
    except Exception as exc:  # OpenCV raises cv2.error on degenerate inputs
        logger.debug("ECC alignment refinement skipped: %s", exc)
        return homography


def estimate_replacement_alignment(
    raw_img: np.ndarray,
    translated_img: np.ndarray,
    min_good_matches: int = 100,
    ratio_thresh: float = 0.75,
    max_side: int = 2048,
    min_inlier_ratio: float = 0.5,
) -> Optional[np.ndarray]:
    """Estimate the translated -> raw homography for replacement translation.

    Returns ``None`` whenever the result is not trustworthy; the caller must
    then fall back to the legacy scale-only path.  Never raises for normal
    OpenCV failures so a bad image pair cannot abort the batch.
    """
    ref_gray = _to_gray(raw_img)
    img_gray = _to_gray(translated_img)
    if ref_gray is None or img_gray is None:
        return None
    try:
        ok, good, src_pts, dst_pts = find_good_matches(
            ref_gray, img_gray,
            min_good_matches=min_good_matches,
            ratio_thresh=ratio_thresh,
            max_side=max_side,
        )
        if not ok or src_pts is None or dst_pts is None:
            return None
        homography, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if homography is None or inlier_mask is None:
            return None
        inlier_ratio = float(inlier_mask.sum()) / max(1, len(good))
        if inlier_ratio < min_inlier_ratio:
            return None
        if not np.all(np.isfinite(homography)):
            return None
        # A reflection/collapse is never a valid scan-to-scan alignment.
        if float(np.linalg.det(homography[:2, :2])) <= 0.0:
            return None
        refined = _refine_alignment(ref_gray, img_gray, homography)
        if refined is None or not np.all(np.isfinite(refined)):
            return refined
        if float(np.linalg.det(refined[:2, :2])) <= 0.0:
            return None
        logger.info(
            "Replace alignment: %d good matches, inlier ratio %.2f, %s+ECC homography accepted",
            len(good), inlier_ratio, _create_feature_backend()[0],
        )
        return refined
    except Exception as exc:
        logger.warning("Replace alignment failed, falling back to scale matching: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Region / image transformation
# ---------------------------------------------------------------------------


_CACHED_REGION_ATTRS = (
    'xyxy', 'xywh', 'center', 'unrotated_polygons', 'unrotated_min_rect', 'min_rect',
    'polygon_aspect_ratio', 'unrotated_size', 'aspect_ratio', 'polygon_object', 'area',
)


def _clear_region_caches(region: TextBlock) -> None:
    for attr in _CACHED_REGION_ATTRS:
        if attr in region.__dict__:
            delattr(region, attr)


def _local_font_scale(homography: np.ndarray, points: np.ndarray, font_size: float) -> float:
    fallback = float(np.sqrt(abs(np.linalg.det(homography[:2, :2]))))
    if not np.isfinite(fallback) or fallback <= 0.0:
        fallback = 1.0
    if font_size <= 0:
        return fallback
    try:
        center = points.mean(axis=0).astype(np.float32)
        probe = np.float32([
            center,
            center + np.float32([font_size, 0.0]),
            center + np.float32([0.0, font_size]),
        ]).reshape(1, -1, 2)
        mapped = cv2.perspectiveTransform(probe, homography).reshape(-1, 2)
        sx = float(np.linalg.norm(mapped[1] - mapped[0])) / float(font_size)
        sy = float(np.linalg.norm(mapped[2] - mapped[0])) / float(font_size)
        scale = (sx + sy) / 2.0
        return scale if np.isfinite(scale) and scale > 0.0 else fallback
    except Exception:
        return fallback


def transform_regions_by_homography(
    regions: Sequence[TextBlock],
    homography: np.ndarray,
) -> List[TextBlock]:
    """Map translated-page text regions into raw-page coordinates.

    The returned objects are deep copies; cached geometry properties are
    cleared so downstream code recomputes them from the transformed lines.
    """
    if homography is None:
        return list(regions)
    transformed: List[TextBlock] = []
    for region in regions:
        new_region = copy.deepcopy(region)
        lines = getattr(new_region, 'lines', None)
        if lines is None or getattr(lines, 'size', 0) == 0:
            transformed.append(new_region)
            continue
        try:
            arr = np.asarray(lines, dtype=np.float32)
            shape = arr.shape
            points = arr.reshape(-1, 2)
            mapped = cv2.perspectiveTransform(points.reshape(1, -1, 2), homography)
            new_region.lines = mapped.reshape(shape)
            old_font_size = float(getattr(new_region, 'font_size', 0) or 0)
            if old_font_size > 0:
                scale = _local_font_scale(homography, points, old_font_size)
                new_region.font_size = max(1, int(round(old_font_size * scale)))
            _clear_region_caches(new_region)
        except Exception as exc:
            logger.warning("Failed to map a translated region through homography: %s", exc)
        transformed.append(new_region)
    return transformed


def warp_image_by_homography(
    image: np.ndarray,
    homography: np.ndarray,
    target_size: Tuple[int, int],
    *,
    is_mask: bool = False,
    border_value: int = 255,
) -> np.ndarray:
    """Warp a translated image (or its mask) into raw-image coordinates.

    ``target_size`` is ``(width, height)``.  The caller is responsible for
    checking that ``homography`` is not ``None``.
    """
    width, height = int(target_size[0]), int(target_size[1])
    flags = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.warpPerspective(
        image,
        homography,
        (width, height),
        flags=flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(border_value, border_value, border_value) if image.ndim == 3 else border_value,
    )


# ---------------------------------------------------------------------------
# Unchanged-region filtering
# ---------------------------------------------------------------------------


def _ink_map(gray: np.ndarray) -> np.ndarray:
    """Adaptive ink mask; ignores overall scan brightness / halftone tone."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    ink = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    # Remove isolated halftone/moiré dots (2x2 opening).
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _stroke_radius(ink: np.ndarray) -> float:
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    values = dist[ink > 0]
    return float(np.median(values)) if values.size else 1.0


def _region_bbox(region: TextBlock) -> Optional[Tuple[int, int, int, int]]:
    lines = getattr(region, 'lines', None)
    if lines is None or getattr(lines, 'size', 0) == 0:
        return None
    points = np.asarray(lines, dtype=np.float32).reshape(-1, 2)
    if points.shape[0] == 0:
        return None
    x1 = int(np.floor(float(points[:, 0].min())))
    y1 = int(np.floor(float(points[:, 1].min())))
    x2 = int(np.ceil(float(points[:, 0].max())))
    y2 = int(np.ceil(float(points[:, 1].max())))
    return x1, y1, x2, y2


def normalize_unchanged_text(text: Optional[str]) -> str:
    """Normalize OCR text for the "same text" unchanged-region check.

    OCR engines may disagree only on line breaks, whitespace, full-width
    punctuation or invisible format characters for the same rendered glyphs.
    NFKC plus whitespace/format-character removal keeps the comparison strict
    enough to avoid false matches between actual Japanese/Chinese text while
    catching cases like ``SEX♡`` and ``バタン``.
    """
    if not text:
        return ''
    normalized = unicodedata.normalize('NFKC', str(text)).replace('[BR]', '')
    return ''.join(
        ch for ch in normalized
        if not ch.isspace() and unicodedata.category(ch) != 'Cf'
    )


def filter_unchanged_text_matches(
    raw_regions: Sequence[TextBlock],
    translated_regions: Sequence[TextBlock],
    matches: Sequence[Tuple[int, int, float]],
) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
    """Split matched pairs into changed pairs and OCR-text-identical pairs.

    The ink-shape filter in :func:`filter_unchanged_regions` cannot reliably
    recognize regions whose glyphs are identical but whose scan/scale differs.
    This second pass compares the OCR texts of each geometrically matched pair:
    if both sides read exactly the same (after normalization), the pair must
    not be masked, inpainted or re-rendered.  Empty OCR text is never treated as
    identical so failed OCR cannot suppress a real translation.
    """
    kept: List[Tuple[int, int, float]] = []
    skipped: List[Tuple[int, int, float]] = []
    raw_count = len(raw_regions)
    trans_count = len(translated_regions)
    for raw_idx, trans_idx, overlap in matches:
        raw_text = (
            normalize_unchanged_text(getattr(raw_regions[raw_idx], 'text', ''))
            if 0 <= raw_idx < raw_count else ''
        )
        trans_text = (
            normalize_unchanged_text(getattr(translated_regions[trans_idx], 'text', ''))
            if 0 <= trans_idx < trans_count else ''
        )
        if raw_text and raw_text == trans_text:
            skipped.append((raw_idx, trans_idx, overlap))
        else:
            kept.append((raw_idx, trans_idx, overlap))
    return kept, skipped


def filter_unchanged_regions(
    reference_img: np.ndarray,
    candidate_img: np.ndarray,
    regions: Sequence[TextBlock],
    *,
    ratio: float = 0.11,
    search: int = 2,
    min_ink: int = 80,
    ink_lo: float = 0.5,
    ink_hi: float = 2.0,
    max_drop: float = 0.85,
) -> List[TextBlock]:
    """Drop regions whose glyphs are unchanged between raw and translated pages.

    The check compares ink *shapes* rather than brightness: two scans of the
    same page differ in tone, halftone and compression everywhere, so a plain
    pixel difference cannot tell "translated" from "dirty scan".  This is a
    region-level port of manga-remake's ``filter_unchanged_blocks``.

    ``reference_img`` and ``candidate_img`` must already share the raw-page
    coordinate space (the translated page should be warped or resized to it).
    When the comparison is inconclusive the region is kept, so a bad estimate
    never silently removes a real translation.  If more than ``max_drop`` of
    the judged regions look unchanged, the whole page is kept (likely a wrong
    page pairing or an untranslated page).
    """
    if not regions or reference_img is None or candidate_img is None:
        return list(regions)
    try:
        ref_gray = _to_gray(reference_img)
        cand_gray = _to_gray(candidate_img)
        if ref_gray is None or cand_gray is None:
            return list(regions)
        if ref_gray.shape[:2] != cand_gray.shape[:2]:
            cand_gray = cv2.resize(
                cand_gray, (ref_gray.shape[1], ref_gray.shape[0]), interpolation=cv2.INTER_AREA
            )
        ref_ink = _ink_map(ref_gray)
        cand_ink = _ink_map(cand_gray)
        if int(ref_ink.sum()) < 1000 or int(cand_ink.sum()) < 1000:
            return list(regions)

        height, width = ref_gray.shape[:2]
        radius = max(0.6, (_stroke_radius(ref_ink) + _stroke_radius(cand_ink)) / 2.0)
        tolerance = max(1.0, round(radius * 0.7, 1))
        dist_ref = cv2.distanceTransform((ref_ink == 0).astype(np.uint8), cv2.DIST_L2, 3)
        dist_cand = cv2.distanceTransform((cand_ink == 0).astype(np.uint8), cv2.DIST_L2, 3)

        kept: List[TextBlock] = []
        judged = 0
        dropped = 0
        for region in regions:
            bbox = _region_bbox(region)
            if bbox is None:
                kept.append(region)
                continue
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 - x1 < 6 or y2 - y1 < 6:
                kept.append(region)
                continue
            sub_ref = ref_ink[y1:y2, x1:x2] > 0
            n_ref = int(sub_ref.sum())
            n_cand = int((cand_ink[y1:y2, x1:x2] > 0).sum())
            if n_ref < min_ink or n_cand < min_ink:
                kept.append(region)
                continue
            density = n_cand / float(n_ref)
            if density < ink_lo or density > ink_hi:
                kept.append(region)
                continue

            judged += 1
            best_mismatch = 1.0
            for dy in range(-search, search + 1):
                for dx in range(-search, search + 1):
                    ys, xs = y1 + dy, x1 + dx
                    if ys < 0 or xs < 0 or ys + (y2 - y1) > height or xs + (x2 - x1) > width:
                        continue
                    shifted = cand_ink[ys:ys + (y2 - y1), xs:xs + (x2 - x1)] > 0
                    if int(shifted.sum()) < min_ink:
                        continue
                    ref_mismatch = float((dist_ref[y1:y2, x1:x2][shifted] > tolerance).mean())
                    cand_mismatch = float((dist_cand[ys:ys + (y2 - y1), xs:xs + (x2 - x1)][sub_ref] > tolerance).mean())
                    best_mismatch = min(best_mismatch, max(ref_mismatch, cand_mismatch))

            if best_mismatch < ratio:
                dropped += 1
            else:
                kept.append(region)

        if judged and dropped / float(judged) > max_drop:
            logger.warning(
                "Unchanged-region filter would drop %d/%d regions; keeping the page to avoid data loss",
                dropped, judged,
            )
            return list(regions)
        logger.info(
            "Unchanged-region filter: judged %d, skipped %d, kept %d",
            judged, dropped, len(kept),
        )
        return kept if kept else list(regions)
    except Exception as exc:
        logger.warning("Unchanged-region filter failed, keeping all regions: %s", exc)
        return list(regions)


__all__ = [
    'find_good_matches',
    'estimate_replacement_alignment',
    'transform_regions_by_homography',
    'warp_image_by_homography',
    'normalize_unchanged_text',
    'filter_unchanged_text_matches',
    'filter_unchanged_regions',
]
