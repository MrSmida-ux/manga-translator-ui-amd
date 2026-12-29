import _bootstrap  # noqa: F401

import asyncio

import cv2
import numpy as np
from PIL import Image

import manga_translator.utils.replace_translation as replace_translation
from manga_translator.config import Config
from manga_translator.utils.generic import Context
from manga_translator.utils.replace_translation_alignment import (
    estimate_replacement_alignment,
    filter_unchanged_regions,
    transform_regions_by_homography,
    warp_image_by_homography,
)
from manga_translator.utils.textblock import TextBlock


def _synthetic_page(height: int = 900, width: int = 600) -> np.ndarray:
    """A deterministic line-art page with enough features for AKAZE/ORB."""
    rng = np.random.default_rng(42)
    page = np.full((height, width, 3), 245, dtype=np.uint8)
    for _ in range(500):
        x1 = int(rng.integers(0, width))
        y1 = int(rng.integers(0, height))
        x2 = int(rng.integers(0, width))
        y2 = int(rng.integers(0, height))
        cv2.line(page, (x1, y1), (x2, y2), int(rng.integers(0, 80)), int(rng.integers(1, 4)))
    for _ in range(200):
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        cv2.circle(page, center, int(rng.integers(5, 40)), int(rng.integers(0, 100)), int(rng.integers(1, 4)))
    for _ in range(50):
        text = str(rng.integers(1000, 9999))
        position = (int(rng.integers(0, width - 100)), int(rng.integers(50, height)))
        cv2.putText(page, text, position, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return page


def test_estimate_alignment_handles_scale_and_offset():
    page = _synthetic_page()
    height, width = page.shape[:2]
    raw_to_translated = np.array(
        [[0.8, 0.0, 20.0], [0.0, 0.8, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    translated_size = (int(width * 0.8) + 40, int(height * 0.8) + 60)
    translated = cv2.warpPerspective(
        page, raw_to_translated, translated_size, borderValue=(255, 255, 255)
    )

    homography = estimate_replacement_alignment(page, translated)

    assert homography is not None, "known scale/offset pair must produce an alignment"
    true_translated_to_raw = np.linalg.inv(raw_to_translated)
    corners = np.float32(
        [[0, 0], [translated_size[0], 0], [translated_size[0], translated_size[1]], [0, translated_size[1]]]
    ).reshape(-1, 1, 2)
    expected = cv2.perspectiveTransform(corners, true_translated_to_raw).reshape(-1, 2)
    actual = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    assert float(np.abs(expected - actual).max()) < 2.0


def test_estimate_alignment_returns_none_on_featureless_images():
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    assert estimate_replacement_alignment(blank, blank.copy()) is None


def test_transform_regions_maps_quad_and_font_size():
    quad = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])
    region = TextBlock(lines=[quad], texts=["test"], font_size=20)
    # Populate the cached geometry to make sure the transform clears it.
    _ = region.center

    homography = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 20.0], [0.0, 0.0, 1.0]])
    transformed = transform_regions_by_homography([region], homography)[0]

    expected = np.array([[30.0, 40.0], [50.0, 40.0], [50.0, 60.0], [30.0, 60.0]])
    assert np.allclose(transformed.lines.reshape(-1, 2), expected)
    assert transformed.font_size == 40
    assert np.allclose(transformed.center, [40.0, 50.0])
    # The source region must stay untouched.
    assert np.allclose(region.lines.reshape(-1, 2), quad)
    assert region.font_size == 20


def test_warp_image_by_homography_shifts_pixels():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[10:20, 10:20] = 255
    homography = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 7.0], [0.0, 0.0, 1.0]])
    warped = warp_image_by_homography(image, homography, (60, 60), border_value=0)
    assert warped.shape == (60, 60, 3)
    # Square rows 10..19 / cols 10..19 moved by (dx=5, dy=7) -> rows 17..26 / cols 15..24.
    assert int(warped[20, 15].max()) > 0
    assert int(warped[10, 10].max()) == 0


def test_filter_unchanged_regions_drops_same_glyphs_and_keeps_changed():
    raw = np.full((300, 320, 3), 255, dtype=np.uint8)
    translated = np.full_like(raw, 255)
    cv2.putText(raw, "AAAA", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
    cv2.putText(raw, "BBBB", (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
    cv2.putText(translated, "AAAA", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
    cv2.putText(translated, "XXXX", (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)

    unchanged = TextBlock(lines=[np.array([[15, 30], [170, 30], [170, 90], [15, 90]])], texts=["AAAA"])
    changed = TextBlock(lines=[np.array([[15, 180], [170, 180], [170, 240], [15, 240]])], texts=["BBBB"])

    kept = filter_unchanged_regions(raw, translated, [unchanged, changed])

    assert [region.text for region in kept] == ["BBBB"]


class _FakeReplaceTranslator:
    """Minimal translator double: no OCR/model, only geometry and flow wiring."""

    verbose = False
    save_text = False
    save_quality = 100

    def __init__(self, raw_regions, translated_regions):
        self.raw_regions = raw_regions
        self.translated_regions = translated_regions
        self.last_render_regions = None

    def _check_cancelled(self):
        pass

    def _set_image_context(self, config, image):
        pass

    async def _translate_until_translation(self, image, config):
        ctx = Context()
        ctx.input = image
        ctx.image_name = image.name
        ctx.img_rgb = np.array(image.convert("RGB"))
        ctx.text_regions = self.raw_regions if image.name.endswith("raw.png") else self.translated_regions
        ctx.mask_raw = np.zeros(ctx.img_rgb.shape[:2], dtype=np.uint8)
        ctx.original_size = image.size
        return ctx

    async def _run_mask_refinement(self, config, ctx):
        mask = np.zeros(ctx.img_rgb.shape[:2], dtype=np.uint8)
        for region in ctx.text_regions:
            for line in np.asarray(region.lines).reshape(-1, 4, 2):
                cv2.fillPoly(mask, [line.astype(np.int32)], 255)
        return mask

    async def _run_inpainting(self, config, ctx):
        return np.array(ctx.img_rgb)

    async def _run_text_rendering(self, config, ctx):
        self.last_render_regions = list(ctx.text_regions)
        return np.array(ctx.img_inpainted)

    async def _report_progress(self, *args, **kwargs):
        pass

    def _notify_file_completed(self, ctx):
        pass

    def _cleanup_context_memory(self, ctx, **kwargs):
        pass


def test_replace_flow_matches_regions_through_alignment(tmp_path, monkeypatch):
    page = _synthetic_page()
    # Raw text occupies the box (100, 100)-(200, 150).
    cv2.putText(page, "AA", (120, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

    # The translated scan is smaller and shifted; the same content sits at
    # (140, 160)-(220, 200).  A scale-only fallback maps it to y~180..225 and
    # cannot overlap the raw box, so a successful match proves the homography
    # path was used.
    raw_to_translated = np.array(
        [[0.8, 0.0, 60.0], [0.0, 0.8, 80.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    translated = cv2.warpPerspective(page, raw_to_translated, (540, 800), borderValue=(255, 255, 255))
    cv2.rectangle(translated, (135, 155), (225, 205), (255, 255, 255), -1)
    cv2.putText(translated, "ZZ", (150, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

    raw_path = tmp_path / "raw.png"
    translated_path = tmp_path / "trans.png"
    Image.fromarray(page).save(raw_path)
    Image.fromarray(translated).save(translated_path)

    raw_region = TextBlock(
        lines=[np.array([[100, 100], [200, 100], [200, 150], [100, 150]], dtype=float)],
        texts=["AA"],
    )
    translated_region = TextBlock(
        lines=[np.array([[140, 160], [220, 160], [220, 200], [140, 200]], dtype=float)],
        texts=["ZZ"],
    )
    translator = _FakeReplaceTranslator([raw_region], [translated_region])
    config = Config()
    monkeypatch.setattr(replace_translation, "find_translated_image", lambda _path: str(translated_path))

    results = asyncio.run(
        replace_translation.translate_batch_replace_translation(
            translator, [(str(raw_path), config)], save_info=None
        )
    )

    assert len(results) == 1
    assert results[0].success is True
    assert translator.last_render_regions is not None
    assert [region.translation for region in translator.last_render_regions] == ["ZZ"]
