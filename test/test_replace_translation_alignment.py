import _bootstrap  # noqa: F401

import asyncio
import os

import cv2
import numpy as np
from PIL import Image

import manga_translator.utils.replace_translation as replace_translation
from manga_translator.config import Config, Inpainter
from manga_translator.utils.generic import Context
from manga_translator.utils.replace_translation_alignment import (
    estimate_replacement_alignment,
    filter_unchanged_regions,
    filter_unchanged_text_matches,
    normalize_unchanged_text,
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


def test_normalize_unchanged_text_handles_width_space_and_format_chars():
    assert normalize_unchanged_text(" SEX \n♡\u200b ") == "SEX♡"
    assert normalize_unchanged_text("ＳＥＸ♡") == "SEX♡"
    assert normalize_unchanged_text(None) == ""
    assert normalize_unchanged_text("   ") == ""


def test_filter_unchanged_text_matches_skips_identical_ocr_pairs_only():
    quad = [[0, 0], [10, 0], [10, 10], [0, 10]]
    raw_regions = [
        TextBlock(lines=[np.array(quad, dtype=float)], texts=["SEX♡"]),
        TextBlock(lines=[np.array(quad, dtype=float)], texts=["バタン"]),
        TextBlock(lines=[np.array(quad, dtype=float)], texts=["AA"]),
        TextBlock(lines=[np.array(quad, dtype=float)], texts=[""]),
    ]
    trans_regions = [
        TextBlock(lines=[np.array(quad, dtype=float)], texts=[" SEX♡\n"]),
        TextBlock(lines=[np.array(quad, dtype=float)], texts=["バタン"]),
        TextBlock(lines=[np.array(quad, dtype=float)], texts=["ZZ"]),
        TextBlock(lines=[np.array(quad, dtype=float)], texts=[""]),
    ]
    matches = [(0, 0, 0.9), (1, 1, 0.9), (2, 2, 0.9), (3, 3, 0.9)]

    kept, skipped = filter_unchanged_text_matches(raw_regions, trans_regions, matches)

    assert kept == [(2, 2, 0.9), (3, 3, 0.9)]
    assert skipped == [(0, 0, 0.9), (1, 1, 0.9)]


class _FakeReplaceTranslator:
    """Minimal translator double: no OCR/model, only geometry and flow wiring."""

    verbose = False
    save_text = False
    save_quality = 100

    def __init__(self, raw_regions, translated_regions, raw_path=None):
        self.raw_regions = raw_regions
        self.translated_regions = translated_regions
        self.raw_path = str(raw_path) if raw_path is not None else None
        self.last_render_regions = None
        self.inpaint_models = []
        self.inpaint_regions = []
        self.inpaint_masks = []
        self.render_calls = 0

    def _check_cancelled(self):
        pass

    def _set_image_context(self, config, image):
        pass

    async def _translate_until_translation(self, image, config):
        ctx = Context()
        ctx.input = image
        ctx.image_name = image.name
        ctx.img_rgb = np.array(image.convert("RGB"))
        ctx.text_regions = self.raw_regions if image.name == self.raw_path else self.translated_regions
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
        self.inpaint_models.append(config.inpainter.inpainter)
        self.inpaint_regions.append([getattr(r, 'text', '') for r in ctx.text_regions])
        self.inpaint_masks.append(
            ctx.mask.copy() if getattr(ctx, 'mask', None) is not None else None
        )
        return np.array(ctx.img_rgb)

    async def _run_text_rendering(self, config, ctx):
        self.render_calls += 1
        self.last_render_regions = list(ctx.text_regions)
        return np.array(ctx.img_inpainted)

    async def _report_progress(self, *args, **kwargs):
        pass

    def _notify_file_completed(self, ctx):
        pass

    def _cleanup_context_memory(self, ctx, **kwargs):
        pass


def test_replace_flow_matches_regions_through_alignment(tmp_path):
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

    custom_translated_dir = tmp_path / "my_translated"
    custom_translated_dir.mkdir()
    raw_path = tmp_path / "raw.png"
    translated_path = custom_translated_dir / "translated_001.png"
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
    translator = _FakeReplaceTranslator([raw_region], [translated_region], raw_path=raw_path)
    config = Config()
    config.render.replace_translated_images_dir = str(custom_translated_dir)
    config.render.replace_translation_match_by_order = True

    results = asyncio.run(
        replace_translation.translate_batch_replace_translation(
            translator, [(str(raw_path), config)], save_info=None
        )
    )

    assert len(results) == 1
    assert results[0].success is True
    assert translator.last_render_regions is not None
    assert [region.translation for region in translator.last_render_regions] == ["ZZ"]


def test_replace_flow_skips_text_identical_region_from_mask_and_render(tmp_path):
    page = _synthetic_page()
    cv2.putText(page, "AA", (120, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
    cv2.putText(page, "AA", (320, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

    # Make the first (skipped) region visually different so the ink-shape
    # filter keeps it; only OCR-text comparison can identify it as unchanged.
    translated = page.copy()
    cv2.rectangle(translated, (95, 95), (205, 155), (255, 255, 255), -1)
    cv2.putText(translated, "WW", (120, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
    cv2.rectangle(translated, (295, 295), (405, 355), (255, 255, 255), -1)
    cv2.putText(translated, "ZZ", (320, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

    raw_path = tmp_path / "raw.png"
    translated_dir = tmp_path / "translated"
    translated_dir.mkdir()
    Image.fromarray(page).save(raw_path)
    Image.fromarray(translated).save(translated_dir / "raw.png")

    skipped_quad = np.array([[100, 100], [200, 100], [200, 150], [100, 150]], dtype=float)
    changed_quad = np.array([[300, 300], [400, 300], [400, 350], [300, 350]], dtype=float)
    raw_regions = [
        TextBlock(lines=[skipped_quad], texts=["SEX♡"]),
        TextBlock(lines=[changed_quad], texts=["AA"]),
    ]
    translated_regions = [
        TextBlock(lines=[skipped_quad], texts=[" SEX♡\n"]),
        TextBlock(lines=[changed_quad], texts=["ZZ"]),
    ]
    translator = _FakeReplaceTranslator(raw_regions, translated_regions, raw_path=raw_path)
    config = Config()
    config.inpainter.inpainter = Inpainter.none
    config.render.replace_use_lama_manga = True
    config.render.replace_translated_images_dir = str(translated_dir)
    config.render.replace_feature_alignment = False
    config.render.replace_skip_unchanged = True

    results = asyncio.run(
        replace_translation.translate_batch_replace_translation(
            translator, [(str(raw_path), config)], save_info=None
        )
    )

    assert len(results) == 1
    assert results[0].success is True
    # Only the changed region is rendered and inpainted.
    assert [region.translation for region in translator.last_render_regions] == ["ZZ"]
    assert translator.inpaint_regions == [["AA"]]
    mask = translator.inpaint_masks[0]
    assert mask is not None
    assert int(mask[105:145, 105:195].max()) == 0
    assert int(mask[305:345, 305:395].max()) > 0


def test_lama_manga_inpainter_is_registered():
    from manga_translator.inpainting import INPAINTERS

    assert INPAINTERS[Inpainter.lama_manga].__name__ == "LamaMangaInpainter"


def test_replace_flow_can_force_lama_manga_for_erasure(tmp_path):
    page = _synthetic_page()
    cv2.putText(page, "AA", (120, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
    translated = page.copy()
    cv2.rectangle(translated, (95, 95), (205, 155), (255, 255, 255), -1)
    cv2.putText(translated, "ZZ", (120, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

    raw_path = tmp_path / "raw.png"
    Image.fromarray(page).save(raw_path)
    translated_dir = tmp_path / "manga_translator_work" / "translated_images"
    translated_dir.mkdir(parents=True)
    Image.fromarray(translated).save(translated_dir / "raw.png")

    raw_region = TextBlock(
        lines=[np.array([[100, 100], [200, 100], [200, 150], [100, 150]], dtype=float)],
        texts=["AA"],
    )
    translated_region = TextBlock(
        lines=[np.array([[100, 100], [200, 100], [200, 150], [100, 150]], dtype=float)],
        texts=["ZZ"],
    )
    translator = _FakeReplaceTranslator([raw_region], [translated_region], raw_path=raw_path)
    config = Config()
    config.inpainter.inpainter = Inpainter.none
    config.render.replace_use_lama_manga = True

    results = asyncio.run(
        replace_translation.translate_batch_replace_translation(
            translator, [(str(raw_path), config)], save_info=None
        )
    )

    assert len(results) == 1
    assert results[0].success is True
    assert translator.inpaint_models == [Inpainter.lama_manga]
    # The per-image override must not leak into the config used by other modes.
    assert config.inpainter.inpainter == Inpainter.none
    # OCR re-render is still the default rendering path when direct paste is off.
    assert translator.render_calls == 1


def test_find_translated_image_prefers_configured_directory(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_path = raw_dir / "001.png"
    Image.new("RGB", (4, 4)).save(raw_path)

    default_dir = raw_dir / "manga_translator_work" / "translated_images"
    default_dir.mkdir(parents=True)
    default_path = default_dir / "001.png"
    Image.new("RGB", (4, 4)).save(default_path)

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    custom_path = custom_dir / "001.png"
    Image.new("RGB", (4, 4)).save(custom_path)

    assert replace_translation.find_translated_image(str(raw_path), str(custom_dir)) == str(custom_path)
    assert replace_translation.find_translated_image(str(raw_path)) == str(default_path)


def test_order_matching_pairs_by_natural_filename_order(tmp_path):
    raw_dir = tmp_path / "raw"
    translated_dir = tmp_path / "translated"
    raw_dir.mkdir()
    translated_dir.mkdir()
    raw_names = ["page10.png", "page2.png", "page1.png"]
    translated_names = ["scan10.png", "scan2.png", "scan1.png"]
    for name in raw_names:
        Image.new("RGB", (4, 4)).save(raw_dir / name)
    for name in translated_names:
        Image.new("RGB", (4, 4)).save(translated_dir / name)

    raw_paths = [str(raw_dir / name) for name in raw_names]
    mapping = replace_translation.build_translated_image_order_map(
        [(path, str(translated_dir)) for path in raw_paths]
    )

    key = lambda path: os.path.normcase(os.path.normpath(os.path.abspath(path)))
    assert mapping[key(raw_dir / "page1.png")] == str(translated_dir / "scan1.png")
    assert mapping[key(raw_dir / "page2.png")] == str(translated_dir / "scan2.png")
    assert mapping[key(raw_dir / "page10.png")] == str(translated_dir / "scan10.png")

    # Extra raw images without a translated partner are skipped (manga-remake behavior).
    extra = raw_dir / "page11.png"
    Image.new("RGB", (4, 4)).save(extra)
    mapping = replace_translation.build_translated_image_order_map(
        [(path, str(translated_dir)) for path in raw_paths + [str(extra)]]
    )
    assert len(mapping) == 3
    assert key(extra) not in mapping


def test_missing_translated_image_reports_actionable_error(tmp_path):
    raw_path = tmp_path / "0003_left.jpg"
    translated_dir = tmp_path / "translated"
    translated_dir.mkdir()
    Image.new("RGB", (16, 16)).save(raw_path)
    Image.new("RGB", (16, 16)).save(translated_dir / "009.jpg")

    translator = _FakeReplaceTranslator([], [], raw_path=raw_path)
    config = Config()
    config.render.replace_translated_images_dir = str(translated_dir)

    results = asyncio.run(
        replace_translation.translate_batch_replace_translation(
            translator, [(str(raw_path), config)], save_info=None
        )
    )

    assert len(results) == 1
    assert results[0].success is False
    assert "Match by File Order" in results[0].translation_error
