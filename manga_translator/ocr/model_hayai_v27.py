"""Hayai OCR v2.7 Supernova local OCR backend.

Hayai OCR is a crop-level vision-to-text model for manga / manhwa / manhua.
Unlike v2, the v2.7 checkpoint ships its own ``HayaiProcessor`` (remote code)
together with the image processor, so only a single model directory has to be
downloaded.  Everything else (region cropping, bubble filtering and 48px colour
prediction) is shared with the PaddleOCR-VL pipeline.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar, List

import numpy as np
import torch
from PIL import Image

from ..config import OcrConfig
from ..utils import Quadrilateral
from ..utils.image_modes import normalize_rgb_image
from .model_paddleocr_vl import ModelPaddleOCRVL

_HAYAI_V27_REPO = "JustANormalTinkerer/hayai-ocr-v2.7-supernova"
# Mirror first: the upstream HF endpoint is often unreachable from mainland China.
_HAYAI_V27_BASE_URLS = (
    f"https://hf-mirror.com/{_HAYAI_V27_REPO}/resolve/main",
    f"https://huggingface.co/{_HAYAI_V27_REPO}/resolve/main",
)

# ``modeling_hayai.py`` instantiates the SigLIP2 vision tower with
# ``Siglip2VisionConfig.from_pretrained("google/siglip2-base-patch16-naflex")``
# when ``config.json`` has no inline ``vision_config``.  Ship that config locally
# so loading works offline, then redirect the lookup at runtime.
_SIGLIP2_VISION_REPO_ID = "google/siglip2-base-patch16-naflex"
_SIGLIP2_VISION_DIR = "siglip2-base-patch16-naflex"
_SIGLIP2_VISION_CONFIG_URLS = (
    f"https://hf-mirror.com/{_SIGLIP2_VISION_REPO_ID}/resolve/main/config.json",
    f"https://huggingface.co/{_SIGLIP2_VISION_REPO_ID}/resolve/main/config.json",
)
_SIGLIP2_VISION_CONFIG_SHA256 = "c0b8c2e7f0527b0bea1b1d9abe0381c0f294352df92439c54590b8420e539118"

# sha256 of the files in the v2.7 Supernova checkpoint.
_HAYAI_V27_FILES: dict[str, str] = {
    "config.json": "e5cf0e59b888ef29155edb40b28f42184b1e22523fca3b38ba62261e743cb91b",
    "configuration_hayai.py": "bbff66c6a1bb7ee2f8097359992546e1c440b65285c608c22c41b204d13927fe",
    "model.safetensors": "a531fc49ff0ec978f0c1eb377d853bdbe9a400559afc1d15de53d1e1bf4767b1",
    "modeling_hayai.py": "106da8660e78aec0b6174d71e9045a2ad0022691e8a5bd0b2e9cb157b50d987a",
    "preprocessor_config.json": "bd64b7f81adb30a4d6ab4a24cda78ddad3eced0c1dfa6c58d87ed10dd069de95",
    "processing_hayai.py": "b7ab25241456e6d3e20d74dedb33c22ef7aeb9c841d378c3f8da096029fc0142",
    "processor_config.json": "0da16f576f41bc6ab34f456d2cc2a9ef89b9076d68b9e86b612bfb94da5478cb",
    "tokenizer.json": "f8a0a909c628a684fe463094614e236a8b1d3609e7770f77e7beafaf1056bf13",
    "tokenizer_config.json": "6fb6c69afaedf1275872d3e62e276fd4467bd00da7a84cbbb5566a2cd28f58f6",
}


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value is not None and value.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _is_rocm() -> bool:
    """是否为 AMD ROCm 版 PyTorch（torch.version.hip 有值）。

    ROCm 下 CUDA Graph 的 stream capture 与并发检测/其他 GPU 线程冲突，
    会抛 ``HIP error: operation not permitted when stream is capturing``。
    """
    try:
        return bool(getattr(torch.version, "hip", None))
    except Exception:
        return False


def _patch_siglip2_vision_config(local_config_path: str) -> None:
    """Make ``Siglip2VisionConfig.from_pretrained`` resolve to a local config.

    Only the hard-coded ``google/siglip2-base-patch16-naflex`` lookup is
    redirected; every other repository id keeps the default behaviour.
    """
    if not os.path.isfile(local_config_path):
        return

    from transformers import Siglip2VisionConfig

    if getattr(Siglip2VisionConfig, "_hayai_local_override", None) == local_config_path:
        return

    original_from_pretrained = Siglip2VisionConfig.from_pretrained.__func__

    def from_pretrained(cls, pretrained_model_name_or_path=None, *args, **kwargs):
        target = pretrained_model_name_or_path
        if isinstance(target, str) and target.strip().rstrip("/") == _SIGLIP2_VISION_REPO_ID:
            target = local_config_path
            kwargs.setdefault("local_files_only", True)
        return original_from_pretrained(cls, target, *args, **kwargs)

    Siglip2VisionConfig.from_pretrained = classmethod(from_pretrained)
    Siglip2VisionConfig._hayai_local_override = local_config_path


class ModelHayaiOCR27(ModelPaddleOCRVL):
    """Hayai OCR v2.7 Supernova using the shared crop / colour pipeline."""

    MODEL_DIR_NAME = "hayai-ocr-v2.7-supernova"
    _MODEL_MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
        **{
            f"hayai_v27_{filename}": {
                "url": [f"{base}/{filename}" for base in _HAYAI_V27_BASE_URLS],
                "hash": sha256,
                "file": os.path.join("hayai-ocr-v2.7-supernova", filename),
            }
            for filename, sha256 in _HAYAI_V27_FILES.items()
        },
        # Reuse the established 48px colour model used by PaddleOCR-VL / Hayai v2.
        "color_model": dict(ModelPaddleOCRVL._MODEL_MAPPING["color_model"]),
        "color_dict": dict(ModelPaddleOCRVL._MODEL_MAPPING["color_dict"]),
        # Offline copy of the SigLIP2 vision tower configuration.
        "siglip2_vision_config": {
            "url": list(_SIGLIP2_VISION_CONFIG_URLS),
            "hash": _SIGLIP2_VISION_CONFIG_SHA256,
            "file": os.path.join(_SIGLIP2_VISION_DIR, "config.json"),
        },
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.processor = None
        # "auto" lets the model pick the smallest patch tier {128, 192, 256, 384}
        # that keeps strokes readable for each crop.
        self.max_patches: Any = self._parse_max_patches(_env_str("HAYAI_OCR_MAX_PATCHES", "auto"))
        self.max_new_tokens: int = max(16, _env_int("HAYAI_OCR_MAX_NEW_TOKENS", 128))
        # ROCm/HIP 的 stream capture 支持不完整：开启 CUDA Graph 时，后台 OCR
        # capture 期间其它 GPU 线程（如 detection 的 .to(device)）会抛
        # "operation not permitted when stream is capturing"。故 ROCm 下默认
        # 关闭；NVIDIA 保持默认开启。显式设置 HAYAI_OCR_CUDA_GRAPH 时尊重用户。
        _graph_env_set = bool((os.environ.get("HAYAI_OCR_CUDA_GRAPH") or "").strip())
        self.use_cuda_graph: bool = _env_bool(
            "HAYAI_OCR_CUDA_GRAPH", default=not _is_rocm()
        )
        if _graph_env_set:
            self._log_graph = f"CUDA Graph={'on' if self.use_cuda_graph else 'off'} (环境变量)"
        else:
            self._log_graph = f"CUDA Graph={'off' if not self.use_cuda_graph else 'on'} (平台默认, ROCm={_is_rocm()})"
        self.batch_size: int = max(1, _env_int("HAYAI_OCR_BATCH_SIZE", 16))

    @staticmethod
    def _parse_max_patches(value: str) -> Any:
        return "auto" if value.lower() == "auto" else int(value)

    async def _download(self):
        os.makedirs(self._get_file_path(self.MODEL_DIR_NAME), exist_ok=True)
        os.makedirs(self._get_file_path(_SIGLIP2_VISION_DIR), exist_ok=True)
        await super()._download()

    async def _load(self, device: str):
        """Load the local Hayai v2.7 model and its bundled processor."""
        try:
            self.logger.info(f"[Hayai v2.7] {self._log_graph}")
        except Exception:
            pass
        if device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
            self.use_gpu = True
            model_dtype = torch.bfloat16
        elif device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            self.use_gpu = True
            model_dtype = torch.float16
        else:
            self.device = "cpu"
            self.use_gpu = False
            model_dtype = torch.float32

        _patch_siglip2_vision_config(self._get_file_path(_SIGLIP2_VISION_DIR, "config.json"))

        from transformers import AutoModel, AutoProcessor

        model_path = self._get_file_path(self.MODEL_DIR_NAME)
        self.processor = self._load_processor(model_path)
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            dtype=model_dtype,
            device_map=self.device if self.device != "cpu" else None,
        )
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()
        await self._load_color_model(device)

    def _load_processor(self, model_path: str):
        """Load ``HayaiProcessor``; fall back to a manual build if auto-loading fails."""
        from transformers import AutoProcessor

        try:
            return AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
        except Exception as exc:
            self.logger.warning(f"AutoProcessor failed ({exc}); building HayaiProcessor manually")
            return self._build_processor_manually(model_path)

    def _build_processor_manually(self, model_path: str):
        import importlib.util
        import sys

        from transformers import PreTrainedTokenizerFast

        processing_file = os.path.join(model_path, "processing_hayai.py")
        spec = importlib.util.spec_from_file_location("hayai_processing_v27", processing_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        image_processor = module.HayaiImageProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            model_path,
            local_files_only=True,
        )
        return module.HayaiProcessor(image_processor=image_processor, tokenizer=tokenizer)

    async def _unload(self):
        await super()._unload()
        self.processor = None

    def _build_ocr_prompt(self, config: OcrConfig) -> str:
        """Hayai does not use a text prompt; keep the shared call signature."""
        return ""

    def _normalize_batch(self, result: Any) -> List[str]:
        if isinstance(result, str):
            return [result.strip()]
        if isinstance(result, (list, tuple)):
            return [(text or "").strip() if isinstance(text, str) else str(text) for text in result]
        return [str(result).strip()]

    def _recognize_batch(self, region_imgs: List[np.ndarray]) -> List[str]:
        """Run crop-level recognition for a batch of regions."""
        if not region_imgs:
            return []

        pil_imgs = []
        for img in region_imgs:
            pil_img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
            pil_imgs.append(normalize_rgb_image(pil_img))

        texts = self.model.ocr(
            pil_imgs,
            self.processor,
            max_new_tokens=self.max_new_tokens,
            max_patches=self.max_patches,
            use_cuda_graph=self.use_cuda_graph and self.use_gpu,
            batch_size=self.batch_size,
        )
        texts = self._normalize_batch(texts)
        if len(texts) != len(pil_imgs):
            raise RuntimeError(
                f"Hayai OCR returned {len(texts)} results for {len(pil_imgs)} regions"
            )
        return texts

    def _recognize_single(self, img: np.ndarray, prompt_text: str) -> str:
        """Single-crop entry point (kept for API parity with the other backends)."""
        return self._recognize_batch([img])[0]

    async def _infer(self, image: np.ndarray, textlines: List[Quadrilateral], config: OcrConfig, verbose: bool = False, bubble_mask: np.ndarray = None) -> List[Quadrilateral]:
        """Crop every region, run one batched OCR pass, then predict colours."""
        text_height = 48  # 仅供气泡过滤和颜色预测使用
        ignore_bubble = config.ignore_bubble
        use_model_bubble_filter = bool(getattr(config, 'use_model_bubble_filter', False))
        image_height, image_width = image.shape[:2]

        quadrilaterals = list(self._generate_text_direction(textlines))

        pending: List[tuple[int, Quadrilateral, str, np.ndarray]] = []
        for idx, (q, direction) in enumerate(quadrilaterals):
            q.assigned_direction = direction
            # VLM 直接识别原尺寸文本框；48px 变换只留给传统过滤和颜色模型。
            x1 = max(int(np.floor(q.pts[:, 0].min())), 0)
            y1 = max(int(np.floor(q.pts[:, 1].min())), 0)
            x2 = min(int(np.ceil(q.pts[:, 0].max())) + 1, image_width)
            y2 = min(int(np.ceil(q.pts[:, 1].max())) + 1, image_height)
            region_img = image[y1:y2, x1:x2].copy()
            if region_img.size == 0:
                region_img = np.full((2, 2, 3), 255, dtype=np.uint8)

            # 过滤非气泡区域
            if ignore_bubble > 0 or use_model_bubble_filter:
                filter_region = q.get_transformed_region(image, direction, text_height)
                should_ignore = self._should_ignore_region(
                    filter_region, ignore_bubble, image, q, config, bubble_mask=bubble_mask
                )
                self._cleanup_ocr_memory(filter_region)
                if should_ignore:
                    self.logger.info(
                        f'[FILTERED] Region {idx} ignored - Non-bubble area detected '
                        f'(ignore_bubble={ignore_bubble}, model_filter={use_model_bubble_filter})'
                    )
                    self._cleanup_ocr_memory(region_img)
                    continue

            pending.append((idx, q, direction, region_img))

        texts = self._run_batched(pending)

        output_regions: List[Quadrilateral] = []
        for (idx, q, direction, region_img), text in zip(pending, texts):
            if not text:
                self.logger.info(f'[EMPTY] Region {idx} - No text detected')
                q.text = ''
                q.prob = 0.0
                q.fg_r = q.fg_g = q.fg_b = 0
                q.bg_r = q.bg_g = q.bg_b = 255
                output_regions.append(q)
            else:
                self.logger.info(f'[OCR] Region {idx}: {text}')
                q.text = text
                q.prob = 0.9  # VLM 模型没有置信度输出，使用固定值
                self._estimate_colors_48px(image, q, direction)
                output_regions.append(q)
            self._cleanup_ocr_memory(region_img)

        return output_regions

    def _run_batched(self, pending: List[tuple[int, Quadrilateral, str, np.ndarray]]) -> List[str]:
        """Batched OCR with a per-region fallback so one bad crop cannot kill the page."""
        if not pending:
            return []

        region_imgs = [item[3] for item in pending]
        try:
            return self._recognize_batch(region_imgs)
        except Exception as exc:
            self.logger.warning(f'Batched Hayai OCR failed ({exc}); retrying region by region')

        texts: List[str] = []
        for idx, _q, _direction, region_img in pending:
            try:
                texts.append(self._recognize_batch([region_img])[0])
            except Exception as exc:
                self.logger.error(f'[ERROR] Region {idx} OCR failed: {exc}')
                texts.append('')
        return texts
