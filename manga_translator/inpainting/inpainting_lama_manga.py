"""LaMa-manga text eraser (ported from manga-remake).

Used by replace-translation to erase the raw page's original text with the same
LaMa-manga model as manga-remake's `eraseTemplate` option.  The model file is
the Koharu/IOPaint-compatible Big-LaMa checkpoint `mayocream/lama-manga`.
"""

import cv2
import numpy as np

from .common import OfflineInpainter
from .lama_manga_model import erase_text_image, load_lama


class LamaMangaInpainter(OfflineInpainter):
    _MODEL_MAPPING = {
        'model': {
            'url': [
                'https://hf-mirror.com/mayocream/lama-manga/resolve/main/lama-manga.safetensors',
                'https://huggingface.co/mayocream/lama-manga/resolve/main/lama-manga.safetensors',
            ],
            'hash': 'a790515e9da839b8d89af7d565ceb110d908b7d6fbdb991f2acb2ec7d9b08bdb',
            'file': 'lama-manga.safetensors',
        },
    }

    async def _load(self, device: str, **kwargs):
        self.device = device
        weight_path = self._get_file_path('lama-manga.safetensors')
        self.model = load_lama(weight_path, device=device, log=self.logger.info)
        self.model.eval()
        self.logger.info(f'LaMa-manga model loaded: {weight_path}')

    async def _unload(self):
        if hasattr(self, 'model'):
            del self.model

    async def _infer(self, image: np.ndarray, mask: np.ndarray, config, inpainting_size: int = 1024, verbose: bool = False) -> np.ndarray:
        if image is None or mask is None:
            raise ValueError('LaMa-manga erase needs an image and a mask')

        # The replace-translation pipeline passes RGB images; the ported
        # erase_text_image follows manga-remake and works in BGR.
        if image.ndim == 2:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        else:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        mask_arr = np.asarray(mask)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[:, :, 0]
        mask_u8 = np.where(mask_arr > 0, 255, 0).astype(np.uint8)

        out_bgr, info = erase_text_image(
            image_bgr,
            mask_u8,
            net=self.model,
            device=self.device,
            grow=2,          # manga-remake ERASE_GROW
            plain_fill=True,  # manga-remake default: flat paper is filled from its ring
            log=self.logger.info,
        )
        self.logger.info(
            "LaMa-manga erase: mask=%spx plain=%spx lama=%spx windows=%s",
            info.get('mask_px', 0),
            info.get('plain_px', 0),
            info.get('lama_px', 0),
            info.get('windows', 0),
        )
        return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
