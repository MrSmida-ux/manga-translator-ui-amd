"""LaMa-manga text eraser (ported from manga-remake).

Used by replace-translation to erase the raw page's original text with the same
LaMa-manga model as manga-remake's `eraseTemplate` option.  The model file is
the Koharu/IOPaint-compatible Big-LaMa checkpoint `mayocream/lama-manga`.
"""

import cv2
import numpy as np

from .common import OfflineInpainter
from .lama_manga_model import erase_text_image, load_lama
from ..utils.screentone_restore import enabled_by_env, restore_screentone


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

    def erase_rgb(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        grow: int = 2,
        plain_fill: bool = True,
        restore_screentone_enabled: bool = True,
    ) -> np.ndarray:
        """Erase text from an RGB image with the remake-style LaMa pipeline.

        Besides ``erase_text_image`` (grow + plain-paper fill + LaMa), this
        also runs manga-remake's ``restore_screentone`` over the actually
        erased mask so erased areas on screentone paper do not remain as
        smooth gray patches ("残影").
        """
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
        if mask_arr.shape[:2] != image_bgr.shape[:2]:
            mask_arr = cv2.resize(mask_arr, (image_bgr.shape[1], image_bgr.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
        mask_u8 = np.where(mask_arr > 0, 255, 0).astype(np.uint8)

        out_bgr, info = erase_text_image(
            image_bgr,
            mask_u8,
            net=self.model,
            device=self.device,
            grow=grow,          # manga-remake ERASE_GROW
            plain_fill=plain_fill,  # manga-remake default: flat paper filled from its ring
            log=self.logger.info,
        )

        if restore_screentone_enabled and enabled_by_env():
            used_mask = mask_u8
            if grow and grow > 0:
                k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (int(grow) * 2 + 1, int(grow) * 2 + 1))
                used_mask = cv2.dilate(used_mask, k)
            try:
                out_bgr, st_stats = restore_screentone(
                    image_bgr, out_bgr, used_mask, log=self.logger.info)
                info['screentone_px'] = int(st_stats.get('pixels', 0))
            except Exception as e:
                self.logger.warning(f"LaMa-manga screentone restore skipped: {e}")
                info['screentone_px'] = 0
        else:
            info['screentone_px'] = 0

        self.logger.info(
            "LaMa-manga erase: mask=%spx plain=%spx lama=%spx windows=%s screentone=%spx",
            info.get('mask_px', 0),
            info.get('plain_px', 0),
            info.get('lama_px', 0),
            info.get('windows', 0),
            info.get('screentone_px', 0),
        )
        return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

    async def _infer(self, image: np.ndarray, mask: np.ndarray, config, inpainting_size: int = 1024, verbose: bool = False) -> np.ndarray:
        return self.erase_rgb(image, mask, grow=2, plain_fill=True,
                              restore_screentone_enabled=True)
