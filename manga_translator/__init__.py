import os
import sys

import colorama

from .utils.dotenv_utils import load_app_dotenv

colorama.init(autoreset=True)
load_app_dotenv(override=False)

# AMD ROCm: 在导入 torch 前默认启用 AOTriton SDPA、MIOPEN_FIND_MODE=FAST 与静默 MIOpen 无害 Warning（可通过环境变量或 .env 覆盖）
os.environ.setdefault('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '1')
os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
os.environ.setdefault('MIOPEN_LOG_LEVEL', '3')

# Windows + transformers 5.x: 异步多线程权重加载（core_model_loading._materialize_copy
# → ThreadPoolExecutor）会在 ROCm/Windows 上偶发原生 0xC0000005（torch.storage.__getitem__）。
# 默认改为同步加载；权重仍按原 dtype 直接拷到 GPU/设备，推理速度不变。
# 可通过环境变量或 .env 显式设 0 覆盖恢复异步加载。
if sys.platform == 'win32':
    os.environ.setdefault('HF_DEACTIVATE_ASYNC_LOAD', '1')

# 延迟导入，避免在 --help 时加载大型库
def __getattr__(name):
    """延迟导入 MangaTranslator 等类"""
    if name in ['MangaTranslator', 'Config', 'Context']:
        from .manga_translator import Config, Context, MangaTranslator
        globals()[name] = locals()[name]
        return locals()[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
