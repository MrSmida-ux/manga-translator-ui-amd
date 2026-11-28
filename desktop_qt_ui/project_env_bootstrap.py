"""启动期环境引导：让本项目自己的运行环境压过系统里给别的项目用的 Python。

背景：
- 本项目的依赖只装在项目目录内的 ``Miniconda3\\envs\\manga-env``（或 ``.venv``），
  系统 PATH 里的 Python（G 盘那套）是给其他项目用的。
- 从别的 shell / 解释器启动本程序时，继承来的 ``PATH``、``CONDA_PREFIX``、
  ``PYTHONHOME`` 会让 pip、git hook、模型下载器等子进程调到外面的解释器，
  表现为「明明装过却 import 不到」；同名系统环境变量还会顶掉 ``.env`` 里的密钥。

处理：
1. 项目根目录的 ``.env`` 以 ``override=True`` 载入 —— .env 的值压过系统环境变量；
2. 项目自带 env 存在、且当前解释器不是它时，把该 env 的运行目录提到 PATH 最前，
   并修正 ``CONDA_PREFIX`` / ``CONDA_DEFAULT_ENV``；
3. 丢掉 ``PYTHONHOME``（别的 Python 安装残留会让标准库指错）。

``desktop_qt_ui/main.py`` 是作者会整体覆盖的文件（一键更新会重置），
所以这段逻辑放独立模块；main.py 顶部只要一行 ``bootstrap_project_environment()``
就能接回来。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# .env 路径可由环境变量显式指定，与 manga_translator.utils.dotenv_utils 保持一致
APP_DOTENV_PATH_ENV = "MANGA_TRANSLATOR_ENV_PATH"


def project_root() -> Path:
    """项目根目录（兼容 PyInstaller 打包后的运行方式）。"""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def project_env_candidates(root: Optional[Path] = None) -> List[Tuple[Path, bool]]:
    """按优先级返回 (环境目录, 是否 conda 环境)。"""
    root = root or project_root()
    candidates: List[Tuple[Path, bool]] = []

    conda_env = root / "Miniconda3" / "envs" / "manga-env"
    if (conda_env / "python.exe").is_file():
        candidates.append((conda_env, True))

    venv = root / ".venv"
    if (venv / "Scripts" / "python.exe").is_file() or (venv / "bin" / "python").is_file():
        candidates.append((venv, False))

    legacy = root / "conda_env"
    if (legacy / "python.exe").is_file():
        candidates.append((legacy, True))

    return candidates


def _env_runtime_dirs(env_path: Path, is_conda: bool) -> List[Path]:
    if is_conda:
        return [
            env_path,
            env_path / "Library" / "mingw-w64" / "bin",
            env_path / "Library" / "usr" / "bin",
            env_path / "Library" / "bin",
            env_path / "Scripts",
            env_path / "bin",
        ]
    return [env_path, env_path / "Scripts", env_path / "bin"]


def load_project_dotenv(root: Optional[Path] = None, override: bool = True) -> Optional[Path]:
    """载入项目 .env；override=True 表示 .env 压过系统环境变量。"""
    root = root or project_root()
    configured = (os.environ.get(APP_DOTENV_PATH_ENV) or "").strip()
    env_file = Path(configured) if configured else (root / ".env")
    if not env_file.is_file():
        return None
    try:
        from dotenv import load_dotenv

        load_dotenv(str(env_file), override=override, encoding="utf-8")
        return env_file
    except Exception:
        pass

    # 兜底：解释器里没有 python-dotenv 时按 KEY=VALUE 逐行解析
    # （.env 由本程序自己写入，格式可控；支持引号、export 前缀与 # 注释）
    try:
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, _, value = line.partition("=")
            key = key.strip()
            if not key:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if override or key not in os.environ:
                os.environ[key] = value
        return env_file
    except Exception:
        return None


def prefer_project_environment(root: Optional[Path] = None) -> Dict[str, object]:
    """把项目自带的 env 提到 PATH 最前，避免子进程调到系统的别的 Python。"""
    root = root or project_root()
    report: Dict[str, object] = {"env": None, "path_prepended": False}

    candidates = project_env_candidates(root)
    if not candidates:
        return report

    env_path, is_conda = candidates[0]
    report["env"] = str(env_path)

    # 别的 Python 安装残留的 PYTHONHOME 会把标准库指到错误目录
    if os.environ.pop("PYTHONHOME", None) is not None:
        report["dropped_pythonhome"] = True

    if is_conda:
        os.environ["CONDA_PREFIX"] = str(env_path)
        os.environ["CONDA_DEFAULT_ENV"] = env_path.name

    # 已经在项目自己的环境里运行：PATH 由启动脚本负责，不必重复插入
    try:
        running = Path(sys.executable).resolve()
        if env_path.resolve() in running.parents:
            report["already_in_env"] = True
            return report
    except OSError:
        pass

    dirs = [str(path) for path in _env_runtime_dirs(env_path, is_conda) if path.is_dir()]
    if dirs:
        lowered = {os.path.normcase(os.path.normpath(path)) for path in dirs}
        rest = [
            entry
            for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry and os.path.normcase(os.path.normpath(entry)) not in lowered
        ]
        os.environ["PATH"] = os.pathsep.join(dirs + rest)
        report["path_prepended"] = True

    return report


def bootstrap_project_environment(override_dotenv: bool = True) -> Dict[str, object]:
    """启动期一次性引导：载入 .env（覆盖系统变量）+ 锁定项目自带环境。"""
    root = project_root()
    report: Dict[str, object] = {"root": str(root)}

    env_file = load_project_dotenv(root, override=override_dotenv)
    report["dotenv"] = str(env_file) if env_file else None
    report.update(prefer_project_environment(root))
    report["root"] = str(root)
    return report
