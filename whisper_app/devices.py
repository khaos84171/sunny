"""偵測有沒有 NVIDIA GPU（用 ctranslate2，不必載入 torch），把 "auto" 換成實際要用的裝置。"""

from __future__ import annotations

import subprocess

from . import config


_cuda_ok = None


def cuda_available() -> bool:
    """
    這台電腦有沒有可用的 NVIDIA GPU。用 faster-whisper 內建的 ctranslate2 偵測，不必載入 torch；
    偵測本身失敗就當作有（維持原本一律用 GPU 的行為）。
    """
    global _cuda_ok
    if _cuda_ok is None:
        try:
            import ctranslate2
            _cuda_ok = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            _cuda_ok = True
    return _cuda_ok


_gpu_mem_gb = "unknown"   # 還沒查過；查過之後是 GB 數或 None（查不到）


def gpu_memory_gb():
    """
    顯示卡的顯存有幾 GB（有好幾張就看最大的那張）。用 nvidia-smi 查，不必載入 torch；查不到回傳 None。
    """
    global _gpu_mem_gb
    if _gpu_mem_gb == "unknown":
        _gpu_mem_gb = None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            sizes = [float(x) for x in out.stdout.split() if x.replace(".", "", 1).isdigit()]
            if out.returncode == 0 and sizes:
                _gpu_mem_gb = round(max(sizes) / 1024, 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return _gpu_mem_gb


def low_vram() -> bool:
    """要不要用省顯存模式（config.LOW_VRAM_MODE）："auto" 時看顯存是否不超過 LOW_VRAM_GB；查不到顯存就當作不用。"""
    if config.LOW_VRAM_MODE is True or config.LOW_VRAM_MODE is False:
        return config.LOW_VRAM_MODE
    if not cuda_available():
        return False
    gb = gpu_memory_gb()
    return gb is not None and gb <= config.LOW_VRAM_GB


def resolve_device(setting: str) -> str:
    """"auto" → 有 GPU 就 "cuda"，沒有就 "cpu"；其他值照原樣。"""
    if setting == "auto":
        return "cuda" if cuda_available() else "cpu"
    return setting
