"""Whisper 轉錄相關:載入模型、hotwords、過濾 Whisper 在靜音上編出來的固定片語。"""

from __future__ import annotations

import re
import threading
import unicodedata

from faster_whisper import WhisperModel

from . import config
from .cuda_dlls import add_nvidia_dll_dirs
from .devices import resolve_device
from .jobs import _console_python

# Windows：pip 裝的 nvidia-cublas-cu12／nvidia-cudnn-cu12 的 DLL 資料夾加進搜尋路徑（要在 Whisper 第一次用 GPU 之前）
CUDA_DLL_DIRS = add_nvidia_dll_dirs()


# === 模型快取：第一次轉錄時載入，之後一直重用 ===
_loaded_model = None
_model_lock = threading.Lock()   # 載入到一半被取消時，載入還會在背景跑完；下一個檔案要等它，不能再載一份（顯存會加倍）
_force_cpu = False               # GPU 的函式庫載入失敗過：之後都用 CPU（重新開啟程式才會再試 GPU）


def get_model(log_func) -> WhisperModel:
    global _loaded_model
    with _model_lock:
        if _loaded_model is None:
            device = "cpu" if _force_cpu else resolve_device(config.WHISPER_DEVICE)
            compute_type = config.WHISPER_COMPUTE_TYPE if device.startswith("cuda") else config.WHISPER_CPU_COMPUTE_TYPE
            if device == "cpu" and config.WHISPER_DEVICE == "auto":
                log_func(f"偵測不到可用的 NVIDIA GPU，Whisper 改用 CPU（{compute_type}），速度會慢很多")
            log_func(f"載入模型中：{config.WHISPER_MODEL}（{device}／{compute_type}）…（只有第一次會比較久）")
            _loaded_model = WhisperModel(config.WHISPER_MODEL, device=device, compute_type=compute_type)
            log_func("模型載入完成。")
        return _loaded_model


# CTranslate2 找不到／載不進 CUDA 函式庫時的錯誤，例如
#   Library cublas64_12.dll is not found or cannot be loaded
#   Could not load library cudnn_ops64_9.dll
#   CUDA failed with error CUDA driver version is insufficient for CUDA runtime version
_GPU_LIBRARY_ERROR = re.compile(
    r"(cublas|cudnn|cudart|cufft|curand|nvrtc)\w*\.(dll|so)|libcu\w*\.so|"
    r"CUDA driver version is insufficient|no CUDA-capable device|CUDA failed with error",
    re.IGNORECASE)


def is_gpu_library_error(exc: BaseException) -> bool:
    return isinstance(exc, (RuntimeError, OSError)) and bool(_GPU_LIBRARY_ERROR.search(str(exc)))


def gpu_fix_hint() -> str:
    """GPU 用不了時，告訴使用者怎麼修（用「目前這個 Python」裝）。"""
    return (f"GPU 版 Whisper 需要 CUDA 12 的 cuBLAS 與 cuDNN 9。請在命令列用「目前這個 Python」安裝：\n"
            f"    \"{_console_python()}\" -m pip install nvidia-cublas-cu12 \"nvidia-cudnn-cu12==9.*\"\n"
            f"裝好後重新開啟程式就會自動找到（不用另外設定 PATH）。"
            f"也可以安裝 NVIDIA CUDA Toolkit 12 與 cuDNN 9，並把它們的 bin 資料夾加進 PATH。")


def fall_back_to_cpu(exc: BaseException, log_func) -> bool:
    """
    GPU 的函式庫載不進來：WHISPER_DEVICE 是 "auto" 時改用 CPU，回傳 True（呼叫端重新轉錄這個檔案）；
    寫死 "cuda" 時不擅自換，回傳 False（呼叫端照原本的錯誤處理）。兩種情況都會在日誌說明怎麼修。
    """
    global _loaded_model, _force_cpu
    log_func(f"!!! Whisper 無法使用 GPU：{exc}")
    log_func("    " + gpu_fix_hint().replace("\n", "\n    "))
    if config.WHISPER_DEVICE != "auto" or _force_cpu:
        if config.WHISPER_DEVICE != "auto":
            log_func("    （whisper_app/config.py 的 WHISPER_DEVICE 寫死了 \"cuda\"；改成 \"auto\" 的話，GPU 不能用時會自動改用 CPU）")
        return False
    with _model_lock:
        _force_cpu = True
        _loaded_model = None   # 丟掉 GPU 版的模型，下次 get_model 會用 CPU 載入
    log_func("    這次（以及之後的檔案）先改用 CPU 重新轉錄，速度會慢很多；裝好上面的套件後重新開啟程式就會再用 GPU。")
    return True


def _phrase_key(text: str) -> str:
    """比對片語用：全形半形統一、去掉標點與空白。"""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


_HALLUCINATION_KEYS = frozenset(_phrase_key(p) for p in config.HALLUCINATION_PHRASES)


def looks_like_hallucination(text: str, no_speech_prob, avg_logprob) -> bool:
    """整條字幕只有已知的幻覺片語，而且 Whisper 自己也覺得那裡不像有人說話。"""
    if not config.FILTER_HALLUCINATIONS or _phrase_key(text) not in _HALLUCINATION_KEYS:
        return False
    return ((no_speech_prob is not None and no_speech_prob >= config.HALLUCINATION_MIN_NO_SPEECH_PROB)
            or (avg_logprob is not None and avg_logprob <= config.HALLUCINATION_MAX_AVG_LOGPROB))


def build_hotwords(words: list[str]) -> str:
    """把勾選的 hotwords 串成傳給 Whisper 的字串。"""
    if not words:
        return ""
    if config.HOTWORDS_JA_PUNCTUATION:
        return "、".join(words) + "。"
    return ", ".join(words)
