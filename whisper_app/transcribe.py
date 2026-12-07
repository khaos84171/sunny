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
_loaded_device = None            # _loaded_model 在哪個裝置上（"cuda"／"cpu"）


def get_model(log_func) -> WhisperModel:
    global _loaded_model, _loaded_device
    with _model_lock:
        if _loaded_model is not None and not _is_on_device(_loaded_model):
            log_func("Whisper 模型從記憶體搬回 GPU…")
            _loaded_model.model.load_model()
        if _loaded_model is None:
            device = "cpu" if _force_cpu else resolve_device(config.WHISPER_DEVICE)
            compute_type = config.WHISPER_COMPUTE_TYPE if device.startswith("cuda") else config.WHISPER_CPU_COMPUTE_TYPE
            if device == "cpu" and config.WHISPER_DEVICE == "auto":
                log_func(f"偵測不到可用的 NVIDIA GPU，Whisper 改用 CPU（{compute_type}），速度會慢很多")
            log_func(f"載入模型中：{config.WHISPER_MODEL}（{device}／{compute_type}）…（只有第一次會比較久）")
            _loaded_model = WhisperModel(config.WHISPER_MODEL, device=device, compute_type=compute_type)
            _loaded_device = device
            log_func("模型載入完成。")
        return _loaded_model


def _is_on_device(model) -> bool:
    """模型的權重還在原本的裝置上（沒被 release_gpu 搬到記憶體）。"""
    return getattr(getattr(model, "model", None), "model_is_loaded", True)


def release_gpu(log_func) -> None:
    """
    省顯存模式：Whisper 轉錄完，把模型的權重搬到記憶體（RAM），讓出顯存給交叉比對、對齊、人聲分離。
    下一次 get_model 會自動搬回 GPU（不用重新讀檔，只要幾秒）。舊版 CTranslate2 不支援搬移時，整個丟掉、下次重新載入。
    """
    global _loaded_model, _loaded_device
    with _model_lock:
        if _loaded_model is None or not (_loaded_device or "").startswith("cuda") or not _is_on_device(_loaded_model):
            return
        try:
            _loaded_model.model.unload_model(to_cpu=True)
            log_func("[省顯存] Whisper 模型先搬到記憶體，讓出顯存給後面的步驟")
        except Exception as e:
            _loaded_model, _loaded_device = None, None
            log_func(f"[省顯存] Whisper 模型無法搬到記憶體（{e}），先釋放掉，下一個檔案會重新載入")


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
    global _loaded_model, _loaded_device, _force_cpu
    log_func(f"!!! Whisper 無法使用 GPU：{exc}")
    log_func("    " + gpu_fix_hint().replace("\n", "\n    "))
    if config.WHISPER_DEVICE != "auto" or _force_cpu:
        if config.WHISPER_DEVICE != "auto":
            log_func("    （whisper_app/config.py 的 WHISPER_DEVICE 寫死了 \"cuda\"；改成 \"auto\" 的話，GPU 不能用時會自動改用 CPU）")
        return False
    with _model_lock:
        _force_cpu = True
        _loaded_model = None   # 丟掉 GPU 版的模型，下次 get_model 會用 CPU 載入
        _loaded_device = None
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


_EXTRA_SPLIT = re.compile(r"[、，,;；\s\u3000]+")


def parse_extra_hotwords(text: str) -> tuple[list[str], dict[str, list[str]]]:
    """
    視窗上「臨時」hotwords 欄位的內容 → (詞的列表, {詞: [讀音, ...]})。
    詞用「、」、逗號或空白分開；寫成「鶴崎修功=つるさきひさのり」可以順便給讀音（交叉比對的 Haas 用），
    好幾個讀音用「/」分開。重複的詞只算一次。
    """
    words, readings = [], {}
    for part in _EXTRA_SPLIT.split(text or ""):
        word, _, reading = part.partition("=")
        word = word.strip()
        if not word:
            continue
        if word not in words:
            words.append(word)
        for r in reading.replace("／", "/").split("/"):
            r = r.strip()
            if r and r not in readings.setdefault(word, []):
                readings[word].append(r)
    return words, {w: r for w, r in readings.items() if r}


def build_hotwords(words: list[str]) -> str:
    """把勾選的 hotwords 串成傳給 Whisper 的字串。"""
    if not words:
        return ""
    if config.HOTWORDS_JA_PUNCTUATION:
        return "、".join(words) + "。"
    return ", ".join(words)
