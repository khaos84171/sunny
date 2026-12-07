"""GPU 函式庫（cuBLAS／cuDNN）載不進來時：Windows 自動找 pip 裝的 CUDA DLL、轉錄改用 CPU 重來、日誌說明怎麼修、子程序拿不到那些 DLL 資料夾。"""
import os
import types
from pathlib import Path

import pytest

from whisper_app import config, cuda_dlls, jobs, pipeline, transcribe

CUBLAS_ERROR = RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")


# ---------------- 找 pip 裝的 CUDA DLL ----------------
def make_site(tmp_path):
    site = tmp_path / "site-packages"
    for pkg, dll in (("cublas", "cublas64_12.dll"), ("cudnn", "cudnn_ops64_9.dll")):
        (site / "nvidia" / pkg / "bin").mkdir(parents=True)
        (site / "nvidia" / pkg / "bin" / dll).write_bytes(b"")
    (site / "nvidia" / "empty" / "bin").mkdir(parents=True)          # 沒有 DLL 的不算
    return site


def test_nvidia_dll_folders_are_found_and_added_to_path_once(tmp_path, monkeypatch):
    site = make_site(tmp_path)
    monkeypatch.setattr(cuda_dlls, "ADDED_DIRS", [])
    monkeypatch.setenv("PATH", "/usr/bin")
    expected = [str(site / "nvidia" / "cublas" / "bin"), str(site / "nvidia" / "cudnn" / "bin")]
    assert cuda_dlls.find_nvidia_dll_dirs([site]) == expected
    assert cuda_dlls.add_nvidia_dll_dirs([site], force=True) == expected
    assert os.environ["PATH"].split(os.pathsep)[-1] == "/usr/bin" and all(d in os.environ["PATH"] for d in expected)
    assert cuda_dlls.add_nvidia_dll_dirs([site], force=True) == []                  # 不會重複加
    assert cuda_dlls.strip_added_dirs(os.environ["PATH"]) == "/usr/bin"


def test_nothing_happens_outside_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(cuda_dlls, "ADDED_DIRS", [])
    if os.name != "nt":
        assert cuda_dlls.add_nvidia_dll_dirs([make_site(tmp_path)]) == []


def test_child_processes_do_not_get_the_added_folders(monkeypatch):
    """子程序用 PyTorch（自己帶一份 cuDNN）：主程式為 faster-whisper 加的 DLL 資料夾不能混進去。"""
    monkeypatch.setattr(cuda_dlls, "ADDED_DIRS", ["/x/nvidia/cudnn/bin"])
    monkeypatch.setenv("PATH", os.pathsep.join(["/x/nvidia/cudnn/bin", "/usr/bin"]))
    assert jobs._child_env()["PATH"] == "/usr/bin"


# ---------------- 認得 GPU 函式庫的錯誤 ----------------
@pytest.mark.parametrize("exc, expected", [
    (CUBLAS_ERROR, True),
    (RuntimeError("Could not load library cudnn_ops64_9.dll. Error code 126"), True),
    (RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"), True),
    (RuntimeError("CUDA failed with error CUDA driver version is insufficient for CUDA runtime version"), True),
    (RuntimeError("CUDA failed with error out of memory"), True),
    (RuntimeError("某個無關的錯誤"), False),
    (ValueError("cublas64_12.dll"), False),
])
def test_gpu_library_errors_are_recognised(exc, expected):
    assert transcribe.is_gpu_library_error(exc) is expected


# ---------------- 轉錄改用 CPU 重來 ----------------
class Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text, self.words = start, end, text, None
        self.no_speech_prob, self.avg_logprob = 0.0, -0.2


class FakeWhisper:
    """GPU 版：第一段就丟 cuBLAS 錯誤（跟真的一樣，載入模型沒事，開始解碼才出錯）；CPU 版正常。"""
    made = []

    def __init__(self, name, device, compute_type):
        self.device = device
        FakeWhisper.made.append((device, compute_type))

    def transcribe(self, path, **kw):
        def gen():
            if self.device == "cuda":
                raise CUBLAS_ERROR
            yield Seg(0, 2, "こんにちは")
        return gen(), types.SimpleNamespace(duration=10.0, duration_after_vad=9.0)


@pytest.fixture
def whisper(monkeypatch):
    FakeWhisper.made.clear()
    monkeypatch.setattr(transcribe, "WhisperModel", FakeWhisper)
    monkeypatch.setattr(transcribe, "resolve_device", lambda setting: "cuda" if setting in ("auto", "cuda") else setting)

    def run():
        logs = []
        out = pipeline.process_file("/x/影片.mp4", False, False, True, [], logs.append, lambda f: None, add_blank=False)
        return Path(out), logs
    return run


def test_missing_cublas_falls_back_to_cpu_and_still_writes_the_file(whisper):
    out, logs = whisper()
    assert FakeWhisper.made == [("cuda", "float16"), ("cpu", "int8")]
    assert "こんにちは" in out.read_text(encoding="utf-8")
    text = "\n".join(logs)
    assert "cublas64_12.dll" in text and "nvidia-cublas-cu12" in text and "nvidia-cudnn-cu12==9.*" in text
    assert "改用 CPU" in text
    out, _ = whisper()                                                       # 下一個檔案直接用 CPU，不再試 GPU
    assert FakeWhisper.made == [("cuda", "float16"), ("cpu", "int8")]


def test_forced_cuda_is_not_silently_switched(whisper, monkeypatch):
    monkeypatch.setattr(config, "WHISPER_DEVICE", "cuda")
    logs = []
    with pytest.raises(RuntimeError, match="cublas64_12"):
        pipeline.process_file("/x/影片.mp4", False, False, True, [], logs.append, lambda f: None, add_blank=False)
    assert any("nvidia-cublas-cu12" in x for x in logs) and any("WHISPER_DEVICE" in x for x in logs)


def test_other_errors_are_not_swallowed(whisper, monkeypatch):
    def broken(self, path, **kw):
        raise RuntimeError("某個無關的錯誤")
    monkeypatch.setattr(FakeWhisper, "transcribe", broken)
    with pytest.raises(RuntimeError, match="無關"):
        whisper()
    assert FakeWhisper.made == [("cuda", "float16")]
