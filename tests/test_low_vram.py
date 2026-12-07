"""省顯存模式（4 GB 之類的小顯示卡）：偵測顯存、Whisper 轉錄完讓出顯存再搬回來、交叉比對的模型用完就結束、Qwen3-ASR 換小模型。"""
import types
from pathlib import Path

import pytest

from whisper_app import config, cross_asr, devices, pipeline, transcribe


# ---------------- 偵測 ----------------
def fake_smi(monkeypatch, stdout, returncode=0):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=returncode, stdout=stdout)
    monkeypatch.setattr(devices.subprocess, "run", run)
    return calls


def test_vram_is_read_from_nvidia_smi_once(monkeypatch):
    calls = fake_smi(monkeypatch, "4096\n")
    assert devices.gpu_memory_gb() == 4.0 and devices.gpu_memory_gb() == 4.0 and len(calls) == 1
    monkeypatch.setattr(devices, "_gpu_mem_gb", "unknown")
    fake_smi(monkeypatch, "4096\n12288\n")                                   # 好幾張：看最大的
    assert devices.gpu_memory_gb() == 12.0


def test_no_nvidia_smi_means_unknown(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(devices.subprocess, "run", missing)
    assert devices.gpu_memory_gb() is None


@pytest.mark.parametrize("mode, gpu, vram, expected", [
    ("auto", True, "4096", True),      # 4 GB 筆電 RTX 3050
    ("auto", True, "12288", False),
    ("auto", True, "", False),          # 查不到：不開
    ("auto", False, "4096", False),     # 沒有能用的 GPU：不需要
    (True, True, "24576", True),        # 強制開
    (False, True, "4096", False),       # 強制關
])
def test_low_vram_decision(monkeypatch, mode, gpu, vram, expected):
    monkeypatch.setattr(config, "LOW_VRAM_MODE", mode)
    monkeypatch.setattr(devices, "_cuda_ok", gpu)
    fake_smi(monkeypatch, vram)
    assert devices.low_vram() is expected


# ---------------- Whisper 讓出顯存 ----------------
class FakeCT2:
    def __init__(self):
        self.model_is_loaded = True
        self.calls = []

    def unload_model(self, to_cpu=False):
        self.calls.append(("unload", to_cpu))
        self.model_is_loaded = False

    def load_model(self, keep_cache=False):
        self.calls.append(("load",))
        self.model_is_loaded = True


class Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text, self.words = start, end, text, None
        self.no_speech_prob, self.avg_logprob = 0.0, -0.2


class FakeWhisper:
    made = []

    def __init__(self, name, device, compute_type):
        self.model = FakeCT2()
        FakeWhisper.made.append(self)

    def transcribe(self, path, **kw):
        assert self.model.model_is_loaded, "轉錄時模型必須在 GPU 上"
        return iter([Seg(0, 2, "こんにちは")]), types.SimpleNamespace(duration=10.0, duration_after_vad=9.0)


@pytest.fixture
def whisper(monkeypatch):
    FakeWhisper.made.clear()
    monkeypatch.setattr(transcribe, "WhisperModel", FakeWhisper)
    monkeypatch.setattr(transcribe, "resolve_device", lambda setting: "cuda")

    def run():
        logs = []
        out = pipeline.process_file("/x/影片.mp4", False, False, True, [], logs.append, lambda f: None, add_blank=False)
        return Path(out), logs
    return run


def test_whisper_moves_to_ram_after_transcribing_and_back_for_the_next_file(whisper, monkeypatch):
    monkeypatch.setattr(config, "LOW_VRAM_MODE", True)
    out, logs = whisper()
    model = FakeWhisper.made[0].model
    assert "こんにちは" in out.read_text(encoding="utf-8")
    assert model.calls == [("unload", True)] and not model.model_is_loaded
    assert any("省顯存模式" in x for x in logs) and any("搬到記憶體" in x for x in logs)
    _, logs = whisper()                                                     # 下一個檔案：搬回 GPU，不重新載入
    assert len(FakeWhisper.made) == 1 and model.calls == [("unload", True), ("load",), ("unload", True)]
    assert any("搬回 GPU" in x for x in logs)


def test_whisper_stays_on_the_gpu_without_low_vram_mode(whisper):
    whisper()
    whisper()
    assert len(FakeWhisper.made) == 1 and FakeWhisper.made[0].model.calls == []


def test_old_ctranslate2_without_unload_just_drops_the_model(whisper, monkeypatch):
    monkeypatch.setattr(config, "LOW_VRAM_MODE", True)

    def no_unload(self, to_cpu=False):
        raise AttributeError("unload_model")
    monkeypatch.setattr(FakeCT2, "unload_model", no_unload)
    _, logs = whisper()
    assert transcribe._loaded_model is None and any("無法搬到記憶體" in x for x in logs)
    whisper()
    assert len(FakeWhisper.made) == 2                                       # 下一個檔案重新載入


# ---------------- 交叉比對 ----------------
def test_only_haas_quits_after_each_file_and_qwen_uses_the_small_model(monkeypatch):
    monkeypatch.setattr(cross_asr, "_is_windows", lambda: False)
    monkeypatch.setattr(config, "CROSS_KEEP_ALIVE_SEC", 1800)
    assert cross_asr.worker_command("qwen3")[-1] == "1800" and cross_asr.worker_command("haas")[-1] == "1800"
    assert cross_asr.model_name("qwen3") == "Qwen/Qwen3-ASR-1.7B"
    monkeypatch.setattr(config, "LOW_VRAM_MODE", True)
    # Qwen3-ASR 用完把模型搬到記憶體等下一個檔案（不用重新載入）；Haas 會一直佔著顯存，用完就結束
    assert cross_asr.worker_command("qwen3")[-1] == "1800" and cross_asr.worker_command("haas")[-1] == "0"
    assert cross_asr.model_name("qwen3") == "Qwen/Qwen3-ASR-0.6B"
    assert cross_asr.model_name("haas") == "third-intelligence/Haas-ja-v1.0"   # 沒有設 low_vram_model 的照舊
