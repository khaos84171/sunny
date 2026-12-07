"""交叉比對裡的 Haas：透過真的 asr_worker.py 子程序（配假的 haas_asr）跑；Windows 上經由 WSL 啟動的指令與路徑換算；
主程式取消時 WSL 裡的程序會自己結束；投票時保留大寫的寫法。"""
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from helpers import ROOT, TESTS, subprocess_env, wait_for
from whisper_app import config, cross_asr, crosscheck
from whisper_app.jobs import JOBS

SR = 16000


def audio_with(spans, total_sec):
    """每段的位置放振幅 = 編號/100 的方波（編號從 1 開始）：假模型靠振幅認出是第幾段。"""
    audio = np.zeros(int(SR * total_sec), dtype=np.float32)
    for k, (s, e) in enumerate(spans, start=1):
        n = int((e - s) * SR)
        audio[int(s * SR):int(s * SR) + n] = (k / 100) * np.where(np.arange(n) % 2, 1.0, -1.0)
    return audio


SPANS = [(1.0, 3.0), (4.0, 6.0)]
SEGMENTS = [{"start": s, "end": e, "text": t, "words": None} for (s, e), t in zip(SPANS, ["今日は天気", "こんにちは"])]
SCRIPT = {"haas": {"1": "今日は電気", "2": "こんにちは"}, "qwen": {"1": "今日は電気", "2": "こんにちは"}}


@pytest.fixture
def haas(monkeypatch, tmp_path):
    script = tmp_path / "script.json"
    script.write_text(json.dumps(SCRIPT, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(TESTS / "ml_stubs"), str(TESTS.parent)]))
    monkeypatch.setenv("FAKE_MODEL_LOG", str(tmp_path / "model.log"))
    monkeypatch.setenv("FAKE_ASR_SCRIPT", str(script))
    monkeypatch.setenv("FAKE_CUDA", "1")
    backends = {k: dict(v) for k, v in config.CROSS_BACKENDS.items()}
    backends["haas"]["python"] = ""            # 測試環境（Linux）：用同一個 Python 直接跑，不經過 WSL
    monkeypatch.setattr(config, "CROSS_BACKENDS", backends)
    monkeypatch.setattr(config, "CROSS_KEEP_ALIVE_SEC", 60)

    class H:
        log = tmp_path / "model.log"
        audio = staticmethod(lambda: audio_with(SPANS, 8))

        @staticmethod
        def model_log() -> str:
            return H.log.read_text(encoding="utf-8") if H.log.exists() else ""

        @staticmethod
        def run(segments=SEGMENTS, hotwords=("伊沢", "クイズ")):
            monkeypatch.setattr(cross_asr, "decode_audio", lambda path, sampling_rate=16000: H.audio())
            logs, prog = [], []
            hyps, used = cross_asr.run_cross_asr("/x/a.wav", segments, list(hotwords), logs.append, prog.append)
            return hyps, used, logs, prog
    yield H
    JOBS.cancel()


def test_haas_and_qwen_are_the_default_voters(haas):
    assert config.CROSS_MODELS == ["haas", "qwen3"]
    hyps, used, logs, prog = haas.run()
    assert used == ["haas", "qwen3"] and hyps[0] == {"haas": "今日は電気", "qwen3": "今日は電気"}
    assert prog == sorted(prog) and prog[-1] == 1.0
    log = haas.model_log()
    assert "load haas third-intelligence/Haas-ja-v1.0 cuda" in log
    # 勾選的 hotwords 連同 HOTWORD_READINGS 的讀音變成 Haas 的自訂詞彙；Qwen3-ASR 拿到的是提示文字
    assert "vocabulary={'伊沢': ['いざわ'], 'クイズ': []}" in log and "context='伊沢、クイズ'" in log
    assert any("Haas 自訂詞彙：伊沢、クイズ" in x for x in logs)


def test_haas_stays_on_the_gpu_between_files(haas):
    haas.run()
    _, _, logs, _ = haas.run()
    log = haas.model_log()
    assert log.count("load haas") == 1 and "haas to cpu" not in log           # 不搬來搬去（CUDA graph 解碼器不保險）
    assert any("沿用已載入的 Haas" in x for x in logs)


def test_haas_refuses_to_run_without_a_gpu_but_qwen_still_votes(haas, monkeypatch):
    monkeypatch.setenv("FAKE_CUDA", "0")
    hyps, used, logs, _ = haas.run()
    assert used == ["qwen3"] and hyps[0]["haas"] is None
    assert any("Haas 失敗" in x and "NVIDIA GPU" in x and "nvidia-smi" in x for x in logs)


def test_missing_haas_package_says_how_to_install_it(haas, monkeypatch):
    monkeypatch.setenv("FAKE_ASR_MISSING", "haas")
    _, used, logs, _ = haas.run()
    assert used == ["qwen3"] and any("Haas 失敗" in x and "haas_asr" in x and "uv sync" in x for x in logs)


def test_clips_longer_than_haas_was_trained_on_use_its_long_form_mode(haas, monkeypatch):
    long_spans = [(1.0, 33.0)]
    monkeypatch.setattr(config, "CROSS_MODELS", ["haas"])
    haas.audio = staticmethod(lambda: audio_with(long_spans, 35))
    hyps, used, _, _ = haas.run([{"start": 1.0, "end": 33.0, "text": "今日は天気", "words": None}])
    assert used == ["haas"] and hyps[0]["haas"] == "今日は電気"
    assert "haas longform sec=32.5" in haas.model_log()


# ---------------- Windows：透過 WSL 啟動 ----------------
def test_on_windows_haas_is_started_inside_wsl(monkeypatch):
    monkeypatch.setattr(cross_asr, "_is_windows", lambda: True)
    monkeypatch.setattr(config, "ASR_WORKER", "D:\\桌面\\whisper\\tool\\asr_worker.py")
    monkeypatch.setattr(config, "CROSS_KEEP_ALIVE_SEC", 120)
    backends = {k: dict(v) for k, v in config.CROSS_BACKENDS.items()}
    backends["haas"].update(wsl_distro="", wsl_user="")                     # 預設的發行版與使用者
    monkeypatch.setattr(config, "CROSS_BACKENDS", backends)
    assert cross_asr.worker_command("haas") == [
        "wsl.exe", "--", "bash", "-lc",
        "exec env PYTHONIOENCODING=utf-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1 "
        "~/Haas-ASR/.venv/bin/python '/mnt/d/桌面/whisper/tool/asr_worker.py' --serve 120"]
    backends = {k: dict(v) for k, v in config.CROSS_BACKENDS.items()}
    backends["haas"].update(wsl_distro="Ubuntu-24.04", wsl_user="khaos", python="/opt/haas env/bin/python")
    monkeypatch.setattr(config, "CROSS_BACKENDS", backends)
    cmd = cross_asr.worker_command("haas")
    assert cmd[:6] == ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "khaos", "--"] and "'/opt/haas env/bin/python'" in cmd[-1]
    qwen = cross_asr.worker_command("qwen3")                                    # 沒設 wsl 的照舊用 Windows 的 Python
    assert qwen[1:] == ["D:\\桌面\\whisper\\tool\\asr_worker.py", "--serve", "120"] and qwen[0] != "wsl.exe"


def test_outside_windows_the_wsl_setting_is_ignored(monkeypatch):
    monkeypatch.setattr(cross_asr, "_is_windows", lambda: False)
    cmd = cross_asr.worker_command("haas")
    assert cmd[0] == os.path.expanduser("~/Haas-ASR/.venv/bin/python") and cmd[1] == str(config.ASR_WORKER)


def test_windows_paths_are_converted_for_wsl():
    assert cross_asr.to_wsl_path("C:\\Users\\khaos\\AppData\\Local\\Temp\\x\\job.json") == \
        "/mnt/c/Users/khaos/AppData/Local/Temp/x/job.json"
    assert cross_asr.to_wsl_path("/home/a/b.py") == "/home/a/b.py"


@pytest.fixture
def worker_mod(monkeypatch):
    import importlib
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("asr_worker", None)
    yield importlib.import_module("asr_worker")
    sys.modules.pop("asr_worker", None)


def test_worker_inside_wsl_reads_the_windows_paths_it_is_given(worker_mod, monkeypatch):
    if os.name == "nt":
        pytest.skip("只在 Linux（WSL）那一側換算")

    def no_wslpath(*a, **k):
        raise FileNotFoundError("wslpath")
    monkeypatch.setattr(worker_mod.subprocess, "run", no_wslpath)
    assert worker_mod.local_path("C:\\Users\\k\\Temp\\audio.npy") == "/mnt/c/Users/k/Temp/audio.npy"
    assert worker_mod.local_path("/tmp/audio.npy") == "/tmp/audio.npy"
    monkeypatch.setattr(worker_mod.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="/win/c/Users/k/Temp/audio.npy\n"))
    assert worker_mod.local_path("C:\\Users\\k\\Temp\\audio.npy") == "/win/c/Users/k/Temp/audio.npy"   # 有 wslpath 就聽它的


def test_worker_quits_mid_job_when_the_app_goes_away(tmp_path):
    """取消時主程式停掉的是 wsl.exe；WSL 裡的程序看到 stdin 被關掉，正在做的工作也不做完，馬上結束，不佔著 GPU。"""
    np.save(tmp_path / "audio.npy", audio_with(SPANS, 8))
    job = {"backend": "haas", "model_name": "x", "device": "auto", "sample_rate": SR, "audio_npy": str(tmp_path / "audio.npy"),
           "clips": [[1.0, 3.0]] * 50, "options": {"batch_size": 1}}
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(ROOT / "asr_worker.py"), "--serve", "60"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            env=subprocess_env(FAKE_CUDA=1, FAKE_ASR_DELAY=0.2))
    try:
        proc.stdin.write(json.dumps({"job": str(tmp_path / "job.json"), "result": str(tmp_path / "r.json")}) + "\n")
        proc.stdin.flush()
        assert proc.stdout.readline().startswith("START")
        time.sleep(0.5)
        proc.stdin.close()
        t0 = time.time()
        assert wait_for(lambda: proc.poll() is not None, timeout=5)
        assert proc.returncode == 3 and time.time() - t0 < 3 and not (tmp_path / "r.json").exists()
    finally:
        if proc.poll() is None:
            proc.kill()


# ---------------- 投票：大寫優先 ----------------
def test_agreeing_voters_keep_the_capitalised_spelling():
    """Haas 只寫小寫：兩個模型寫法一樣時，用有大寫的那個（「gameknack」不要蓋掉「GameKnack」）。"""
    edits, _ = crosscheck.vote("今日はQuizの動画", {"haas": "今日はknockの動画", "qwen3": "今日はKnockの動画"})
    assert crosscheck.apply_edits("今日はQuizの動画", edits) == "今日はKnockの動画"


def test_status_line_shows_count_time_left_and_the_latest_text(worker_mod):
    assert worker_mod.status_line(40, 120, 30.0, "今日は電気") == "辨識中 40/120 條（33%），預計還要 1 分 0 秒｜最新：「今日は電気」"
    assert worker_mod.status_line(120, 120, 95.0, "") == "辨識完成 120/120 條，花了 1 分 35 秒"
    assert worker_mod.status_line(1, 2, 1.0, "あ" * 40).endswith("「" + "あ" * 30 + "…」")


def test_readings_typed_in_the_window_override_the_config(haas):
    haas.run(hotwords=("伊沢", "鶴崎修功"))
    assert "vocabulary={'伊沢': ['いざわ'], '鶴崎修功': []}" in haas.model_log()
    import whisper_app.cross_asr as ca
    logs = []
    ca.run_cross_asr("/x/a.wav", SEGMENTS, ["伊沢", "鶴崎修功"], logs.append, lambda p: None,
                     readings={"鶴崎修功": ["つるさきひさのり"], "伊沢": ["いさわ"]})
    assert "vocabulary={'伊沢': ['いさわ'], '鶴崎修功': ['つるさきひさのり']}" in haas.model_log()
