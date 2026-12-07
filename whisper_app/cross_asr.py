"""交叉比對的主程式這一側:把每條字幕的那段聲音交給 asr_worker.py（Haas、Qwen3-ASR、Parakeet）再聽一次，收回辨識結果。"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from faster_whisper import decode_audio

from . import config
from .devices import low_vram
from .jobs import JOBS, JobCancelled, _console_python
from .workers import WorkerServer


SERVERS: dict[str, WorkerServer] = {}   # 每種模型一個常駐程序（可能各自用不同的 Python 環境）

# 做完一個檔案會把模型搬到記憶體（不佔顯存）的模型；Haas 不會（NeMo 的 CUDA graph 解碼器搬來搬去不保險），見 asr_worker.py
_PARKS_TO_CPU = {"qwen3", "parakeet"}


def backend_label(name: str) -> str:
    return (config.CROSS_BACKENDS.get(name) or {}).get("label", name)


def _is_windows() -> bool:
    return os.name == "nt"


def to_wsl_path(path: str) -> str:
    """Windows 路徑 → WSL 裡看到的路徑（D:\\桌面\\a.py → /mnt/d/桌面/a.py，WSL 預設的掛載方式）。"""
    m = re.match(r"^([A-Za-z]):[\\/]*(.*)$", str(path))
    if not m:
        return str(path).replace("\\", "/")
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{m.group(1).lower()}/{rest}"


def model_name(name: str) -> str:
    """這個模型要載入哪一個權重：省顯存模式而且有設 low_vram_model 時用小的那個。"""
    cfg = config.CROSS_BACKENDS[name]
    return cfg["low_vram_model"] if low_vram() and cfg.get("low_vram_model") else cfg["model"]


def worker_command(name: str) -> list[str]:
    """
    啟動某個模型的 asr_worker.py 的指令。
    一般：[python, asr_worker.py, --serve, 秒數]（python 沒填就用跑這個程式的同一個 Python）。
    wsl=True 而且在 Windows 上（Haas 只支援 Linux）：透過 wsl.exe 在 WSL2 裡用 Linux 的 Python 跑，
    asr_worker.py 的路徑換成 /mnt/<磁碟>/…；python 可以用 ~ 開頭（WSL 裡的家目錄）。
    """
    cfg = config.CROSS_BACKENDS[name]
    python = (cfg.get("python") or "").strip()
    # 省顯存模式：會一直佔著顯存的模型（Haas）用完就結束；會把模型搬到記憶體的照樣留著等下一個檔案
    keep = "0" if low_vram() and name not in _PARKS_TO_CPU else str(config.CROSS_KEEP_ALIVE_SEC)
    if cfg.get("wsl") and _is_windows():
        python = python or "python3"
        py = "~/" + shlex.quote(python[2:]) if python.startswith("~/") else shlex.quote(python)
        script = shlex.quote(to_wsl_path(str(config.ASR_WORKER)))
        distro = (cfg.get("wsl_distro") or "").strip()
        user = (cfg.get("wsl_user") or "").strip()
        return (["wsl.exe"] + (["-d", distro] if distro else []) + (["-u", user] if user else [])
                + ["--", "bash", "-lc",
                   f"exec env PYTHONIOENCODING=utf-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1 {py} {script} --serve {keep}"])
    if python.startswith("~"):
        python = os.path.expanduser(python)
    return [python or _console_python(), str(config.ASR_WORKER), "--serve", keep]


def _server(name: str) -> WorkerServer:
    if name not in SERVERS:
        def command() -> list[str]:
            return worker_command(name)
        label = backend_label(name)
        SERVERS[name] = WorkerServer(f"交叉比對:{label}", f" {label} 程序", command)
    return SERVERS[name]


def clip_spans(segments: list[dict], duration: float) -> list[list[float]]:
    """每條字幕要送去辨識的聲音範圍：前後各多取 CROSS_PAD_SEC 秒，但不伸進前後句的時間裡。"""
    spans = []
    pad = config.CROSS_PAD_SEC
    for i, seg in enumerate(segments):
        lo, hi = seg["start"] - pad, seg["end"] + pad
        if i > 0:
            lo = max(lo, min(segments[i - 1]["end"], seg["start"]))
        if i + 1 < len(segments):
            hi = min(hi, max(segments[i + 1]["start"], seg["end"]))
        spans.append([round(max(0.0, lo), 3), round(min(duration, hi), 3)])
    return spans


def find_gaps(segments: list[dict], duration: float) -> list[list[float]]:
    """
    Whisper 沒有字幕的空白（至少 CROSS_GAP_MIN_SEC 秒），給「補聽空白」用；很長的空白切成 CROSS_GAP_CHUNK_SEC 秒一段。
    前後各留 0.1 秒，不會聽到旁邊那條字幕的頭尾。
    """
    gaps, cursor = [], 0.0
    for seg in sorted(segments, key=lambda s: s["start"]):
        if seg["start"] - cursor >= config.CROSS_GAP_MIN_SEC:
            gaps.append((cursor, seg["start"]))
        cursor = max(cursor, seg["end"])
    if duration - cursor >= config.CROSS_GAP_MIN_SEC:
        gaps.append((cursor, duration))
    out = []
    for lo, hi in gaps:
        lo, hi = lo + 0.1, hi - 0.1
        n = max(1, int(-(-(hi - lo) // config.CROSS_GAP_CHUNK_SEC)))   # 無條件進位
        step = (hi - lo) / n
        out.extend([round(lo + i * step, 3), round(lo + (i + 1) * step, 3)] for i in range(n))
    return out


def run_cross_asr(audio_path: str, segments: list[dict], hotwords: list[str],
                  log_func, progress_func, gaps=(), readings: dict | None = None) -> tuple[list[dict], list[str]]:
    """
    用 CROSS_MODELS 裡的每個模型辨識每條字幕的聲音（另外給 gaps 時，也辨識這些空白：結果接在後面，
    回傳的 hyps 長度是 len(segments) + len(gaps)）。
    回傳 (每條字幕 {模型名稱: 結果 或 None}, 成功跑完的模型名稱)。某個模型失敗（沒裝、顯存不足…）只記在日誌、
    那個模型的結果全部是 None，不會讓整個檔案失敗；取消則照常往外丟。
    """
    if not config.ASR_WORKER.exists():
        raise FileNotFoundError(f"找不到 {config.ASR_WORKER.name}，請把它放在 {config.BASE_DIR}")
    names = []
    for name in config.CROSS_MODELS:
        if name in config.CROSS_BACKENDS:
            names.append(name)
        else:
            log_func(f"!!! [交叉比對] 不認得的模型「{name}」（whisper_app/config.py 的 CROSS_MODELS），略過")
    hyps = [{name: None for name in names} for _ in range(len(segments) + len(gaps))]
    if not names or not segments:
        return hyps, []

    t0 = time.perf_counter()
    audio = JOBS.run_interruptibly(decode_audio, audio_path, sampling_rate=config.SAMPLE_RATE)  # 長影片要解碼好幾秒
    decode_sec = time.perf_counter() - t0
    duration = len(audio) / config.SAMPLE_RATE
    spans = clip_spans(segments, duration) + [list(g) for g in gaps]
    used = []
    tmp = Path(tempfile.mkdtemp(prefix="whisper_cross_"))
    try:
        audio_npy = tmp / "audio.npy"
        t0 = time.perf_counter()
        np.save(audio_npy, audio.astype(np.float32, copy=False))
        del audio
        log_func(f"[交叉比對] 音訊準備：解碼 {decode_sec:.1f} 秒＋寫暫存檔 {time.perf_counter() - t0:.1f} 秒")
        for k, name in enumerate(names):
            cfg = config.CROSS_BACKENDS[name]
            label = backend_label(name)
            job_json, result_json = tmp / f"job_{name}.json", tmp / f"result_{name}.json"
            # 省顯存模式：一次少辨識幾條（長片段一批 8 條，Qwen3-ASR 光算機率就要將近 1 GB 顯存）
            batch = cfg.get("low_vram_batch_size") if low_vram() and cfg.get("low_vram_batch_size") else cfg.get("batch_size", 8)
            options = {"batch_size": batch}
            if cfg.get("language"):
                options["language"] = cfg["language"]
            if cfg.get("use_hotwords") and hotwords:
                options["context"] = "、".join(hotwords)                      # Qwen3-ASR：提示文字
                # Haas：自訂詞彙＋讀音（視窗上臨時寫的讀音優先，其次是 config 的 HOTWORD_READINGS）
                options["vocabulary"] = {w: list((readings or {}).get(w) or config.HOTWORD_READINGS.get(w, []))
                                         for w in hotwords}
            if "decoder" in cfg:
                options["decoder"] = cfg["decoder"]
            job_json.write_text(json.dumps({
                "backend": name, "model_name": model_name(name), "device": config.CROSS_DEVICE,
                "sample_rate": config.SAMPLE_RATE, "audio_npy": str(audio_npy), "clips": spans, "options": options,
            }, ensure_ascii=False), encoding="utf-8")
            log_func(f"[交叉比對] 用 {label} 再聽一次（{len(segments)} 條字幕"
                     + (f"＋{len(gaps)} 段沒有字幕的空白" if gaps else "") + "）…")
            try:
                code, tail = _server(name).run(
                    job_json, result_json, log_func,
                    lambda frac, k=k: progress_func((k + frac) / len(names)))
                if code != 0 or not result_json.exists():
                    raise RuntimeError("\n".join(tail) if tail else f"代碼 {code}，沒有輸出")
                texts = json.loads(result_json.read_text(encoding="utf-8"))["texts"]
                if len(texts) != len(spans):
                    raise RuntimeError(f"結果數量不符（送出 {len(spans)} 條，收到 {len(texts)} 條）")
            except JobCancelled:
                raise
            except Exception as e:
                log_func(f"!!! [交叉比對] {label} 失敗，這次不用它：{e}")
                continue
            for h, text in zip(hyps, texts):
                h[name] = text
            missing = sum(1 for t in texts if t is None)
            if missing:
                log_func(f"[交叉比對] {label} 有 {missing} 條沒有辨識到（顯存不足），那幾條這次不比對")
            used.append(name)
            progress_func((k + 1) / len(names))
    finally:
        _remove_tree(tmp)
    return hyps, used


def _remove_tree(path: Path) -> None:
    """刪掉暫存資料夾。剛結束的程序可能還開著裡面的檔案（Windows 上就刪不掉）：等一下再試；真的刪不掉就留著，不影響結果。"""
    for _ in range(10):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        time.sleep(0.5)
    print(f"[交叉比對] 暫存資料夾刪不掉，先留著：{path}")
