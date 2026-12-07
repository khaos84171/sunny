"""測試用的假 qwen_asr（說明見 fake_asr_common.py）。"""
import os
import time
from types import SimpleNamespace

from fake_asr_common import Module, answer, check_installed, log

check_installed("qwen", "qwen_asr")


class Qwen3ASRModel:
    @classmethod
    def from_pretrained(cls, name, dtype=None, device_map=None, **kwargs):
        if os.environ.get("FAKE_ASR_TOUCH_STDIN"):
            # 像某些 DLL 載入時那樣去碰 stdin：如果 stdin 還是送工作進來的管線，這裡會一直等下去
            log(f"stdin read {os.read(0, 1)!r}")
        if os.environ.get("FAKE_ASR_LOAD_DELAY"):
            time.sleep(float(os.environ["FAKE_ASR_LOAD_DELAY"]))
        log(f"load qwen {name} {device_map} {dtype}")
        return cls()

    def __init__(self):
        self.model = Module("qwen")

    def transcribe(self, audio, context="", language=None, return_time_stamps=False):
        log(f"qwen transcribe n={len(audio)} context={context!r} language={language!r}")
        # FAKE_ASR_OOM_OVER=N：一次超過 N 段就顯存不足；FAKE_ASR_OOM_OVER=0：每次都顯存不足（像真的 4 GB 顯示卡那樣）
        limit = os.environ.get("FAKE_ASR_OOM_OVER")
        if limit is not None and len(audio) > int(limit):
            raise RuntimeError("CUDA error: out of memory")
        return [SimpleNamespace(language="Japanese", text=answer("qwen", wav)) for wav, sr in audio]
