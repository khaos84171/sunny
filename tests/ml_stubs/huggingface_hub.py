"""測試用的假 huggingface_hub（asr_worker 先用 snapshot_download 準備 Qwen3-ASR 的模型檔）。"""
from fake_asr_common import log


def snapshot_download(repo_id, **kwargs):
    log(f"snapshot_download {repo_id}")
    return repo_id
