"""交叉比對的模型呼叫：透過真的 asr_worker.py 子程序（配假的 qwen_asr / nemo；Haas 在 test_haas.py）跑，涵蓋結果回收、提示詞、
程序重用、顯存搬移、某個模型沒裝時不影響其他的；以及 process_file 裡的交叉比對（修正、檔名、進度、失敗時照常輸出）。"""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from helpers import TESTS
from whisper_app import config, cross_asr, pipeline, runtime
from whisper_app.jobs import JOBS
from whisper_app.models import Word

SR = 16000
SPANS = [(1.0, 3.0), (4.0, 6.0), (7.0, 9.0)]


def make_audio():
    """每條字幕的位置放一段振幅 = 編號/100 的方波（編號從 1 開始），其他地方靜音：假模型靠振幅認出是第幾條。"""
    audio = np.zeros(SR * 10, dtype=np.float32)
    for k, (s, e) in enumerate(SPANS, start=1):
        n = int((e - s) * SR)
        audio[int(s * SR):int(s * SR) + n] = (k / 100) * np.where(np.arange(n) % 2, 1.0, -1.0)
    return audio


SEGMENTS = [{"start": s, "end": e, "text": t, "words": None} for (s, e), t in zip(SPANS, ["今日は天気", "こんにちは", "ご視聴"])]
SCRIPT = {"qwen": {"1": "今日は電気", "2": "こんにちは"}, "parakeet": {"1": "今日は電気。", "2": "こんにちは"}}


@pytest.fixture
def workers(monkeypatch, tmp_path):
    script = tmp_path / "script.json"
    script.write_text(json.dumps(SCRIPT, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(TESTS / "ml_stubs"), str(TESTS.parent)]))
    monkeypatch.setenv("FAKE_MODEL_LOG", str(tmp_path / "model.log"))
    monkeypatch.setenv("FAKE_ASR_SCRIPT", str(script))
    monkeypatch.setattr(cross_asr, "decode_audio", lambda path, sampling_rate=16000: make_audio())
    monkeypatch.setattr(config, "CROSS_KEEP_ALIVE_SEC", 60)
    monkeypatch.setattr(config, "CROSS_MODELS", ["qwen3", "parakeet"])   # Haas 的測試在 test_haas.py

    class W:
        log = tmp_path / "model.log"

        @staticmethod
        def model_log() -> str:
            return W.log.read_text(encoding="utf-8") if W.log.exists() else ""

        @staticmethod
        def run(segments=SEGMENTS, hotwords=("伊沢拓司",)):
            logs, prog = [], []
            hyps, used = cross_asr.run_cross_asr("/x/a.wav", segments, list(hotwords), logs.append, prog.append)
            return hyps, used, logs, prog
    yield W
    JOBS.cancel()


def test_both_models_hear_every_subtitle(workers):
    hyps, used, logs, prog = workers.run()
    assert used == ["qwen3", "parakeet"]
    assert hyps == [{"qwen3": "今日は電気", "parakeet": "今日は電気。"}, {"qwen3": "こんにちは", "parakeet": "こんにちは"},
                    {"qwen3": "", "parakeet": ""}]                                   # 劇本沒寫 = 聽不到任何字
    assert prog[-1] == 1.0 and prog == sorted(prog)
    assert any("啟動 Qwen3-ASR 程序" in x for x in logs) and any("啟動 Parakeet 程序" in x for x in logs)
    assert any("[交叉比對:Qwen3-ASR] 開始辨識 3 條" in x for x in logs)                  # 辨識中也看得到進度
    assert any("[交叉比對:Qwen3-ASR] 辨識完成 3/3 條" in x for x in logs)
    log = workers.model_log()
    assert "load qwen Qwen/Qwen3-ASR-1.7B cpu float32" in log and "load parakeet nvidia/parakeet-tdt_ctc-0.6b-ja cpu" in log
    assert "context='伊沢拓司' language='Japanese'" in log                         # hotwords 當成 Qwen3-ASR 的提示
    assert "parakeet decoder" not in log                                           # 預設 TDT：不用切換解碼器


def test_workers_are_reused_and_park_the_model_on_the_cpu_between_files(workers, monkeypatch):
    monkeypatch.setenv("FAKE_CUDA", "1")
    spawned = []
    real_spawn = JOBS.spawn
    monkeypatch.setattr(JOBS, "spawn", lambda cmd, **kw: (spawned.append(cmd), real_spawn(cmd, **kw))[1])
    workers.run()
    _, used, logs, _ = workers.run()
    assert used == ["qwen3", "parakeet"] and len(spawned) == 2                      # 兩種模型各一個程序，第二個檔案沿用
    log = workers.model_log()
    assert log.count("load qwen") == 1 and log.count("load parakeet") == 1 and "load qwen Qwen/Qwen3-ASR-1.7B cuda bfloat16" in log
    assert log.count("qwen to cpu") == 2 and log.count("qwen to cuda") == 1        # 做完搬到 CPU，下一個檔案再搬回來
    assert any("沿用已載入的 Qwen3-ASR" in x for x in logs)


def test_low_vram_mode_still_reuses_qwen_with_the_model_waiting_in_ram(workers, monkeypatch):
    """4 GB 顯示卡：Qwen3-ASR 做完把模型搬到記憶體、程序留著，下一個檔案只要搬回 GPU，不用重新載入。"""
    monkeypatch.setenv("FAKE_CUDA", "1")
    monkeypatch.setattr(config, "LOW_VRAM_MODE", True)
    workers.run()
    _, used, logs, _ = workers.run()
    log = workers.model_log()
    assert used == ["qwen3", "parakeet"]
    assert log.count("load qwen Qwen/Qwen3-ASR-0.6B") == 1                     # 小模型，只載入一次
    assert log.count("qwen to cpu") == 2 and log.count("qwen to cuda") == 1
    assert any("沿用已載入的 Qwen3-ASR" in x for x in logs)


def test_slow_model_loading_shows_each_step_and_keeps_saying_it_is_still_loading(workers, monkeypatch):
    """載入很久時，日誌要看得出停在哪一步（匯入套件／下載模型檔／放上 GPU），而且定期報「還在載入」。"""
    monkeypatch.setenv("ASR_WORKER_HEARTBEAT_SEC", "0.2")
    monkeypatch.setenv("FAKE_ASR_LOAD_DELAY", "0.9")
    _, used, logs, _ = workers.run()
    assert "qwen3" in used
    steps = [x for x in logs if x.startswith("[交叉比對:Qwen3-ASR] Qwen3-ASR：")]
    assert [x.split("：", 1)[1] for x in steps] == ["匯入 qwen-asr 套件…", "下載／確認模型檔…", "讀取模型…"]
    assert any("還在載入 Qwen3-ASR…" in x and "目前：讀取模型" in x for x in logs)
    assert any("Qwen3-ASR 模型載入完成（" in x for x in logs)
    assert "snapshot_download Qwen/Qwen3-ASR-1.7B" in workers.model_log()


def test_loading_a_model_that_touches_stdin_does_not_hang(workers, monkeypatch):
    """qwen-asr 的 DLL 載入時會碰 stdin；送工作的管線不能是 stdin，不然 Windows 上會永遠等下去。"""
    monkeypatch.setenv("FAKE_ASR_TOUCH_STDIN", "1")
    monkeypatch.setattr(config, "CROSS_MODELS", ["qwen3"])
    _, used, _, _ = workers.run()
    assert used == ["qwen3"] and "stdin read b''" in workers.model_log()      # stdin 是 NUL：馬上讀到結尾
    _, used, _, _ = workers.run()                                               # 工作照樣從管線送得進去
    assert used == ["qwen3"]


def test_a_stuck_load_dumps_where_every_thread_is(workers, monkeypatch, capsys):
    monkeypatch.setenv("ASR_WORKER_HEARTBEAT_SEC", "0.1")
    monkeypatch.setenv("FAKE_ASR_LOAD_DELAY", "1.0")
    monkeypatch.setattr(config, "CROSS_MODELS", ["qwen3"])
    workers.run()
    out = capsys.readouterr().out                                               # 非協定的輸出寫進 log 檔（測試裡是 stdout）
    assert "most recent call first" in out and "from_pretrained" in out


def test_out_of_memory_halves_the_batch_and_still_returns_every_clip(workers, monkeypatch):
    monkeypatch.setenv("FAKE_ASR_OOM_OVER", "1")                               # 一次只放得下一段
    monkeypatch.setattr(config, "CROSS_MODELS", ["qwen3"])
    hyps, used, logs, _ = workers.run()
    assert used == ["qwen3"] and [h["qwen3"] for h in hyps] == ["今日は電気", "こんにちは", ""]
    assert any("顯存不足，改成一次辨識 4 條再試" in x for x in logs) and any("一次辨識 1 條" in x for x in logs)


def test_hopeless_out_of_memory_keeps_the_other_models_results(workers, monkeypatch):
    """Qwen3-ASR 一直顯存不足：它的結果作廢（或只剩一部分），但 Parakeet 的結果照樣拿去投票，暫存資料夾也清掉。"""
    import glob
    import tempfile
    monkeypatch.setenv("FAKE_ASR_OOM_OVER", "0")
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "whisper_cross_*")))
    hyps, used, logs, _ = workers.run()
    assert used == ["qwen3", "parakeet"]                                         # 程序有好好回報，只是結果是空的
    assert [h["qwen3"] for h in hyps] == [None, None, None] and hyps[0]["parakeet"] == "今日は電気。"
    assert any("顯存一直不夠" in x for x in logs) and any("3 條沒有辨識到" in x for x in logs)
    assert any("GPU 狀態可能不正常，程序先結束" in x for x in logs)
    assert set(glob.glob(os.path.join(tempfile.gettempdir(), "whisper_cross_*"))) == before


def test_low_vram_mode_sends_the_small_batch_size(workers, monkeypatch):
    monkeypatch.setenv("FAKE_CUDA", "1")
    monkeypatch.setattr(config, "LOW_VRAM_MODE", True)
    monkeypatch.setattr(config, "CROSS_MODELS", ["qwen3"])
    workers.run()
    sizes = [int(x.split("n=")[1].split()[0]) for x in workers.model_log().splitlines() if x.startswith("qwen transcribe")]
    assert max(sizes) == 2                                                     # low_vram_batch_size


def test_a_failed_worker_is_waited_for_before_moving_on(workers, monkeypatch):
    monkeypatch.setenv("FAKE_ASR_MISSING", "qwen")
    monkeypatch.setattr(config, "CROSS_MODELS", ["qwen3"])
    _, used, _, _ = workers.run()
    proc = cross_asr.SERVERS["qwen3"]._proc
    assert used == [] and (proc is None or proc.poll() is not None)            # 已經真的結束（放掉顯存與檔案）


def test_a_missing_model_does_not_stop_the_others(workers, monkeypatch):
    monkeypatch.setenv("FAKE_ASR_MISSING", "parakeet")
    hyps, used, logs, _ = workers.run()
    assert used == ["qwen3"] and hyps[0] == {"qwen3": "今日は電気", "parakeet": None}
    assert any("Parakeet 失敗" in x and "nemo_toolkit[asr]" in x for x in logs)


def test_settings_reach_the_worker(workers, monkeypatch):
    backends = {k: dict(v) for k, v in config.CROSS_BACKENDS.items()}
    backends["parakeet"]["decoder"] = "ctc"
    backends["qwen3"]["use_hotwords"] = False
    backends["qwen3"]["python"] = sys.executable                                   # 指定別的 Python（虛擬環境）
    monkeypatch.setattr(config, "CROSS_BACKENDS", backends)
    monkeypatch.setattr(config, "CROSS_MODELS", ["qwen3", "parakeet", "whisperx"])
    spawned = []
    real_spawn = JOBS.spawn
    monkeypatch.setattr(JOBS, "spawn", lambda cmd, **kw: (spawned.append(cmd), real_spawn(cmd, **kw))[1])
    _, used, logs, _ = workers.run()
    assert used == ["qwen3", "parakeet"] and spawned[0][0] == sys.executable
    assert any("不認得的模型「whisperx」" in x for x in logs)
    log = workers.model_log()
    assert "context=''" in log and "parakeet decoder ctc" in log


def test_missing_worker_file_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ASR_WORKER", tmp_path / "nope.py")
    with pytest.raises(FileNotFoundError, match="nope.py"):
        cross_asr.run_cross_asr("/x/a.wav", SEGMENTS, [], lambda m: None, lambda p: None)


# ---------------- process_file 裡的交叉比對 ----------------
class Seg:
    def __init__(self, start, end, text, words=None):
        self.start, self.end, self.text, self.words = start, end, text, words
        self.no_speech_prob, self.avg_logprob = 0.0, -0.2


class W:
    def __init__(self, start, end, word):
        self.start, self.end, self.word = start, end, word


@pytest.fixture
def cross_stub(monkeypatch):
    calls = types.SimpleNamespace(aligned=[], cross=[], gaps=[])
    calls.gap_answer = lambda gaps, used: [{n: "" for n in used} for _ in gaps]   # 預設：空白裡什麼都沒聽到
    monkeypatch.setattr(config, "CROSS_AUTO_FIX", True)   # 這一組測的是「直接修改」；只建議的模式另外測
    segments = [Seg(0, 2, "今日は天気", [W(0, 1, "今日は"), W(1, 2, "天気")]), Seg(3, 5, "こんにちは", [W(3, 5, "こんにちは")])]

    class Model:
        def transcribe(self, path, **kw):
            return iter(segments), types.SimpleNamespace(duration=10.0, duration_after_vad=9.0)

    def fake_cross(audio, segs, hotwords, log, progress, gaps=(), readings=None):
        calls.cross.append((audio, [s["text"] for s in segs], hotwords))
        calls.readings = readings
        calls.gaps = list(gaps)
        progress(0.5)
        progress(1.0)
        hyps, used = calls.answer(segs)
        return hyps + calls.gap_answer(gaps, used), used

    def fake_align(audio, segs, log, progress):
        calls.aligned.append([(s["text"], [w.word for w in s["words"]] if s.get("words") else None) for s in segs])
        progress(1.0)
        n = len(segs)
        return {"duration": 10.0, "spans": [[s["start"], s["end"]] for s in segs], "confs": [0.9] * n,
                "wide": [False] * n, "word_spans": [None] * n}

    calls.answer = lambda segs: ([{"qwen3": "今日は電気", "parakeet": "今日は電気"}, {"qwen3": "こんにちは", "parakeet": "こんにちは"}],
                                 ["qwen3", "parakeet"])
    monkeypatch.setattr(pipeline, "get_model", lambda log: Model())
    monkeypatch.setattr(pipeline, "run_cross_asr", fake_cross)
    monkeypatch.setattr(pipeline, "run_alignment", fake_align)

    def run(use_align=False, use_split=True, use_cross=True, hotwords=()):
        logs, prog = [], []
        out = pipeline.process_file("/x/影片.mp4", False, use_align, use_split, list(hotwords), logs.append, prog.append,
                                    add_blank=False, use_cross=use_cross)
        return Path(out), logs, [round(p, 4) for p in prog]
    calls.run = run
    return calls


def test_cross_check_fixes_the_text_before_alignment(cross_stub):
    out, logs, prog = cross_stub.run(use_align=True, hotwords=["クイズ"])
    assert out.name == "影片_large-v3_nosep_cross_align.srt"
    assert "今日は電気" in out.read_text(encoding="utf-8") and "天気" not in out.read_text(encoding="utf-8")
    assert cross_stub.cross[0] == ("/x/影片.mp4", ["今日は天気", "こんにちは"], ["クイズ"])
    assert cross_stub.aligned[0][0] == ("今日は電気", ["今日は", "電気"])            # 對齊用的是修正後的文字與詞
    assert prog == sorted(prog) and prog[-1] == 1.0
    assert prog[:4] == [0.13, 0.325, 0.725, 0.8]                                 # 轉錄 65% → 交叉比對 15% → 對齊 20%
    assert any("交叉比對 = Haas＋Qwen3-ASR" in x for x in logs)


def test_timing_report_includes_the_cross_check_stage(cross_stub):
    _, logs, _ = cross_stub.run(use_align=True)
    report = [x for x in logs if x.startswith("[耗時]")]
    assert len(report) == 1
    stages = [row.strip().split("：")[0] for row in report[0].split("\n")[1:]]
    assert stages.index("Whisper 轉錄") < stages.index("交叉比對") < stages.index("對齊")
    _, logs, _ = cross_stub.run(use_cross=False)                 # 沒勾就不會出現這一行
    assert "交叉比對" not in [row.strip().split("：")[0] for x in logs if x.startswith("[耗時]") for row in x.split("\n")[1:]]


def test_without_the_option_nothing_changes(cross_stub):
    out, _, prog = cross_stub.run(use_cross=False)
    assert out.name == "影片_large-v3_nosep.srt" and "天気" in out.read_text(encoding="utf-8") and not cross_stub.cross


def test_failed_cross_check_still_writes_whisper_text(cross_stub):
    def boom(segs):
        raise RuntimeError("顯存不足")
    cross_stub.answer = boom
    out, logs, _ = cross_stub.run()
    assert out.name == "影片_large-v3_nosep.srt" and "天気" in out.read_text(encoding="utf-8")
    assert any("[交叉比對] 失敗" in x and "顯存不足" in x for x in logs)


def test_with_only_one_model_differences_are_listed_but_not_fixed(cross_stub):
    cross_stub.answer = lambda segs: ([{"qwen3": "今日は電気", "parakeet": None}, {"qwen3": "こんにちは", "parakeet": None}], ["qwen3"])
    out, logs, _ = cross_stub.run()
    assert out.name == "影片_large-v3_nosep.srt" and "天気" in out.read_text(encoding="utf-8")
    assert any("只列出差異" in x for x in logs)
    assert Path(out).parent == Path(runtime.output_dir)


def test_pipeline_writes_the_checklist_next_to_the_srt(cross_stub):
    out, logs, _ = cross_stub.run(use_align=True)
    check = out.with_name(out.stem + "_check.txt")
    assert check.exists() and "今日は電気" in check.read_text(encoding="utf-8-sig")
    assert any("檢查清單已儲存" in x for x in logs)
    cross_stub.answer = lambda segs: ([{"qwen3": "今日は天気", "parakeet": "今日は天気"},
                                       {"qwen3": "こんにちは", "parakeet": "こんにちは"}], ["qwen3", "parakeet"])
    out2, logs, _ = cross_stub.run(use_align=True)
    assert out2.name == "影片_large-v3_nosep_cross_align.srt" and not check.exists()   # 沒有要檢查的：舊清單刪掉
    assert any("沒有需要檢查的地方" in x for x in logs)


# ---------------- 補聽空白 ----------------
def test_gaps_are_found_between_and_after_subtitles(monkeypatch):
    monkeypatch.setattr(config, "CROSS_GAP_MIN_SEC", 1.5)
    monkeypatch.setattr(config, "CROSS_GAP_CHUNK_SEC", 20.0)
    segs = [{"start": 1.0, "end": 3.0}, {"start": 3.5, "end": 5.0}, {"start": 50.0, "end": 52.0}]
    # 開頭 1 秒、中間 0.5 秒、結尾 1 秒太短；中間 44.8 秒（前後各留 0.1 秒）切成 3 段，每段不超過 20 秒
    assert cross_asr.find_gaps(segs, 53.0) == [[5.1, 20.033], [20.033, 34.967], [34.967, 49.9]]


def test_worker_also_listens_to_the_gaps(workers):
    script = json.loads(Path(os.environ["FAKE_ASR_SCRIPT"]).read_text(encoding="utf-8"))
    script["qwen"]["3"] = script["parakeet"]["3"] = "そこ難しいですよね"
    Path(os.environ["FAKE_ASR_SCRIPT"]).write_text(json.dumps(script, ensure_ascii=False), encoding="utf-8")
    gaps = [[6.1, 9.9]]                                                          # 第 3 段的聲音沒有字幕
    logs, prog = [], []
    hyps, used = cross_asr.run_cross_asr("/x/a.wav", SEGMENTS[:2], [], logs.append, prog.append, gaps=gaps)
    assert len(hyps) == 3 and hyps[2] == {"qwen3": "そこ難しいですよね", "parakeet": "そこ難しいですよね"}
    assert any("2 條字幕＋1 段沒有字幕的空白" in x for x in logs)


def test_pipeline_lists_missed_speech_and_by_default_only_suggests(cross_stub, monkeypatch):
    monkeypatch.setattr(config, "CROSS_AUTO_FIX", False)
    cross_stub.gap_answer = lambda gaps, used: [{n: "そこ難しいですよね" for n in used} for _ in gaps]
    out, logs, _ = cross_stub.run(use_align=True)
    text = out.read_text(encoding="utf-8")
    assert "天気" in text and "電気" not in text                                  # 只建議：字幕沒有改
    assert cross_stub.gaps and cross_stub.gaps[0][0] > 5.0                        # 第 2 條字幕之後的空白有送去補聽
    check = out.with_name(out.stem + "_check.txt").read_text(encoding="utf-8-sig")
    assert "■ 可能漏掉的話" in check and "そこ難しいですよね" in check and "■ 建議修改" in check
    assert any("空白裡可能漏掉的話：" in x for x in logs)


def test_missed_speech_is_filled_into_the_subtitles_and_aligned(cross_stub, monkeypatch):
    cross_stub.gap_answer = lambda gaps, used: [{n: "そこ難しいですよね" for n in used} for _ in gaps]
    out, logs, _ = cross_stub.run(use_align=True)
    srt = out.read_text(encoding="utf-8")
    assert "そこ難しいですよね" in srt                                           # 補進字幕了
    aligned = [t for t, _ in cross_stub.aligned[0]]
    assert "そこ難しいですよね" in aligned                                        # 跟其他字幕一起對齊
    check = out.with_name(out.stem + "_check.txt").read_text(encoding="utf-8-sig")
    assert "已補進字幕（用 Qwen3-ASR 的文字" in check
    assert any("已補進字幕 " in x for x in logs)
    monkeypatch.setattr(config, "CROSS_GAP_INSERT", False)
    out, logs, _ = cross_stub.run(use_align=True)
    assert "そこ難しいですよね" not in out.read_text(encoding="utf-8")
    check = out.with_name(out.stem + "_check.txt").read_text(encoding="utf-8-sig")
    assert "可能漏掉的話" in check and "已補進字幕" not in check and "#2 之後" in check   # 只列出位置


def test_readings_from_the_window_reach_the_cross_check(cross_stub):
    logs, prog = [], []
    pipeline.process_file("/x/影片.mp4", False, False, True, ["鶴崎修功"], logs.append, prog.append, add_blank=False,
                          use_cross=True, hotword_readings={"鶴崎修功": ["つるさきひさのり"]})
    assert cross_stub.cross[-1][2] == ["鶴崎修功"] and cross_stub.readings == {"鶴崎修功": ["つるさきひさのり"]}
