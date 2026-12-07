"""
交叉比對用的語音辨識工作程序（由 w1_1.py 自動呼叫，不需要手動執行，請跟 w1_1.py 放在同一個資料夾）。

Whisper 轉錄完後，主程式把每一條字幕的那一段聲音交給這裡，用另一個獨立的辨識模型再聽一次，
結果拿回去跟 Whisper 投票（多數決修正聽錯的字，見 whisper_app/crosscheck.py）。支援三種模型：
    haas       Haas-ja-v1.0（Third Intelligence；github.com/third-intelligence/Haas-ASR）
               只支援 Linux＋NVIDIA GPU。在 Windows 上由主程式透過 wsl.exe 在 WSL2 裡啟動這個檔案，
               收到的 Windows 路徑（C:\\…）會自動換成 WSL 的路徑（/mnt/c/…）。
               自訂詞彙（vocabulary）：主程式會把勾選的 hotwords 連同讀音傳進來。
    qwen3      Qwen3-ASR（阿里巴巴 Qwen 團隊，pip install -U qwen-asr）
               可以給「提示」（context）：主程式會把勾選的 hotwords 傳進來，人名比較不會聽錯。
    parakeet   NVIDIA Parakeet TDT-CTC 日文版（pip install -U "nemo_toolkit[asr]"）

跟 align_worker.py 一樣用獨立程序跑（PyTorch 與 faster-whisper 的 cuDNN 版本衝突，說明見 align_worker.py 開頭），
而且兩種模型各自一個程序：它們需要的 transformers／NeMo 版本不同，可以分別裝在不同的虛擬環境
（whisper_app/config.py 的 CROSS_BACKENDS[...]["python"]）。

用法：
    python asr_worker.py --serve <閒置秒數>
        常駐模式（w1_1.py 用這個）：通訊協定跟 align_worker.py 完全一樣——工作一行一個從 stdin 讀進來
        （JSON：{"job": job.json 路徑, "result": result.json 路徑}），開始做印 "START"，做完印 "END <0=成功>"。
        模型載入一次就重複用；每個工作做完先把模型搬到 CPU 釋放顯存。閒置超過指定秒數自己結束；0 = 做完一個就結束。
    python asr_worker.py job.json result.json
        單次模式（手動測試用）。
    job.json    {"backend": "haas"／"qwen3"／"parakeet", "model_name", "device", "sample_rate", "audio_npy",
                 "clips": [[起點秒, 終點秒], ...],
                 "options": {"batch_size", "language", "context", "decoder", "vocabulary": {寫法: [讀音, ...]}}}
    result.json {"texts": [辨識結果（聽不到任何字是 ""）, ...]}，跟 clips 一樣長
stdout 每行一則訊息給主程式："LOG <文字>"、"PROGRESS <已完成> <總數>"、"ERROR <文字>"、"START"、"END <代碼>"
"""

import json
import os
import queue
import re
import subprocess
import sys
import faulthandler
import gc
import threading
import time
import traceback

import numpy as np

MIN_CLIP_SEC = 0.3   # 太短的片段前後補靜音到這個長度（模型對極短的輸入常常什麼都不輸出）
STATUS_EVERY_SEC = 3.0   # 辨識中每隔多久在日誌報一次進度（條數、預計剩下的時間、最新聽到的內容）
LOAD_HEARTBEAT_SEC = float(os.environ.get("ASR_WORKER_HEARTBEAT_SEC") or 30)   # 載入模型時每隔多久報一次「還在載入」


_emit_lock = threading.Lock()


def emit(kind: str, msg) -> None:
    with _emit_lock:  # 載入模型時另一個執行緒也會報進度，一行一行不要交錯
        print(f"{kind} {msg}", flush=True)


def local_path(path: str) -> str:
    """
    在 WSL（Linux）裡收到 Windows 的路徑（C:\\Users\\…）時換成 WSL 看得到的路徑（/mnt/c/Users/…）。
    有 wslpath 就用它（自訂了掛載位置也對），沒有就照 WSL 預設的 /mnt/<磁碟>/。其他路徑原樣回傳。
    """
    path = str(path)
    if os.name == "nt" or not re.match(r"^[A-Za-z]:[\\/]", path):
        return path
    try:
        out = subprocess.run(["wslpath", "-u", path], capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return f"/mnt/{path[0].lower()}/" + path[3:].replace("\\", "/")


def take_job_pipe():
    """
    把「主程式送工作進來的管線」（stdin）留給自己讀，程序自己的 stdin 改指向 NUL。

    為什麼：Windows 上，一個執行緒在等管線的輸入時，別的執行緒對同一個管線做「查詢檔案類型」之類的動作會一直等到
    有輸入為止。載入某些套件（例如 qwen-asr 用到的 nagisa／DyNet、librosa）時，它們的 DLL 自帶的 C 執行環境
    一初始化就會去查 stdin——工作已經送進來了、不會再有下一行，於是整個載入永遠停住，什麼訊息都沒有。
    讀工作改用一個私有的複本（不會被子程序繼承），stdin 換成 NUL 之後，就沒有人會去碰那條正在等的管線。
    """
    reader = open(os.dup(sys.stdin.fileno()), "r", encoding="utf-8", errors="replace")
    try:
        nul = os.open(os.devnull, os.O_RDONLY)
        os.dup2(nul, 0)
        os.close(nul)
        sys.stdin = open(os.devnull, "r")
        if os.name == "nt":
            import ctypes
            import msvcrt
            ctypes.windll.kernel32.SetStdHandle(-10, msvcrt.get_osfhandle(0))   # STD_INPUT_HANDLE
    except Exception:
        pass   # 換不掉也照常工作（只是少了這層保護）
    return reader


def _resolve_device(device: str) -> str:
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class _Backend:
    """一種辨識模型：載入、辨識一批聲音、搬到 CPU 讓出顯存／搬回來。"""

    label = ""
    parkable = True   # 做完一個工作可以把模型搬到 CPU
    broken = False    # 顯存不足一直救不回來：這個工作做完就結束程序，下次重新載入（GPU 狀態可能已經不正常）

    def __init__(self, model_name: str, device: str):
        self.requested = (type(self).__name__, model_name, device)
        self.device = _resolve_device(device)
        if device == "auto" and self.device == "cpu":
            emit("LOG", "偵測不到可用的 NVIDIA GPU，改用 CPU（會慢很多）")
        emit("LOG", f"載入 {self.label} 模型：{model_name}（{self.device}）…（第一次使用會自動下載）")
        self._stage = "匯入套件"
        started = time.time()
        done = threading.Event()

        def heartbeat() -> None:
            # 載入卡住時才看得出卡在哪一步；連這個都不再出現，代表整個程序停住了（不是在慢慢下載）
            while not done.wait(LOAD_HEARTBEAT_SEC):
                emit("LOG", f"還在載入 {self.label}…（已經 {int(time.time() - started)} 秒，目前：{self._stage}）")

        threading.Thread(target=heartbeat, daemon=True).start()
        # 載入超過 LOAD_HEARTBEAT_SEC × 4 秒還沒好：把每個執行緒正在執行哪一行印出來（寫進 whisper_app.log），
        # 真的卡住時才查得到原因。不需要 Python 能繼續執行也印得出來
        faulthandler.dump_traceback_later(LOAD_HEARTBEAT_SEC * 4, repeat=True)
        try:
            self._load(model_name)
        finally:
            faulthandler.cancel_dump_traceback_later()
            done.set()
        self._parked = False
        emit("LOG", f"{self.label} 模型載入完成（{int(time.time() - started)} 秒）")

    def _step(self, stage: str) -> None:
        """載入的下一個步驟：記下來給「還在載入」用，也寫進日誌。"""
        self._stage = stage
        emit("LOG", f"{self.label}：{stage}…")

    def _modules(self) -> list:
        return []

    def park(self) -> None:
        """做完一個工作：模型搬到 CPU，顯存留給 Whisper／Demucs／對齊。"""
        if not self.parkable or not self.device.startswith("cuda"):
            return
        import torch
        for module in self._modules():
            module.to("cpu")
        torch.cuda.empty_cache()
        self._parked = True

    def free_memory(self) -> None:
        """顯存不足之後：把能放掉的暫存都放掉，再試一次。"""
        gc.collect()
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()

    def unpark(self) -> None:
        if self._parked:
            for module in self._modules():
                module.to(self.device)
            self._parked = False
        emit("LOG", f"沿用已載入的 {self.label} 模型")


class Qwen3Backend(_Backend):
    label = "Qwen3-ASR"

    def _load(self, model_name: str) -> None:
        import torch
        self._step("匯入 qwen-asr 套件")
        from qwen_asr import Qwen3ASRModel
        path = model_name
        if not os.path.isdir(model_name):
            try:
                from huggingface_hub import snapshot_download
            except ImportError:
                snapshot_download = None
            if snapshot_download is not None:
                # 先把模型檔準備好（第一次會下載，進度會顯示在視窗上）；已經下載過就只是確認一下
                self._step("下載／確認模型檔")
                path = snapshot_download(model_name)
        self._step("讀取模型並放上 GPU" if self.device.startswith("cuda") else "讀取模型")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = Qwen3ASRModel.from_pretrained(path, dtype=dtype, device_map=self.device,
                                                   max_inference_batch_size=-1, max_new_tokens=512)

    def _modules(self) -> list:
        return [self.model.model]

    def transcribe(self, clips: list, sr: int, opts: dict) -> list[str]:
        results = self.model.transcribe(audio=[(c, sr) for c in clips], context=opts.get("context") or "",
                                        language=opts.get("language") or None)
        return [r.text for r in results]


class ParakeetBackend(_Backend):
    label = "Parakeet"

    def _load(self, model_name: str) -> None:
        import torch
        import nemo.collections.asr as nemo_asr
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name, map_location=torch.device(self.device))
        self.model.eval()
        self._decoder = "tdt"  # 模型本來的解碼器

    def _modules(self) -> list:
        return [self.model]

    def transcribe(self, clips: list, sr: int, opts: dict) -> list[str]:
        decoder = opts.get("decoder") or "tdt"
        if decoder != self._decoder and hasattr(self.model, "change_decoding_strategy"):
            try:  # 混合 TDT-CTC 模型可以切換解碼方式；"tdt" 是它本來的解碼器（在 NeMo 裡叫 "rnnt"）
                self.model.change_decoding_strategy(decoder_type="ctc" if decoder == "ctc" else "rnnt")
            except Exception as e:
                emit("LOG", f"無法切換成 {decoder} 解碼（{e}），用模型預設的")
            self._decoder = decoder
        out = self.model.transcribe(list(clips), batch_size=len(clips), verbose=False)
        if isinstance(out, tuple):  # 舊版 NeMo：(最佳結果, 所有候選)
            out = out[0]
        return [o if isinstance(o, str) else getattr(o, "text", "") for o in out]


class HaasBackend(_Backend):
    """
    Haas-ja-v1.0：Parakeet-TDT 的改良版（預測網路換成 Kimi Delta Attention），只能在 Linux＋NVIDIA GPU 上跑。
    模型不大（約 0.6B，bfloat16 約 1.2 GB 顯存），而且 NeMo 的 CUDA graph 解碼器搬來搬去不保險，所以不搬到 CPU。
    """

    label = "Haas"
    parkable = False
    MAX_CLIP_SEC = 28.0   # 模型訓練時的句子最長 30 秒；更長的片段用 Haas 自己的長音訊切法

    def _load(self, model_name: str) -> None:
        if not self.device.startswith("cuda"):
            raise RuntimeError("Haas 只能用 NVIDIA GPU（CUDA）執行。在 WSL 裡執行 nvidia-smi 確認看得到顯示卡，"
                               "並確認 WSL 裡的 PyTorch 是 CUDA 版")
        import haas_asr
        self.haas = haas_asr
        self.model = haas_asr.load_model(model_name, device=self.device)
        self._vocab_key, self._vocab = None, None

    def _vocabulary(self, words: dict):
        key = json.dumps(words, ensure_ascii=False, sort_keys=True) if words else None
        if key != self._vocab_key:
            self._vocab_key = key
            self._vocab = self.haas.Vocabulary(words) if words else None
            if words:
                emit("LOG", f"Haas 自訂詞彙：{'、'.join(words)}")
        return self._vocab

    def transcribe(self, clips: list, sr: int, opts: dict) -> list[str]:
        vocab = self._vocabulary(opts.get("vocabulary") or {})
        limit = int(self.MAX_CLIP_SEC * sr)
        short = [i for i, c in enumerate(clips) if len(c) <= limit]
        texts = [""] * len(clips)
        if short:
            out = self.haas.transcribe(self.model, [clips[i] for i in short], batch_size=len(short), vocabulary=vocab)
            for i, t in zip(short, out):
                texts[i] = t
        for i, c in enumerate(clips):
            if len(c) > limit:
                texts[i] = self.haas.transcribe_longform(self.model, c, vocabulary=vocab)
        return texts


BACKENDS = {"haas": HaasBackend, "qwen3": Qwen3Backend, "parakeet": ParakeetBackend}


def cut_clips(audio: np.ndarray, sr: int, spans: list) -> list:
    """依 [起點秒, 終點秒] 切出每一段聲音；太短的前後補靜音。"""
    clips = []
    min_len = int(MIN_CLIP_SEC * sr)
    for s, e in spans:
        a = max(0, int(round(s * sr)))
        b = min(len(audio), max(a, int(round(e * sr))))
        clip = np.asarray(audio[a:b], dtype=np.float32)
        if len(clip) < min_len:
            pad = min_len - len(clip)
            clip = np.pad(clip, (pad // 2, pad - pad // 2))
        clips.append(clip)
    return clips


def is_out_of_memory(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


MAX_OOM_IN_A_ROW = 3   # 已經一次只辨識一條了，還連續這麼多條顯存不足，就放棄剩下的


def asr_job(backend: _Backend, job: dict) -> dict:
    """
    辨識每一段聲音，回傳 {"texts": [...]}。
    ・由短到長分批辨識（同一批的長度差不多，補白比較少，省顯存也比較快），結果照原本的順序傳回
    ・顯存不足時放掉暫存、每批減半再試；一次一條還是不夠就略過那一條（結果是 null，那條不參與投票）。
      連續好幾次都不夠就停下來，已經辨識好的照樣傳回，剩下的都是 null（只有一部分字幕能投票，總比全部作廢好）
    """
    sr = int(job.get("sample_rate", 16000))
    # 整個讀進來，不用 mmap：Windows 上檔案開著，主程式之後就刪不掉暫存資料夾
    audio = np.load(local_path(job["audio_npy"]))
    opts = job.get("options") or {}
    clips = cut_clips(audio, sr, job["clips"])
    del audio
    size = max(1, int(opts.get("batch_size") or 8))
    total = len(clips)
    texts: list = [None] * total
    order = sorted(range(total), key=lambda i: len(clips[i]))
    emit("PROGRESS", f"0 {total}")
    emit("LOG", f"開始辨識 {total} 條字幕的聲音…")
    t0 = last_status = time.time()
    pos, oom_in_a_row, latest = 0, 0, ""
    while pos < total:
        idx = order[pos:pos + size]
        try:
            out = backend.transcribe([clips[i] for i in idx], sr, opts)
        except Exception as e:
            if not is_out_of_memory(e):
                raise
            backend.free_memory()
            if size > 1:   # 先減半再試（減半不算失敗）
                size = max(1, size // 2)
                emit("LOG", f"顯存不足，改成一次辨識 {size} 條再試")
                continue
            oom_in_a_row += 1   # 一次一條還是不夠
            if oom_in_a_row >= MAX_OOM_IN_A_ROW:
                backend.broken = True
                emit("LOG", f"顯存一直不夠，停在 {pos}/{total} 條；已經辨識好的照樣拿去投票，剩下的這次不比對")
                break
            emit("LOG", f"第 {idx[0] + 1} 條（{len(clips[idx[0]]) / sr:.1f} 秒）顯存不足，略過這一條")
            pos += 1
            continue
        oom_in_a_row = 0
        if len(out) != len(idx):
            raise RuntimeError(f"辨識結果數量不符（送出 {len(idx)} 段，收到 {len(out)} 段）")
        for i, t in zip(idx, out):
            texts[i] = (t or "").strip()
        latest = texts[idx[-1]]
        pos += len(idx)
        emit("PROGRESS", f"{pos} {total}")
        now = time.time()
        if pos == total or now - last_status >= STATUS_EVERY_SEC:
            last_status = now
            emit("LOG", status_line(pos, total, now - t0, latest))
    return {"texts": texts}


def _fmt_sec(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60} 分 {sec % 60} 秒" if sec >= 60 else f"{sec} 秒"


def status_line(done: int, total: int, elapsed: float, latest: str) -> str:
    """「辨識中 40/120 條（33%），預計還要 1 分 20 秒｜最新：「…」」；做完時改成花了多久。"""
    pct = int(100 * done / max(total, 1))
    if done < total:
        timing = f"，預計還要 {_fmt_sec(elapsed / max(done, 1) * (total - done))}"
        head = f"辨識中 {done}/{total} 條（{pct}%）"
    else:
        timing = f"，花了 {_fmt_sec(elapsed)}"
        head = f"辨識完成 {done}/{total} 條"
    latest = latest.replace("\n", " ")
    shown = (latest[:30] + "…") if len(latest) > 30 else latest
    return head + timing + (f"｜最新：「{shown}」" if shown else "")


def _make_backend(job: dict) -> _Backend:
    name = job.get("backend")
    if name not in BACKENDS:
        raise ValueError(f"不認得的模型種類：{name!r}（可用的：{', '.join(BACKENDS)}）")
    return BACKENDS[name](job["model_name"], job.get("device", "auto"))


def run_once(job_path: str, result_path: str) -> None:
    with open(local_path(job_path), encoding="utf-8") as f:
        job = json.load(f)
    result = asr_job(_make_backend(job), job)
    with open(local_path(result_path), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


_INSTALL_HINT = {
    "qwen_asr": 'pip install -U qwen-asr',
    "nemo": 'pip install -U "nemo_toolkit[asr]"',
    "haas_asr": "照 README.md「交叉比對的安裝」在 WSL 裡 git clone Haas-ASR 並執行 uv sync",
    "fla": "照 README.md「交叉比對的安裝」在 WSL 裡 git clone Haas-ASR 並執行 uv sync",
}


def _missing_package_message(e: ImportError) -> str:
    missing = (getattr(e, "name", None) or "").split(".")[0] or "qwen-asr / nemo_toolkit / haas_asr"
    hint = _INSTALL_HINT.get(missing, f"pip install -U {missing}")
    return f"缺少套件 {missing}（目前的 Python：{sys.executable}；安裝方式：{hint}）"


def serve(idle_sec: float) -> None:
    """常駐模式：從 stdin 一行一個工作，模型只載入一次；idle_sec <= 0 表示做完一個就結束。"""
    lines: queue.Queue = queue.Queue()
    busy = threading.Event()

    jobs_in = take_job_pipe()

    def read_stdin() -> None:
        for line in jobs_in:
            lines.put(line)
        # stdin 被關掉了：主程式不需要我了（取消、關閉視窗）。正在做的工作也不用做完：
        # 在 WSL 裡跑時，主程式停掉的是 wsl.exe，Linux 這邊的程序要靠這裡自己結束，不然會一直佔著 GPU
        if busy.is_set():
            os._exit(3)
        lines.put(None)

    threading.Thread(target=read_stdin, daemon=True).start()
    backend = None
    while True:
        try:
            line = lines.get(timeout=idle_sec) if idle_sec > 0 else lines.get()
        except queue.Empty:
            if backend is not None:
                emit("LOG", f"閒置超過 {idle_sec:g} 秒，{backend.label} 程序結束（下次會重新載入模型）")
            return
        if line is None:
            return
        if not line.strip():
            continue
        request = json.loads(line)
        busy.set()
        emit("START", "")
        try:
            with open(local_path(request["job"]), encoding="utf-8") as f:
                job = json.load(f)
            cls = BACKENDS.get(job.get("backend"))
            key = (cls.__name__ if cls else None, job["model_name"], job.get("device", "auto"))
            if backend is not None and backend.requested == key:
                backend.unpark()
            else:
                backend = None  # 先放掉舊的再載入新的
                backend = _make_backend(job)
            result = asr_job(backend, job)
            with open(local_path(request["result"]), "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False)
            backend.park()
        except ImportError as e:
            traceback.print_exc()
            sys.stdout.flush()
            emit("ERROR", _missing_package_message(e))
            emit("END", 2)
            sys.exit(2)
        except Exception as e:
            traceback.print_exc()
            sys.stdout.flush()
            emit("ERROR", f"{type(e).__name__}: {e}")
            emit("END", 1)
            sys.exit(1)  # 出錯之後模型狀態不可信（例如顯存不足），結束讓主程式下次重開
        busy.clear()
        if backend is not None and backend.broken:
            emit("LOG", f"{backend.label} 的 GPU 狀態可能不正常，程序先結束（下次會重新載入）")
            emit("END", 0)
            return
        emit("END", 0)
        if idle_sec <= 0:
            return


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--serve":
        serve(float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
    else:
        run_once(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        emit("ERROR", _missing_package_message(e))
        sys.exit(2)
    except Exception as e:
        traceback.print_exc()
        sys.stdout.flush()
        emit("ERROR", f"{type(e).__name__}: {e}")
        sys.exit(1)
