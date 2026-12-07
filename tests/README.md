# 自動測試

不需要 GPU、不需要下載模型，也不需要真的裝 faster-whisper / torch / Demucs：這些都用 `stubs/`、`ml_stubs/`、`fakes/`
裡的假替身取代。

## 怎麼跑

```
pip install pytest numpy
python -m pytest tests
```

- 介面測試（`test_gui.py`）需要 tkinter 和顯示器，沒有的話會自動跳過。
  Linux 沒有螢幕時：`xvfb-run -a python -m pytest tests`。
- 想連斷詞（janome）的測試一起跑：`pip install janome`。沒裝的話「有 janome」那一組會跳過。
- 測試會在暫存資料夾裡工作，不會動到專案、也不會建立你設定的 `D:\桌面\whisper\…` 資料夾。

## 各檔案測什麼

| 檔案 | 內容 |
|---|---|
| `test_srt_io.py` | SRT 時間格式、各種編碼、多行字幕、開頭空白字幕；寫檔的原子寫入（出錯不弄壞原檔、不留暫存檔）與舊檔備份（內容不同才備份、同一秒的備份不互相覆蓋、可關閉） |
| `test_stage_timer.py` | 各階段耗時的記錄（用可撥快的假時鐘）與報表格式 |
| `test_splitter.py` | 字幕拆分：句尾標點、停頓、長度上限、右括號、不切在詞中間（有／沒有 janome） |
| `test_timing.py` | 對齊後的時間微調（不推遲下一條）、套用對齊結果、檢查報告、字幕時間軸整個差整數小時的偵測（剪輯軟體匯出的字幕） |
| `test_dropped.py`, `test_settings_store.py` | 拖進來的東西整理、設定檔讀寫 |
| `test_jobs.py` | 取消與子程序管理；可中斷的等待（Whisper 在主程式裡跑、殺不掉，按取消要「不等它」） |
| `test_separation.py` | Demucs：呼叫方式、進度、快取（含殘檔）、取消、找 Demucs 的順序（用 `fakes/demucs`） |
| `test_transcribe.py` | GPU 偵測與 CPU 備援、Whisper 模型載入、幻覺片語過濾 |
| `test_pipeline.py` | 完整流程、進度條分配、輸出檔名、重跑時舊輸出的備份、各階段耗時報表、取消（Whisper 卡在載入模型／解碼音訊／解碼視窗，都要馬上停） |
| `test_align_worker.py` | `align_worker.py`：結果不變（`golden/`）、frame 時間換算、常駐模式、顯存搬移、萬用字元、CTC |
| `test_align_refine.py` | 用聲音能量微調邊界 + 交叉驗證：用合成音訊（真正的起訖已知）驗證邊界貼回去、背景太吵／連續語音時不亂動、不越過鄰居、聽不到聲音的詞會被點名 |
| `test_accuracy_e2e.py` | 端到端：合成音訊 → 真的 worker 子程序（假模型照劇本放帶偏差的 CTC 尖峰）→ SRT → 跟標準答案比誤差，比較「只用 CTC」與「聲音微調」 |
| `test_evaluate.py` | 評估工具 `python -m whisper_app.evaluate`：配對、誤差統計、K 折交叉驗證、建議設定值、命令列 |
| `test_crosscheck.py` | 多模型交叉比對的投票規則：兩個模型一致才改、開頭結尾不增刪、語助詞／同音異字／漢字與假名／hotwords 不改、差太多只列出來；修改套用到詞（時間不變）；日誌與「其他模型都聽不到」的處理 |
| `test_haas.py` | 交叉比對裡的 Haas：真的 `asr_worker.py` 配假的 `haas_asr`（自訂詞彙與讀音、不搬到 CPU、沒有 GPU／沒裝時不影響 Qwen3-ASR、超過 28 秒用長音訊模式）；Windows 上經由 WSL 啟動的指令與路徑換算；取消時 WSL 裡的程序自己結束；投票保留大寫 |
| `test_cross_asr.py` | 交叉比對的模型呼叫：真的 `asr_worker.py` 子程序配假的 `qwen_asr`／`nemo`（`ml_stubs/`，照劇本回答），程序重用、顯存搬移、提示詞、某個模型沒裝時不影響其他的；`process_file` 裡的修正、檔名、進度與失敗時照常輸出 |
| `test_aligner.py` | 主程式這一側的對齊程序管理（重用、逾時、取消、出錯、重試） |
| `test_runtime.py` | log 輪替（含開檔失敗的半成品被回收時不出錯）、輸出資料夾與備用位置（以及 `.gitignore` 有擋住備用資料夾）、啟動失敗的訊息框 |
| `test_gui.py` | 設定記憶、Hotwords 預設、日誌視窗、取消／佇列／拖放（取消按鈕在頂部橫幅、視窗縮到最小仍看得到）、錯誤回報、關閉視窗、DPI |
| `test_startup.py` | 入口 `w1_1.py` 的啟動保護（缺套件資料夾、缺必要套件、正常載入、重複開啟會安靜地結束） |
| `test_vbs.py`（`vbs_lint.py`） | `字幕產生器.vbs` 的靜態檢查：純 ASCII／CRLF、區塊配對、`Option Explicit` 下的變數宣告，以及它試跑 Python 用的結束碼約定。Linux 上沒辦法真的執行 .vbs，所以只能檢查到這裡 |

## 黃金檔 `golden/`

`align_seed*_result.json` 與 `_stdout.txt` 是 `align_worker.py` 對同一個假模型工作的輸出（沒開聲音微調，
也就是純 CTC 的部分）。輸出必須跟它一致（數字容許極小的浮點誤差）。**只有在你是故意改變對齊演算法時**才重新產生這兩份檔案。

`golden/legacy/` 是「修正 frame 時間換算」之前的輸出（每格時間用「視窗秒數 / frame 數」估，越靠視窗尾端越晚，
最多晚一格）。`test_only_difference_from_the_old_frame_time_estimate_is_a_small_shift` 用它確認：
換成精確的 0.02 秒之後，哪些句子對得上、用哪一輪、信心都完全沒變，只有時間最多早 10 毫秒。

## 假模型的劇本模式

`ml_stubs/transformers.py` 平常輸出「由音訊內容決定的固定亂數」。設定環境變數 `FAKE_SCRIPT=劇本.json` 時，
改成照劇本在指定的時間放 CTC 的尖峰（`{"audio": 音訊.npy, "spikes": [[秒, "字"], ...]}`），
所以測試可以精確控制「CTC 偏了多少」，再驗證後面的處理把它修回來（`test_accuracy_e2e.py`）。

**這些測試證明的是程式的邏輯與串接正確；真實音訊、真實模型上準確度到底多少，
沒辦法在這裡驗證，要用 `python -m whisper_app.evaluate` 拿自己的影片量。**

## 環境變數（只給測試用）

- `WHISPER_APP_NO_DIALOG=1`：啟動失敗時不跳出訊息框（否則自動測試會卡在訊息框）。
