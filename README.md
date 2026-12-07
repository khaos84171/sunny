# QuizKnock 專用字幕產生器

把影片或音訊拖進視窗，自動產生日文 `.srt` 字幕。Windows 桌面程式（Tkinter 介面），轉錄用 Whisper large-v3，
並提供人聲分離、多模型交叉比對修字、時間戳強制對齊、自動拆分字幕等功能。

## 功能一覽

### 處理流程

```
(人聲分離) → Whisper 轉錄 → (交叉比對修字) → (強制對齊) → (自動拆分／合併) → 延長結尾 → (開頭空白字幕) → 輸出 SRT
```

括號內的步驟是視窗上的勾選項。

| 功能 | 說明 |
|---|---|
| Whisper 轉錄 | 固定使用 faster-whisper large-v3，語言為日文，開 VAD。沒有 NVIDIA GPU 時自動改用 CPU（int8，會慢很多）。 |
| 幻覺過濾 | 靜音或背景音樂上 Whisper 編出來的固定片語（例如「ご視聴ありがとうございました」）會被略過，每一筆都寫在日誌。只有在無語音機率高或信心低時才過濾，真的有人說這句話時不會誤刪。 |
| Hotwords | 依實際出場人物勾選人名與關鍵字當作提示（塞太多反而干擾辨識）。用「、」串接並加「。」，讓 Whisper 比較願意輸出日文標點。 |
| 人聲分離 | 用 Demucs（htdemucs）在獨立程序裡跑，不跳黑色視窗，進度顯示在進度條。結果快取在暫存資料夾，同一個檔案（大小與修改時間沒變）再處理時直接重用；中斷留下的殘檔不會被當成已完成。 |
| 交叉比對 | 每條字幕的聲音再交給 Qwen3-ASR 與 NVIDIA Parakeet 各聽一次，三方逐段投票：另外兩個模型寫法一致、且跟 Whisper 不同時，改成它們的寫法（2 票勝 1 票）。標點、語助詞、讀音相同的不同寫法、勾選的 hotwords、字幕開頭結尾多一個字少一個字都不改。兩個模型都聽不到任何字的字幕列為可能是幻覺。只有一個模型可用時只列出差異、不修正。輸出檔名多 `_cross`。 |
| 時間戳對齊 | 用日文 wav2vec2 做 CTC 強制對齊，把每條字幕的起訖校正到實際開口／收尾的位置。分兩輪：第一輪在 Whisper 時間附近窄範圍找，只有看起來失敗的句子才在第二輪擴大範圍重找。不在字表的字（罕見漢字、英文、數字）用萬用字元佔位，平假名與片假名互相替代。信心低或位移大的字幕列在日誌，建議人工檢查。 |
| 聲音能量微調 | 對齊後再用聲音能量（獨立於文字與模型）找「靜音→有聲」「有聲→靜音」的位置，把詞的起訖貼過去；同時當作交叉驗證，處理完在日誌統計一致率。背景太吵或連續語音時維持 CTC 的時間，不亂動。 |
| 自動拆分 | 把塞了好幾句的字幕依「句尾標點 → 詞間停頓 → 長度上限」拆開。有裝 janome 時用日文斷詞判斷，不會把「熊本」切成「熊／本」；不會切出只有助詞的碎片，右括號與引號跟著前一條。有對齊時用 wav2vec2 的詞時間判斷停頓，沒對齊時用 Whisper 的詞時間。 |
| 相鄰字幕合併 | Whisper 把一句話分成兩段、交界剛好在句子中間時，拆完後把跨片段的交界接回去（後一條以「けど」等接續詞或長音開頭、前一條停在助詞上等）。 |
| 結尾延長 | 前一條字幕離下一條開頭不到 2 秒時，結尾延長到下一條開頭，中間不出現空白畫面。 |
| 開頭空白字幕 | 在 00:00:00,000 到第一句之間插一條空白字幕（內容為零寬空格），有些剪輯軟體匯入 SRT 時會把第一條字幕放在播放頭位置，有這條墊著就能對軸。 |
| 只對齊模式 | 手動改過字幕文字之後，把 `.srt` 和對應影片一起拖進來，只重新校正時間，不跑 Whisper、不做人聲分離。偵測到字幕整個差了整數小時（剪輯軟體匯出的時間軸常從 01:00:00 開始）時，會先扣掉再對齊，輸出維持原本的時間軸。輸出為原檔名加 `_align`，不覆蓋原字幕。 |
| 各階段耗時 | 每個檔案處理完，日誌會列出人聲分離、載入模型、解碼音訊、Whisper 轉錄、交叉比對、對齊、拆分、寫檔各花了幾秒、佔幾 %，以及處理時間是音訊長度的幾倍（沒執行到的階段不會出現）。同一份報表也會寫進 `whisper_app.log`，想知道哪一步最慢、值不值得優化，看這個。 |
| 輸出不會默默覆蓋 | 輸出的 `.srt` 先寫到暫存檔、寫完才換成正式檔名，中途出錯不會留下半個檔案。同名檔案已經存在而且內容不一樣時（例如你手動改過上一份，又重跑同一支影片），舊的會先備份成 `檔名.srt.<舊檔最後修改時間>.bak`，並在日誌提醒；內容一樣就不備份。可用 `BACKUP_EXISTING_OUTPUT` 關閉。 |

### 介面

- **拖放**：可一次拖多個檔案，自動排隊依序處理；也可以拖資料夾，會把裡面（含子資料夾）的影片／音訊依檔名加入佇列，其他檔案略過並在日誌說明。一次加入超過 30 個檔案會先詢問。
- **取消處理**：按鈕在最上方橫幅（視窗再小都看得到），按下後畫面馬上回應。會停掉目前的檔案（連同背景的 Demucs／對齊程序）並清掉排隊中的。
- **設定記憶**：視窗上的勾選狀態與 hotwords 記在 `whisper_settings.json`，下次開啟沿用。人名預設不勾、通用詞預設勾。
- **日誌視窗**：最多留 3000 行，往上捲動看舊訊息時不會被新訊息拉回底部。注意視窗上的日誌**不會**寫進 `whisper_app.log`（log 檔只收錯誤堆疊、背景程序的輸出和耗時報表），想留存請在關閉視窗前自己複製。
- 處理中關閉視窗會先詢問；螢幕縮放大於 100% 時不會模糊；視窗大小會依螢幕調整。

### 輸出檔名

輸出的 `.srt` 以原始檔名為基礎，用後綴標示處理方式，不同版本不會互相覆蓋：

```
原檔名_large-v3_{sep|nosep}[_cross][_align|_align_ctc][_nosplit].srt
```

| 後綴 | 意思 |
|---|---|
| `sep` / `nosep` | 有／沒有先做人聲分離 |
| `_cross` | 有交叉比對並實際修正過 |
| `_align` | 有時間戳對齊（含聲音能量微調） |
| `_align_ctc` | 有對齊，但 `ALIGN_REFINE = False`（只用 CTC 結果） |
| `_nosplit` | 沒有勾自動拆分 |

只對齊模式的輸出是 `原檔名_align.srt`（`ALIGN_REFINE = False` 時為 `_align_ctc`）。

## 安裝

需要 Python 3.9 以上。請用**同一個 Python** 安裝以下套件：

```
pip install tkinterdnd2 faster-whisper transformers torch numpy demucs janome
```

| 套件 | 用途 | 沒裝的話 |
|---|---|---|
| `tkinterdnd2`、`faster-whisper` | 拖放視窗、Whisper 轉錄 | 無法啟動 |
| `transformers`、`torch`、`numpy` | 時間戳對齊 | 會自動略過對齊 |
| `demucs` | 人聲分離 | 勾選人聲分離時會報錯並提示安裝 |
| `janome` | 日文斷詞，讓拆分只在詞與詞之間切 | 改用比較粗略的判斷規則 |
| `qwen-asr` | 交叉比對（Qwen3-ASR，模型約 4.7 GB） | 可只用另一個模型，但只做比對不修正 |
| `nemo_toolkit[asr]` | 交叉比對（Parakeet，模型約 2.5 GB；NeMo 在 Windows 上比較難裝） | 同上 |

- 對齊模型（約 1.2 GB）與交叉比對模型第一次使用時會自動從 Hugging Face 下載。
- 交叉比對的兩個模型套件版本可能互相衝突，可以裝在不同的虛擬環境，並在 `whisper_app/config.py` 的 `CROSS_BACKENDS` 為各自指定 `python.exe`。
- 建議使用 NVIDIA GPU；沒有的話所有模型都會改用 CPU，速度慢很多。

## 使用方式

1. 雙擊 **`字幕產生器.vbs`** 開啟（不會跳出黑色 cmd 視窗）。也可以在命令列執行 `python w1_1.py`。
2. 在左側選好設定與這次影片會出現的 hotwords。
3. 把影片或音訊拖到下方的拖放區，會自動開始處理；輸出的 `.srt` 存在輸出資料夾。
4. 只想重新對齊現有字幕：把 `.srt` 和對應影片一起拖進來（只拖 `.srt` 會跳出視窗讓你選影片）。

`.vbs` 會自己找電腦上能用的 Python（3.9 以上）：先看 PATH，再看 `py` launcher 和登錄檔（沒勾「Add to PATH」也找得到），Microsoft Store 的空殼捷徑排最後，每個候選都會先試跑。想指定某個 Python 或虛擬環境，改 `.vbs` 開頭的 `PYTHONW_PATH`。

程式異常結束時 `.vbs` 會跳出訊息，提示去看 `whisper_app.log`。同時只能開一個視窗（要允許多開，把 `config.py` 的 `ALLOW_MULTIPLE_INSTANCES` 改成 `True`）。

## 設定

所有可調整的設定都在 **`whisper_app/config.py`**，每一項旁邊都有說明，改完存檔、重新開啟程式就生效：

- 輸出資料夾 `OUTPUT_DIR`、人聲分離暫存資料夾 `SEPARATION_WORK_DIR`（預設在 `D:\桌面\whisper\` 底下；建立不起來時會依序改用腳本旁邊的 `text`／`separated`、使用者家目錄下的 `whisper_subtitles`，實際用到哪裡寫在日誌第一行）；這兩個備用資料夾已列在 `.gitignore`，不會被誤提交
- 輸出檔名已存在時是否先備份舊的 `BACKUP_EXISTING_OUTPUT`（備份不會自動刪除，需要時自己清）
- 認得的影片／音訊副檔名 `MEDIA_EXTENSIONS`
- Whisper 的裝置、精度與轉錄參數、幻覺片語清單 `HALLUCINATION_PHRASES`
- hotwords 候選清單 `HOTWORD_NAME_CANDIDATES`、`HOTWORD_COMMON_CANDIDATES`
- 對齊與聲音微調的各種門檻（`ALIGN_*`）
- 交叉比對使用的模型與投票規則（`CROSS_*`）
- 字幕拆分與合併的門檻（`SPLIT_*`、`MERGE_*`），例如停頓 0.5 秒、最多 28 字、最長 7 秒
- 結尾延長 `EXTEND_END_TO_NEXT_SEC`、開頭空白字幕的內容

視窗上的勾選狀態不在 `config.py`，會自動存在 `whisper_settings.json`。

## 專案結構

```
w1_1.py                入口（雙擊 .vbs 或 python w1_1.py 都從這裡開始）
字幕產生器.vbs          雙擊啟動器
align_worker.py        時間戳對齊的獨立程序（常駐，模型只載入一次）
asr_worker.py          交叉比對用的 Qwen3-ASR／Parakeet 獨立程序
whisper_app/           程式本體
  config.py              所有可調整的設定
  gui.py                 介面（拖放、佇列、取消、日誌）
  pipeline.py            單一檔案的完整流程；只對齊現有 SRT
  transcribe.py          Whisper 載入、hotwords、幻覺過濾
  separation.py          Demucs 人聲分離與快取
  cross_asr.py           呼叫 asr_worker.py 取得其他模型的辨識結果
  crosscheck.py          多模型投票修字
  aligner.py             呼叫 align_worker.py、處理整數小時偏移
  timing.py              套用對齊結果、檢查報告、時間微調
  splitter.py            字幕拆分與相鄰字幕合併
  srt_io.py              SRT 讀寫（自動判斷編碼）、開頭空白字幕、原子寫入與舊檔備份
  stage_timer.py         各階段耗時的記錄與報表
  jobs.py                取消與子程序管理
  workers.py             常駐背景程序的通訊
  runtime.py             log 輪替、單一實例鎖、資料夾備援、啟動錯誤訊息框
  evaluate.py            對齊準確度評估工具
  devices.py、dropped.py、settings_store.py、models.py   小工具
tests/                 自動測試（開發用，說明見 tests/README.md）
```

PyTorch 和 faster-whisper 各自帶一份小版本不同的 cuDNN 9，放在同一個程序會出現
`Could not load symbol cudnnGetLibConfig. Error code 127`，所以對齊、人聲分離與交叉比對都用獨立程序跑，主程式完全不 import torch。

## 疑難排解

- **看不到錯誤訊息**：用雙擊啟動時沒有終端機，所有錯誤都寫進腳本資料夾的 `whisper_app.log`（超過 2 MB 會換檔，只留最近 3 份舊的；資料夾不能寫入時改放系統暫存資料夾）。啟動失敗也會跳出訊息框。
- **缺套件**：訊息框會顯示目前使用的 Python 路徑與該用哪個 Python 安裝。電腦上有好幾個 Python 時，請用同一個。
- **`Library cublas64_12.dll is not found or cannot be loaded`（或找不到 `cudnn_ops64_9.dll`）**：GPU 版 Whisper 需要 CUDA 12 的 cuBLAS 與 cuDNN 9，用「日誌第一行顯示的那個 Python」安裝 `python -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"`，重新開啟程式就會自動找到。在那之前程式會自動改用 CPU 轉錄（慢很多），不會整個失敗。電腦上有好幾個 Python 時，可以在 `.vbs` 開頭的 `PYTHONW_PATH` 指定要用哪一個。
- **Demucs 失敗並提到 CPU 版 PyTorch**：把 `SEPARATION_DEVICE` 改成 `"cpu"`，或安裝 CUDA 版 PyTorch。
- **字幕時間跟影片對不起來**：確認選的是同一部影片。字幕若是剪輯軟體匯出且時間軸起點不是整數小時（例如從 00:59:50 開始），需要先平移到從 0 開始再對齊。
- **手動改過的字幕被重跑的結果取代了**：看輸出資料夾裡 `檔名.srt.<時間>.bak`，那是被取代之前的版本，把 `.bak` 拿掉就能還原。
- **輸出資料夾裡多了很多 `.bak`**：這是重跑時留下的舊版備份，不會自動刪除，不需要的自己刪；不想要備份就把 `BACKUP_EXISTING_OUTPUT` 改成 `False`。

## 量對齊準確度

拿人工校正過的 SRT 當標準答案，量程式輸出的字幕起點、終點差多少秒：

```
python -m whisper_app.evaluate 人工校正.srt 程式輸出.srt
python -m whisper_app.evaluate 人工校正.srt 微調版.srt CTC版.srt     # 同一份標準答案比較多個版本
```

選項：`--folds`（交叉驗證折數，預設 5）、`--tolerance`（準確率用的容許誤差，秒）、`--show`（列出最不準的幾條）、`--json`（存成 JSON）。
報告包含平均／中位數／90%／最大誤差、各容許誤差內的比例、系統性偏差，以及 K 折交叉驗證後的建議（可據以調整 `ALIGN_START_LEAD_SEC`、`ALIGN_END_HOLD_SEC`）。

## 測試

不需要 GPU、不需要下載模型，也不需要真的裝 faster-whisper／torch／Demucs（都用假替身取代）：

```
pip install pytest numpy
python -m pytest tests
```

介面測試需要 tkinter 和顯示器，沒有的話會自動跳過（Linux 沒有螢幕時用 `xvfb-run -a python -m pytest tests`）。
各測試檔的內容與黃金檔的用法見 [tests/README.md](tests/README.md)。
