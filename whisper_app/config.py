"""
所有「可以調整的設定」都在這個檔案。改完存檔，重新開啟程式就生效。
（設定的說明寫在每一項旁邊；視窗上的勾選狀態不在這裡，會自動記在 whisper_settings.json。）
"""

from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent   # 放 w1_1.py 的那個資料夾

# log 檔超過這個大小就換檔（whisper_app.log → .log.1 → .log.2 …），只留最近幾份，不會無限長大
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUPS = 3
ALLOW_MULTIPLE_INSTANCES = False   # False = 同時只能開一個視窗（兩個會同時寫同一個 log 與設定檔、各載入一份模型搶顯存）
SEPARATION_DEVICE = "auto"        # "auto" = 有 NVIDIA GPU 就用，沒有就用 CPU（也可寫死 "cuda"／"cpu"）
                                   # 用 GPU 時是與 Whisper 共用，注意顯存是否足夠
SEPARATION_MODEL = "htdemucs"     # htdemucs_ft 是 4 個模型的組合，記憶體需求約 4 倍，容易爆記憶體
                                   # 若記憶體充足想換回更高品質版本，可改成 "htdemucs_ft"
SEPARATION_SEGMENT = 7            # htdemucs 是 Transformer 架構，硬性上限 7.8 秒，不能設更大
                                   # 只能往下調（例如 5）來進一步省記憶體；設 None 則不加此參數
SEPARATION_PROGRESS_SHARE = 0.25  # 有勾人聲分離時，分離佔進度條的前多少比例（轉錄、對齊縮進剩下的部分）

# 偏好的資料夾。建立不起來（例如這台電腦沒有 D 槽）會自動改用腳本旁邊的 text／separated，
# 實際用到的位置會寫進視窗開啟後日誌的第一行。
OUTPUT_DIR = r"D:\桌面\whisper\text"
SEPARATION_WORK_DIR = r"D:\桌面\whisper\separated"

# 輸出的 .srt 已經存在、而且內容不一樣時（同一個檔案用相同設定重跑，或你手動改過上一份），先把舊的備份成
# 「檔名.srt.<舊檔最後修改時間>.bak」再寫新的，不會默默蓋掉你修過的字幕；內容完全一樣就不備份。
# 備份不會自動刪除，不需要時自己清掉；想直接覆蓋就改成 False。
BACKUP_EXISTING_OUTPUT = True

# 拖放進來的影片／音訊只接受這些副檔名（拖資料夾進來時，只會挑出裡面符合的）；沒列到的格式可自己加進來
MEDIA_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".ts", ".mts", ".m2ts", ".flv", ".wmv", ".m4v",
    ".mpg", ".mpeg", ".3gp", ".ogv",
    ".m4a", ".mp3", ".wav", ".flac", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".aif",
}
MANY_FILES_CONFIRM = 30   # 一次要加入超過這麼多個檔案（例如不小心拖了整個資料夾）時，先問一下
DEBUG_LOG = False         # True = faster_whisper 的詳細除錯訊息（每個語音片段、每次解碼）也寫進 log 檔；檔案會長得很快
LOG_MAX_LINES = 3000      # 視窗右側「進度與日誌」最多留幾行，超過就從最舊的開始刪（完整內容還在 log 檔裡）
SETTINGS_FILE = BASE_DIR / "whisper_settings.json"   # 記住視窗上的勾選狀態與 Hotwords

# === Whisper 設定（固定使用 large-v3）===
WHISPER_MODEL = "large-v3"
WHISPER_DEVICE = "auto"            # "auto" = 有 NVIDIA GPU 就用，沒有就改用 CPU（也可寫死 "cuda"／"cpu"）
WHISPER_COMPUTE_TYPE = "float16"   # 用 GPU 時的計算精度
WHISPER_CPU_COMPUTE_TYPE = "int8"  # 用 CPU 時的計算精度（CPU 不支援 float16）；large-v3 跑在 CPU 上會慢很多

# === 顯存不多的顯示卡（例如 4 GB 的筆電 RTX 3050）===
# Whisper large-v3 本身就要約 3 GB 顯存，原本會一直留在 GPU 上；顯存小的時候，交叉比對、對齊、人聲分離會擠不進去。
# 省顯存模式會：
#   1. Whisper 轉錄完先把模型搬到記憶體（RAM），讓出顯存給後面的步驟；下一個檔案轉錄前再搬回 GPU（只要幾秒，不用重新讀檔）
#   2. 交叉比對的模型用完就讓出顯存：Qwen3-ASR／Parakeet 把模型搬到記憶體等下一個檔案（只要幾秒就搬回來）；
#      Haas 不能這樣搬，用完就結束程序（下一個檔案要重新載入）
#   3. Qwen3-ASR 改用 CROSS_BACKENDS["qwen3"]["low_vram_model"]（0.6B，約 1.2 GB；1.7B 的模型本身就要 3.4 GB）
LOW_VRAM_MODE = "auto"   # "auto" = 顯示卡顯存不超過 LOW_VRAM_GB 就開啟；True／False = 強制開／關
LOW_VRAM_GB = 6

# 轉錄參數集中放這裡，要微調不用去翻 process_file
TRANSCRIBE_OPTIONS = dict(
    language="ja",
    beam_size=5,
    best_of=5,
    vad_filter=True,
    vad_parameters=dict(
        threshold=0.2,
        min_silence_duration_ms=400,
        speech_pad_ms=300,
    ),
    # large-v3 開著這個很容易把前面的幻覺或重複一路帶下去，關掉比較穩
    condition_on_previous_text=False,
    temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    compression_ratio_threshold=2.4,   # 同一句一直重複（壓縮率太高）就換溫度重跑
    log_prob_threshold=-1.5,
    no_speech_threshold=0.8,
    # 只有在有詞時間時（勾了「自動拆分」）才會生效：偵測到可能是幻覺時，跳過超過這麼多秒的靜音再繼續。
    # 不需要就設成 None
    hallucination_silence_threshold=2.0,
)

# Whisper 在靜音或背景音樂上常常編出固定的片語（例如影片結尾的「ご視聴ありがとうございました」）。
# 整條字幕「只有」下面這些片語之一，而且 Whisper 自己也覺得那裡不像有人說話（無語音機率高，或平均信心低）
# 才會略過；真的有人說這句話時無語音機率會很低，不會被誤刪。被略過的每一筆都會寫在日誌。
FILTER_HALLUCINATIONS = True
HALLUCINATION_MIN_NO_SPEECH_PROB = 0.4   # 無語音機率達到這個值…
HALLUCINATION_MAX_AVG_LOGPROB = -1.0     # …或平均 log 機率低於這個值，才當成幻覺
HALLUCINATION_PHRASES = [
    "ご視聴ありがとうございました", "ご視聴ありがとうございます", "最後までご視聴いただきありがとうございました",
    "ご覧いただきありがとうございました", "チャンネル登録お願いします", "チャンネル登録をお願いします",
    "チャンネル登録よろしくお願いします", "高評価お願いします",
]

# large-v3 的日文輸出常常完全沒有標點，會讓「依句尾標點拆分」派不上用場。
# hotwords 會被放進每一個 30 秒視窗的提示裡，Whisper 會模仿提示的書寫風格，
# 所以把 hotwords 用「、」串起來、最後加「。」，讓它比較願意輸出日文標點。
# 如果發現反而變差（例如字幕出現奇怪的「、」），改成 False 就會回到原本的「, 」串法。
HOTWORDS_JA_PUNCTUATION = True

# hotwords 候選清單（用於前端勾選）：每部影片出現的人不同，hotwords 塞太多
# 反而會干擾 Whisper 辨識，所以改成每次依實際出場人物勾選要用哪些詞。
# 分成「人名」跟「通用詞」兩組只是方便介面分區顯示，程式邏輯上一視同仁。
HOTWORD_NAME_CANDIDATES = [
    "伊沢", "福良", "河村", "niceguy須貝", "須貝",
    "山本", "鶴崎", "東モン", "モン", "モンちゃん",
    "東ゴン", "ゴン", "ゴンちゃん", "こうちゃん", "乾", "川上",
]
HOTWORD_COMMON_CANDIDATES = [
    "クイズ", "クイズノック", "クイズ王", "東大", "誤答", "正解", "押し", "早押し", "ボタン", "GameKnack", "学ぼう",
]

# hotwords 的讀音（交叉比對的 Haas 用：它是看讀音加強辨識的，漢字的人名沒給讀音效果有限）。
# 新增漢字的候選詞時，記得在這裡補上讀音（平假名或片假名，可以有好幾個）；只有假名的詞不用填。
HOTWORD_READINGS = {
    "伊沢": ["いざわ"], "福良": ["ふくら"], "河村": ["かわむら"], "須貝": ["すがい"], "niceguy須貝": ["ないすがいすがい"],
    "山本": ["やまもと"], "鶴崎": ["つるさき"], "東モン": ["あずまもん"], "東ゴン": ["あずまごん"], "乾": ["いぬい"],
    "川上": ["かわかみ"], "東大": ["とうだい"], "誤答": ["ごとう"], "正解": ["せいかい"], "早押し": ["はやおし"],
    "押し": ["おし"], "クイズ王": ["くいずおう"], "GameKnack": ["げーむなっく"], "学ぼう": ["まなぼう"],
}

# === 時間戳對齊（wav2vec2 CTC 強制對齊）設定 ===
# Whisper 的片段時間常常會早開始／晚結束，或整句偏移 0.5～1 秒。
# 這裡用日文 wav2vec2 聲學模型，把 Whisper 已經辨識出的文字「對」回音訊上，
# 取第一個字與最後一個字實際發音的位置當作字幕起訖點（與 WhisperX 同樣的做法）。
ALIGN_MODEL_NAME = "jonatasgrosman/wav2vec2-large-xlsr-53-japanese"
ALIGN_DEVICE = "auto"        # "auto" = 有 NVIDIA GPU 就用，沒有就用 CPU（也可寫死 "cuda"／"cpu"）
ALIGN_KEEP_ALIVE_SEC = 120   # 對齊完後對齊程序留著等下一個檔案幾秒（省掉重新載入模型）；0 = 每個檔案都重新載入

# 對齊分兩輪：第一輪每句只在 Whisper 時間附近找（穩）；只有第一輪看起來失敗的句子
# 才在第二輪擴大範圍重找（範圍會被夾在前後對好的句子之間）。詳見 align_worker.py 開頭說明。
ALIGN_PAD_SEC = 0.4          # 第一輪：Whisper 時間前後各多取幾秒
ALIGN_EDGE_SEC = 0.12        # 第一輪結果離搜尋範圍邊緣小於這個值 → 真正的聲音可能在範圍外，進第二輪
ALIGN_WIDE_SEC = 3.0         # 第二輪：往前後各多找幾秒
ALIGN_BATCH_SEC = 20.0       # 第二輪：連續有問題的句子每批最長幾秒
ALIGN_MAX_INNER_GAP = 1.0    # 第二輪結果若同一句相鄰兩字空超過這麼多秒（句子被拉長），不採用
ALIGN_START_LEAD_SEC = 0.0   # 字幕比第一個字提早多少秒出現（想讓字幕早一點點出來可設 0.05～0.1）
ALIGN_BIG_SHIFT_SEC = 1.0    # 對齊後起點移動超過這麼多秒的字幕會列在日誌裡，建議確認
ALIGN_END_HOLD_SEC = 0.25    # 對齊後的結束點剛好落在最後一個字，稍微延長讓字幕不會一閃就消失（不會蓋到下一句）
ALIGN_MIN_DURATION = 0.3     # 單條字幕最短顯示秒數（後面緊接下一條、空隙不夠時就不延長，不會推遲下一條）
ALIGN_LOW_CONF = 0.3         # 對齊信心低於這個值的字幕會列在日誌裡，建議人工檢查
SAMPLE_RATE = 16000

# === 用聲音能量微調邊界 + 交叉驗證 ===
# CTC 只會在「模型確定聽到那個字」的一兩格（每格 20 毫秒）標出位置，通常落在母音附近：
# 詞的起點常常比真正開口晚 0.03～0.1 秒，終點比聲音真正結束早 0.05～0.15 秒。
# 這裡在 CTC 的結果附近，用聲音能量（獨立於文字與模型的量測）找「靜音 → 有聲」和「有聲 → 靜音」的位置，
# 把每個詞的起訖貼過去；同時當作交叉驗證：兩種算法差多少、是否一致，處理完會在日誌裡統計。
# 只有邊界前後找得到明確的靜音／有聲交界才會動；連續語音、背景聲太大（建議開人聲分離）時原樣保留。
# 註：起訖點更貼近真正的聲音後，詞與詞之間量到的停頓會比以前短一點點（約 0.1 秒），
#     如果覺得 SPLIT_PAUSE_SEC 的拆分變少了，可以把它調小一點（例如 0.4）。
ALIGN_REFINE = True              # False = 只用 CTC 的結果（輸出檔名會加上 _ctc，方便跟微調版比較）
ALIGN_REFINE_BACK_SEC = 0.15     # 起點最多往前（提早）修正幾秒
ALIGN_REFINE_FWD_SEC = 0.06      # 起點最多往後（延遲）修正幾秒（CTC 起點落在還沒有聲音的地方時）
ALIGN_REFINE_END_FWD_SEC = 0.30  # 終點最多往後（延後）修正幾秒，找聲音真正結束的地方
ALIGN_REFINE_END_BACK_SEC = 0.08 # 終點最多往前（提早）修正幾秒（CTC 終點已經落在靜音裡時）
ALIGN_REFINE_MIN_CONTRAST_DB = 15.0  # 附近最大聲與背景至少差幾 dB 才判定；背景聲太大時放棄，維持 CTC 的時間
ALIGN_REFINE_THRESHOLD = 0.30    # 多大聲才算「有聲音」：在背景到最大聲之間（dB）的這個比例（0～1）。
                                 # 調大 = 保守（只認明顯的聲音，起點會比較晚、終點比較早，不容易把呼吸聲當成開頭）；調小 = 敏感
ALIGN_AGREE_SEC = 0.04           # CTC 與聲音的差距不超過這麼多秒，統計時算「一致」

# === 多模型交叉比對（Haas ＋ Qwen3-ASR 修正 Whisper 聽錯的字）===
# 視窗上勾選「交叉比對」時，Whisper 轉錄完後，把每一條字幕的那一段聲音再交給另外兩個獨立的辨識模型各聽一次，
# 三個結果逐段比較（ROVER 多數決）：
#   ・三個模型都一樣的地方 → 當作錨點，不動
#   ・錨點之間不一樣的地方：另外兩個模型「完全一致」、而且跟 Whisper 不同 → 改成它們的寫法（2 票勝 1 票）
#   ・另外兩個模型彼此也不一致 → 維持 Whisper（沒有多數，不亂改）
# 比較時忽略標點、空白、全形半形、平假名／片假名、漢數字／阿拉伯數字的差別（例如「3人」＝「三人」不算不同），
# 標點與寫法以 Whisper 為主，只在真的聽成不同字時才換。每一處修改都會列在日誌裡。
# 字幕開頭／結尾的「多一個字、少一個字」不改：那常常只是切出來的聲音多包到或少包到前後句的一點點。
# 另外兩個模型都聽不到任何字的字幕（多半是 Whisper 在靜音或音樂上編出來的）會列為建議檢查。
#
# 預設用 Haas-ja-v1.0（Third Intelligence，日文公開模型裡最準）和 Qwen3-ASR-1.7B：
# 跟 Whisper 是三種不同的架構，聽錯的地方比較不會一樣，投票才有意義。
# （Parakeet 也還能用，但 Haas 就是從 Parakeet 改良來的，兩個一起投票容易錯在同一個地方，所以預設不放。）
#
# 需要另外安裝（安裝步驟見 README.md「交叉比對的安裝」）：
#   Haas     ：只支援 Linux＋NVIDIA GPU。在 Windows 上要裝在 WSL2 裡（wsl=True），程式會自動透過 wsl.exe 呼叫它。
#   Qwen3-ASR：pip install -U qwen-asr（Windows 直接裝在跑這個程式的 Python 就可以）
# 只有一個模型能用時，只做比對、列出差異（兩票對一票才算多數，一票對一票不改）。
CROSS_MODELS = ["haas", "qwen3"]          # 要用哪些模型（名稱見下面 CROSS_BACKENDS），排前面的寫法優先；拿掉其中一個就只做比對不修正
CROSS_BACKENDS = {
    "haas": dict(
        label="Haas",
        model="third-intelligence/Haas-ja-v1.0",
        # Haas 不支援 Windows：wsl=True 時用 WSL2 裡的 Linux 跑，python 填 WSL 裡的 Python 路徑
        # （照 README 的步驟裝，就是下面這個預設值；~ 代表 WSL 裡的家目錄）。在 Linux 上執行這個程式時 wsl 會被忽略。
        wsl=True,
        wsl_distro="Ubuntu-24.04",         # 空字串 = WSL 的預設發行版；裝在別的發行版時填名稱（例如 "Ubuntu-24.04"，wsl -l -v 看得到）
        wsl_user="khaos",                  # 空字串 = 那個發行版的預設使用者；預設是 root 但 Haas 裝在你的帳號下時，填你的 Linux 帳號名稱
        python="~/Haas-ASR/.venv/bin/python",
        use_hotwords=True,                 # 勾選的 hotwords 加進 Haas 的自訂詞彙（讀音在 HOTWORD_READINGS）
        batch_size=16,
    ),
    "qwen3": dict(
        label="Qwen3-ASR",
        model="Qwen/Qwen3-ASR-1.7B",
        low_vram_model="Qwen/Qwen3-ASR-0.6B",   # 省顯存模式（LOW_VRAM_MODE）時改用這個
        low_vram_batch_size=2,             # 省顯存模式時一次辨識幾條（顯存還是不夠時會自動再減半）
        python="",                         # 空字串 = 用跑這個程式的同一個 Python；裝在別的虛擬環境時填那個 python.exe 的完整路徑
        language="Japanese",
        use_hotwords=True,                 # 把勾選的 hotwords 當成提示（context）給 Qwen3-ASR，人名比較不會聽錯
        batch_size=8,
    ),
    "parakeet": dict(
        label="Parakeet",
        model="nvidia/parakeet-tdt_ctc-0.6b-ja",
        python="",
        decoder="tdt",                     # "tdt"（較準）或 "ctc"（較快）
        batch_size=8,
    ),
}
CROSS_DEVICE = "auto"            # "auto" = 有 NVIDIA GPU 就用，沒有就用 CPU（很慢）；也可寫死 "cuda"／"cpu"
CROSS_KEEP_ALIVE_SEC = 1800      # 做完後程序留著等下一個檔案幾秒（省掉重新載入模型）；0 = 每個檔案都重新載入。
                                 # 要比「人聲分離＋Whisper 轉錄」一個檔案花的時間長，不然輪到交叉比對時程序早就結束了。
                                 # 等待期間模型放在記憶體（RAM），不佔顯存（Qwen3-ASR 0.6B 約 2 GB、1.7B 約 4 GB 記憶體）
CROSS_PAD_SEC = 0.25             # 每條字幕的聲音前後各多取幾秒（Whisper 的時間常常偏一點；不會超過前後句的時間）
CROSS_MIN_VOTES = 2              # 至少要有幾個模型寫法一致，才改掉 Whisper 的寫法
CROSS_MAX_CHANGE_CHARS = 12      # 一處修改最多換掉幾個字；超過就只列在日誌，不改（一大段完全不同，多半是切錯聲音或整句幻覺）
CROSS_REVIEW_SIM = 0.5           # Whisper 跟每個模型的相似度都低於這個值（0～1）時，列為建議檢查
CROSS_DROP_UNHEARD = False       # True = 另外兩個模型都聽不到任何字的字幕直接刪掉（預設只列出來，不刪）
# 語助詞：某一處的差別「只是多了／少了這些詞」時不改（Whisper 常常省略「えー」「あの」，字幕通常也不需要它們）
CROSS_FILLERS = ("えーっと", "えっと", "えーと", "ええと", "えー", "ええ", "あー", "あのー", "あの", "うーん", "うん", "んー", "まあ", "まぁ",
                 # 口語裡填空用的詞：Haas、Qwen3-ASR 會照實際發音逐字寫出來，字幕通常省略（實測加這些幾乎都是改壞）
                 "もう", "なんか", "なんだろう", "その", "この", "こう", "これ", "やっぱ", "やっぱり", "多分", "たぶん",
                 "ちょっと", "よ", "ほら", "ま")
# 感嘆詞、應聲：兩邊都只是這些詞（或語助詞）時也不改——「へー」和「え」只是語氣不同，不是聽錯。
# 長音「ー」也不算差別：「でーす」和「です」一樣（比較時會先把「ー」拿掉，所以這裡不用寫拉長的版本）
CROSS_INTERJECTIONS = ("へえ", "へ", "ほう", "はあ", "わあ", "うわ", "おお", "お", "あ", "え", "ん",
                       "はい", "いや", "ね", "ねえ", "ちょっと", "あっ", "えっ", "おっ", "そう")
CROSS_REVIEW_MIN_CHARS = 3   # Whisper 那條字幕少於這麼多字（不算標點）、或只有感嘆詞／語助詞時，不列進「建議檢查」
CROSS_CHECKLIST = True       # 在字幕檔旁邊另外輸出「<字幕檔名>_check.txt」：建議檢查的地方（附 SRT 編號與三個模型的版本）和自動修改過的地方
# 口語的縮寫：只差在這些（やっぱり／やっぱ、ている／てる…）時不算差別，不建議修改（左右兩邊寫平假名）
CROSS_COLLOQUIAL = (("やっぱり", "やっぱ"), ("あんまり", "あんま"), ("ている", "てる"), ("でいる", "でる"), ("ていた", "てた"),
                    ("ていま", "てま"), ("ていな", "てな"), ("くらい", "ぐらい"), ("ところ", "とこ"), ("けれども", "けど"),
                    ("けれど", "けど"), ("っていう", "って"), ("という", "って"), ("ので", "んで"), ("では", "じゃ"))
# 自動修改：False = 只把「另外兩個模型一致、跟 Whisper 不同」的地方列進檢查清單的「建議修改」，字幕維持 Whisper 的文字（建議）；
# True = 直接改進字幕。實測 35 分鐘的影片：兩個模型一致的地方，照人工校對版只有約三成改對（多半是兩個模型一起聽錯，
# 或照發音逐字寫出字幕不需要的口語），所以預設不直接改。
CROSS_AUTO_FIX = False

# 補聽空白：Whisper 沒有字幕的地方（例如邊彈琴邊說話、小聲的對話），讓交叉比對的模型也聽一次，
# 聽到話就列進檢查清單的「可能漏掉的話」（不會自動加進字幕）。
CROSS_GAP_SCAN = True
CROSS_GAP_MIN_SEC = 1.5      # 多長的空白才補聽
CROSS_GAP_CHUNK_SEC = 20.0   # 很長的空白（例如整段演奏）切成這麼長一段一段聽
CROSS_GAP_MIN_CHARS = 3      # 聽到至少這麼多字（不算語助詞）才列出來；有兩個以上模型時，要兩個都聽到才列（音樂上容易聽出假的字）
# 把「可能漏掉的話」直接補進字幕：用 CROSS_MODELS 排最前面、有聽到話的那個模型的文字（預設是 Haas），
# 跟其他字幕一樣再做對齊、拆分；檢查清單標出補上的字幕編號，方便逐條確認（音樂上聽出來的雜訊要自己刪掉）。
# 實測 35 分鐘的影片：Whisper 漏掉的話有約七成找得回來。False = 只列在檢查清單，不補進字幕。
CROSS_GAP_INSERT = True
CROSS_PROGRESS_SHARE = 0.15      # 交叉比對佔進度條的比例

# === 字幕拆分設定（解決 Whisper 把好幾句塞進同一條字幕）===
# 依序套用三種切法：
#   1. 句尾標點（。！？ 等）後面一律切開
#   2. 詞與詞之間停頓 >= SPLIT_PAUSE_SEC 就切開（常常是換人講話或換一句）
#   3. 切完還是太長（字數或秒數超過上限）的，在「最像斷句的地方」再切一刀，
#      優先切在「、」後面，其次是停頓最長、前後長度最平均的地方，直到符合上限
SPLIT_PAUSE_SEC = 0.5        # 停頓超過幾秒就切；覺得切太碎就調大（例如 0.8），切不夠就調小（例如 0.35）
                             # 有對齊時量的是 wav2vec2 的字間空白（字的拉長音也會算進空白），
                             # 沒對齊時量的是 Whisper 的詞間空白，兩者手感略有不同
SPLIT_MAX_CHARS = 28         # 單條字幕最多幾個字（日文字幕一行約 14 字，兩行約 28 字）
SPLIT_MAX_DURATION = 7.0     # 單條字幕最長幾秒
SPLIT_MIN_CHARS = 2          # 依長度切時，兩邊至少要有幾個字（避免切出只有一個字的碎片）
SPLIT_MIN_CHARS_PAUSE = 4    # 依停頓切時，兩邊至少要有幾個字（避免切出「私は」「6度。」這種碎片）；
                             # 左邊本來就以「、」結尾時，只要 SPLIT_MIN_CHARS 個字
SPLIT_PAUSE_CONTINUE_SEC = 1.0   # 左邊停在助詞（は／が／を／も／に／で／と／の／て…）表示話還沒說完，
                                 # 這時停頓要超過幾秒才切（一般的停頓門檻是 SPLIT_PAUSE_SEC）
SPLIT_OVERFLOW_CHARS = 2     # 依長度切時，超過 SPLIT_MAX_CHARS 這麼多字以內不切（只多一兩個字就硬切反而不自然）
SPLIT_MIN_DISPLAY_SEC = 0.3  # 沒做對齊時，拆出來的字幕最短顯示秒數
SENTENCE_END_CHARS = "。．！？!?♪"

# 句尾標點後面可以緊跟的右括號／引號：切點要放在它們後面，不然「」」會跑到下一條開頭
CLOSING_CHARS = "」』）)】〕］]”’"

# === 字幕結尾延長到下一條開頭 ===
# 前一條字幕結束後，如果離下一條字幕開頭不到這麼多秒，就把前一條的結尾延長到下一條的開頭
# （中間不會出現空白畫面；超過這個空隙的停頓照原樣留白）。0 或 None = 不延長。
EXTEND_END_TO_NEXT_SEC = 2.0

# === 開頭空白字幕設定（方便匯入剪輯軟體時對軸）===
# 內容用「零寬空格」：畫面上看不到，但不會像真正的空白一樣被剪輯軟體或 SRT 解析器
# 修剪成空字串、當成空字幕丟掉。如果你的剪輯軟體把它顯示成方框或問號，
# 可以改成全形空格 "　" 或半形句點 "." 試試。
LEADING_BLANK_TEXT = "\u200b"
LEADING_BLANK_MIN_SEC = 0.05   # 第一句字幕離 0 秒不到這麼多時（本來就從開頭開始），就不用插
SOFT_BREAK_CHARS = "、，,…"

# 依長度切時的日文斷句提示：
#   切在這些字尾之後比較自然（子句結束）
CLAUSE_END_SUFFIXES = ("けど", "けれど", "けども", "けれども", "から", "ので", "のに", "たら", "ですが", "ますが")

#   切在這些單獨的助詞之後也還算自然（例如「一緒に / 早押しクイズを」）
AFTER_PARTICLES = {"は", "が", "を", "に", "と", "で", "も"}

#   有裝 janome 時，這些單獨假名一律當成助詞（janome 偶爾會把人名後面的「が」判成接續詞）
PARTICLE_SURFACES = {"は", "が", "を", "に", "の", "も", "と", "で", "へ", "や", "よ", "ね", "か", "な", "わ", "さ"}

#   沒裝 janome 時的替代規則：這些詞後面不切（它們是跟後面的話連在一起的）
ATTACH_NEXT_WORDS = ("そして", "それから", "それで", "だから", "でも", "じゃあ", "えーと", "えっと",
                     "あのー", "この", "その", "あの", "まあ")

#   下一條字幕不要用這些單獨的助詞開頭（例如「最近 / はゲーム」這種切法）
NO_START_PARTICLES = {"は", "が", "を", "に", "の", "も", "と", "へ", "や", "よ", "ね", "か", "な", "わ", "さ", "で"}

# 這些詞是接在前一句後面的，不能放在下一條字幕的開頭（例如「Bの生みの親は誰? / みたいになるはずだ。」
# 「どの方角でしょう? / だと思うんだけど。」）。Whisper 常在句子中間誤標「。」「?」，所以標點或停頓後面
# 緊跟這些詞時就不在那裡切；相鄰兩段 Whisper 片段的交界也一樣（見 MERGE_FRAGMENTS）。
# 要整個詞符合：有 janome 時依斷詞判斷（「よし」「ねえ」不會被當成「よ」「ね」）；沒裝 janome 時，
# 單字的詞後面必須是標點或結尾。如果你的影片常用「けど」「から」開頭新句子，可以把它們從這裡刪掉。
ATTACH_PREV_WORDS = ("っていう", "ってこと", "とかは", "とか", "になってる", "になって", "のだと", "だと", "みたい",
                     "ぐらい", "くらい", "けれども", "けども", "けれど", "けど", "ので", "のに", "から",
                     "し", "ね", "よ")

# 「這段字幕停在助詞上，話還沒說完」的判斷：有 janome 時看最後一個詞的詞性（格助詞、係助詞、副助詞、
# 並立助詞、連体化，以及て／で／と／ば），下面兩項只在沒裝 janome 時用（或 janome 判成別的詞性時補充）。
CONTINUE_ENDINGS = ("は", "が", "を", "も", "に", "で", "と", "の", "て", "って")
CONTINUE_EXCLUDE = ("こんにちは", "こんばんは")   # 以「は」結尾但已經說完的詞

# === 相鄰字幕合併 ===
# Whisper 有時把一句話分成兩段（交界剛好在句子中間），而拆分是一段一段處理的，所以拆完後再看一次
# 相鄰、來自不同 Whisper 片段的兩條字幕：符合下面任一種就併成一條（不能超過字數與秒數上限）：
#   ・後一條以 ATTACH_PREV_WORDS 的詞開頭
#   ・後一條以長音（ー）或小寫假名開頭（例如「はい」「ー。」）
#   ・前一條停在助詞上，話還沒說完（例如「皆さんも」「クリアしたいですよね。」）
MERGE_FRAGMENTS = True
MERGE_MAX_GAP_SEC = 0.5      # 兩條字幕之間的空隙超過這麼多秒就不併（多半是換人講話）

# PyTorch 和 faster-whisper 各帶一份不同小版本的 cuDNN 9，放在同一個程序裡會出現
# 「Could not load symbol cudnnGetLibConfig. Error code 127」，所以對齊跟 Demucs 一樣
# 用獨立程序跑，主程式完全不 import torch。
ALIGN_WORKER = BASE_DIR / "align_worker.py"
ASR_WORKER = BASE_DIR / "asr_worker.py"      # 交叉比對用的 Qwen3-ASR／Parakeet 也一樣用獨立程序跑
