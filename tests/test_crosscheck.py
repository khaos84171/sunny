"""多模型交叉比對：投票規則（crosscheck.py）、套用到字幕與詞、日誌報告、每條字幕送去辨識的聲音範圍。"""
import pytest

from whisper_app import config, cross_asr, crosscheck as cc
from whisper_app.models import Word


@pytest.fixture(autouse=True)
def auto_fix(monkeypatch):
    """這個檔案大多在測「直接修改」；只建議的模式（預設）在最後面另外測。"""
    monkeypatch.setattr(config, "CROSS_AUTO_FIX", True)


def fixed(primary, q, p, protect=()):
    edits, held = cc.vote(primary, {"qwen3": q, "parakeet": p}, protect)
    return cc.apply_edits(primary, edits), [h.reason for h in held]


# ---------------- 比較用的字串 ----------------
def test_comparison_ignores_punctuation_width_kana_and_kanji_digits():
    assert cc.normalize_key("「ＱｕｉｚＫｎｏｃｋ」、３人。") == cc.normalize_key("quizknock 三人")
    assert cc.normalize_key("クイズ") == cc.normalize_key("くいず")
    keys, pos = cc.key_chars("あ、い")
    assert keys == ["あ", "い"] and pos == [0, 2]                      # 位置指回原文，標點不算


def test_match_positions_marks_only_identical_characters():
    m, dist = cc.match_positions(list("今日は天気"), list("今日は電気"))
    assert m == [0, 1, 2, None, 4] and dist == 1


# ---------------- 投票 ----------------
def test_two_models_agreeing_outvote_whisper_and_keep_whisper_punctuation():
    assert fixed("今日は天気がいいですね。", "今日は電気がいいですね", "今日は電気がいいですね。") == ("今日は電気がいいですね。", [])
    assert fixed("早押しクイズで、勝った！", "早押しクイズで言った", "早押しクイズで言った") == ("早押しクイズで、言った！", [])
    assert fixed("早押しクイズで勝った", "早押しクイズで買った", "早押しクイズで買った")[0] == "早押しクイズで勝った" or cc._JanomeTokenizer is None  # 同音：聽不出差別


def test_no_majority_keeps_whisper():
    assert fixed("今日は天気がいい", "今日は電気がいい", "今日は元気がいい") == ("今日は天気がいい", [])
    assert fixed("今日は天気がいい", "今日は電気がいい", "今日は天気がいい") == ("今日は天気がいい", [])


def test_missing_words_in_the_middle_are_inserted_and_extra_words_removed():
    assert fixed("これは大丈夫", "これは本当に大丈夫", "これは本当に大丈夫")[0] == "これは本当に大丈夫"
    assert fixed("これは本当に大丈夫、はい。", "これは大丈夫はい", "これは大丈夫、はい")[0] == "これは大丈夫、はい。"


@pytest.mark.parametrize("primary, other", [
    ("行きます", "行きます次の"),            # 結尾多出來的字：可能是聲音多包到下一句
    ("行きます", "えっと行きます"),          # 開頭多出來的字
    ("ありがとう。", "がとう"),              # 開頭少了：可能是聲音切得太緊
])
def test_edges_are_never_extended_or_trimmed(primary, other):
    assert fixed(primary, other, other) == (primary, ["edge"])


def test_fillers_are_not_added_or_removed():
    assert fixed("そう行くよ", "そうえー行くよ", "そうえー行くよ") == ("そう行くよ", ["filler"])
    assert fixed("そうあのー行くよ", "そう行くよ", "そう行くよ") == ("そうあのー行くよ", ["filler"])


def test_kanji_vs_kana_is_only_a_spelling_difference():
    assert fixed("一人で行きます", "ひとりで行きます", "ひとりで行きます") == ("一人で行きます", ["spelling"])


def test_same_reading_is_not_a_mishearing():
    pytest.importorskip("janome")
    assert fixed("クイズ王の伊沢です", "クイズ王の井沢です", "クイズ王の井沢です") == ("クイズ王の伊沢です", ["same_reading"])


def test_selected_hotwords_are_never_changed():
    assert fixed("伊沢拓司です", "石沢拓司です", "石沢拓司です", protect=["伊沢拓司"]) == ("伊沢拓司です", ["hotword"])
    assert fixed("伊沢拓司です", "石沢拓司です", "石沢拓司です")[0] == "石沢拓司です"


def test_large_disagreements_are_left_for_a_human(monkeypatch):
    monkeypatch.setattr(config, "CROSS_MAX_CHANGE_CHARS", 5)
    assert fixed("全然違う文章がここにあります", "まったく別のことを話しています", "まったく別のことを話しています") == \
        ("全然違う文章がここにあります", ["too_long"])


def test_one_model_alone_cannot_outvote_whisper():
    edits, held = cc.vote("今日は天気", {"qwen3": "今日は電気", "parakeet": None})
    assert edits == [] and held == []


def test_digits_and_kanji_numerals_count_as_the_same():
    assert fixed("3人で行く", "三人で行く", "三人で行く") == ("3人で行く", [])


# ---------------- 套用到詞（拆分與對齊要用）----------------
def test_edits_keep_word_boundaries_and_times():
    words = [Word(0, 1, " クイズ"), Word(1, 2, "王の"), Word(2, 3, "伊沢"), Word(3, 4, "です。")]
    surface = "".join(w.word for w in words)
    edits, _ = cc.vote(surface, {"a": "クイズ王の吉沢です", "b": "クイズ王の吉沢です"})
    assert cc.apply_edits_to_words(words, edits) == [
        Word(0, 1, " クイズ"), Word(1, 2, "王の"), Word(2, 3, "吉沢"), Word(3, 4, "です。")]


def test_edits_that_delete_a_whole_word_drop_it():
    words = [Word(0, 1, "これは"), Word(1, 2, "本当に"), Word(2, 3, "大丈夫")]
    edits, _ = cc.vote("これは本当に大丈夫", {"a": "これは大丈夫", "b": "これは大丈夫"})
    assert cc.apply_edits_to_words(words, edits) == [Word(0, 1, "これは"), Word(2, 3, "大丈夫")]


def test_inserted_text_joins_the_previous_word():
    words = [Word(0, 1, "これは"), Word(1, 2, "大丈夫")]
    edits, _ = cc.vote("これは大丈夫", {"a": "これは本当に大丈夫", "b": "これは本当に大丈夫"})
    assert cc.apply_edits_to_words(words, edits) == [Word(0, 1, "これは本当に"), Word(1, 2, "大丈夫")]


# ---------------- 套用到整份字幕 + 日誌 ----------------
LABELS = {"qwen3": "Qwen3-ASR", "parakeet": "Parakeet"}


def seg(start, text, words=None):
    return {"start": start, "end": start + 2, "text": text, "words": words}


def test_apply_crosscheck_fixes_text_and_words_and_logs_each_change():
    segs = [seg(0, "今日は天気がいい", [Word(0, 1, "今日は"), Word(1, 2, "天気が"), Word(2, 3, "いい")]),
            seg(5, "こんにちは")]
    hyps = [{"qwen3": "今日は電気がいい", "parakeet": "今日は電気がいい"},
            {"qwen3": "こんにちは", "parakeet": "こんにちは。"}]
    logs = []
    stats = cc.apply_crosscheck(segs, hyps, LABELS, logs.append)
    assert segs[0]["text"] == "今日は電気がいい" and segs[0]["words"][1] == Word(1, 2, "電気が") and segs[0]["cross_fixed"]
    assert segs[1]["text"] == "こんにちは" and not segs[1].get("cross_fixed")
    assert stats["fixed"] == 1 and stats["same"] == 1 and stats["edits"] == 1
    assert any("「天」→「電」" in x and "Qwen3-ASR、Parakeet 一致" in x for x in logs)
    assert any("2 條中 1 條各模型完全一致" in x for x in logs)


def test_subtitles_nobody_else_heard_are_reported_or_dropped(monkeypatch):
    hyps = [{"qwen3": "", "parakeet": ""}]
    logs = []
    segs = [seg(10, "ご視聴ありがとうございました")]
    assert cc.apply_crosscheck(segs, hyps, LABELS, logs.append)["unheard"] == 1
    assert len(segs) == 1 and any("聽不到任何字" in x and "00:00:10,000" in x for x in logs)
    monkeypatch.setattr(config, "CROSS_DROP_UNHEARD", True)
    logs = []
    stats = cc.apply_crosscheck(segs, hyps, LABELS, logs.append)
    assert segs == [] and stats["dropped"] == 1 and any("刪除" in x for x in logs)


def test_big_disagreement_without_majority_is_listed_for_review():
    logs = []
    cc.apply_crosscheck([seg(3, "全然違う内容")], [{"qwen3": "まったく別の話", "parakeet": "ほかのことです"}], LABELS, logs.append)
    assert any("建議檢查" in x for x in logs) and any("跟其他模型差很多" in x and "Qwen3-ASR：まったく別の話" in x for x in logs)


def test_failed_model_is_ignored_and_whisper_kept():
    segs = [seg(0, "今日は天気")]
    stats = cc.apply_crosscheck(segs, [{"qwen3": "今日は電気", "parakeet": None}], LABELS, lambda m: None)
    assert segs[0]["text"] == "今日は天気" and stats.get("fixed", 0) == 0 and segs[0]["cross"] == {"qwen3": "今日は電気"}


# ---------------- 送去辨識的聲音範圍 ----------------
def test_clip_spans_are_padded_but_stay_out_of_neighbours(monkeypatch):
    monkeypatch.setattr(config, "CROSS_PAD_SEC", 0.25)
    segs = [{"start": 0.1, "end": 2.0}, {"start": 2.1, "end": 4.0}, {"start": 6.0, "end": 9.9}]
    assert cross_asr.clip_spans(segs, 10.0) == [[0.0, 2.1], [2.0, 4.25], [5.75, 10.0]]
    overlapping = [{"start": 1.0, "end": 3.0}, {"start": 2.5, "end": 4.0}]
    assert cross_asr.clip_spans(overlapping, 10.0) == [[0.75, 3.0], [2.5, 4.25]]


# ---------------- 只差語氣不改、太短的不列進建議檢查（例子來自實際影片的日誌）----------------
def test_elongation_alone_is_not_a_change():
    assert fixed("こっからでーす", "こっからです", "こっからです") == ("こっからでーす", ["tone"])


def test_interjections_are_not_swapped_for_each_other():
    assert fixed("へー", "え", "え") == ("へー", ["filler"])
    assert fixed("はい、そう", "いや、そう", "いや、そう") == ("はい、そう", ["filler"])


def test_real_substitutions_and_particles_are_still_voted_on():
    assert fixed("これは本当の", "あれは本当だ", "あれは本当だ")[0] == "あれは本当だ"
    assert fixed("東京は行く", "東京に行く", "東京に行く")[0] == "東京に行く"


@pytest.mark.parametrize("text, expected", [
    ("へー", False), ("はい", False), ("いやー", False), ("ちょっと", False), ("その", False), ("え…", False),
    ("5から", True), ("高松が", True), ("え、薬味だけ?", True), ("ありがとうございます", True),
])
def test_short_or_interjection_only_lines_are_not_worth_reviewing(text, expected):
    assert cc.worth_reviewing(text) is expected


def test_review_list_skips_interjections_but_keeps_real_suspects():
    segs = [seg(61, "はい"), seg(17, "え、薬味だけ?")]
    hyps = [{"qwen3": "じゃあ", "parakeet": "ちゅ"}, {"qwen3": "エックスレビだけ", "parakeet": "フェックス指だけ"}]
    logs = []
    stats = cc.apply_crosscheck(segs, hyps, LABELS, logs.append)
    assert stats["review"] == 1 and [x["before"] for x in stats["items"]] == ["え、薬味だけ?"]
    assert not any("はい" in x and "差很多" in x for x in logs)


# ---------------- 檢查清單檔 ----------------
def test_checklist_lists_srt_numbers_all_versions_and_fixes(tmp_path):
    segs = [seg(0, "今日は天気がいい"), seg(5, "え、薬味だけ?"), seg(9, "こんにちは")]
    hyps = [{"qwen3": "今日は電気がいい", "parakeet": "今日は電気がいい"},
            {"qwen3": "エックスレビだけ", "parakeet": "フェックス指だけ"}, {"qwen3": "こんにちは", "parakeet": "こんにちは"}]
    items = cc.apply_crosscheck(segs, hyps, LABELS, lambda m: None)["items"]
    # 最後的字幕：開頭空白字幕、第 1 段拆成兩條、第 2 段跟第 3 段合併成一條
    subs = [{"start": 0.0, "end": 0.1, "text": "\u200b"},
            {"start": 0.1, "end": 1.0, "text": "今日は", "src": 0}, {"start": 1.0, "end": 2.0, "text": "電気がいい", "src": 0},
            {"start": 5.2, "end": 9.5, "text": "え、薬味だけ?こんにちは", "src": 1, "srcs": [1, 2]}]
    srt = tmp_path / "影片_large-v3_sep_cross_align.srt"
    path = cc.write_checklist(srt, items, segs, subs, "影片.mp4")
    assert path == tmp_path / "影片_large-v3_sep_cross_align_check.txt"
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")                                     # 有 BOM：記事本不會亂碼
    text = raw.decode("utf-8-sig")
    assert "影片.mp4" in text and srt.name in text
    review = text.split("■ 建議檢查")[1].split("■ 已自動修改")[0]
    assert "#4  00:00:05,200  跟其他模型差很多" in review                        # 編號跟 SRT 一致、時間是最後的時間
    assert "Whisper  ：え、薬味だけ?" in review and "Qwen3-ASR：エックスレビだけ" in review and "Parakeet ：フェックス指だけ" in review
    fixed_part = text.split("■ 已自動修改")[1]
    assert "#2～3  00:00:00,100" in fixed_part and "原本" in fixed_part and "今日は天気がいい" in fixed_part
    assert "改成" in fixed_part and "今日は電気がいい" in fixed_part


def test_no_items_means_no_checklist_and_the_old_one_is_removed(tmp_path):
    srt = tmp_path / "a.srt"
    old = cc.checklist_path(srt)
    old.write_text("上一次的清單", encoding="utf-8")
    assert cc.write_checklist(srt, [], [], [], "a.mp4") is None and not old.exists()


# ---------------- 口語、填空詞不算差別（例子來自 35 分鐘影片跟人工校對版的比較：這些都是改壞的）----------------
@pytest.mark.parametrize("whisper, others, reason", [
    ("個人練習っていうのが8割以上", "個人練習っていうのがもう8割以上", "filler"),
    ("意外と忙しい", "意外とそのなんか忙しい", "filler"),
    ("素晴らしいよ、本当に", "素晴らしい、本当に", "filler"),
    ("ゆっくり練習されていると思う", "ゆっくり練習されてると思う", "style"),
    ("あんまりやったことない", "あんまやったことない", "style"),
    ("7回くらいレッスン", "7回ぐらいレッスン", "style"),
    ("みたいなところってあります", "みたいなとこってあります", "style"),
])
def test_fillers_and_colloquial_contractions_are_not_changes(whisper, others, reason):
    assert fixed(whisper, others, others) == (whisper, [reason])


def test_real_content_differences_are_still_found():
    assert fixed("自分っていう部下を大事に", "自分っていう空間を大事に", "自分っていう空間を大事に")[0] == "自分っていう空間を大事に"


# ---------------- 只建議、不直接改（預設）----------------
def test_by_default_differences_are_only_suggested(monkeypatch):
    monkeypatch.setattr(config, "CROSS_AUTO_FIX", False)
    segs = [seg(0, "自分っていう部下を大事に", [Word(0, 1, "自分っていう"), Word(1, 2, "部下を大事に")])]
    logs = []
    stats = cc.apply_crosscheck(segs, [{"qwen3": "自分っていう空間を大事に", "parakeet": "自分っていう空間を大事に"}],
                                LABELS, logs.append)
    assert segs[0]["text"] == "自分っていう部下を大事に" and segs[0]["words"][1].word == "部下を大事に"   # 字幕沒有改
    item = stats["items"][0]
    assert item["kind"] == "suggest" and item["after"] == "自分っていう空間を大事に" and stats["suggested"] == 1
    assert any("字幕沒有改" in x for x in logs)


def test_checklist_shows_suggestions_and_missed_speech(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CROSS_AUTO_FIX", False)
    segs = [seg(0, "自分っていう部下を大事に"), seg(10, "こんにちは")]
    hyps = [{"qwen3": "自分っていう空間を大事に", "parakeet": "自分っていう空間を大事に"}, {"qwen3": "こんにちは", "parakeet": "こんにちは"}]
    items = cc.apply_crosscheck(segs, hyps, LABELS, lambda m: None)["items"]
    items += cc.missed_speech([(3.0, 8.0)], [{"qwen3": "そこ難しいですよね", "parakeet": "そこが難しいですね"}], LABELS)
    subs = [{"start": 0.0, "end": 2.0, "text": "自分っていう部下を大事に", "src": 0}, {"start": 10.0, "end": 12.0, "text": "こんにちは", "src": 1}]
    text = cc.write_checklist(tmp_path / "a.srt", items, segs, subs, "a.mp4").read_text(encoding="utf-8-sig")
    missing = text.split("■ 可能漏掉的話")[1].split("■ 建議修改")[0]
    assert "#1～#2 之間  00:00:03,000 ～ 00:00:08,000" in missing and "Qwen3-ASR：そこ難しいですよね" in missing
    suggest = text.split("■ 建議修改")[1]
    assert "原本     ：自分っていう部下を大事に" in suggest and "建議     ：自分っていう空間を大事に" in suggest


# ---------------- 補聽空白 ----------------
def test_missed_speech_needs_real_words_from_both_models():
    gaps = [(0, 5), (5, 10), (10, 15), (15, 20)]
    hyps = [{"qwen3": "そこ難しいですよね", "parakeet": "そこ難しいですね"},     # 兩個都聽到話 → 列
            {"qwen3": "ラララ", "parakeet": ""},                                 # 只有一個聽到（音樂上常見）→ 不列
            {"qwen3": "えー", "parakeet": "あの"},                               # 只有語助詞 → 不列
            {"qwen3": "そうです", "parakeet": None}]                             # 只有一個模型能用：它聽到就列
    found = cc.missed_speech(gaps, hyps, LABELS)
    assert [x["span"] for x in found] == [(0, 5), (15, 20)]


# ---------------- 插在詞中間的殘片不提出（例子來自實際影片）----------------
def test_insertions_in_the_middle_of_a_word_are_dropped():
    pytest.importorskip("janome")
    other = "さらにやられたところまでどういうふうにやったかちょっと見せていただければと思います。鶴崎にレッスンをしていただける"
    edits, held = cc.vote("さらに、鶴崎にレッスンをしていただける", {"a": other, "b": other})
    assert not any(e.new == "らにや" for e in edits)
    assert "mid_word" in [h.reason for h in held] or "too_long" in [h.reason for h in held]
    out, reasons = fixed("これだけピタッと一等星が光るのが", "これだけピタッてちょっと一等星が光ると", "これだけピタッてちょっと一等星が光ると")
    assert "ちょッ" not in out and "mid_word" in reasons                         # 「ピタ｜ッてちょ｜ッと」不提出
    assert out == "これだけピタッと一等星が光ると"                                # 「のが」→「と」照樣提出


# ---------------- 補進字幕 ----------------
def test_fill_gaps_uses_the_first_model_that_heard_words():
    items = [{"kind": "missing", "span": (10.0, 14.0), "why": "",
              "others": {"Qwen3-ASR": "えー", "Parakeet": "そこ難しいですよね"}}]       # 第一個只有語助詞：跳過
    segs = cc.fill_gaps(items)
    assert len(segs) == 1 and segs[0]["text"] == "そこ難しいですよね" and segs[0]["gap_fill"]
    words = segs[0]["words"]
    assert "".join(w.word for w in words) == "そこ難しいですよね"
    assert words[0].start == 10.0 and words[-1].end == 14.0 and all(a.end == b.start for a, b in zip(words, words[1:]))
    assert items[0]["seg"] is segs[0] and items[0]["filled_from"] == "Parakeet"

