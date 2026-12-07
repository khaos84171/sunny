"""
多模型交叉比對:Whisper 跟 Haas、Qwen3-ASR（或 Parakeet）的辨識結果逐段比較，多數決修正 Whisper 聽錯的字（ROVER）。

做法（每一條字幕各自做）：
    1. 把三個結果轉成「比較用的字串」：去掉標點與空白、全形半形統一、片假名當平假名、漢數字當阿拉伯數字，
       記下每個字在原文的位置。
    2. 用編輯距離把另外兩個結果逐字對到 Whisper 上。三個都對得上同一個字的地方是「錨點」。
    3. 錨點之間的每一段各自投票：另外兩個模型在這段寫得一樣、而且跟 Whisper 不同，就換成它們的寫法（2 票勝 1 票）。
       換的時候只換這一段，Whisper 的標點、前後文、詞的時間都保留。
    4. 下列情況有多數也不改（只記下來）：
       ・字幕開頭／結尾「多一段」或「少一段」：切出來的聲音常常多包到、少包到前後句的一點點
       ・差別只是多了／少了語助詞（えー、あの…）
       ・一邊是漢字、一邊只有假名（「一人」／「ひとり」）：多半只是寫法不同
       ・讀音一樣、只是寫法不同（有裝 janome 時才判斷得到，例如「伊沢」／「井沢」、「勝った」／「買った」）
       ・這次勾選的 hotwords（人名）：Whisper 有拿到提示，以 Whisper 為準
       ・一次要換太多字（CROSS_MAX_CHANGE_CHARS）：一大段完全不同，多半是聲音切錯或整句幻覺，留給人工判斷
主程式這一側的模型呼叫在 cross_asr.py；這裡只有純文字的比較，不需要模型也能測試。
"""

from __future__ import annotations

import collections
import re
import unicodedata
from pathlib import Path

from . import config
from .models import Word
from .srt_io import format_timestamp

try:
    from janome.tokenizer import Tokenizer as _JanomeTokenizer
except ImportError:
    _JanomeTokenizer = None


_KANJI_DIGITS = str.maketrans("〇一二三四五六七八九", "0123456789")


def _to_hiragana(ch: str) -> str:
    code = ord(ch)
    return chr(code - 0x60) if 0x30A1 <= code <= 0x30F6 else ch


def key_chars(text: str) -> tuple[list[str], list[int]]:
    """比較用的字（只留文字與數字）以及每個字在 text 裡的位置。"""
    keys, pos = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).lower():
            c = _to_hiragana(c).translate(_KANJI_DIGITS)
            if unicodedata.category(c)[0] in "LN":
                keys.append(c)
                pos.append(i)
    return keys, pos


def normalize_key(text: str) -> str:
    return "".join(key_chars(text)[0])


def match_positions(a: list[str], b: list[str]) -> tuple[list[int | None], int]:
    """
    編輯距離逐字對齊。回傳 (m, 距離)：m[i] = a[i] 對到的 b 的位置（同一個字才算），對不到是 None。
    同分時優先「對到同一個字」，讓錨點越多越好。
    """
    n, k = len(a), len(b)
    dp = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(k + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        row, prev, ai = dp[i], dp[i - 1], a[i - 1]
        for j in range(1, k + 1):
            row[j] = min(prev[j - 1] + (ai != b[j - 1]), prev[j] + 1, row[j - 1] + 1)
    m: list[int | None] = [None] * n
    i, j = n, k
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            m[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return m, dp[n][k]


def similarity(a: str, b: str) -> float:
    """兩個結果有多像（比較用的字串，0～1）。"""
    ka, kb = normalize_key(a), normalize_key(b)
    if not ka and not kb:
        return 1.0
    return 1.0 - match_positions(list(ka), list(kb))[1] / max(len(ka), len(kb))


_filler_re = None


def _strip_long(key: str) -> str:
    """拿掉長音「ー」：「でーす」＝「です」、「へー」＝「へ」。"""
    return key.replace("ー", "")


def _is_soft(key: str) -> bool:
    """空的，或只由語助詞／感嘆詞組成（不算長音）：這種差別只是語氣，不是聽錯。"""
    global _filler_re
    if _filler_re is None:
        words = tuple(config.CROSS_FILLERS) + tuple(getattr(config, "CROSS_INTERJECTIONS", ()))
        alts = sorted({_strip_long(normalize_key(f)) for f in words} - {""}, key=len, reverse=True)
        _filler_re = re.compile("(?:" + "|".join(map(re.escape, alts)) + ")+") if alts else re.compile("(?!)")
    key = _strip_long(key)
    return not key or _filler_re.fullmatch(key) is not None


_janome = None


def _colloquial(key: str) -> str:
    """把口語縮寫換成同一種寫法（やっぱり→やっぱ、ている→てる…），比較兩句是不是只差在說法的鬆緊。"""
    for full, short in getattr(config, "CROSS_COLLOQUIAL", ()):
        key = key.replace(normalize_key(full), normalize_key(short))
    return key


def _at_word_boundary(text: str, pos: int) -> bool:
    """pos 是不是 janome 斷詞的詞與詞之間（沒裝 janome 時一律當作是）。"""
    global _janome
    if _JanomeTokenizer is None or pos <= 0 or pos >= len(text):
        return True
    if _janome is None:
        _janome = _JanomeTokenizer()
    offset = 0
    for t in _janome.tokenize(text):
        if offset == pos:
            return True
        offset += len(t.surface)
        if offset > pos:
            return False
    return True


def _reading(text: str) -> str | None:
    """讀音（平假名，比較用）；沒裝 janome 時回傳 None。"""
    global _janome
    if _JanomeTokenizer is None:
        return None
    if _janome is None:
        _janome = _JanomeTokenizer()
    parts = []
    for t in _janome.tokenize(text):
        parts.append(t.surface if t.reading in ("*", "") else t.reading)
    return normalize_key("".join(parts))


def _is_kana(text: str) -> bool:
    """只有平假名／片假名（和長音、標點），沒有漢字、英數字。"""
    keys = key_chars(text)[0]
    return bool(keys) and all("\u3041" <= k <= "\u3096" or k in "ー゛゜" for k in keys)


def _same_reading(primary: str, start: int, end: int, new_text: str) -> bool:
    """換掉之後整句的讀音跟原本一樣（伊沢／井沢）：只是寫法不同，不是聽錯。整句一起讀，漢字的讀法才準。"""
    before = _reading(primary)
    if before is None:
        return False
    return (before == _reading(primary[:start] + new_text + primary[end:])
            or _reading(primary[start:end]) == _reading(new_text))  # 人名之類整句讀錯時，單獨讀常常是對的


Edit = collections.namedtuple("Edit", "start end old new voters")        # 把 text[start:end] 換成 new
Held = collections.namedtuple("Held", "old new voters reason")            # 有多數但沒有改的地方


def _protected_spans(primary: str, protect) -> list[tuple[int, int]]:
    spans = []
    for word in protect or ():
        if word:
            spans.extend((m.start(), m.end()) for m in re.finditer(re.escape(word), primary))
    return spans


def vote(primary: str, others: dict[str, str | None], protect=()) -> tuple[list[Edit], list[Held]]:
    """
    primary（Whisper）跟 others（{模型名稱: 結果，None = 這個模型沒有結果}）逐段投票。
    protect：不能改的詞（這次勾選的 hotwords：Whisper 有拿到提示，其他模型不一定有，人名以 Whisper 為準）。
    回傳 (要做的修改, 有多數但沒改的差異)；修改的位置是 primary 裡的字元位置，照先後排好、不重疊。
    """
    guarded = _protected_spans(primary, protect)
    hyps = {name: text for name, text in others.items() if text is not None}
    if len(hyps) < max(config.CROSS_MIN_VOTES, 1):
        return [], []
    a_keys, a_pos = key_chars(primary)
    if not a_keys:
        return [], []
    h_info = {}
    for name, text in hyps.items():
        keys, pos = key_chars(text)
        h_info[name] = (text, keys, pos, match_positions(a_keys, keys)[0])

    n = len(a_keys)
    anchors = [i for i in range(n) if all(info[3][i] is not None for info in h_info.values())]
    edits, held = [], []
    prev = -1
    for nxt in anchors + [n]:
        a_key = "".join(a_keys[prev + 1:nxt])
        regions = {}
        for name, (text, keys, pos, m) in h_info.items():
            lo = m[prev] + 1 if prev >= 0 else 0
            hi = m[nxt] if nxt < n else len(keys)
            h_key = "".join(keys[lo:hi])
            h_text = text[pos[lo]:pos[hi - 1] + 1] if hi > lo else ""
            regions[name] = (h_key, h_text, lo, hi, pos)
        counts = collections.Counter(r[0] for r in regions.values())
        counts[a_key] += 1  # Whisper 自己也是一票
        winner, votes = max(((k, c) for k, c in counts.items() if k != a_key), key=lambda kc: kc[1], default=(None, 0))
        if winner is not None and votes >= config.CROSS_MIN_VOTES and votes > counts[a_key]:
            voters = [name for name, r in regions.items() if r[0] == winner]
            # 寫法一樣（比較用的字串相同）的幾個模型裡，照 CROSS_MODELS 的順序挑；但有大寫的優先
            # （Haas 只寫小寫：「GameKnack」不要被換成「gameknack」）
            new_text = max((regions[v][1] for v in voters), key=lambda t: any(c.isupper() for c in t))
            if a_key:
                start, end = a_pos[prev + 1], a_pos[nxt - 1] + 1
            else:  # 插入：放在前一個字後面（標點前面）
                start = end = a_pos[prev] + 1 if prev >= 0 else a_pos[0]
            old_text = primary[start:end]
            at_edge = prev < 0 or nxt >= n
            reason = None
            if at_edge and (not a_key or not winner):
                reason = "edge"
            elif any(start < g_end and g_start < max(end, start + 1) for g_start, g_end in guarded):
                reason = "hotword"
            elif _strip_long(a_key) == _strip_long(winner):
                reason = "tone"         # 只差在長音：「こっからでーす」／「こっからです」
            elif _is_soft(a_key) and _is_soft(winner):
                reason = "filler"       # 只差在語助詞或感嘆詞：「へー」／「え」、多了「えー」「もう」「なんか」
            elif _colloquial(normalize_key(primary)) == _colloquial(normalize_key(primary[:start] + new_text + primary[end:])):
                reason = "style"        # 只差在口語縮寫：「やっぱり」／「やっぱ」、「している」／「してる」
            elif not a_key and not _at_word_boundary(primary, start):
                reason = "mid_word"     # 插在一個詞的中間（「さ｜らにや｜らに」）：多半是另一句話的殘片，不是漏聽的字
            elif max(len(a_key), len(winner)) > config.CROSS_MAX_CHANGE_CHARS:
                reason = "too_long"
            elif not _clean_cut(a_pos, prev, nxt) or not all(_clean_cut(regions[v][4], regions[v][2] - 1, regions[v][3])
                                                              for v in voters):
                reason = "split_char"   # 一個字（例如「㍻」）展開成好幾個比較用的字，差異切在它中間：不動
            elif a_key and winner and _is_kana(old_text) != _is_kana(new_text):
                reason = "spelling"     # 一邊是漢字、一邊只有假名（一人／ひとり）：多半只是寫法不同
            elif a_key and winner and _same_reading(primary, start, end, new_text):
                reason = "same_reading"
            if reason is None:
                edits.append(Edit(start, end, old_text, new_text, voters))
            else:
                held.append(Held(old_text, new_text, voters, reason))
        prev = nxt
    return edits, held


def _clean_cut(pos: list[int], prev: int, nxt: int) -> bool:
    """[prev+1, nxt) 這段的邊界沒有把同一個原文字元拆開。"""
    if 0 <= prev < len(pos) - 1 and pos[prev] == pos[prev + 1]:
        return False
    if 0 < nxt < len(pos) and pos[nxt - 1] == pos[nxt]:
        return False
    return True


def apply_edits(text: str, edits: list[Edit]) -> str:
    for e in reversed(edits):
        text = text[:e.start] + e.new + text[e.end:]
    return text


def apply_edits_to_words(words: list, edits: list[Edit]) -> list:
    """
    把修改套用到詞的列表上（words 接起來就是修改用的原文）。每個字記得自己屬於哪個詞：
    換進來的字歸到被換掉的第一個字所屬的詞（插入時歸到前一個字的詞），詞的時間不變；整個被刪光的詞拿掉。
    """
    chars, owner = [], []
    for wi, w in enumerate(words):
        chars.extend(w.word)
        owner.extend([wi] * len(w.word))
    for e in reversed(edits):
        if e.start < e.end:
            who = owner[e.start]
        elif e.start > 0:
            who = owner[e.start - 1]
        else:
            who = owner[0] if owner else 0
        chars[e.start:e.end] = list(e.new)
        owner[e.start:e.end] = [who] * len(e.new)
    out, cur, cur_owner = [], [], None
    for ch, who in zip(chars, owner):
        if who != cur_owner and cur:
            out.append(Word(words[cur_owner].start, words[cur_owner].end, "".join(cur)))
            cur = []
        cur_owner = who
        cur.append(ch)
    if cur:
        out.append(Word(words[cur_owner].start, words[cur_owner].end, "".join(cur)))
    return [w for w in out if w.word.strip()] or out[:1]


def apply_crosscheck(segments: list[dict], hyps: list[dict], labels: dict[str, str], log_func, protect=()) -> dict:
    """
    segments：Whisper 的片段（原地修改文字與詞）；hyps：每個片段 {模型名稱: 結果 或 None}；labels：模型名稱 → 顯示用名稱；
    protect：不能改的詞（hotwords）。
    回傳統計 {"fixed", "edits", "same", "review", "unheard", "dropped"}。
    """
    stats = collections.Counter()
    review, fixes = [], []
    items = []   # 給 write_checklist 用：{"kind", "seg", "why", "before", "others"}
    keep = []
    for seg, others in zip(segments, hyps):
        available = {k: v for k, v in others.items() if v is not None}
        seg["cross"] = dict(available)
        text = seg["text"]
        a_key = normalize_key(text)
        when = format_timestamp(seg["start"])
        if not a_key or not available:
            keep.append(seg)
            continue
        if all(normalize_key(v) == a_key for v in available.values()):
            stats["same"] += 1
        shown_others = {labels.get(k, k): v for k, v in available.items()}
        heard = [k for k, v in available.items() if normalize_key(v)]
        if not heard and len(available) >= config.CROSS_MIN_VOTES:
            stats["unheard"] += 1
            if config.CROSS_DROP_UNHEARD:
                stats["dropped"] += 1
                log_func(f"[交叉比對] 刪除 [{when}] {text}（其他模型都聽不到任何字）")
                items.append({"kind": "dropped", "seg": seg, "why": "其他模型都聽不到任何字", "before": text,
                              "others": shown_others})
                continue
            if worth_reviewing(text):
                review.append(f"    [{when}]（其他模型都聽不到任何字，可能是幻覺）{text}")
                items.append({"kind": "review", "seg": seg, "why": "其他模型都聽不到任何字，可能是 Whisper 編出來的",
                              "before": text, "others": shown_others})
            keep.append(seg)
            continue

        words = seg.get("words")
        surface = "".join(w.word for w in words) if words else text
        edits, held = vote(surface, available, protect)
        if edits and not config.CROSS_AUTO_FIX:
            # 只建議：字幕維持 Whisper 的文字，建議的版本列進檢查清單
            suggested = apply_edits(surface, edits).strip()
            stats["suggested"] += 1
            stats["edits"] += len(edits)
            changes = "、".join(f"「{e.old}」→「{e.new}」" for e in edits)
            who = "、".join(labels.get(v, v) for v in edits[0].voters)
            fixes.append(f"    [{when}] {changes}（{who} 一致）\n        {text}\n      → {suggested}")
            items.append({"kind": "suggest", "seg": seg, "why": f"{changes}（{who} 一致）", "before": text,
                          "after": suggested, "others": shown_others})
        elif edits:
            new_surface = apply_edits(surface, edits)
            if words:
                seg["words"] = apply_edits_to_words(words, edits)
                seg["text"] = new_surface.strip()
            else:
                seg["text"] = new_surface
            seg["cross_fixed"] = True
            stats["fixed"] += 1
            stats["edits"] += len(edits)
            changes = "、".join(f"「{e.old}」→「{e.new}」" for e in edits)
            who = "、".join(labels.get(v, v) for v in edits[0].voters)
            fixes.append(f"    [{when}] {changes}（{who} 一致）\n        {text}\n      → {seg['text']}")
            items.append({"kind": "fixed", "seg": seg, "why": f"{changes}（{who} 一致）", "before": text,
                          "after": seg["text"], "others": shown_others})
        elif (max((similarity(text, v) for v in available.values()), default=1.0) < config.CROSS_REVIEW_SIM
              and worth_reviewing(text)):
            shown = "／".join(f"{k}：{v or '（沒聽到）'}" for k, v in shown_others.items())
            review.append(f"    [{when}]（跟其他模型差很多）{text}\n        {shown}")
            items.append({"kind": "review", "seg": seg, "why": "跟其他模型差很多", "before": text, "others": shown_others})
        for h in held:
            if h.reason == "too_long":
                review.append(f"    [{when}]（其他模型一致聽成「{h.new}」，差太多沒有自動改）{text}")
                items.append({"kind": "review", "seg": seg, "why": f"其他模型一致聽成「{h.new}」，差太多沒有自動改",
                              "before": text, "others": shown_others})
        keep.append(seg)
    segments[:] = keep

    if config.CROSS_AUTO_FIX:
        log_func(f"[交叉比對] 完成：{len(hyps)} 條中 {stats['same']} 條各模型完全一致，"
                 f"{stats['fixed']} 條依多數修正（共 {stats['edits']} 處）"
                 + (f"，{stats['dropped']} 條刪除" if stats["dropped"] else ""))
    else:
        log_func(f"[交叉比對] 完成：{len(hyps)} 條中 {stats['same']} 條各模型完全一致，"
                 f"{stats['suggested']} 條另外兩個模型一致聽成別的（共 {stats['edits']} 處，列在檢查清單的「建議修改」，字幕沒有改）"
                 + (f"，{stats['dropped']} 條刪除" if stats["dropped"] else ""))
    for line in fixes:
        log_func(line)
    if review:
        log_func(f"[交叉比對] 以下 {len(review)} 處建議檢查（字幕文字可能跟實際說的不一樣）：")
        for line in review[:30]:
            log_func(line)
        if len(review) > 30:
            log_func(f"    …還有 {len(review) - 30} 處，請看 whisper_app.log")
            for line in review[30:]:
                print(line)
    stats["review"] = len(review)
    result = dict(stats)
    result["items"] = items
    return result


def missed_speech(gaps: list, gap_hyps: list[dict], labels: dict[str, str]) -> list[dict]:
    """
    Whisper 沒有字幕的空白裡，其他模型聽到的話（給檢查清單的「可能漏掉的話」）。
    要聽到至少 CROSS_GAP_MIN_CHARS 個字（不算語助詞）；有兩個以上模型時要兩個都聽到，音樂上單一模型聽出來的假字才不會列進來。
    """
    items = []
    for span, hyp in zip(gaps, gap_hyps):
        available = {labels.get(k, k): v for k, v in hyp.items() if v is not None}
        if not available:
            continue
        heard = [v for v in available.values()
                 if len(_strip_long(normalize_key(v))) >= config.CROSS_GAP_MIN_CHARS and not _is_soft(normalize_key(v))]
        if len(heard) >= min(2, len(available)):
            items.append({"kind": "missing", "span": tuple(span), "why": "這段時間沒有字幕，但其他模型聽到了",
                          "others": available})
    return items


def fill_gaps(items: list[dict]) -> list[dict]:
    """
    把「可能漏掉的話」做成新的片段（給 pipeline 補進字幕）：用排在最前面、有聽到話的模型的文字（others 的順序就是
    CROSS_MODELS 的順序）。詞用 janome 斷（沒裝就一個字一個詞），時間先平均分配在那段空白裡，之後對齊會換成實際的時間。
    在 item 裡記下 seg 與 filled_from，檢查清單才找得到補上的字幕編號。回傳新的片段。
    """
    new = []
    for item in items:
        if item["kind"] != "missing":
            continue
        picked = next(((k, v.strip()) for k, v in item["others"].items()
                       if v and len(_strip_long(normalize_key(v))) >= config.CROSS_GAP_MIN_CHARS
                       and not _is_soft(normalize_key(v))), None)
        if picked is None:
            continue
        label, text = picked
        start, end = item["span"]
        seg = {"start": start, "end": end, "text": text, "words": _even_words(text, start, end), "gap_fill": True}
        item["seg"], item["filled_from"] = seg, label
        new.append(seg)
    return new


def _even_words(text: str, start: float, end: float) -> list:
    from .splitter import _get_janome   # 有 hotwords 字典的那一個
    tok = _get_janome()
    pieces = [t.surface for t in tok.tokenize(text)] if tok is not None else list(text)
    total = max(sum(len(p) for p in pieces), 1)
    words, pos = [], 0
    for p in pieces:
        t0 = start + (end - start) * pos / total
        pos += len(p)
        words.append(Word(t0, start + (end - start) * pos / total, p))
    return words


def worth_reviewing(text: str) -> bool:
    """太短（CROSS_REVIEW_MIN_CHARS）或只有感嘆詞／語助詞的字幕不列進建議檢查：其他模型在這種地方本來就各聽各的。"""
    key = _strip_long(normalize_key(text))
    return len(key) >= config.CROSS_REVIEW_MIN_CHARS and not _is_soft(key)


def _display_width(text: str) -> int:
    """畫面上的寬度：全形字（中日文）算 2 格，清單裡的冒號才對得齊。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def checklist_path(srt_path) -> Path:
    srt_path = Path(srt_path)
    return srt_path.with_name(srt_path.stem + "_check.txt")


def write_checklist(srt_path, items: list[dict], segments: list[dict], subs: list[dict], media_name: str):
    """
    在字幕檔旁邊寫一份「<字幕檔名>_check.txt」：建議檢查的地方（附 SRT 編號、時間、三個模型的版本），
    以及自動修改過的地方。segments 是最後的 Whisper 片段（拆分前），subs 是真正寫進 SRT 的字幕（含開頭空白字幕），
    編號才會跟 SRT 一致。沒有任何項目時不寫，並刪掉上一次留下的舊清單（免得看到過時的內容）。回傳寫出的路徑或 None。
    """
    path = checklist_path(srt_path)
    if not items:
        path.unlink(missing_ok=True)
        return None
    index = {id(seg): i for i, seg in enumerate(segments)}
    numbers, starts = {}, {}
    for no, sub in enumerate(subs, start=1):
        for src in sub.get("srcs") or ([sub["src"]] if sub.get("src") is not None else []):
            numbers.setdefault(src, []).append(no)
            starts.setdefault(src, sub["start"])

    def gap_label(span) -> str:
        """空白在哪兩條字幕之間（給「可能漏掉的話」）。"""
        k = sum(1 for sub in subs if sub["start"] < span[0])
        return "#1 之前" if k == 0 else f"#{k} 之後" if k == len(subs) else f"#{k}～#{k + 1} 之間"

    def entry(item: dict) -> list[str]:
        if item["kind"] == "missing":
            i = index.get(id(item["seg"])) if item.get("seg") is not None else None
            nos = numbers.get(i, []) if i is not None else []
            if nos:   # 已經補進字幕：標出補上的字幕編號
                label = f"#{nos[0]}" if len(nos) == 1 else f"#{nos[0]}～{nos[-1]}"
                lines = [f"{label}  {format_timestamp(starts[i])}  已補進字幕（用 {item['filled_from']} 的文字，請確認；"
                         f"音樂上聽出來的雜訊請刪掉）"]
            else:
                lines = [f"{gap_label(item['span'])}  {format_timestamp(item['span'][0])} ～ {format_timestamp(item['span'][1])}"]
            width = max(_display_width(n) for n in item["others"])
            for name, text in item["others"].items():
                lines.append(f"    {name + ' ' * (width - _display_width(name))}：{text or '（沒聽到）'}")
            return lines + [""]
        i = index.get(id(item["seg"]))
        nos = numbers.get(i, []) if i is not None else []
        label = "（已刪除）" if not nos else f"#{nos[0]}" if len(nos) == 1 else f"#{nos[0]}～{nos[-1]}"
        start = starts.get(i, item["seg"]["start"]) if i is not None else item["seg"]["start"]
        lines = [f"{label}  {format_timestamp(start)}  {item['why']}"]
        after_name = {"fixed": "改成", "suggest": "建議"}.get(item["kind"])
        names = ["原本", after_name] if after_name else ["Whisper"]
        width = max(_display_width(n) for n in names + list(item["others"]))
        pad = lambda n: n + " " * (width - _display_width(n))   # noqa: E731
        if after_name:
            lines.append(f"    {pad('原本')}：{item['before']}")
            lines.append(f"    {pad(after_name)}：{item['after']}")
        else:
            lines.append(f"    {pad('Whisper')}：{item['before']}")
        for name, text in item["others"].items():
            lines.append(f"    {pad(name)}：{text or '（沒聽到）'}")
        return lines + [""]

    groups = [("建議檢查（字幕文字可能跟實際說的不一樣）", [x for x in items if x["kind"] == "review"]),
              ("可能漏掉的話（這段時間沒有字幕，但其他模型聽到了）", [x for x in items if x["kind"] == "missing"]),
              ("建議修改（另外兩個模型一致，跟 Whisper 不同；字幕沒有改，要不要改請自己判斷）",
               [x for x in items if x["kind"] == "suggest"]),
              ("已自動修改（另外兩個模型一致，跟 Whisper 不同）", [x for x in items if x["kind"] == "fixed"]),
              ("已刪除（其他模型都聽不到任何字）", [x for x in items if x["kind"] == "dropped"])]
    out = [f"交叉比對檢查清單：{media_name}", f"字幕檔：{Path(srt_path).name}",
           "（# 後面是字幕檔裡的編號，時間是那條字幕開始的時間）", ""]
    for title, group in groups:
        if group:
            out += [f"■ {title}：{len(group)} 處", ""]
            for item in sorted(group, key=lambda x: x["span"][0] if "span" in x else x["seg"]["start"]):
                out += entry(item)
    path.write_text("\n".join(out), encoding="utf-8-sig")   # 有 BOM：舊版記事本也不會變亂碼
    return path
