"""處理單一檔案的完整流程:（可選）人聲分離 → 轉錄 →（可選）交叉比對 →（可選）對齊 → 拆分 → 輸出 SRT；以及只對齊現有 SRT。"""

from __future__ import annotations

import os
import traceback
from pathlib import Path

from . import config, runtime
from .aligner import run_alignment
from .cross_asr import backend_label, find_gaps, run_cross_asr
from .crosscheck import apply_crosscheck, checklist_path, fill_gaps, missed_speech, write_checklist
from .jobs import JOBS, JobCancelled
from .models import Word
from .separation import separate_vocals
from .splitter import _ensure_min_display, merge_fragments, split_boundary_mode, split_segment
from .srt_io import add_leading_blank, format_timestamp, is_blank_text, parse_srt, write_srt
from .stage_timer import StageTimer
from .timing import apply_alignment, extend_end_to_next, finalize_aligned_timing, report_alignment
from .devices import gpu_memory_gb, low_vram
from .transcribe import (build_hotwords, fall_back_to_cpu, get_model, is_gpu_library_error, looks_like_hallucination,
                         release_gpu)


def align_existing_srt(srt_path: str, media_path: str,
                       log_func, progress_func, add_blank: bool = True) -> str:
    """只對齊：讀取現有 SRT 的文字與大略時間，用影片音訊重新校正時間戳，不跑 Whisper，也不做人聲分離。"""
    srt_path = Path(srt_path)
    media_path = Path(media_path)
    timer = StageTimer()

    log_func(f"\n=== 只對齊時間戳：{srt_path.name} ===")
    log_func(f"對應影片／音訊：{media_path}")

    segments = parse_srt(srt_path)
    # 之前加的開頭空白字幕（或其他看不到字的字幕）沒東西可對齊，先拿掉；需要的話最後再重新加
    n_blank = sum(1 for seg in segments if is_blank_text(seg["text"]))
    segments = [seg for seg in segments if not is_blank_text(seg["text"])]
    if not segments:
        raise ValueError("SRT 裡沒有讀到任何字幕（格式可能不正確）")
    log_func(f"讀到 {len(segments)} 條字幕"
             + (f"（另有 {n_blank} 條空白字幕，已略過）" if n_blank else ""))
    timer.lap("讀取字幕")

    # 只對齊不做人聲分離：直接用影片／音訊本身（不管視窗上有沒有勾「先用 Demucs 分離人聲」）
    JOBS.check()

    # detect_offset：剪輯軟體匯出的字幕常從 01:00:00 開始，整個差一小時；偵測到就先扣掉再對齊，輸出維持原本的時間軸
    result = run_alignment(str(media_path), segments, log_func, progress_func, detect_offset=True)
    timer.lap("對齊（含解碼音訊）")
    apply_alignment(segments, result, log_func)
    # 輸出用另一份，檢查報告才看得到後處理（提早出現、防重疊）之前的對齊時間
    subs = [{"start": seg["start"], "end": seg["end"], "text": seg["text"],
             "src": i, "aligned": seg["aligned"]} for i, seg in enumerate(segments)]
    finalize_aligned_timing(subs, result["duration"])
    extend_end_to_next(subs)
    if add_blank:
        add_leading_blank(subs, log_func, origin=result["offset"])
    report_alignment(segments, subs, log_func)
    timer.lap("整理時間與檢查報告")

    JOBS.check()
    align_tag = "_align" if config.ALIGN_REFINE else "_align_ctc"  # 關掉聲音微調的版本不會蓋掉微調版，方便比較
    output_path = os.path.join(runtime.output_dir, f"{srt_path.stem}{align_tag}.srt")
    write_srt(output_path, subs, log_func)
    timer.lap("寫入檔案")
    progress_func(1.0)
    timer.report(log_func, srt_path.name, audio_sec=result["duration"] - result["offset"])
    log_func(f"=== 完成，對齊後字幕已儲存：{output_path} ===\n")
    return output_path


def process_file(file_path: str, use_sep: bool, use_align: bool, use_split: bool,
                  hotword_list: list[str],
                  log_func, progress_func, add_blank: bool = True, use_cross: bool = False,
                  hotword_readings: dict | None = None) -> str:
    """
    處理單一檔案：（可選）人聲分離 -> 轉錄 ->（可選）交叉比對 ->（可選）時間戳對齊 -> 輸出 SRT，回傳輸出檔案路徑。
    hotword_readings：視窗上臨時加的 hotwords 的讀音（{詞: [讀音, ...]}），交叉比對的 Haas 用。
    """
    input_path = Path(file_path)
    base = input_path.stem  # 用原始檔名作為輸出檔名的基礎，取代固定的 "abc"
    timer = StageTimer()    # 每個階段花了幾秒，最後在日誌印一份總表

    sep_tag = "sep" if use_sep else "nosep"

    log_func(f"\n=== 開始處理：{input_path.name} ===")
    log_func(
        f"設定：模型 = {config.WHISPER_MODEL}、人聲分離 = {'是' if use_sep else '否'}、"
        f"時間戳對齊 = {'是' if use_align else '否'}、自動拆分 = {'是' if use_split else '否'}"
        + (f"、交叉比對 = {'＋'.join(backend_label(n) for n in config.CROSS_MODELS)}" if use_cross else "")
    )
    if low_vram():
        gb = gpu_memory_gb()
        log_func(f"省顯存模式{f'（顯示卡顯存 {gb:g} GB）' if gb else ''}：Whisper 轉錄完先讓出顯存，交叉比對的模型用完也讓出顯存")

    # 有做人聲分離時，分離佔進度條的前一段，轉錄與對齊縮進剩下的部分
    overall_progress = progress_func
    if use_sep:
        transcribe_input = separate_vocals(
            str(input_path), runtime.separation_work_dir, log_func,
            device=config.SEPARATION_DEVICE, model_name=config.SEPARATION_MODEL,
            segment=config.SEPARATION_SEGMENT,
            progress_func=lambda frac: overall_progress(config.SEPARATION_PROGRESS_SHARE * frac),
        )
        progress_func = lambda frac: overall_progress(
            config.SEPARATION_PROGRESS_SHARE + (1 - config.SEPARATION_PROGRESS_SHARE) * frac)
        timer.lap("人聲分離")
    else:
        transcribe_input = str(input_path)
    JOBS.check()

    # hotwords 由前端勾選傳入；每部影片出場的人不同，只放這次用得到的詞
    hotwords = build_hotwords(hotword_list)
    log_func(f"本次使用的 hotwords：{hotwords if hotwords else '（無）'}")

    # 要做對齊時，對齊佔進度條最後 20%；交叉比對佔它前面的 CROSS_PROGRESS_SHARE；剩下的都是轉錄
    align_weight = 0.2 if use_align else 0.0
    cross_weight = config.CROSS_PROGRESS_SHARE if use_cross else 0.0
    transcribe_weight = 1.0 - align_weight - cross_weight

    def run_whisper():
        """載入模型並轉錄，回傳 (Whisper 原本的片段（還沒拆）, 音訊資訊)。"""
        # 載入模型、解碼音訊、轉錄每一段都是停不下來的呼叫：用可中斷的方式等，按取消才能馬上反應
        model = JOBS.run_interruptibly(get_model, log_func)
        timer.lap("載入 Whisper 模型")
        segments, info = JOBS.run_interruptibly(
            model.transcribe,
            transcribe_input,
            **config.TRANSCRIBE_OPTIONS,
            word_timestamps=use_split,  # 拆分需要每個詞的時間
            hotwords=hotwords or None,
        )
        timer.lap("解碼音訊與 VAD")   # model.transcribe() 在回傳前就解碼完整段音訊、跑完 VAD；真正的解碼在下面的迴圈裡

        log_func(f"轉錄來源: {transcribe_input}")
        log_func(f"音訊總長度: {info.duration:.2f} 秒")
        log_func(f"VAD 後語音長度: {info.duration_after_vad:.2f} 秒")

        total = max(info.duration, 0.01)
        raw = []
        for segment in JOBS.iter_interruptibly(segments):  # Whisper 是在這個迴圈裡一段一段轉錄的；按取消不用等它做完手上這段
            JOBS.check()
            text = segment.text.strip()
            no_speech = getattr(segment, "no_speech_prob", None)
            if looks_like_hallucination(text, no_speech, getattr(segment, "avg_logprob", None)):
                shown = f"，無語音機率 {no_speech:.2f}" if no_speech is not None else ""
                log_func(f"[幻覺過濾] 略過 [{format_timestamp(segment.start)}] {text}{shown}")
                progress_func(min(segment.end / total, 1.0) * transcribe_weight)
                continue
            words = ([Word(w.start, w.end, w.word) for w in segment.words]
                     if use_split and segment.words else None)
            raw.append({"start": segment.start, "end": segment.end, "text": text, "words": words})
            log_func(f"[{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}] {text}")
            progress_func(min(segment.end / total, 1.0) * transcribe_weight)
        timer.lap("Whisper 轉錄")
        return raw, info

    try:
        raw, info = run_whisper()
    except Exception as e:
        # GPU 的函式庫（cuBLAS／cuDNN）載不進來：真正用到 GPU 時才會發現，所以在這裡接住，改用 CPU 整個重來
        if not is_gpu_library_error(e) or not fall_back_to_cpu(e, log_func):
            raise
        JOBS.check()
        progress_func(0.0)
        raw, info = run_whisper()
    if low_vram():
        release_gpu(log_func)   # 顯存小：交叉比對、對齊（以及下一個檔案的人聲分離）要用顯存

    # 交叉比對：另外兩個模型再聽一次，多數決修正 Whisper 聽錯的字（要在對齊之前做，對齊才會用修正後的文字）
    cross_used = False
    cross_items = None   # 交叉比對有跑完時：要寫進檢查清單的項目
    if use_cross and raw:
        # 補聽空白：Whisper 沒有字幕的地方也讓其他模型聽一次（邊彈琴邊說話、小聲的對話常被漏掉）
        gaps = find_gaps(raw, info.duration) if config.CROSS_GAP_SCAN else []
        if gaps:
            log_func(f"[交叉比對] 另外補聽 {len(gaps)} 段沒有字幕的空白（共 {sum(e - s for s, e in gaps):.0f} 秒）")
        try:
            hyps, used = run_cross_asr(
                transcribe_input, raw, hotword_list, log_func,
                lambda frac: progress_func(transcribe_weight + cross_weight * frac),
                gaps=gaps, readings=hotword_readings,
            )
            hyps, gap_hyps = hyps[:len(raw)], hyps[len(raw):]
        except JobCancelled:
            raise
        except Exception as e:
            traceback.print_exc()
            log_func(f"!!! [交叉比對] 失敗：{e}（這次先輸出 Whisper 原本的文字）")
        else:
            if used:
                if len(used) < config.CROSS_MIN_VOTES:
                    log_func(f"[交叉比對] 只有 {len(used)} 個模型可以用，這次只列出差異、不提出修改"
                             f"（至少要 {config.CROSS_MIN_VOTES} 個模型寫法一致）")
                labels = {n: backend_label(n) for n in used}
                cross_items = apply_crosscheck(raw, hyps, labels, log_func, protect=hotword_list)["items"]
                missed = missed_speech(gaps, gap_hyps, labels)
                cross_items += missed
                added = fill_gaps(missed) if config.CROSS_GAP_INSERT else []
                if added:
                    # 補進字幕：放回時間順序，接下來跟其他片段一起對齊、拆分
                    raw.extend(added)
                    raw.sort(key=lambda s: s["start"])
                if gaps:
                    log_func(f"[交叉比對] 空白裡可能漏掉的話：{len(missed)} 段"
                             + (f"，已補進字幕 {len(added)} 段（檢查清單標出了補上的字幕編號，請確認）" if added
                                else "（列在檢查清單）" if missed else ""))
                    for item in missed[:10]:
                        heard = "／".join(f"{k}：{v}" for k, v in item["others"].items())
                        log_func(f"    [{format_timestamp(item['span'][0])}] {heard}")
                    if len(missed) > 10:
                        log_func(f"    …還有 {len(missed) - 10} 段，請看檢查清單")
                cross_used = len(used) >= config.CROSS_MIN_VOTES
        timer.lap("交叉比對")
        JOBS.check()

    # 先對齊 Whisper 原本的整段（文字長對得穩），順便拿到每個詞的精確時間
    align_result = None
    if use_align and raw:
        log_func("[對齊] 開始校正時間戳…")
        try:
            align_result = run_alignment(
                transcribe_input, raw, log_func,
                lambda frac: progress_func(transcribe_weight + cross_weight + align_weight * frac),
            )
        except JobCancelled:
            raise
        except Exception as e:
            traceback.print_exc()
            log_func(f"!!! [對齊] 失敗：{e}（這次先輸出未對齊的字幕）")
        if align_result is not None:
            apply_alignment(raw, align_result, log_func)
        timer.lap("對齊")

    # 再拆：有對齊的片段用 wav2vec2 的詞時間判斷停頓，沒對齊的用 Whisper 的詞時間
    subs = []
    for i, seg in enumerate(raw):
        if use_split:
            pieces = split_segment(seg)
        else:
            pieces = [{"start": seg["start"], "end": seg["end"], "text": seg["text"]}]
        for piece in pieces:
            piece["src"] = i
            piece["aligned"] = seg.get("aligned", False)
        if len(pieces) > 1:
            log_func(f"[拆分] {seg['text']}\n    → " + " ／ ".join(p["text"] for p in pieces))
        subs.extend(pieces)
    if use_split and config.MERGE_FRAGMENTS:
        # Whisper 自己把一句話分成兩段時，split_segment 看不到：拆完後再把跨片段的交界接回去
        subs, merge_notes = merge_fragments(subs)
        for note in merge_notes:
            log_func(f"[合併] {note}")
    if use_split:
        log_func(f"[拆分] Whisper 原本 {len(raw)} 段 → 拆成 {len(subs)} 條字幕"
                 f"（切點判斷：{split_boundary_mode()}）")

    if align_result is not None:
        finalize_aligned_timing(subs, align_result["duration"])
    elif use_split:
        _ensure_min_display(subs)
    extend_end_to_next(subs)
    if add_blank:
        add_leading_blank(subs, log_func)
    if align_result is not None:
        report_alignment(raw, subs, log_func)  # 插完空白字幕再列，編號才跟 SRT 一致
    timer.lap("拆分、合併與整理時間")

    align_tag = ("_align" if config.ALIGN_REFINE else "_align_ctc") if align_result is not None else ""
    JOBS.check()
    split_tag = "" if use_split else "_nosplit"  # 有沒有拆分的版本不會互相覆蓋
    cross_tag = "_cross" if cross_used else ""    # 有交叉比對修正的版本也不會蓋掉只用 Whisper 的
    output_filename = f"{base}_{config.WHISPER_MODEL}_{sep_tag}{cross_tag}{align_tag}{split_tag}.srt"
    output_path = os.path.join(runtime.output_dir, output_filename)
    write_srt(output_path, subs, log_func)
    if cross_items is not None and config.CROSS_CHECKLIST:
        # SRT 寫好之後才寫清單：編號要跟最後的字幕檔一致（拆分、合併、開頭空白字幕都算進去）
        checklist = write_checklist(output_path, cross_items, raw, subs, input_path.name)
        if checklist:
            log_func(f"[交叉比對] 檢查清單已儲存：{checklist}")
        else:
            log_func(f"[交叉比對] 沒有需要檢查的地方（不另外輸出 {checklist_path(output_path).name}）")
    timer.lap("寫入檔案")

    progress_func(1.0)
    timer.report(log_func, input_path.name, audio_sec=info.duration)
    log_func(f"=== 完成，字幕已儲存：{output_path} ===\n")
    return output_path
