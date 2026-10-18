"""SRT 字幕檔的讀寫，以及開頭空白字幕。"""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

from . import config


def format_timestamp(seconds: float) -> str:
    """將秒數轉換為 SRT 標準時間格式 HH:MM:SS,mmm"""
    total_ms = int(round(max(seconds, 0.0) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, milliseconds = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


_SRT_TIME_RE = re.compile(
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
)


def _srt_time_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _read_text_any_encoding(path: Path) -> str:
    """字幕檔可能是 UTF-8（含 BOM）、UTF-16、Shift-JIS 或 Big5，依序嘗試。"""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "cp932", "cp950"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_srt(path) -> list[dict]:
    """讀取 SRT，回傳 [{"start", "end", "text"}, ...]；多行字幕保留換行。"""
    text = _read_text_any_encoding(Path(path)).replace("\r\n", "\n").replace("\r", "\n")
    segments = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            m = _SRT_TIME_RE.search(line)
            if m:
                g = m.groups()
                segments.append({
                    "start": _srt_time_to_sec(*g[:4]),
                    "end": _srt_time_to_sec(*g[4:]),
                    "text": "\n".join(l.strip() for l in lines[i + 1:] if l.strip()),
                })
                break
    return segments


_INVISIBLE_RE = re.compile(r"[\s\u200b\u200c\u200d\u2060\ufeff]")


def is_blank_text(text: str) -> bool:
    """只有空白或零寬字元（看不到任何字）的字幕文字。"""
    return not _INVISIBLE_RE.sub("", text)


def add_leading_blank(subs: list[dict], log_func, origin: float = 0.0) -> None:
    """
    在最前面插入一條從 00:00:00,000 開始、到第一句字幕出現為止的空白字幕（原地修改）。
    結束點剛好是第一句的起點，不會蓋到任何字幕。
    origin = 時間軸的起點：字幕來自時間軸從 01:00:00 開始的剪輯軟體時，空白字幕從那裡開始，不是從 0。
    """
    if not subs:
        return
    first_start = min(sub["start"] for sub in subs)
    if first_start - origin < config.LEADING_BLANK_MIN_SEC:
        log_func("第一句字幕從影片開頭就開始了，不需要插入空白字幕")
        return
    subs.insert(0, {"start": origin, "end": first_start, "text": config.LEADING_BLANK_TEXT})
    log_func(f"已在最前面插入空白字幕（{format_timestamp(origin)} --> {format_timestamp(first_start)}）")


def _backup_path(path: Path) -> Path:
    """舊檔的備份位置：<檔名>.<舊檔最後修改時間>.bak；同一秒已經有了就加 -2、-3…，每一份舊的都留得下來。"""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(path.stat().st_mtime))
    backup = path.with_name(f"{path.name}.{stamp}.bak")
    n = 1
    while backup.exists():
        n += 1
        backup = path.with_name(f"{path.name}.{stamp}-{n}.bak")
    return backup


def write_srt(path, segments: list[dict], log_func=None):
    """
    寫出 SRT。先寫到暫存檔，寫完才換成正式檔名：中途出錯或當掉不會留下寫到一半的字幕，原本的檔案也不會被弄壞。
    目標檔已經存在而且內容不一樣時，先備份舊的（config.BACKUP_EXISTING_OUTPUT），再換成新的。
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for idx, seg in enumerate(segments, start=1):
                f.write(
                    f"{idx}\n{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}\n"
                    f"{seg['text']}\n\n"
                )
        if config.BACKUP_EXISTING_OUTPUT and path.is_file() and path.read_bytes() != tmp.read_bytes():
            backup = _backup_path(path)
            shutil.copy2(path, backup)   # 用複製：備份好之前，正式檔名一直是完整的檔案
            if log_func:
                log_func(f"注意：{path.name} 已經存在，舊的先備份成 {backup.name}")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass   # 清不掉暫存檔不要蓋掉真正的錯誤
        raise
