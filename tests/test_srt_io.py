"""SRT 讀寫：時間格式、各種編碼、多行字幕、空白字幕、寫檔時的備份與原子寫入。"""
import os
import time

import pytest

from whisper_app import config, srt_io


@pytest.mark.parametrize("seconds, expected", [
    (0, "00:00:00,000"), (3661.5, "01:01:01,500"), (59.9996, "00:01:00,000"),
    (-1, "00:00:00,000"),                      # 負數當作 0
    (36000.25, "10:00:00,250"),
])
def test_format_timestamp(seconds, expected):
    assert srt_io.format_timestamp(seconds) == expected


def test_parse_srt_basic_multiline_and_blank_cue(tmp_path):
    path = tmp_path / "a.srt"
    path.write_bytes("1\r\n00:00:01,000 --> 00:00:02,500\r\nこんにちは\r\n世界\r\n\r\n"
                     "2\r\n00:00:03,000 --> 00:00:04,000\r\n​\r\n\r\n"
                     "3\r\n00:01:00.5 --> 00:01:02.25\r\nおわり\r\n".encode("utf-8-sig"))
    assert srt_io.parse_srt(path) == [
        {"start": 1.0, "end": 2.5, "text": "こんにちは\n世界"},   # 多行字幕保留換行
        {"start": 3.0, "end": 4.0, "text": "​"},
        {"start": 60.5, "end": 62.25, "text": "おわり"},           # 也認得用「.」當小數點的時間
    ]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp932"])
def test_parse_srt_encodings(tmp_path, encoding):
    path = tmp_path / "enc.srt"
    path.write_bytes("1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n".encode(encoding))
    assert srt_io.parse_srt(path) == [{"start": 1.0, "end": 2.0, "text": "こんにちは"}]


def test_parse_srt_ignores_garbage_blocks(tmp_path):
    path = tmp_path / "g.srt"
    path.write_text("這不是字幕\n\n1\n00:00:01,000 --> 00:00:02,000\nok\n", encoding="utf-8")
    assert [s["text"] for s in srt_io.parse_srt(path)] == ["ok"]


def test_write_then_parse_roundtrip(tmp_path):
    subs = [{"start": 0, "end": 1.5, "text": "x\ny"}, {"start": 2, "end": 3.25, "text": "z"}]
    path = tmp_path / "o.srt"
    srt_io.write_srt(path, subs)
    assert path.read_bytes() == b"1\n00:00:00,000 --> 00:00:01,500\nx\ny\n\n2\n00:00:02,000 --> 00:00:03,250\nz\n\n"
    assert srt_io.parse_srt(path) == subs


# ---------------- 寫檔：原子寫入與備份 ----------------
OLD = [{"start": 0, "end": 1, "text": "手動改過的字幕"}]
NEW = [{"start": 0, "end": 1, "text": "重新轉錄的字幕"}]


@pytest.fixture
def folder(tmp_path):
    """只放這個測試寫出來的檔案的空資料夾（tmp_path 裡還有 conftest 建好的 out／sep）。"""
    d = tmp_path / "srt"
    d.mkdir()
    return d


def stamp(ts: float) -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(ts))


def test_overwriting_a_different_file_keeps_the_old_one_as_a_backup(folder):
    path = folder / "o.srt"
    srt_io.write_srt(path, OLD)
    old_bytes, mtime = path.read_bytes(), 1_700_000_000
    os.utime(path, (mtime, mtime))
    logs = []
    srt_io.write_srt(path, NEW, logs.append)
    backup = folder / f"o.srt.{stamp(mtime)}.bak"                       # 備份名稱記的是舊檔最後寫入的時間
    assert backup.read_bytes() == old_bytes and "重新轉錄" in path.read_text(encoding="utf-8")
    assert len(logs) == 1 and "o.srt" in logs[0] and backup.name in logs[0] and "備份" in logs[0]
    assert sorted(p.name for p in folder.iterdir()) == sorted(["o.srt", backup.name])      # 沒有留下 .tmp


def test_rewriting_identical_content_makes_no_backup(folder):
    path = folder / "o.srt"
    srt_io.write_srt(path, NEW)
    logs = []
    srt_io.write_srt(path, NEW, logs.append)
    assert [p.name for p in folder.iterdir()] == ["o.srt"] and logs == []


def test_backups_with_the_same_timestamp_do_not_overwrite_each_other(folder):
    """連續覆蓋好幾次，每一份舊的都要留下來（不然第三次會蓋掉第一次手動修過的版本）。"""
    path, mtime = folder / "o.srt", 1_700_000_000
    versions = ["第一版", "第二版", "第三版"]
    for text in versions:
        srt_io.write_srt(path, [{"start": 0, "end": 1, "text": text}])
        os.utime(path, (mtime, mtime))                                    # 每一版的修改時間都一樣
    kept = sorted(p.read_text(encoding="utf-8").split("\n")[2] for p in folder.glob("o.srt.*.bak"))
    assert kept == ["第一版", "第二版"] and path.read_text(encoding="utf-8").split("\n")[2] == "第三版"
    assert sorted(p.name for p in folder.glob("o.srt.*.bak")) == [f"o.srt.{stamp(mtime)}-2.bak", f"o.srt.{stamp(mtime)}.bak"]


def test_backup_can_be_turned_off(folder, monkeypatch):
    monkeypatch.setattr(config, "BACKUP_EXISTING_OUTPUT", False)
    path = folder / "o.srt"
    srt_io.write_srt(path, OLD)
    srt_io.write_srt(path, NEW)
    assert [p.name for p in folder.iterdir()] == ["o.srt"] and "重新轉錄" in path.read_text(encoding="utf-8")


def test_a_failure_while_writing_leaves_the_existing_file_untouched(folder):
    """寫到一半出錯（這裡是第二條少了 end）：原本的檔案要原封不動，也不能留下半個暫存檔或備份。"""
    path = folder / "o.srt"
    srt_io.write_srt(path, OLD)
    before = path.read_bytes()
    with pytest.raises(KeyError):
        srt_io.write_srt(path, [{"start": 0, "end": 1, "text": "好"}, {"start": 2, "text": "壞"}])
    assert path.read_bytes() == before and [p.name for p in folder.iterdir()] == ["o.srt"]


def test_a_failure_for_a_new_file_leaves_nothing_behind(folder):
    path = folder / "o.srt"
    with pytest.raises(KeyError):
        srt_io.write_srt(path, [{"start": 0, "text": "壞"}])
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("text, blank", [("​ \n", True), ("", True), ("﻿⁠", True), ("あ", False), (" a ", False)])
def test_is_blank_text(text, blank):
    assert srt_io.is_blank_text(text) is blank


def test_add_leading_blank_inserts_until_first_subtitle():
    subs, logs = [{"start": 2.0, "end": 3.0, "text": "a"}], []
    srt_io.add_leading_blank(subs, logs.append)
    assert subs[0] == {"start": 0.0, "end": 2.0, "text": "​"} and subs[1]["text"] == "a"
    assert "00:00:02,000" in logs[0]


def test_add_leading_blank_starts_at_the_timeline_origin():
    """時間軸從 01:00:00 開始的字幕：空白字幕從那裡開始，不是從 0（不然是一條長一小時的空白字幕）。"""
    subs = [{"start": 3603.5, "end": 3605.0, "text": "a"}]
    logs = []
    srt_io.add_leading_blank(subs, logs.append, origin=3600.0)
    assert (subs[0]["start"], subs[0]["end"]) == (3600.0, 3603.5) and "01:00:00,000 --> 01:00:03,500" in logs[0]
    subs = [{"start": 3600.0, "end": 3601.0, "text": "a"}]                # 一開始就有字幕：不用插
    srt_io.add_leading_blank(subs, logs.append, origin=3600.0)
    assert len(subs) == 1


def test_add_leading_blank_skipped_when_already_at_start():
    subs, logs = [{"start": 0.01, "end": 3.0, "text": "a"}], []
    srt_io.add_leading_blank(subs, logs.append)
    assert len(subs) == 1 and "不需要" in logs[0]


def test_add_leading_blank_empty_list_is_noop():
    subs = []
    srt_io.add_leading_blank(subs, lambda m: None)
    assert subs == []
