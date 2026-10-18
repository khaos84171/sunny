"""各階段耗時的記錄與報表。"""
from whisper_app.stage_timer import StageTimer


class Clock:
    """可以手動撥快的時鐘，測試不用真的等。"""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_each_lap_measures_the_time_since_the_previous_one():
    clock = Clock()
    timer = StageTimer(clock)
    clock.advance(2.5)
    timer.lap("轉錄")
    clock.advance(0.5)
    timer.lap("對齊")
    assert timer.laps == {"轉錄": 2.5, "對齊": 0.5} and timer.total == 3.0


def test_the_same_stage_recorded_twice_adds_up():
    clock = Clock()
    timer = StageTimer(clock)
    for seconds in (1.0, 2.0):
        clock.advance(seconds)
        timer.lap("對齊")
    assert timer.laps == {"對齊": 3.0}


def test_report_lists_every_stage_with_its_share_and_the_ratio_to_the_audio(capsys):
    clock = Clock()
    timer = StageTimer(clock)
    clock.advance(75)
    timer.lap("Whisper 轉錄")
    clock.advance(25)
    timer.lap("對齊")
    logs = []
    timer.report(logs.append, "影片.mp4", audio_sec=200.0)
    assert len(logs) == 1                                                  # 一次寫完，視窗上才不會被其他訊息夾在中間
    lines = logs[0].split("\n")
    assert lines[0] == "[耗時] 影片.mp4：共 100.0 秒（音訊 200 秒，處理時間是音訊長度的 0.50 倍）"
    assert lines[1:] == ["    Whisper 轉錄：75.0 秒（75%）", "    對齊：25.0 秒（25%）"]
    assert logs[0] in capsys.readouterr().out                              # 同時留一份在 log 檔（stdout 導向那裡）


def test_report_without_audio_length_omits_the_ratio():
    timer = StageTimer(Clock())
    timer.lap("寫入檔案")
    logs = []
    timer.report(logs.append, "a.srt")
    assert logs[0].split("\n")[0] == "[耗時] a.srt：共 0.0 秒"             # 全部 0 秒也不會除以零
    assert "0%" in logs[0]


def test_report_with_no_stage_recorded_logs_nothing(capsys):
    logs = []
    StageTimer(Clock()).report(logs.append, "a.srt", audio_sec=10.0)
    assert logs == [] and capsys.readouterr().out == ""
