"""記錄處理流程每個階段花了幾秒，結束時在日誌印一份總表，看得出哪個階段最慢。"""

from __future__ import annotations

import time


class StageTimer:
    """
    lap("名稱")：從上一次 lap（或建立計時器）到現在花的時間，記在這個名稱底下。
    沒執行到的階段（例如沒勾的選項）不會出現；同一個名稱記好幾次會加總。
    """

    def __init__(self, clock=time.perf_counter):
        self._clock = clock
        self._last = clock()
        self.laps: dict[str, float] = {}

    def lap(self, name: str) -> None:
        now = self._clock()
        self.laps[name] = self.laps.get(name, 0.0) + (now - self._last)
        self._last = now

    @property
    def total(self) -> float:
        return sum(self.laps.values())

    def report(self, log_func, label: str, audio_sec: float | None = None) -> None:
        """
        把每個階段的秒數與佔比寫進日誌。label = 這份報表是哪個檔案的；audio_sec = 音訊長度（有的話一併算出處理時間是它的幾倍）。
        視窗上的日誌不會寫進 log 檔，所以另外 print 一份：視窗關掉之後還查得到，也能跨幾次執行比較。
        """
        if not self.laps:
            return
        total = self.total
        head = f"[耗時] {label}：共 {total:.1f} 秒"
        if audio_sec and audio_sec > 0:
            head += f"（音訊 {audio_sec:.0f} 秒，處理時間是音訊長度的 {total / audio_sec:.2f} 倍）"
        lines = [head]
        for name, seconds in self.laps.items():
            share = 100 * seconds / total if total > 0 else 0.0
            lines.append(f"    {name}：{seconds:.1f} 秒（{share:.0f}%）")
        text = "\n".join(lines)
        log_func(text)
        print(text)
