"""
Windows：讓 faster-whisper（CTranslate2）找得到用 pip 裝的 CUDA 函式庫。

GPU 版 faster-whisper 需要 CUDA 12 的 cuBLAS 和 cuDNN 9，但它自己不帶這些 DLL。最簡單的裝法是
    python -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
這些套件把 DLL 放在 site-packages\\nvidia\\<套件>\\bin，Windows 預設不會去那裡找，就會出現
「Library cublas64_12.dll is not found or cannot be loaded」。這裡在載入 Whisper 之前把那些資料夾
加進 DLL 搜尋路徑（PATH 與 os.add_dll_directory），裝好就能直接用。

加進 PATH 的資料夾只給主程式自己用：子程序（對齊、Demucs、交叉比對都用 PyTorch，自己帶一份不同小版本的
cuDNN）拿到的 PATH 會把它們拿掉，見 jobs._child_env。
"""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

ADDED_DIRS: list[str] = []   # 這次加進 PATH 的資料夾
_handles = []                # os.add_dll_directory 的回傳值要留著，丟掉就失效


def _site_dirs() -> list[Path]:
    dirs = []
    try:
        dirs.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        dirs.append(site.getusersitepackages())
    except Exception:
        pass
    dirs.extend(p for p in sys.path if p and p.lower().endswith("site-packages"))
    seen, out = set(), []
    for d in dirs:
        key = os.path.normcase(os.path.abspath(d))
        if key not in seen and os.path.isdir(d):
            seen.add(key)
            out.append(Path(d))
    return out


def find_nvidia_dll_dirs(site_dirs=None) -> list[str]:
    """site-packages\\nvidia\\*\\bin 裡有 DLL 的資料夾（nvidia-cublas-cu12、nvidia-cudnn-cu12 等）。"""
    found = []
    for base in (site_dirs if site_dirs is not None else _site_dirs()):
        nvidia = Path(base) / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in sorted(nvidia.glob("*/bin")):
            if any(f.suffix.lower() == ".dll" for f in bin_dir.iterdir()):
                found.append(str(bin_dir))
    return found


def add_nvidia_dll_dirs(site_dirs=None, force: bool = False) -> list[str]:
    """只在 Windows 上做（force=True 給測試用）。回傳這次加進去的資料夾；重複呼叫不會加兩次。"""
    if os.name != "nt" and not force:
        return []
    added = []
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for d in find_nvidia_dll_dirs(site_dirs):
        if d in ADDED_DIRS:
            continue
        add_dir = getattr(os, "add_dll_directory", None)
        if add_dir is not None:
            try:
                _handles.append(add_dir(d))
            except OSError:
                pass
        if d not in path_parts:
            path_parts.insert(0, d)
        ADDED_DIRS.append(d)
        added.append(d)
    if added:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    return added


def strip_added_dirs(path_value: str) -> str:
    """把這裡加進 PATH 的資料夾從 path_value 拿掉（給子程序用）。"""
    if not ADDED_DIRS:
        return path_value
    added = {os.path.normcase(d) for d in ADDED_DIRS}
    return os.pathsep.join(p for p in path_value.split(os.pathsep) if os.path.normcase(p) not in added)
