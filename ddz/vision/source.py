"""Local WSL/Windows capture and deterministic video sampling."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import time
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from ddz.vision.reader import Rect


def parse_region(value: str | None) -> Rect | None:
    if not value:
        return None
    try:
        x, y, w, h = map(int, value.split(","))
    except ValueError as exc:
        raise ValueError("--region 需要四个整数 X,Y,W,H") from exc
    if not (600 <= w <= 8192 and 300 <= h <= 4608 and abs(w / h - 16/9) < .10):
        raise ValueError("区域应为包含标题栏的 16:9 游戏窗口，例如 84,148,1440,810")
    return x, y, w, h


def video_frames(path: str, fps: int):
    win = PureWindowsPath(path)
    if os.name != "nt" and win.is_absolute() and win.drive.endswith(":") and not Path(path).is_file():
        path = str(Path("/mnt", win.drive[0].lower(), *win.parts[1:]))
    video = cv2.VideoCapture(path)
    try:
        rate = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or not rate > 0:
            raise OSError(f"无法读取视频 {path}")
        sample = index = 0
        while video.grab():
            if index == round(sample * rate / min(rate, fps)):
                ok, frame = video.retrieve()
                if not ok:
                    raise OSError(f"无法解码第 {index} 帧")
                yield index / rate, frame
                sample += 1
            index += 1
        if not sample:
            raise OSError("视频中没有可读帧")
    finally:
        video.release()


def capture_command(region):
    shell = shutil.which("powershell.exe")
    if not shell:
        raise OSError("找不到 Windows PowerShell，请在 Windows 或支持 Windows 互操作的 WSL2 中启动")
    script = Path(__file__).with_name("capture.ps1").read_text(encoding="utf-8")
    coords = ",".join(map(str, region or (0, 0, 0, 0)))
    return [shell, "-NoProfile", "-NonInteractive", "-Command", script + f"\n[TableCapture]::Run({coords})"]


def screen_frames(region: Rect | None, fps: int):
    # Request one fresh frame at a time. A slow search cannot leave a queue
    # of stale screen captures in the Windows -> WSL pipe.
    with subprocess.Popen(capture_command(region), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        start = time.monotonic()
        try:
            while True:
                before = time.monotonic()
                proc.stdin.write(b"\x01")
                proc.stdin.flush()
                header = proc.stdout.read(4)
                if len(header) != 4:
                    raise OSError("Windows 取图进程已退出，请检查上面的 PowerShell 报错")
                size, = struct.unpack("<I", header)
                frame = None
                if size:
                    if size > 64 * 1024 * 1024:
                        raise OSError("取图进程返回了无效的帧长度")
                    data = proc.stdout.read(size)
                    if len(data) != size:
                        raise OSError("Windows 取图中断")
                    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                yield time.monotonic() - start, frame
                time.sleep(max(0, before + 1 / fps - time.monotonic()))
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.terminate()
