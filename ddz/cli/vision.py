"""Compact adviser output for live tables and recorded sessions."""
from __future__ import annotations

import os
import queue
import select
import sys
from threading import Thread
import time
from contextlib import closing

import cv2
import numpy as np

from ddz.vision.reader import TableReader
from ddz.vision.source import parse_region, screen_frames, video_frames
from ddz.vision.table import STAGES, VisionTable


class _StdinCommands:
    """Non-blocking terminal command reader for both POSIX and Windows."""

    def __init__(self, enabled: bool, *, force_thread: bool = False) -> None:
        self._enabled = enabled
        self._queue: queue.Queue[str] | None = None
        if enabled and (force_thread or os.name == "nt"):
            q: queue.Queue[str] = queue.Queue()
            self._queue = q
            stream = sys.stdin

            def _pump() -> None:
                while True:
                    try:
                        line = stream.readline()
                    except (OSError, ValueError):
                        q.put("")
                        return
                    q.put(line)
                    if not line or line.strip().lower() == "exit":
                        return

            Thread(target=_pump, daemon=True).start()

    def poll(self) -> str | None:
        if not self._enabled:
            return None
        if self._queue is not None:
            try:
                return self._queue.get_nowait()
            except queue.Empty:
                return None
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.readline()
        return None


def run_vision(args, analyze, full_history, format_action):
    cv2.setNumThreads(1)
    region = parse_region(args.region)
    # In live mode Windows already sends only the requested rectangle.
    reader = TableReader((0, 0, *region[2:]) if args.screen and region else region)
    source = (screen_frames(region, args.vision_fps) if args.screen
              else video_frames(args.video, args.vision_fps))
    table = VisionTable(fps=args.vision_fps)
    print("画面识别已开启，等待发牌。右侧为下家，左侧为上家。T=10，X=小王，D=大王。")
    if args.screen:
        print("只显示建议，请在游戏中实际操作。pause 暂停，undo 撤回，go 恢复，reset 重置，exit 退出。")
    commands = _StdinCommands(bool(args.screen and sys.stdin.isatty()))
    samples = []
    advice = 0
    pending = printed = ""
    since = 0
    with closing(source):
        for seconds, frame in source:
            prefix = f"[{seconds:6.2f}s]"
            line = commands.poll()
            if line is not None:
                if not line or line.strip().lower() == "exit":
                    break
                try:
                    print(prefix, table.command(line), flush=True)
                except ValueError as exc:
                    print(prefix, exc, flush=True)
            # A gap freezes this deal, but keep looking for the next auction.
            if table.paused and table.repair is None:
                continue
            start = time.perf_counter()
            raw = reader.read(frame) if frame is not None else None
            messages = table.observe(raw)
            ms = (time.perf_counter() - start) * 1000
            if raw and not args.screen:
                samples.append(ms)
            for msg in messages:
                print(prefix, msg, flush=True)
            warning = ""
            if not raw:
                warning = "未找到牌桌，请显示完整的欢乐斗地主窗口，或指定 --region"
            elif table.warning and not table.paused:
                warning = f"{table.warning}  {table.waiting()}"
            if warning != pending:
                pending, since, printed = warning, seconds, ""
            if pending and not printed and seconds - since >= .6:
                print(prefix, pending, flush=True)
                printed = pending
            if table.ready:
                tracker = table.tracker
                view = tracker.build_policy_view(full_history=full_history)
                decision = analyze(view, tracker.legal_for_me())
                elapsed = (time.perf_counter() - start) * 1000
                print(f"{prefix}  >>> 【{STAGES[tracker.phase]}建议】 {format_action(decision.action)}"
                      f"  （识别及决策 {elapsed:.0f} ms）", flush=True)
                advice += 1
    if not args.screen:
        if not samples:
            raise ValueError("录屏中未定位到游戏窗口，请使用 --region X,Y,W,H")
        print(f"回放结束，输出 {advice} 次建议，单帧识别中位数 {np.median(samples):.1f} ms"
              f"（不含视频解码、连续帧等待及模型推理）。{table.waiting()}")
