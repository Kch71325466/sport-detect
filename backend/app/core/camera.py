"""视频采集：实时摄像头 / 本地视频文件双输入源。

本地视频回放用于让算法与 Prompt 调试可复现；时间戳统一为“秒”，且严格单调递增
（MediaPipe VIDEO 模式要求）。
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray  # BGR
    t: float           # 秒，单调递增
    index: int


class FrameSource:
    fps: float = 30.0
    is_live: bool = False

    def read(self) -> Frame | None:  # pragma: no cover - 接口
        raise NotImplementedError

    def release(self) -> None:  # pragma: no cover - 接口
        pass

    @property
    def description(self) -> str:  # pragma: no cover - 接口
        return self.__class__.__name__


class CameraSource(FrameSource):
    is_live = True

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.index = index
        self._t0 = time.monotonic()
        self._n = 0

    def read(self) -> Frame | None:
        ok, img = self.cap.read()
        if not ok:
            return None
        f = Frame(img, time.monotonic() - self._t0, self._n)
        self._n += 1
        return f

    def release(self) -> None:
        self.cap.release()

    @property
    def description(self) -> str:
        return f"摄像头 #{self.index}"


class VideoFileSource(FrameSource):
    def __init__(self, path: str | Path, realtime: bool = True, loop: bool = False):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频 {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.realtime = realtime
        self.loop = loop
        self._n = 0          # 全局帧序号（循环播放时继续累加，保证时间戳单调）
        self._wall0: float | None = None

    def read(self) -> Frame | None:
        ok, img = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
        if not ok:
            return None
        t = self._n / self.fps
        if self.realtime:  # 按原始帧率节流，模拟真实摄像头
            if self._wall0 is None:
                self._wall0 = time.monotonic()
            delay = self._wall0 + t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        f = Frame(img, t, self._n)
        self._n += 1
        return f

    def release(self) -> None:
        self.cap.release()

    @property
    def description(self) -> str:
        return f"视频 {self.path.name}"


def open_source(spec: str, realtime: bool = True, loop: bool = False) -> FrameSource:
    """spec 形如 'camera:0' 或 'file:<路径>'。"""
    kind, _, value = spec.partition(":")
    if kind == "camera":
        return CameraSource(int(value or 0))
    if kind == "file":
        return VideoFileSource(value, realtime=realtime, loop=loop)
    raise ValueError(f"无法识别的输入源: {spec}")
