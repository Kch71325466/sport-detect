"""动作分析器基类与通用数据结构。

每个动作 = YAML 配置（阈值 / 关键帧 / Rubric） + 一个分析器类（状态机 + 指标计算）。
动作周期状态机的思路参考了 Ultralytics AIGym 的“关节角上下阈值计数”，
并扩展了阶段计时、关键帧抽取与错误判定。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..pose_estimator import PoseResult


@dataclass
class Snapshot:
    """缓存的一帧：压缩图像 + 缩放后的关键点 + 当帧指标。"""
    t: float
    jpeg: bytes
    px: np.ndarray            # (33, 2) 缩放后图像上的像素坐标
    size: tuple[int, int]     # (w, h) 缩放后尺寸
    metrics: dict[str, float]

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)


def make_snapshot(image: np.ndarray, pose: PoseResult, t: float, metrics: dict,
                  max_side: int = 480, quality: int = 85) -> Snapshot:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return Snapshot(t=t, jpeg=buf.tobytes(), px=pose.px * scale,
                    size=(small.shape[1], small.shape[0]), metrics=dict(metrics))


@dataclass
class RepRecord:
    """一次分析单元：动态动作 = 一次 rep；静态动作 = 一次持续支撑。"""
    index: int
    t_start: float
    t_end: float
    metrics: dict[str, Any]
    issues: list[str]
    score: float
    counted: bool
    keyframes: list[tuple[str, Snapshot]] = field(default_factory=list)
    side: str = "left"

    def summary(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "duration_sec": round(self.t_end - self.t_start, 2),
            "counted": self.counted,
            "score": round(self.score, 1),
            "issues": self.issues,
            "metrics": self.metrics,
        }


@dataclass
class Event:
    type: str                       # rep | partial_rep | hint | hold_start | set_end
    data: dict[str, Any] = field(default_factory=dict)


class ExerciseAnalyzer(ABC):
    def __init__(self, cfg: dict, profile: dict, session_cfg: dict | None = None):
        self.cfg = cfg
        self.profile = profile
        self.th = profile.get("thresholds", {})
        self.sm = cfg.get("state_machine", {})
        self.checks = cfg.get("checks", {})
        self.keyframe_side = (session_cfg or {}).get("keyframe_max_side", 480)
        self.reps: list[RepRecord] = []     # 当前组内的分析单元
        self.set_index = 0
        self.live_metrics: dict[str, Any] = {}
        self.phase = "idle"
        self._hint_last: dict[str, float] = {}

    # ---- 子类实现 ----
    @abstractmethod
    def update(self, pose: PoseResult, image: np.ndarray, t: float) -> list[Event]: ...

    def on_pose_lost(self, t: float) -> list[Event]:
        return []

    @abstractmethod
    def counters(self) -> dict[str, Any]: ...

    def should_end_set(self, t: float, idle_timeout: float) -> bool:
        return False

    def force_finish(self) -> list[Event]:
        """手动结束本组前的收尾（如静态动作仍在支撑中）。"""
        return []

    # ---- 通用 ----
    def take_set(self) -> list[RepRecord]:
        """取出当前组的全部记录并开启新的一组。"""
        reps, self.reps = self.reps, []
        if reps:
            self.set_index += 1
        self.reset_set_state()
        return reps

    def reset_set_state(self) -> None:
        pass

    def snapshot(self, image, pose, t, metrics) -> Snapshot:
        return make_snapshot(image, pose, t, metrics, self.keyframe_side)

    def hint(self, key: str, text: str, t: float, cooldown: float = 6.0,
             level: str = "warn") -> list[Event]:
        """带冷却时间的实时提醒，避免同一句话反复播报。"""
        last = self._hint_last.get(key, -1e9)
        if t - last < cooldown:
            return []
        self._hint_last[key] = t
        return [Event("hint", {"key": key, "text": text, "level": level})]

    def live_state(self) -> dict[str, Any]:
        return {"phase": self.phase, "metrics": self.live_metrics, **self.counters()}


def nearest_index(values: list[float], target: float, lo: int, hi: int) -> int:
    seg = np.asarray(values[lo:hi + 1], dtype=float)
    if seg.size == 0:
        return lo
    return lo + int(np.nanargmin(np.abs(seg - target)))


def first_index_at_least(values: list[float], target: float, lo: int, hi: int) -> int:
    for i in range(lo, hi + 1):
        if values[i] >= target:
            return i
    return hi
