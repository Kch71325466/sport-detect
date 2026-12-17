"""配置驱动的动态动作周期状态机与通用关键帧抽取。

支持两种周期方向：
- down_up：高值准备 → 降至最低点（谷值）→ 回到高值完成（如深蹲、俯卧撑、二头弯举、箭步蹲）
- up_down：低值准备 → 升至最高点（峰值）→ 回到低值完成（如侧平举、过头推举）
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .exercises.base import (Event, ExerciseAnalyzer, RepRecord, Snapshot, first_index_at_least,
                             nearest_index)
from .pose_estimator import PoseResult


def first_index_crossing(values: list[float], target: float, lo: int, hi: int,
                         increasing: bool) -> int:
    for i in range(lo, hi + 1):
        if (values[i] >= target) if increasing else (values[i] <= target):
            return i
    return hi


def select_six_keyframes(
    cfg: dict[str, Any],
    buf: list[Snapshot],
    vals: list[float],
    turn_i: int,
    direction: str,
) -> list[tuple[str, Snapshot]]:
    """根据 YAML `keyframes` 顺序，通用抽取 6 阶段关键帧。"""
    last = len(buf) - 1
    v0, vt, v1 = vals[0], vals[turn_i], vals[last]
    returning_up = direction == "down_up"

    slots = {
        "start": 0,
        "mid_descent": nearest_index(vals, (v0 + vt) / 2, 0, turn_i),
        "mid_lift": nearest_index(vals, (v0 + vt) / 2, 0, turn_i),
        "bottom": turn_i,
        "peak": turn_i,
        "early_ascent": first_index_crossing(vals, vt + 0.2 * (v1 - vt), turn_i, last, returning_up),
        "early_lower": first_index_crossing(vals, vt + 0.2 * (v1 - vt), turn_i, last, returning_up),
        "mid_ascent": first_index_crossing(vals, vt + 0.6 * (v1 - vt), turn_i, last, returning_up),
        "mid_lower": first_index_crossing(vals, vt + 0.6 * (v1 - vt), turn_i, last, returning_up),
        "lockout": last,
        "end": last,
    }
    return [(kf["label"], buf[slots[kf["key"]]]) for kf in cfg["keyframes"]]


class ConfigDynamicAnalyzer(ExerciseAnalyzer):
    """配置驱动的动态动作通用分析器：状态机切分、计数、缓存、基线与拼图抽帧全托管。"""

    ISSUE_PRIORITY: tuple[str, ...] = ()
    HINT_TEXTS: dict[str, str] = {}
    PHASE_NAMES: tuple[str, str, str] = ("ready", "going", "returning")  # 准备/前半程/后半程

    def __init__(self, cfg: dict, profile: dict, session_cfg: dict | None = None):
        super().__init__(cfg, profile, session_cfg)
        self.direction: str = self.sm.get("direction", "down_up")
        self.primary_metric: str = self.sm["primary_metric"]
        self.start_th: float = float(self.sm["start_threshold"])
        self.hyst: float = float(self.sm.get("hysteresis", 8))
        self.min_rep: float = float(self.sm.get("min_rep_sec", 0.6))
        self.max_rep: float = float(self.sm.get("max_rep_sec", 12.0))

        pass_key = self.sm.get("pass_threshold_key")
        count_key = self.sm.get("count_threshold_key")
        self.pass_th: float = float(self.th.get(pass_key, self.sm.get("pass_threshold", 95)))
        self.count_th: float = float(self.th.get(count_key, self.sm.get("count_threshold", 140)))
        self.push_depth: bool = bool(self.th.get("push_depth", True))

        self.total_count = 0
        self.partial_count = 0
        self.last_activity_t: float | None = None
        self._last_ready: Snapshot | None = None
        self._baseline: list[dict[str, float]] = []
        self._reset_rep()
        self.phase = self.PHASE_NAMES[0]

    def _is_ready_val(self, v: float) -> bool:
        return v >= self.start_th if self.direction == "down_up" else v <= self.start_th

    def _is_counted(self, turn_val: float) -> bool:
        return turn_val <= self.count_th if self.direction == "down_up" else turn_val >= self.count_th

    def _reset_rep(self) -> None:
        self.state = "ready"
        self.buf: list[Snapshot] = []
        self.vals: list[float] = []
        self.turn_i = 0
        self.side: str | None = None

    def reset_set_state(self) -> None:
        self._reset_rep()
        self.phase = self.PHASE_NAMES[0]
        self.last_activity_t = None

    def counters(self) -> dict[str, Any]:
        set_count = sum(1 for r in self.reps if r.counted)
        return {
            "set_count": set_count,
            "total_count": self.total_count,
            "partial_count": self.partial_count,
            "set_index": self.set_index + 1,
        }

    def should_end_set(self, t: float, idle_timeout: float) -> bool:
        return (
            bool(self.reps)
            and self.state == "ready"
            and self.last_activity_t is not None
            and t - self.last_activity_t > idle_timeout
        )

    def on_pose_lost(self, t: float) -> list[Event]:
        if self.state != "ready":
            self._reset_rep()
            self.phase = self.PHASE_NAMES[0]
        self._last_ready = None
        return []

    # ---- 子类钩子 ----
    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        raise NotImplementedError

    def is_valid_start_pose(self, metrics: dict[str, float]) -> bool:
        """可选门控（如过头推举要求双手先处于肩旁架位，垂在身侧不触发）。"""
        return True

    def evaluate_rep(
        self, buf: list[Snapshot], vals: list[float], turn_i: int, side: str,
        baseline: list[dict[str, float]],
    ) -> tuple[dict[str, Any], list[str], float]:
        raise NotImplementedError

    def update(self, pose: PoseResult, image: np.ndarray, t: float) -> list[Event]:
        side, raw, live = self.extract_metrics(pose)
        self.live_metrics = live
        val = raw.get(self.primary_metric, float("nan"))
        if np.isnan(val):
            return []
        events: list[Event] = []

        if self.state == "ready":
            self.phase = self.PHASE_NAMES[0]
            if not self.is_valid_start_pose(raw):
                self._last_ready = None
                return events
            if self._is_ready_val(val):
                self._last_ready = self.snapshot(image, pose, t, raw)
                self._baseline = (self._baseline + [raw])[-15:]
                return events
            if self._last_ready is None:
                return events
            self.state, self.side = "going", side
            self.buf = [self._last_ready]
            self.vals = [self._last_ready.metrics[self.primary_metric]]
            self.turn_i = 0

        snap = self.snapshot(image, pose, t, raw)
        self.buf.append(snap)
        self.vals.append(val)
        self.last_activity_t = t

        if t - self.buf[0].t > self.max_rep:
            self._reset_rep()
            return events

        is_down_up = self.direction == "down_up"
        if self.state == "going":
            self.phase = self.PHASE_NAMES[1]
            better = val <= self.vals[self.turn_i] if is_down_up else val >= self.vals[self.turn_i]
            reversed_ = (
                val > self.vals[self.turn_i] + self.hyst
                if is_down_up
                else val < self.vals[self.turn_i] - self.hyst
            )
            if better:
                self.turn_i = len(self.vals) - 1
            elif reversed_:
                self.state = "returning"

        if self.state == "returning":
            self.phase = self.PHASE_NAMES[2]
            deeper = val < self.vals[self.turn_i] if is_down_up else val > self.vals[self.turn_i]
            if deeper:
                self.turn_i = len(self.vals) - 1
                self.state = "going"
            elif self._is_ready_val(val):
                events += self._finish_rep(t)
        return events

    def _finish_rep(self, t: float) -> list[Event]:
        buf, vals, ti = self.buf, self.vals, self.turn_i
        side = self.side or "left"
        self._reset_rep()
        self._last_ready = buf[-1]
        self.phase = self.PHASE_NAMES[0]
        if buf[-1].t - buf[0].t < self.min_rep:
            return []

        turn_val = vals[ti]
        counted = self._is_counted(turn_val)
        metrics, issues, score = self.evaluate_rep(buf, vals, ti, side, self._baseline)
        keyframes = select_six_keyframes(self.cfg, buf, vals, ti, self.direction)
        rep = RepRecord(
            index=self.total_count + 1,
            t_start=buf[0].t,
            t_end=buf[-1].t,
            metrics=metrics,
            issues=issues,
            score=score,
            counted=counted,
            keyframes=keyframes,
            side=side,
        )
        if not rep.counted:
            self.partial_count += 1
            msg = "幅度太小，本次未计数" if self.push_depth else "动作幅度偏小，量力而行即可"
            return [Event("partial_rep", rep.summary())] + self.hint("partial", msg, t, 4)

        self.reps.append(rep)
        self.total_count += 1
        events = [Event("rep", {**rep.summary(), "set_count": self.counters()["set_count"]})]

        for key in self.ISSUE_PRIORITY:
            if key in rep.issues:
                if key in ("depth", "height_short", "peak_flexion", "lockout") and not self.push_depth:
                    continue
                if key in self.HINT_TEXTS:
                    events += self.hint(key, self.HINT_TEXTS[key], t, 6)
                    break
        return events
