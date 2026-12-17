"""徒手深蹲（侧面机位）：周期切分、计数、指标计算、6 阶段关键帧抽取。"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry import angle_deg, choose_side, incline_from_vertical, round_or_none, side_points
from ..pose_estimator import PoseResult, side_index
from .base import (Event, ExerciseAnalyzer, RepRecord, Snapshot, first_index_at_least,
                   nearest_index)

PARTS = ("ear", "shoulder", "hip", "knee", "ankle", "heel", "foot_index")

ISSUE_TEXT = {
    "depth": "下蹲深度不足",
    "tempo_fast": "下蹲速度过快",
    "early_hip_rise": "起立时臀部先抬起（早安蹲）",
    "heel_lift": "脚跟离地",
    "excessive_lean": "躯干前倾过大",
}


def squat_frame_metrics(pose: PoseResult, side: str) -> dict[str, float]:
    p = side_points(pose, side, PARTS)
    shin = float(np.linalg.norm(p["knee"] - p["ankle"])) or 1.0
    heel_i, toe_i = side_index(side, "heel"), side_index(side, "foot_index")
    has_foot = (
        pose.has_foot_landmarks
        and pose.vis(heel_i) > 0.45
        and pose.vis(toe_i) > 0.45
        and float(pose.norm[heel_i, 1]) <= 0.985
        and float(pose.norm[toe_i, 1]) <= 0.985
    )
    return {
        "knee_angle": angle_deg(p["hip"], p["knee"], p["ankle"]),
        "hip_angle": angle_deg(p["shoulder"], p["hip"], p["knee"]),
        "torso_lean": incline_from_vertical(p["shoulder"], p["hip"]),
        "shin_px": shin,
        # 脚跟相对脚尖的垂直像素差（正值 = 脚跟高于脚尖），后续用站立小腿长度归一化
        "heel_diff_px": float(p["foot_index"][1] - p["heel"][1]) if has_foot else float("nan"),
        "heel_y_px": float(p["heel"][1]) if has_foot else float("nan"),
    }


class SquatAnalyzer(ExerciseAnalyzer):
    def __init__(self, cfg: dict, profile: dict, session_cfg: dict | None = None):
        super().__init__(cfg, profile, session_cfg)
        self.top = self.sm.get("top_knee_angle", 160)
        self.hyst = self.sm.get("bottom_hysteresis", 8)
        self.min_rep = self.sm.get("min_rep_sec", 0.6)
        self.max_rep = self.sm.get("max_rep_sec", 12.0)
        self.pass_angle = self.th.get("squat_pass_knee_angle", 95)
        self.count_angle = self.th.get("squat_count_knee_angle", 140)
        self.max_lean = self.th.get("max_torso_lean", 45)
        self.push_depth = self.th.get("push_depth", True)
        self.total_count = 0
        self.partial_count = 0
        self.last_activity_t: float | None = None
        self._reset_rep()
        self._last_up: Snapshot | None = None
        self._up_heel_diff: list[float] = []
        self._up_shin: list[float] = []
        self.phase = "ready"

    def _reset_rep(self) -> None:
        self.state = "up"
        self.buf: list[Snapshot] = []
        self.knees: list[float] = []
        self.bottom_i = 0
        self.side: str | None = None

    def reset_set_state(self) -> None:
        self._reset_rep()
        self.phase = "ready"
        self.last_activity_t = None

    def counters(self) -> dict[str, Any]:
        set_count = sum(1 for r in self.reps if r.counted)
        return {"set_count": set_count, "total_count": self.total_count,
                "partial_count": self.partial_count, "set_index": self.set_index + 1}

    def should_end_set(self, t: float, idle_timeout: float) -> bool:
        return (bool(self.reps) and self.state == "up" and self.last_activity_t is not None
                and t - self.last_activity_t > idle_timeout)

    def on_pose_lost(self, t: float) -> list[Event]:
        if self.state != "up":
            self._reset_rep()  # 动作中途丢失目标，丢弃本次
            self.phase = "ready"
        self._last_up = None
        return []

    def update(self, pose: PoseResult, image: np.ndarray, t: float) -> list[Event]:
        side = self.side or choose_side(pose)
        m = squat_frame_metrics(pose, side)
        self.live_metrics = {
            "knee_angle": round_or_none(m["knee_angle"], 1),
            "hip_angle": round_or_none(m["hip_angle"], 1),
            "torso_lean": round_or_none(m["torso_lean"], 1),
        }
        knee = m["knee_angle"]
        if np.isnan(knee):
            return []
        events: list[Event] = []

        if self.state == "up":
            self.phase = "standing"
            if knee >= self.top:
                # 记录最近一帧站直画面，作为下一次 rep 的“起始”关键帧
                self._last_up = self.snapshot(image, pose, t, m)
                self._up_heel_diff = (self._up_heel_diff + [m["heel_diff_px"]])[-15:]
                self._up_shin = (self._up_shin + [m["shin_px"]])[-15:]
                return events
            if self._last_up is None:  # 必须先看到一次站直，才开始切分
                return events
            self.state, self.side = "down", side
            self.buf = [self._last_up]
            self.knees = [self._last_up.metrics["knee_angle"]]
            self.bottom_i = 0

        snap = self.snapshot(image, pose, t, m)
        self.buf.append(snap)
        self.knees.append(knee)
        self.last_activity_t = t

        if t - self.buf[0].t > self.max_rep:  # 在底部停留过久等异常情况：放弃本次
            self._reset_rep()
            return events

        if self.state == "down":
            self.phase = "descending"
            if knee <= self.knees[self.bottom_i]:
                self.bottom_i = len(self.knees) - 1
            elif knee > self.knees[self.bottom_i] + self.hyst:
                self.state = "ascend"
        if self.state == "ascend":
            self.phase = "ascending"
            if knee < self.knees[self.bottom_i]:
                self.bottom_i = len(self.knees) - 1
                self.state = "down"
            elif knee >= self.top:
                events += self._finish_rep(t)
        return events

    # ------------------------------------------------------------------
    def _finish_rep(self, t: float) -> list[Event]:
        buf, knees, bi = self.buf, self.knees, self.bottom_i
        side = self.side or "left"
        self._reset_rep()
        self._last_up = buf[-1]
        self.phase = "standing"
        duration = buf[-1].t - buf[0].t
        if duration < self.min_rep:
            return []

        rep = self._build_rep(buf, knees, bi, side)
        if not rep.counted:
            self.partial_count += 1
            msg = "幅度太小，本次未计数" if self.push_depth else "动作幅度偏小，量力而行即可"
            return [Event("partial_rep", rep.summary())] + self.hint("partial", msg, t, 4)

        self.reps.append(rep)
        self.total_count += 1
        events = [Event("rep", {**rep.summary(), "set_count": self.counters()["set_count"]})]
        # 每次 rep 结束只给一条最重要的实时提醒
        for key in ("heel_lift", "early_hip_rise", "tempo_fast", "depth", "excessive_lean"):
            if key in rep.issues:
                if key == "depth" and not self.push_depth:
                    continue
                text = {
                    "depth": "再蹲深一点",
                    "tempo_fast": "下蹲慢一点，控制住",
                    "early_hip_rise": "起立时胸口和臀部一起上来",
                    "heel_lift": "脚跟踩稳，重心放在足中",
                    "excessive_lean": "挺胸，躯干别太往前倒",
                }[key]
                events += self.hint(key, text, t, 6)
                break
        return events

    def _build_rep(self, buf: list[Snapshot], knees: list[float], bi: int, side: str) -> RepRecord:
        last = len(buf) - 1
        k_start, k_min, k_end = knees[0], knees[bi], knees[last]
        t0, tb, t1 = buf[0].t, buf[bi].t, buf[last].t
        leans = [s.metrics["torso_lean"] for s in buf]
        hips = [s.metrics["hip_angle"] for s in buf]
        stand_shin = float(np.median(self._up_shin)) if self._up_shin else buf[0].metrics["shin_px"]
        stand_shin = max(stand_shin, 1.0)
        heel_diffs = [s.metrics["heel_diff_px"] for s in buf if not np.isnan(s.metrics["heel_diff_px"])]
        up_diffs = [x for x in self._up_heel_diff if not np.isnan(x)]
        if heel_diffs:
            heel_base = float(np.median(up_diffs)) if up_diffs else heel_diffs[0]
            heel_lift = max((d - heel_base) / stand_shin for d in heel_diffs)
        else:
            heel_lift = float("nan")

        # 起立前半程（膝角恢复 50% 以内）躯干前倾的增量 → 早安蹲
        half_i = first_index_at_least(knees, k_min + 0.5 * (k_end - k_min), bi, last)
        lean_bottom = leans[bi]
        early_rise = max(leans[bi:half_i + 1]) - lean_bottom if half_i >= bi else 0.0

        metrics = {
            "min_knee_angle_deg": round_or_none(k_min),
            "min_hip_angle_deg": round_or_none(float(np.nanmin(hips))),
            "max_torso_lean_deg": round_or_none(float(np.nanmax(leans))),
            "torso_lean_at_bottom_deg": round_or_none(lean_bottom),
            "early_ascent_lean_increase_deg": round_or_none(early_rise),
            "heel_lift_ratio": round_or_none(heel_lift, 3),
            "eccentric_sec": round(tb - t0, 2),
            "concentric_sec": round(t1 - tb, 2),
            "depth_pass_threshold_deg": self.pass_angle,
        }
        issues = []
        if k_min > self.pass_angle:
            issues.append("depth")
        if tb - t0 < self.checks.get("min_eccentric_sec", 0.8):
            issues.append("tempo_fast")
        if early_rise > self.checks.get("early_hip_rise_deg", 10):
            issues.append("early_hip_rise")
        if not np.isnan(heel_lift) and heel_lift > self.checks.get("heel_lift_ratio", 0.10):
            issues.append("heel_lift")
        if np.nanmax(leans) > self.max_lean:
            issues.append("excessive_lean")
        penalty = {"depth": 20, "tempo_fast": 10, "early_hip_rise": 20, "heel_lift": 15,
                   "excessive_lean": 15}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))

        # 6 阶段关键帧
        idx = {
            "start": 0,
            "mid_descent": nearest_index(knees, (k_start + k_min) / 2, 0, bi),
            "bottom": bi,
            "early_ascent": first_index_at_least(knees, k_min + 0.2 * (k_end - k_min), bi, last),
            "mid_ascent": first_index_at_least(knees, k_min + 0.6 * (k_end - k_min), bi, last),
            "lockout": last,
        }
        keyframes = [(kf["label"], buf[idx[kf["key"]]]) for kf in self.cfg["keyframes"]]
        return RepRecord(
            index=self.total_count + 1, t_start=t0, t_end=t1, metrics=metrics, issues=issues,
            score=score, counted=k_min <= self.count_angle, keyframes=keyframes, side=side,
        )
