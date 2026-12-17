"""平板支撑（侧面机位）：支撑状态识别、计时、身体直线度/塌腰/撅臀检测、定时抽帧。"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry import (angle_deg, choose_side, incline_from_horizontal, round_or_none,
                        side_points, signed_line_offset)
from ..pose_estimator import PoseResult
from .base import Event, ExerciseAnalyzer, RepRecord, Snapshot

PARTS = ("ear", "shoulder", "elbow", "hip", "knee", "ankle")

ISSUE_TEXT = {
    "hip_sag": "塌腰（髋部下沉）",
    "hip_pike": "撅臀（髋部过高）",
    "neck": "头颈未保持中立",
    "unstable": "后半程晃动或体态崩塌",
}


def plank_frame_metrics(pose: PoseResult, side: str) -> dict[str, float]:
    p = side_points(pose, side, PARTS)
    head_dir = 1.0 if p["ear"][0] >= p["hip"][0] else -1.0
    upper_arm = float(np.linalg.norm(p["shoulder"] - p["elbow"])) or 1.0
    return {
        "body_incline": incline_from_horizontal(p["shoulder"], p["ankle"]),
        # 髋部偏离肩-踝连线（/身体长度）：正 = 塌腰，负 = 撅臀
        "hip_offset": signed_line_offset(p["hip"], p["shoulder"], p["ankle"]),
        "body_angle": angle_deg(p["shoulder"], p["hip"], p["ankle"]),
        "neck_angle": angle_deg(p["ear"], p["shoulder"], p["hip"]),
        # 肩相对肘的水平前探量（/上臂长）：正 = 肩在肘前方（朝头方向）
        "shoulder_stack": float((p["shoulder"][0] - p["elbow"][0]) * head_dir) / upper_arm,
    }


class PlankAnalyzer(ExerciseAnalyzer):
    def __init__(self, cfg: dict, profile: dict, session_cfg: dict | None = None):
        super().__init__(cfg, profile, session_cfg)
        self.max_incline = self.sm.get("max_body_incline_deg", 30)
        self.min_hold = self.sm.get("min_hold_sec", 3.0)
        self.grace = self.sm.get("release_grace_sec", 1.5)
        self.sample_dt = self.sm.get("sample_interval_sec", 1.0)
        self.sag = self.th.get("plank_sag_ratio", 0.05)
        self.pike = self.th.get("plank_pike_ratio", 0.07)
        self.neck_min = self.checks.get("neck_min_angle", 150)
        self.best_hold = 0.0
        self.total_hold = 0.0
        self._reset_hold()
        self.phase = "ready"

    def _reset_hold(self) -> None:
        self.holding = False
        self.t_start: float | None = None
        self.t_last_ok: float | None = None
        self.samples: list[Snapshot] = []
        self.series: list[dict[str, float]] = []
        self._enter_t: float | None = None
        self._flag_since: dict[str, float] = {}
        self.side: str | None = None

    def reset_set_state(self) -> None:
        self._reset_hold()
        self.phase = "ready"

    def counters(self) -> dict[str, Any]:
        hold = (self.t_last_ok - self.t_start) if self.holding and self.t_start is not None else 0.0
        return {"hold_sec": round(hold, 1), "best_hold_sec": round(self.best_hold, 1),
                "total_hold_sec": round(self.total_hold, 1), "set_index": self.set_index + 1,
                "set_count": len(self.reps)}

    def should_end_set(self, t: float, idle_timeout: float) -> bool:
        return bool(self.reps) and not self.holding

    def on_pose_lost(self, t: float) -> list[Event]:
        if self.holding and self.t_last_ok is not None and t - self.t_last_ok > self.grace:
            return self._end_hold()
        return []

    def update(self, pose: PoseResult, image: np.ndarray, t: float) -> list[Event]:
        side = self.side or choose_side(pose)
        m = plank_frame_metrics(pose, side)
        self.live_metrics = {k: round_or_none(v, 3 if k in ("hip_offset", "shoulder_stack") else 1)
                             for k, v in m.items()}
        in_pose = m["body_incline"] < self.max_incline
        events: list[Event] = []

        if not self.holding:
            self.phase = "ready"
            if in_pose:
                self._enter_t = self._enter_t if self._enter_t is not None else t
                if t - self._enter_t >= 0.5:  # 稳定 0.5s 才算开始
                    self.holding, self.t_start, self.t_last_ok, self.side = True, t, t, side
                    self.samples = [self.snapshot(image, pose, t, m)]
                    self.series = [m]
                    events.append(Event("hold_start", {}))
            else:
                self._enter_t = None
            return events

        if not in_pose:
            if t - (self.t_last_ok or t) > self.grace:
                return self._end_hold()
            return events

        self.phase = "holding"
        self.t_last_ok = t
        self.series.append(m)
        if t - self.samples[-1].t >= self.sample_dt:
            self.samples.append(self.snapshot(image, pose, t, m))

        # 实时提醒：异常需持续 1 秒以上才播报，避免抖动误报
        flags = {
            "hip_sag": m["hip_offset"] > self.sag,
            "hip_pike": m["hip_offset"] < -self.pike,
            "neck": m["neck_angle"] < self.neck_min,
        }
        texts = {"hip_sag": "腰塌了，收紧腹部和臀部", "hip_pike": "臀部放低一点，身体成一条线",
                 "neck": "头部放松，眼睛看向地面"}
        for key, on in flags.items():
            if on:
                since = self._flag_since.setdefault(key, t)
                if t - since >= 1.0:
                    events += self.hint(key, texts[key], t, 8)
            else:
                self._flag_since.pop(key, None)
        return events

    def _end_hold(self) -> list[Event]:
        t0, t1 = self.t_start, self.t_last_ok
        samples, series, side = self.samples, self.series, self.side or "left"
        self._reset_hold()
        self.phase = "ready"
        if t0 is None or t1 is None or t1 - t0 < self.min_hold or not samples:
            return []
        dur = t1 - t0
        rep = self._build_record(t0, t1, samples, series, side)
        self.reps.append(rep)
        self.best_hold = max(self.best_hold, dur)
        self.total_hold += dur
        return [Event("hold_end", rep.summary())]

    def _build_record(self, t0, t1, samples, series, side) -> RepRecord:
        off = np.array([s["hip_offset"] for s in series], dtype=float)
        neck = np.array([s["neck_angle"] for s in series], dtype=float)
        stack = np.array([s["shoulder_stack"] for s in series], dtype=float)
        n = len(off)
        first, second = off[: max(1, n // 2)], off[n // 2:]
        metrics = {
            "hold_sec": round(t1 - t0, 1),
            "hip_offset_mean": round_or_none(float(np.nanmean(off)), 3),
            "hip_offset_max": round_or_none(float(np.nanmax(off)), 3),
            "hip_offset_min": round_or_none(float(np.nanmin(off)), 3),
            "sag_time_ratio": round(float(np.mean(off > self.sag)), 2),
            "pike_time_ratio": round(float(np.mean(off < -self.pike)), 2),
            "neck_angle_mean": round_or_none(float(np.nanmean(neck))),
            "shoulder_stack_mean": round_or_none(float(np.nanmean(stack)), 2),
            "hip_offset_std_first_half": round_or_none(float(np.nanstd(first)), 3),
            "hip_offset_std_second_half": round_or_none(float(np.nanstd(second)), 3),
            "sag_threshold": self.sag,
            "pike_threshold": self.pike,
        }
        issues = []
        if metrics["sag_time_ratio"] > 0.3:
            issues.append("hip_sag")
        if metrics["pike_time_ratio"] > 0.3:
            issues.append("hip_pike")
        if np.nanmean(neck) < self.neck_min:
            issues.append("neck")
        if n > 10 and np.nanstd(second) > max(0.02, 2 * np.nanstd(first)):
            issues.append("unstable")
        penalty = {"hip_sag": 30, "hip_pike": 20, "neck": 10, "unstable": 15}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))

        # 在整个支撑时段内均匀抽取 6 帧
        kfs = self.cfg["keyframes"]
        picks = np.linspace(0, len(samples) - 1, num=len(kfs)).round().astype(int)
        keyframes = [(kf["label"], samples[i]) for kf, i in zip(kfs, picks)]
        return RepRecord(index=len(self.reps) + 1, t_start=t0, t_end=t1, metrics=metrics,
                         issues=issues, score=score, counted=True, keyframes=keyframes, side=side)

    def force_finish(self) -> list[Event]:
        """用户手动结束本组时，收尾进行中的支撑。"""
        return self._end_hold() if self.holding else []
