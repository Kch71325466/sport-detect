"""开练前机位与全身入镜检测，给出“后退一步 / 侧身站立”等引导。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import choose_side, estimate_view
from .pose_estimator import LM, PoseResult, side_index

VIEW_NAMES = {"side": "侧面", "front": "正面", "oblique": "斜侧", "unknown": "未知"}


@dataclass
class FramingStatus:
    ok: bool
    ready: bool                  # 连续多帧达标
    view: str
    body_extent: float
    hints: list[str] = field(default_factory=list)
    landmarks_ok: bool = False   # 关键关节可见（可用于动作分析）

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "ready": self.ready,
            "view": self.view,
            "view_name": VIEW_NAMES.get(self.view, self.view),
            "body_extent": round(self.body_extent, 2),
            "hints": self.hints,
        }


class FramingChecker:
    def __init__(self, exercise_cfg: dict, framing_cfg: dict):
        self.exercise_id = exercise_cfg.get("id", "")
        self.expected_view = exercise_cfg.get("camera_view", "side")
        self.required = exercise_cfg.get("required_landmarks", [])
        self.setup_hint = exercise_cfg.get("setup_hint", "")
        self.min_vis = framing_cfg.get("min_visibility", 0.5)
        self.min_extent = framing_cfg.get("min_body_height", 0.35)
        self.max_extent = framing_cfg.get("max_body_height", 0.97)
        self.margin = framing_cfg.get("edge_margin", 0.01)
        self.stable_needed = framing_cfg.get("stable_frames", 10)
        self._stable = 0

    def reset(self) -> None:
        self._stable = 0

    def check(self, pose: PoseResult | None) -> FramingStatus:
        if pose is None:
            self._stable = 0
            return FramingStatus(False, False, "unknown", 0.0, ["未检测到人体，请站到摄像头前"])

        hints: list[str] = []
        if self.expected_view == "front":
            # 正面双侧动作需要左右对称关键点都可见
            sides = ("left", "right")
        else:
            sides = (choose_side(pose),)

        missing: list[str] = []
        m = self.margin
        for p in self.required:
            if not pose.has_foot_landmarks and p in ("heel", "foot_index"):
                continue  # COCO-17 后端无细化足部节点，改为以 ankle 为准
            if p in LM:
                idxs = [LM[p]]
            else:
                idxs = [side_index(s, p) for s in sides]
            for i in idxs:
                v = pose.visibility[i]
                xy = pose.norm[i, :2]
                if v < self.min_vis or bool(((xy < m) | (xy > 1 - m)).any()):
                    if p not in missing:
                        missing.append(p)

        visible = pose.visibility > self.min_vis
        pts = pose.norm[visible, :2] if visible.any() else pose.norm[:, :2]
        extent = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))

        if missing:
            if any(p in ("ankle", "heel", "foot_index") for p in missing):
                hints.append("脚部不在画面内，请后退一步或把摄像头放低")
            elif "wrist" in missing or "elbow" in missing:
                hints.append("手臂或手腕超出画面，请后退一步或适当调远镜头")
            elif "shoulder" in missing:
                hints.append("上半身不在画面内，请后退一步")
            else:
                hints.append("部分关节被遮挡，请调整站位确保完整入镜")
        if extent < self.min_extent:
            hints.append("离摄像头太远了，请靠近一些")
        elif extent > self.max_extent and not missing:
            hints.append("离摄像头太近，请后退一步")

        view, _ = estimate_view(pose)
        if self.expected_view == "side" and view == "front":
            hints.append("请侧身对着摄像头（本动作需要侧面机位）")
        elif self.expected_view == "front" and view == "side":
            hints.append("请正面对着摄像头（本动作需要正面机位）")

        ok = not hints
        self._stable = self._stable + 1 if ok else 0
        if ok and view == "oblique" and self.expected_view == "side":
            hints.append("可以再侧一点，角度越正分析越准")  # 仅提示，不阻断
        elif ok and self.exercise_id == "pullup":
            top_y = min(float(pose.norm[LM["left_wrist"], 1]), float(pose.norm[LM["right_wrist"], 1]))
            if top_y < 0.22:
                hints.append("检测到仰拍仰角：将以过杠高度为主判断幅度")
        return FramingStatus(ok, self._stable >= self.stable_needed, view, extent, hints,
                             landmarks_ok=not missing)
