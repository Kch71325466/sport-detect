"""第二梯队进阶动作分析器：
- 哑铃罗马尼亚硬拉 RDL (rdl，侧面)
- 引体向上 (pullup，正面/背面，含仰拍畸变提示与轻微遮挡容错)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry import (angle_deg, choose_side, incline_from_vertical, round_or_none,
                        side_points, signed_torso_tilt_deg)
from ..pose_estimator import LM, PoseResult
from ..state_machine import ConfigDynamicAnalyzer

ADVANCED_ISSUE_TEXT: dict[str, dict[str, str]] = {
    "rdl": {
        "hinge_depth": "屈髋幅度不足（折髋不够充分）",
        "squat_like": "屈膝过多做成了深蹲（小腿未保持近垂直）",
        "bar_drift": "哑铃/手腕离腿过远（未贴腿下放）",
        "lumbar_risk": "躯干前倾过高，存在弓腰代偿高风险",
        "tempo_fast": "离心下放速度过快",
    },
    "pullup": {
        "chin_over_bar": "顶峰拉起高度不足（未接近/过杠）",
        "bottom_extension": "底部未充分伸直手臂（半程引体）",
        "kipping_swing": "躯干明显摆动甩腿借力",
        "asymmetry": "左右手臂发力不对称",
    },
}


# ======================================================================
# 1. 哑铃罗马尼亚硬拉 (RDL, side)
# ======================================================================
class RDLAnalyzer(ConfigDynamicAnalyzer):
    ISSUE_PRIORITY = ("lumbar_risk", "squat_like", "bar_drift", "hinge_depth", "tempo_fast")
    HINT_TEXTS = {
        "lumbar_risk": "警示：俯身过深或疑似圆背，请立即收紧背部并减小幅度！",
        "squat_like": "减少屈膝，保持小腿垂直，臀部往后推",
        "bar_drift": "哑铃紧贴大腿和小腿前侧滑动",
        "hinge_depth": "臀部再往后推，加大屈髋幅度",
        "tempo_fast": "下放慢一点，感受大腿后侧拉伸",
    }
    PHASE_NAMES = ("ready", "descending", "ascending")

    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        side = self.side or choose_side(pose, ("shoulder", "hip", "knee", "ankle", "wrist"))
        p = side_points(pose, side, ("shoulder", "wrist", "hip", "knee", "ankle"))
        thigh = float(np.linalg.norm(p["hip"] - p["knee"])) or 1.0
        raw = {
            "hip_angle": angle_deg(p["shoulder"], p["hip"], p["knee"]),
            "knee_angle": angle_deg(p["hip"], p["knee"], p["ankle"]),
            "torso_lean": incline_from_vertical(p["shoulder"], p["hip"]),
            "wrist_leg_ratio": abs(float(p["wrist"][0] - p["knee"][0])) / thigh,
        }
        live = {
            "hip_angle": round_or_none(raw["hip_angle"], 1),
            "knee_angle": round_or_none(raw["knee_angle"], 1),
            "torso_lean": round_or_none(raw["torso_lean"], 1),
        }
        return side, raw, live

    def evaluate_rep(self, buf, vals, turn_i, side, baseline):
        h_min = float(vals[turn_i])
        knees = np.array([s.metrics["knee_angle"] for s in buf], dtype=float)
        leans = np.array([s.metrics["torso_lean"] for s in buf], dtype=float)
        drifts = np.array([s.metrics["wrist_leg_ratio"] for s in buf], dtype=float)
        ecc = buf[turn_i].t - buf[0].t
        con = buf[-1].t - buf[turn_i].t

        min_knee = float(np.nanmin(knees))
        max_lean = float(np.nanmax(leans))
        max_drift = float(np.nanmax(drifts))

        min_knee_rdl = float(self.checks.get("min_knee_angle_rdl", 132))
        max_drift_th = float(self.checks.get("max_wrist_leg_ratio", 0.45))
        high_risk_lean = float(self.checks.get("high_risk_lean_deg", 72))
        if "lumbar" in (self.profile.get("protect_joints") or []):
            high_risk_lean = min(high_risk_lean, 64.0)

        metrics = {
            "min_hip_angle_deg": round_or_none(h_min),
            "pass_hip_threshold_deg": self.pass_th,
            "min_knee_angle_deg": round_or_none(min_knee),
            "max_torso_lean_deg": round_or_none(max_lean),
            "max_wrist_leg_ratio": round_or_none(max_drift, 3),
            "eccentric_sec": round(ecc, 2),
            "concentric_sec": round(con, 2),
            "high_risk_lumbar": max_lean > high_risk_lean,
        }
        issues: list[str] = []
        if max_lean > high_risk_lean:
            issues.append("lumbar_risk")
        if h_min > self.pass_th:
            issues.append("hinge_depth")
        if min_knee < min_knee_rdl:
            issues.append("squat_like")
        if max_drift > max_drift_th:
            issues.append("bar_drift")
        if ecc < float(self.checks.get("min_eccentric_sec", 0.9)):
            issues.append("tempo_fast")

        penalty = {"lumbar_risk": 35, "hinge_depth": 15, "squat_like": 20, "bar_drift": 15, "tempo_fast": 10}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))
        return metrics, issues, score


# ======================================================================
# 2. 引体向上 (pullup, front / back)
# ======================================================================
class PullupAnalyzer(ConfigDynamicAnalyzer):
    ISSUE_PRIORITY = ("kipping_swing", "chin_over_bar", "bottom_extension", "asymmetry")
    HINT_TEXTS = {
        "kipping_swing": "控制核心别甩腿借力，直上直下",
        "chin_over_bar": "再拉高一点，让下巴靠近或过手腕高度",
        "bottom_extension": "下放到底让手臂接近伸直，再拉下一次",
        "asymmetry": "双臂同步均匀发力，注意别歪向一边",
    }
    PHASE_NAMES = ("ready", "ascending", "descending")

    def __init__(self, cfg: dict, profile: dict, session_cfg: dict | None = None):
        super().__init__(cfg, profile, session_cfg)
        self._last_valid_wrist_y: float | None = None

    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        ls, rs = pose.point(LM["left_shoulder"]), pose.point(LM["right_shoulder"])
        lelb, relb = pose.point(LM["left_elbow"]), pose.point(LM["right_elbow"])
        lw, rw = pose.point(LM["left_wrist"]), pose.point(LM["right_wrist"])
        le, re = pose.point(LM["left_ear"]), pose.point(LM["right_ear"])

        l_vis = min(pose.vis(LM["left_elbow"]), pose.vis(LM["left_wrist"]))
        r_vis = min(pose.vis(LM["right_elbow"]), pose.vis(LM["right_wrist"]))
        l_elb = angle_deg(ls, lelb, lw)
        r_elb = angle_deg(rs, relb, rw)

        # 轻微手臂遮挡容错：若单侧被单杠/立柱短时遮挡，优先取清晰侧的肘角，不因遮挡丢失本次动作
        if l_vis >= 0.45 and r_vis >= 0.45:
            mean_elb = (l_elb + r_elb) / 2.0
            asym = abs(l_elb - r_elb)
            wrist_y = float((lw[1] + rw[1]) / 2.0)
            self._last_valid_wrist_y = wrist_y
        elif l_vis >= r_vis and l_vis >= 0.30:
            mean_elb = l_elb
            asym = float("nan")
            wrist_y = float(lw[1])
            self._last_valid_wrist_y = wrist_y
        elif r_vis >= 0.30:
            mean_elb = r_elb
            asym = float("nan")
            wrist_y = float(rw[1])
            self._last_valid_wrist_y = wrist_y
        else:
            mean_elb = (l_elb + r_elb) / 2.0
            asym = float("nan")
            wrist_y = self._last_valid_wrist_y if self._last_valid_wrist_y is not None else float((lw[1] + rw[1]) / 2.0)

        upper_arm = max(float(np.linalg.norm(ls - lelb)), float(np.linalg.norm(rs - relb)), 1.0)
        # 用耳朵或鼻子高度推算下巴位置（背对镜头时用耳部高度，兼容正面/背面机位）
        if pose.vis(LM["nose"]) >= 0.45:
            head_y = float(pose.point(LM["nose"])[1]) + 0.12 * upper_arm
        else:
            head_y = float((le[1] + re[1]) / 2.0) + 0.12 * upper_arm

        chin_above_ratio = (wrist_y - head_y) / upper_arm
        # 仰拍透视检测：手腕处于画面很靠上且肩宽比躯干偏宽时，提示存在低机位仰拍畸变
        wrist_top_norm = min(float(pose.norm[LM["left_wrist"], 1]), float(pose.norm[LM["right_wrist"], 1]))
        upward_tilt = 1.0 if wrist_top_norm < 0.22 else 0.0

        raw = {
            "elbow_angle": mean_elb,
            "chin_above_wrist_ratio": chin_above_ratio,
            "asymmetry_deg": asym,
            "torso_tilt_deg": signed_torso_tilt_deg(pose),
            "upward_tilt": upward_tilt,
        }
        live = {
            "elbow_angle": round_or_none(mean_elb, 1),
            "chin_ratio": round_or_none(chin_above_ratio, 2),
            "torso_tilt": round_or_none(raw["torso_tilt_deg"], 1),
            "upward_tilt": bool(upward_tilt),
        }
        return "both", raw, live

    def evaluate_rep(self, buf, vals, turn_i, side, baseline):
        e_min = float(vals[turn_i])
        e_start, e_end = float(vals[0]), float(vals[-1])
        chins = np.array([s.metrics["chin_above_wrist_ratio"] for s in buf], dtype=float)
        asym = np.array([s.metrics["asymmetry_deg"] for s in buf], dtype=float)
        tilt = np.array([s.metrics["torso_tilt_deg"] for s in buf], dtype=float)
        upward = any(s.metrics.get("upward_tilt", 0) > 0.5 for s in buf)

        max_chin = float(np.nanmax(chins))
        sway_range = float(np.nanmax(tilt) - np.nanmin(tilt))
        valid_asym = asym[~np.isnan(asym)]
        max_asym = float(np.max(valid_asym)) if valid_asym.size > 0 else float("nan")

        con = buf[turn_i].t - buf[0].t
        ecc = buf[-1].t - buf[turn_i].t

        min_chin_th = float(self.checks.get("min_chin_above_wrist_ratio", -0.05))
        min_ext = float(self.checks.get("min_bottom_extension", 142))
        max_kip = float(self.checks.get("max_kipping_sway_deg", 18.0))
        max_asym_th = float(self.checks.get("max_asymmetry_deg", 15.0))

        metrics = {
            "min_elbow_angle_deg": round_or_none(e_min),
            "pass_elbow_threshold_deg": self.pass_th,
            "peak_chin_above_wrist_ratio": round_or_none(max_chin, 3),
            "start_elbow_angle_deg": round_or_none(e_start),
            "end_elbow_angle_deg": round_or_none(e_end),
            "max_asymmetry_deg": round_or_none(max_asym),
            "torso_swing_range_deg": round_or_none(sway_range),
            "concentric_sec": round(con, 2),
            "eccentric_sec": round(ecc, 2),
            "upward_perspective_hint": upward,
        }
        issues: list[str] = []
        # 综合肘角与过杠高度判断，减轻仰拍角度误差影响
        if max_chin < min_chin_th and e_min > self.pass_th:
            issues.append("chin_over_bar")
        if min(e_start, e_end) < min_ext:
            issues.append("bottom_extension")
        if sway_range > max_kip:
            issues.append("kipping_swing")
        if not np.isnan(max_asym) and max_asym > max_asym_th:
            issues.append("asymmetry")

        penalty = {"chin_over_bar": 20, "bottom_extension": 15, "kipping_swing": 20, "asymmetry": 15}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))
        return metrics, issues, score
