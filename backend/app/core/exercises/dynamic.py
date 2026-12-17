"""配置驱动的 5 个扩展核心动作分析器：
- 侧面：俯卧撑 (pushup)、站姿哑铃二头弯举 (bicep_curl)、箭步蹲 (lunge)
- 正面：哑铃侧平举 (lateral_raise)、站姿过头推举 (overhead_press)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry import (angle_deg, arm_abduction_deg, choose_side, incline_from_horizontal,
                        incline_from_vertical, round_or_none, side_points,
                        signed_line_offset, signed_torso_tilt_deg)
from ..pose_estimator import LM, PoseResult, side_index
from ..state_machine import ConfigDynamicAnalyzer
from .base import Snapshot

DYNAMIC_ISSUE_TEXT: dict[str, dict[str, str]] = {
    "pushup": {
        "depth": "下放深度不足（肘角未屈曲到位）",
        "hip_sag": "塌腰（核心未收紧）",
        "hip_pike": "撅臀（髋部过高）",
        "tempo_fast": "下放过快（离心未受控）",
        "neck": "头颈未保持中立",
    },
    "bicep_curl": {
        "peak_flexion": "顶峰弯举幅度不足",
        "bottom_extension": "底部未充分伸直下放",
        "elbow_drift": "大臂与手肘前移代偿",
        "torso_sway": "躯干后仰甩腰借力",
        "tempo_fast": "下放速度过快",
    },
    "lunge": {
        "depth": "下蹲深度不足",
        "torso_lean": "躯干过度前倾",
        "knee_forward": "前膝过度前冲超过脚尖",
        "tempo_fast": "下蹲速度过快",
    },
    "lateral_raise": {
        "height_short": "抬举高度不足（未接近肩高）",
        "over_raise": "手臂抬举过高（易压迫肩峰）",
        "shrug": "明显耸肩（斜方肌代偿）",
        "asymmetry": "左右手臂高度不对称",
        "torso_sway": "身体左右摆动借力",
    },
    "overhead_press": {
        "lockout": "顶峰未充分推起锁定",
        "asymmetry": "双臂推举高度或发力不对称",
        "shrug": "推举时过度耸肩缩颈",
        "torso_sway": "躯干晃动借力",
        "tempo_fast": "下放速度过快",
    },
}


# ======================================================================
# 1. 俯卧撑 (side)
# ======================================================================
class PushupAnalyzer(ConfigDynamicAnalyzer):
    ISSUE_PRIORITY = ("hip_sag", "hip_pike", "depth", "tempo_fast", "neck")
    HINT_TEXTS = {
        "hip_sag": "收紧腹部和臀部，不要塌腰",
        "hip_pike": "臀部放低，肩髋踝成一条直线",
        "depth": "胸口再靠近地面一些",
        "tempo_fast": "下放慢一点，稳稳控制住",
        "neck": "眼睛看手前方地面，别低头或仰头",
    }
    PHASE_NAMES = ("ready", "descending", "ascending")

    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        side = self.side or choose_side(pose, ("shoulder", "elbow", "wrist", "hip", "ankle"))
        p = side_points(pose, side, ("ear", "shoulder", "elbow", "wrist", "hip", "ankle"))
        raw = {
            "elbow_angle": angle_deg(p["shoulder"], p["elbow"], p["wrist"]),
            "hip_offset": signed_line_offset(p["hip"], p["shoulder"], p["ankle"]),
            "neck_angle": angle_deg(p["ear"], p["shoulder"], p["hip"]),
            "body_incline": incline_from_horizontal(p["shoulder"], p["ankle"]),
        }
        live = {
            "elbow_angle": round_or_none(raw["elbow_angle"], 1),
            "hip_offset": round_or_none(raw["hip_offset"], 3),
            "neck_angle": round_or_none(raw["neck_angle"], 1),
        }
        return side, raw, live

    def evaluate_rep(self, buf, vals, turn_i, side, baseline):
        sag_th = float(self.th.get("plank_sag_ratio", 0.05))
        pike_th = float(self.th.get("plank_pike_ratio", 0.07))
        bad_ratio_th = float(self.checks.get("bad_ratio_threshold", 0.25))
        neck_min = float(self.checks.get("neck_min_angle", 145))

        e_min = float(vals[turn_i])
        off = np.array([s.metrics["hip_offset"] for s in buf], dtype=float)
        neck = np.array([s.metrics["neck_angle"] for s in buf], dtype=float)
        ecc = buf[turn_i].t - buf[0].t
        con = buf[-1].t - buf[turn_i].t
        sag_ratio = float(np.mean(off > sag_th))
        pike_ratio = float(np.mean(off < -pike_th))

        metrics = {
            "min_elbow_angle_deg": round_or_none(e_min),
            "depth_pass_threshold_deg": self.pass_th,
            "hip_offset_mean": round_or_none(float(np.nanmean(off)), 3),
            "sag_time_ratio": round(sag_ratio, 2),
            "pike_time_ratio": round(pike_ratio, 2),
            "neck_angle_mean": round_or_none(float(np.nanmean(neck))),
            "eccentric_sec": round(ecc, 2),
            "concentric_sec": round(con, 2),
        }
        issues: list[str] = []
        if e_min > self.pass_th:
            issues.append("depth")
        if sag_ratio > bad_ratio_th:
            issues.append("hip_sag")
        if pike_ratio > bad_ratio_th:
            issues.append("hip_pike")
        if ecc < float(self.checks.get("min_eccentric_sec", 0.6)):
            issues.append("tempo_fast")
        if float(np.nanmean(neck)) < neck_min:
            issues.append("neck")

        penalty = {"depth": 20, "hip_sag": 25, "hip_pike": 15, "tempo_fast": 10, "neck": 10}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))
        return metrics, issues, score


# ======================================================================
# 2. 站姿哑铃二头弯举 (side)
# ======================================================================
class BicepCurlAnalyzer(ConfigDynamicAnalyzer):
    ISSUE_PRIORITY = ("torso_sway", "elbow_drift", "peak_flexion", "bottom_extension", "tempo_fast")
    HINT_TEXTS = {
        "torso_sway": "挺直腰背，不要靠后仰甩腰借力",
        "elbow_drift": "大臂夹紧体侧，手肘固定别往前跑",
        "peak_flexion": "往上弯举再充分一些，感受二头收缩",
        "bottom_extension": "每次下放到底，手臂接近伸直",
        "tempo_fast": "下放慢一点，控制哑铃回落",
    }
    PHASE_NAMES = ("ready", "ascending", "descending")

    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        side = self.side or choose_side(pose, ("shoulder", "elbow", "wrist", "hip"))
        p = side_points(pose, side, ("shoulder", "elbow", "wrist", "hip"))
        raw = {
            "elbow_angle": angle_deg(p["shoulder"], p["elbow"], p["wrist"]),
            "torso_lean": incline_from_vertical(p["shoulder"], p["hip"]),
            "upper_arm_swing_deg": incline_from_vertical(p["shoulder"], p["elbow"]),
        }
        live = {
            "elbow_angle": round_or_none(raw["elbow_angle"], 1),
            "upper_arm_swing": round_or_none(raw["upper_arm_swing_deg"], 1),
            "torso_lean": round_or_none(raw["torso_lean"], 1),
        }
        return side, raw, live

    def evaluate_rep(self, buf, vals, turn_i, side, baseline):
        e_min = float(vals[turn_i])
        e_start, e_end = float(vals[0]), float(vals[-1])
        swings = np.array([s.metrics["upper_arm_swing_deg"] for s in buf], dtype=float)
        leans = np.array([s.metrics["torso_lean"] for s in buf], dtype=float)
        base_swing = float(np.median([b["upper_arm_swing_deg"] for b in baseline])) if baseline else float(swings[0])
        swing_delta = float(np.nanmax(swings) - base_swing)
        lean_range = float(np.nanmax(leans) - np.nanmin(leans))
        con = buf[turn_i].t - buf[0].t      # 向上弯举是向心
        ecc = buf[-1].t - buf[turn_i].t     # 向下回放是离心

        max_sway = float(self.th.get("max_torso_sway", 10))
        min_ext = float(self.checks.get("min_bottom_extension", 145))

        metrics = {
            "min_elbow_angle_deg": round_or_none(e_min),
            "pass_elbow_threshold_deg": self.pass_th,
            "start_elbow_angle_deg": round_or_none(e_start),
            "end_elbow_angle_deg": round_or_none(e_end),
            "max_upper_arm_swing_deg": round_or_none(float(np.nanmax(swings))),
            "upper_arm_swing_delta_deg": round_or_none(swing_delta),
            "torso_lean_range_deg": round_or_none(lean_range),
            "concentric_sec": round(con, 2),
            "eccentric_sec": round(ecc, 2),
        }
        issues: list[str] = []
        if e_min > self.pass_th:
            issues.append("peak_flexion")
        if min(e_start, e_end) < min_ext:
            issues.append("bottom_extension")
        if swing_delta > 16.0 or float(np.nanmax(swings)) > 28.0:
            issues.append("elbow_drift")
        if lean_range > max_sway:
            issues.append("torso_sway")
        if ecc < float(self.checks.get("min_eccentric_sec", 0.8)):
            issues.append("tempo_fast")

        penalty = {"peak_flexion": 15, "bottom_extension": 15, "elbow_drift": 25,
                   "torso_sway": 25, "tempo_fast": 10}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))
        return metrics, issues, score


# ======================================================================
# 3. 箭步蹲 / 分腿蹲 (side)
# ======================================================================
class LungeAnalyzer(ConfigDynamicAnalyzer):
    ISSUE_PRIORITY = ("knee_forward", "torso_lean", "depth", "tempo_fast")
    HINT_TEXTS = {
        "knee_forward": "重心垂直下沉，前膝别过度往前顶",
        "torso_lean": "挺胸收腹，上半身尽量保持直立",
        "depth": "后膝再往下沉一点",
        "tempo_fast": "下蹲慢一点，稳稳蹲下去",
    }
    PHASE_NAMES = ("ready", "descending", "ascending")

    def _pick_front_side(self, pose: PoseResult) -> str:
        # 根据鼻子相对双肩中心判断朝向，再选前脚一侧作为前腿
        mid_sh_x = float((pose.point(LM["left_shoulder"])[0] + pose.point(LM["right_shoulder"])[0]) / 2)
        nose_x = float(pose.point(LM["nose"])[0])
        la_x, ra_x = float(pose.point(LM["left_ankle"])[0]), float(pose.point(LM["right_ankle"])[0])
        if abs(nose_x - mid_sh_x) > 4.0:
            facing = 1.0 if nose_x >= mid_sh_x else -1.0
            return "left" if la_x * facing >= ra_x * facing else "right"
        return choose_side(pose, ("hip", "knee", "ankle"))

    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        side = self.side or self._pick_front_side(pose)
        back_side = "right" if side == "left" else "left"
        pf = side_points(pose, side, ("shoulder", "hip", "knee", "ankle"))
        pb = side_points(pose, back_side, ("hip", "knee", "ankle"))
        shin = float(np.linalg.norm(pf["knee"] - pf["ankle"])) or 1.0
        facing = 1.0 if float(pose.point(LM["nose"])[0]) >= float(pf["shoulder"][0]) else -1.0
        raw = {
            "front_knee_angle": angle_deg(pf["hip"], pf["knee"], pf["ankle"]),
            "back_knee_angle": angle_deg(pb["hip"], pb["knee"], pb["ankle"]),
            "torso_lean": incline_from_vertical(pf["shoulder"], pf["hip"]),
            "knee_over_toe_ratio": float((pf["knee"][0] - pf["ankle"][0]) * facing) / shin,
        }
        live = {
            "front_knee_angle": round_or_none(raw["front_knee_angle"], 1),
            "back_knee_angle": round_or_none(raw["back_knee_angle"], 1),
            "torso_lean": round_or_none(raw["torso_lean"], 1),
        }
        return side, raw, live

    def evaluate_rep(self, buf, vals, turn_i, side, baseline):
        fk_min = float(vals[turn_i])
        bk = np.array([s.metrics["back_knee_angle"] for s in buf], dtype=float)
        leans = np.array([s.metrics["torso_lean"] for s in buf], dtype=float)
        kot = np.array([s.metrics["knee_over_toe_ratio"] for s in buf], dtype=float)
        ecc = buf[turn_i].t - buf[0].t
        con = buf[-1].t - buf[turn_i].t
        max_lean = float(self.th.get("max_torso_lean", 45))
        max_kot = float(self.checks.get("max_knee_over_toe_ratio", 0.38))

        metrics = {
            "min_front_knee_angle_deg": round_or_none(fk_min),
            "min_back_knee_angle_deg": round_or_none(float(np.nanmin(bk))),
            "depth_pass_threshold_deg": self.pass_th,
            "max_torso_lean_deg": round_or_none(float(np.nanmax(leans))),
            "max_knee_over_toe_ratio": round_or_none(float(np.nanmax(kot)), 3),
            "eccentric_sec": round(ecc, 2),
            "concentric_sec": round(con, 2),
        }
        issues: list[str] = []
        if fk_min > self.pass_th:
            issues.append("depth")
        if float(np.nanmax(leans)) > max_lean:
            issues.append("torso_lean")
        if float(np.nanmax(kot)) > max_kot:
            issues.append("knee_forward")
        if ecc < float(self.checks.get("min_eccentric_sec", 0.7)):
            issues.append("tempo_fast")

        penalty = {"depth": 20, "torso_lean": 15, "knee_forward": 20, "tempo_fast": 10}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))
        return metrics, issues, score


# ======================================================================
# 4. 哑铃侧平举 (front)
# ======================================================================
class LateralRaiseAnalyzer(ConfigDynamicAnalyzer):
    ISSUE_PRIORITY = ("shrug", "over_raise", "asymmetry", "torso_sway", "height_short")
    HINT_TEXTS = {
        "shrug": "沉肩放松，别用脖子耸肩发力",
        "over_raise": "手臂抬到接近肩高即可，别举太高",
        "asymmetry": "注意左右手同步抬起，保持一样高",
        "torso_sway": "身体站稳，别靠左右晃腰甩上去",
        "height_short": "双臂再抬高一些，接近水平高度",
    }
    PHASE_NAMES = ("ready", "ascending", "descending")

    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        ls, rs = pose.point(LM["left_shoulder"]), pose.point(LM["right_shoulder"])
        lw, rw = pose.point(LM["left_wrist"]), pose.point(LM["right_wrist"])
        le, re = pose.point(LM["left_ear"]), pose.point(LM["right_ear"])
        sh_w = float(np.linalg.norm(ls - rs)) or 1.0

        l_abd = arm_abduction_deg(ls, lw)
        r_abd = arm_abduction_deg(rs, rw)
        mean_abd = (l_abd + r_abd) / 2.0
        ear_vis = min(pose.vis(LM["left_ear"]), pose.vis(LM["right_ear"]))
        ear_sh = (
            float(((ls[1] - le[1]) + (rs[1] - re[1])) / 2.0) / sh_w
            if ear_vis >= 0.45
            else float("nan")
        )

        w_vis = min(pose.vis(LM["left_wrist"]), pose.vis(LM["right_wrist"]))
        asym_abd = abs(l_abd - r_abd) if w_vis >= 0.55 else float("nan")
        raw = {
            "left_abduction": l_abd,
            "right_abduction": r_abd,
            "arm_abduction_deg": mean_abd,
            "asymmetry_deg": asym_abd,
            "ear_shoulder_ratio": ear_sh,
            "torso_tilt_deg": signed_torso_tilt_deg(pose),
        }
        live = {
            "arm_abduction": round_or_none(mean_abd, 1),
            "asymmetry": round_or_none(raw["asymmetry_deg"], 1),
            "torso_tilt": round_or_none(raw["torso_tilt_deg"], 1),
        }
        return "both", raw, live

    def evaluate_rep(self, buf, vals, turn_i, side, baseline):
        max_abd = float(vals[turn_i])
        asym = np.array([s.metrics["asymmetry_deg"] for s in buf], dtype=float)
        ear_sh = np.array([s.metrics["ear_shoulder_ratio"] for s in buf], dtype=float)
        tilt = np.array([s.metrics["torso_tilt_deg"] for s in buf], dtype=float)

        valid_es = ear_sh[~np.isnan(ear_sh)]
        valid_base = [b["ear_shoulder_ratio"] for b in baseline if not np.isnan(b.get("ear_shoulder_ratio", float("nan")))]
        if valid_es.size > 0:
            base_es = float(np.median(valid_base)) if valid_base else float(valid_es[0])
            shrug_drop = (base_es - float(np.min(valid_es))) / max(base_es, 0.15)
        else:
            shrug_drop = float("nan")
        sway_range = float(np.nanmax(tilt) - np.nanmin(tilt))

        con = buf[turn_i].t - buf[0].t
        ecc = buf[-1].t - buf[turn_i].t
        over_limit = float(self.th.get("lateral_max_abduction_deg", 102))
        max_asym = float(self.checks.get("max_asymmetry_deg", 12.0))
        max_shrug = float(self.checks.get("max_shrug_drop_ratio", 0.16))
        max_sway = float(self.th.get("max_torso_sway", 10))

        valid_asym = asym[~np.isnan(asym)]
        max_asym_val = float(np.max(valid_asym)) if valid_asym.size > 0 else float("nan")

        metrics = {
            "max_arm_abduction_deg": round_or_none(max_abd),
            "pass_abduction_threshold_deg": self.pass_th,
            "max_abduction_limit_deg": over_limit,
            "max_asymmetry_deg": round_or_none(max_asym_val),
            "shrug_drop_ratio": round_or_none(shrug_drop, 3),
            "torso_sway_range_deg": round_or_none(sway_range),
            "concentric_sec": round(con, 2),
            "eccentric_sec": round(ecc, 2),
        }
        issues: list[str] = []
        if max_abd < self.pass_th:
            issues.append("height_short")
        if max_abd > over_limit:
            issues.append("over_raise")
        if not np.isnan(shrug_drop) and shrug_drop > max_shrug:
            issues.append("shrug")
        if not np.isnan(max_asym_val) and max_asym_val > max_asym:
            issues.append("asymmetry")
        if sway_range > max_sway:
            issues.append("torso_sway")

        penalty = {"height_short": 15, "over_raise": 20, "shrug": 25, "asymmetry": 15, "torso_sway": 20}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))
        return metrics, issues, score


# ======================================================================
# 5. 站姿过头推举 (front)
# ======================================================================
class OverheadPressAnalyzer(ConfigDynamicAnalyzer):
    ISSUE_PRIORITY = ("shrug", "torso_sway", "asymmetry", "lockout", "tempo_fast")
    HINT_TEXTS = {
        "shrug": "推起时保持沉肩，不要缩脖子",
        "torso_sway": "收紧腹部和臀部，身体稳住别晃",
        "asymmetry": "双手同步推起，注意左右一样高",
        "lockout": "向上再推直一点，接近完全伸展",
        "tempo_fast": "下放慢一点，控制回肩部高度",
    }
    PHASE_NAMES = ("ready", "ascending", "descending")

    def extract_metrics(self, pose: PoseResult) -> tuple[str, dict[str, float], dict[str, Any]]:
        ls, rs = pose.point(LM["left_shoulder"]), pose.point(LM["right_shoulder"])
        lelb, relb = pose.point(LM["left_elbow"]), pose.point(LM["right_elbow"])
        lw, rw = pose.point(LM["left_wrist"]), pose.point(LM["right_wrist"])
        le, re = pose.point(LM["left_ear"]), pose.point(LM["right_ear"])

        sh_w = float(np.linalg.norm(ls - rs)) or 1.0
        upper_arm = (float(np.linalg.norm(ls - lelb)) + float(np.linalg.norm(rs - relb))) / 2.0 or 1.0
        l_elb = angle_deg(ls, lelb, lw)
        r_elb = angle_deg(rs, relb, rw)
        mean_elb = (l_elb + r_elb) / 2.0
        # 手腕相对肩部高度（正值 = 手腕高于肩，负值 = 垂在肩下方）
        rack_ratio = float(((ls[1] - lw[1]) + (rs[1] - rw[1])) / 2.0) / upper_arm
        ear_vis = min(pose.vis(LM["left_ear"]), pose.vis(LM["right_ear"]))
        ear_sh = (
            float(((ls[1] - le[1]) + (rs[1] - re[1])) / 2.0) / sh_w
            if ear_vis >= 0.45
            else float("nan")
        )

        arm_vis = min(
            pose.vis(LM["left_wrist"]), pose.vis(LM["right_wrist"]),
            pose.vis(LM["left_elbow"]), pose.vis(LM["right_elbow"]),
        )
        asym_elb = abs(l_elb - r_elb) if arm_vis >= 0.55 else float("nan")
        raw = {
            "left_elbow_angle": l_elb,
            "right_elbow_angle": r_elb,
            "elbow_angle": mean_elb,
            "rack_wrist_ratio": rack_ratio,
            "asymmetry_deg": asym_elb,
            "ear_shoulder_ratio": ear_sh,
            "torso_tilt_deg": signed_torso_tilt_deg(pose),
        }
        live = {
            "elbow_angle": round_or_none(mean_elb, 1),
            "asymmetry": round_or_none(raw["asymmetry_deg"], 1),
            "torso_tilt": round_or_none(raw["torso_tilt_deg"], 1),
        }
        return "both", raw, live

    def is_valid_start_pose(self, metrics: dict[str, float]) -> bool:
        return metrics["rack_wrist_ratio"] >= float(self.checks.get("min_rack_wrist_ratio", -0.45))

    def evaluate_rep(self, buf, vals, turn_i, side, baseline):
        max_elb = float(vals[turn_i])
        asym = np.array([s.metrics["asymmetry_deg"] for s in buf], dtype=float)
        ear_sh = np.array([s.metrics["ear_shoulder_ratio"] for s in buf], dtype=float)
        tilt = np.array([s.metrics["torso_tilt_deg"] for s in buf], dtype=float)

        valid_es = ear_sh[~np.isnan(ear_sh)]
        valid_base = [b["ear_shoulder_ratio"] for b in baseline if not np.isnan(b.get("ear_shoulder_ratio", float("nan")))]
        if valid_es.size > 0:
            base_es = float(np.median(valid_base)) if valid_base else float(valid_es[0])
            shrug_drop = (base_es - float(np.min(valid_es))) / max(base_es, 0.15)
        else:
            shrug_drop = float("nan")
        sway_range = float(np.nanmax(tilt) - np.nanmin(tilt))
        con = buf[turn_i].t - buf[0].t
        ecc = buf[-1].t - buf[turn_i].t

        max_asym = float(self.checks.get("max_asymmetry_deg", 14.0))
        max_shrug = float(self.checks.get("max_shrug_drop_ratio", 0.22))
        max_sway = float(self.th.get("max_torso_sway", 10))

        valid_asym = asym[~np.isnan(asym)]
        max_asym_val = float(np.max(valid_asym)) if valid_asym.size > 0 else float("nan")

        metrics = {
            "max_elbow_angle_deg": round_or_none(max_elb),
            "pass_elbow_threshold_deg": self.pass_th,
            "max_asymmetry_deg": round_or_none(max_asym_val),
            "shrug_drop_ratio": round_or_none(shrug_drop, 3),
            "torso_sway_range_deg": round_or_none(sway_range),
            "concentric_sec": round(con, 2),
            "eccentric_sec": round(ecc, 2),
        }
        issues: list[str] = []
        if max_elb < self.pass_th:
            issues.append("lockout")
        if not np.isnan(max_asym_val) and max_asym_val > max_asym:
            issues.append("asymmetry")
        if not np.isnan(shrug_drop) and shrug_drop > max_shrug:
            issues.append("shrug")
        if sway_range > max_sway:
            issues.append("torso_sway")
        if ecc < float(self.checks.get("min_eccentric_sec", 0.7)):
            issues.append("tempo_fast")

        penalty = {"lockout": 15, "asymmetry": 15, "shrug": 20, "torso_sway": 25, "tempo_fast": 10}
        score = max(0.0, 100.0 - sum(penalty[i] for i in issues))
        return metrics, issues, score
