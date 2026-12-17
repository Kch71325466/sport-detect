"""运动学几何计算（全部基于像素坐标，图像坐标系 y 轴向下）。"""
from __future__ import annotations

import math

import numpy as np

from .pose_estimator import PoseResult, side_index


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """三点夹角 ∠abc（度），范围 [0, 180]。"""
    ba, bc = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-9:
        return float("nan")
    cos = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def incline_from_vertical(top: np.ndarray, bottom: np.ndarray) -> float:
    """线段 bottom->top 与竖直向上方向的夹角（度）。躯干前倾角 = incline(肩, 髋)。"""
    dx, dy = top[0] - bottom[0], bottom[1] - top[1]  # dy>0 表示 top 在上方
    return math.degrees(math.atan2(abs(dx), dy)) if (dx or dy) else float("nan")


def incline_from_horizontal(p1: np.ndarray, p2: np.ndarray) -> float:
    """线段与水平线的夹角（度），范围 [0, 90]。"""
    dx, dy = abs(p2[0] - p1[0]), abs(p2[1] - p1[1])
    return math.degrees(math.atan2(dy, dx)) if (dx or dy) else float("nan")


def arm_abduction_deg(shoulder: np.ndarray, wrist: np.ndarray) -> float:
    """手臂相对竖直向下方向的外展角度（度），下垂≈0°，平举≈90°，高举>90°。"""
    dx = abs(float(wrist[0] - shoulder[0]))
    dy = float(wrist[1] - shoulder[1])  # 屏幕坐标 y 向下，下垂时 dy > 0
    return math.degrees(math.atan2(dx, dy)) if (dx or dy) else float("nan")


def signed_torso_tilt_deg(pose: PoseResult) -> float:
    """正面视角躯干相对竖直方向的偏斜角（度，绝对值），用于检测左右甩腰晃动。"""
    mid_sh = (pose.point(11) + pose.point(12)) / 2
    mid_hip = (pose.point(23) + pose.point(24)) / 2
    return incline_from_vertical(mid_sh, mid_hip)


def signed_line_offset(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """点 p 到直线 ab 的垂直距离 / |ab|。

    符号：p 在直线“下方”（图像 y 更大，即朝地面方向）为正，上方为负。
    平板支撑中：正值 = 塌腰，负值 = 撅臀。
    """
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    ab = b - a
    length = float(np.linalg.norm(ab))
    if length < 1e-9:
        return float("nan")
    cross = ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])
    dist = cross / length
    # 法向量 (−ab_y, ab_x) 指向哪边取决于 ab 方向；统一换算为“朝下为正”
    normal_y = ab[0] / length
    sign = 1.0 if normal_y >= 0 else -1.0
    return sign * dist / length


def choose_side(pose: PoseResult, parts: tuple[str, ...] = ("shoulder", "hip", "knee", "ankle")) -> str:
    """侧面机位下选择可见度更高的一侧身体。"""
    score = {s: sum(pose.vis(side_index(s, p)) for p in parts) for s in ("left", "right")}
    return "left" if score["left"] >= score["right"] else "right"


def side_points(pose: PoseResult, side: str, parts: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {p: pose.point(side_index(side, p)) for p in parts}


def estimate_view(pose: PoseResult) -> tuple[str, float]:
    """根据肩宽/躯干长度估计机位：side（侧面）/ front（正面或背面）/ oblique（斜侧）。"""
    ls, rs = pose.point(11), pose.point(12)
    lh, rh = pose.point(23), pose.point(24)
    shoulder_w = float(np.linalg.norm(ls - rs))  # 用欧氏距离，站姿/卧姿通用
    torso = float(np.linalg.norm((ls + rs) / 2 - (lh + rh) / 2))
    if torso < 1e-6:
        return "unknown", 0.0
    ratio = shoulder_w / torso
    if ratio < 0.35:
        return "side", ratio
    if ratio > 0.6:
        return "front", ratio
    return "oblique", ratio


def round_or_none(x: float | None, nd: int = 1) -> float | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)
