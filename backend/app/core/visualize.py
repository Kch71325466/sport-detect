"""绘制工具：实时骨架叠加、2×3 多阶段时序拼图（保留原图，仅叠加极细参考线）。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .exercises.base import Snapshot
from .pose_estimator import PoseResult, pose_connections

# ---------------------------------------------------------------- 实时叠加
_CONNS = None


def draw_skeleton(img: np.ndarray, pose: PoseResult, highlight: set[int] | None = None,
                  min_vis: float = 0.4) -> None:
    global _CONNS
    if _CONNS is None:
        _CONNS = pose_connections()
    px = pose.px.astype(int)
    vis = pose.visibility
    thick = max(2, img.shape[0] // 300)
    for a, b in _CONNS:
        if a < 11 or b < 11:  # 面部细节点不画
            continue
        if vis[a] > min_vis and vis[b] > min_vis:
            cv2.line(img, tuple(px[a]), tuple(px[b]), (255, 220, 80), thick, cv2.LINE_AA)
    for i in range(11, 33):
        if vis[i] > min_vis:
            color = (60, 60, 255) if highlight and i in highlight else (80, 255, 120)
            cv2.circle(img, tuple(px[i]), thick + 2, color, -1, cv2.LINE_AA)


def draw_angle_label(img: np.ndarray, pose: PoseResult, joint: int, value: float | None) -> None:
    if value is None or np.isnan(value):
        return
    x, y = pose.px[joint].astype(int)
    scale = max(0.5, img.shape[0] / 1000)
    cv2.putText(img, f"{value:.0f}", (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, f"{value:.0f}", (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def save_jpeg(img: np.ndarray, path: Path, quality: int = 88) -> Path:
    """cv2.imwrite 在 Windows 中文路径下可能失败，统一用 imencode + 写文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    path.write_bytes(buf.tobytes())
    return path


def encode_jpeg(img: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


# 兼容 Phase 1 导入路径，同时把拼图实现解耦到 keyframe_grid.py
from .keyframe_grid import build_keyframe_grid, draw_reference_lines, put_text_cn  # noqa: E402,F401
