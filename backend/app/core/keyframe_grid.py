"""多阶段抽帧与 2×3 时序拼图生成（保留原图细节，仅叠加极细辅助参考线）。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .exercises.base import Snapshot
from .pose_estimator import side_index

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]


@lru_cache(maxsize=8)
def _font(size: int):
    from PIL import ImageFont

    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def put_text_cn(img: np.ndarray, items: list[tuple[str, tuple[int, int], tuple[int, int, int]]],
                size: int = 20, bg: tuple[int, int, int] | None = (0, 0, 0)) -> np.ndarray:
    """OpenCV 不支持中文，借助 Pillow 绘制。items: (文本, (x, y), BGR 颜色)。"""
    from PIL import Image, ImageDraw

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _font(size)
    for text, (x, y), color in items:
        if bg is not None:
            l, t, r, b = draw.textbbox((x, y), text, font=font)
            draw.rectangle((l - 4, t - 3, r + 4, b + 3), fill=bg[::-1])
        draw.text((x, y), text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _dashed_line(img: np.ndarray, p1, p2, color, thickness: int = 1, dash: int = 8) -> None:
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    length = float(np.linalg.norm(p2 - p1))
    if length < 1:
        return
    n = max(1, int(length // dash))
    for i in range(0, n, 2):
        a = p1 + (p2 - p1) * (i / n)
        b = p1 + (p2 - p1) * (min(i + 1, n) / n)
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, thickness, cv2.LINE_AA)


def draw_reference_lines(img: np.ndarray, snap: Snapshot, exercise_id: str, side: str) -> None:
    """按动作类型绘制极细参考线，不覆盖骨骼粗线，避免遮挡腰背/肩颈轮廓。"""
    px = snap.px
    h, w = img.shape[:2]

    if exercise_id == "squat":
        heel, toe = px[side_index(side, "heel")], px[side_index(side, "foot_index")]
        mid_x = int((heel[0] + toe[0]) / 2)
        _dashed_line(img, (mid_x, 0), (mid_x, h), (0, 220, 255), 1)          # 足中垂线
        knee_y = int(px[side_index(side, "knee")][1])
        _dashed_line(img, (0, knee_y), (w, knee_y), (255, 180, 0), 1)        # 膝关节水平线
    elif exercise_id == "plank":
        sh, an = px[side_index(side, "shoulder")], px[side_index(side, "ankle")]
        _dashed_line(img, sh, an, (0, 220, 255), 1)                           # 肩-踝参考直线
    elif exercise_id == "pushup":
        sh, an = px[side_index(side, "shoulder")], px[side_index(side, "ankle")]
        _dashed_line(img, sh, an, (0, 220, 255), 1)                           # 肩-踝直线
        sh_x = int(sh[0])
        _dashed_line(img, (sh_x, 0), (sh_x, h), (255, 180, 0), 1)            # 肩部垂线
    elif exercise_id == "bicep_curl":
        sh_x = int(px[side_index(side, "shoulder")][0])
        _dashed_line(img, (sh_x, 0), (sh_x, h), (0, 220, 255), 1)            # 肩垂线（参照肘部前移）
    elif exercise_id == "lunge":
        ank_x = int(px[side_index(side, "ankle")][0])
        _dashed_line(img, (ank_x, 0), (ank_x, h), (0, 220, 255), 1)          # 前脚踝垂线
        sh, hip = px[side_index(side, "shoulder")], px[side_index(side, "hip")]
        _dashed_line(img, sh, hip, (255, 180, 0), 1)                         # 躯干直线度参考
    elif exercise_id in ("lateral_raise", "overhead_press"):
        ls, rs = px[11], px[12]
        lw, rw = px[15], px[16]
        _dashed_line(img, ls, rs, (0, 220, 255), 1)                          # 双肩水平/对称线
        _dashed_line(img, lw, rw, (255, 180, 0), 1)                          # 双腕对称高度线
        if exercise_id == "overhead_press":
            mid_x = int((ls[0] + rs[0]) / 2)
            _dashed_line(img, (mid_x, 0), (mid_x, h), (160, 220, 160), 1)    # 身体中线
    elif exercise_id == "rdl":
        ank_x = int(px[side_index(side, "ankle")][0])
        _dashed_line(img, (ank_x, 0), (ank_x, h), (0, 220, 255), 1)          # 脚踝垂线（参考小腿垂直）
        knee_x = int(px[side_index(side, "knee")][0])
        _dashed_line(img, (knee_x, 0), (knee_x, h), (255, 180, 0), 1)        # 膝前缘垂线（参考哑铃贴腿）
    elif exercise_id == "pullup":
        lw, rw = px[15], px[16]
        _dashed_line(img, lw, rw, (0, 220, 255), 1)                          # 单杠握位水平线
        ls, rs = px[11], px[12]
        _dashed_line(img, ls, rs, (255, 180, 0), 1)                          # 双肩水平线


def build_keyframe_grid(
    keyframes: list[tuple[str, Snapshot]],
    exercise_id: str,
    side: str,
    title: str = "",
    tile_width: int = 400,
    cols: int = 3,
) -> np.ndarray:
    if not keyframes:
        raise ValueError("没有可用关键帧")
    t0 = keyframes[0][1].t
    tiles = []
    for label, snap in keyframes:
        img = snap.image()
        draw_reference_lines(img, snap, exercise_id, side)
        scale = tile_width / img.shape[1]
        img = cv2.resize(img, (tile_width, int(img.shape[0] * scale)))
        img = put_text_cn(img, [(f"{label}  {snap.t - t0:.2f}s", (8, 6), (255, 255, 255))], size=18)
        tiles.append(img)
    tile_h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, tile_h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    pad = 4
    rows = []
    for r in range(0, len(tiles), cols):
        row = [
            cv2.copyMakeBorder(t, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            for t in tiles[r:r + cols]
        ]
        rows.append(np.hstack(row))
    grid = np.vstack(rows)
    if title:
        header = np.full((40, grid.shape[1], 3), 30, np.uint8)
        header = put_text_cn(header, [(title, (10, 8), (255, 255, 255))], size=20, bg=None)
        grid = np.vstack([header, grid])
    return grid
