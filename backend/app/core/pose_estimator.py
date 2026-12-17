"""姿态估计抽象层（多后端：MediaPipe Full / MediaPipe Lite / YOLO11-Pose ONNX）。

所有后端统一输出 MediaPipe 33 点拓扑的 PoseResult，供几何计算与 9 个动作分析器无缝复用。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .smoother import OneEuroFilter

LM = {
    "nose": 0,
    "left_eye": 2, "right_eye": 5,
    "left_ear": 7, "right_ear": 8,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}
NUM_LANDMARKS = 33

# COCO-17 索引 -> MediaPipe-33 索引映射
COCO17_TO_MP33 = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def side_index(side: str, part: str) -> int:
    """side_index('left', 'knee') -> 25"""
    return LM[f"{side}_{part}"]


@dataclass
class PoseResult:
    norm: np.ndarray        # (33, 3) 归一化 x, y, z
    visibility: np.ndarray  # (33,)
    width: int
    height: int
    has_foot_landmarks: bool = True  # COCO-17 (YOLO-Pose) 无足跟/脚尖节点时为 False

    @property
    def px(self) -> np.ndarray:
        """(33, 2) 像素坐标。角度计算必须用像素坐标，否则画面宽高比会扭曲角度。"""
        return self.norm[:, :2] * np.array([self.width, self.height], dtype=np.float64)

    def point(self, idx: int) -> np.ndarray:
        return self.px[idx]

    def vis(self, idx: int) -> float:
        return float(self.visibility[idx])


class PoseEstimator(ABC):
    backend_id: str = "base"

    @abstractmethod
    def process(self, image_bgr: np.ndarray, t: float) -> PoseResult | None: ...

    def close(self) -> None:
        pass


class MediaPipePoseEstimator(PoseEstimator):
    def __init__(
        self,
        model_path: str | Path,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        max_input_side: int = 960,
        smoothing: dict | None = None,
        backend_id: str = "mediapipe_full",
    ):
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            PoseLandmarker,
            PoseLandmarkerOptions,
            RunningMode,
        )

        self.backend_id = backend_id
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"缺少姿态模型 {model_path}，请运行 python backend/tools/download_models.py"
            )
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._max_side = max_input_side
        self._filter = OneEuroFilter(**smoothing) if smoothing else None
        self._last_ts_ms = -1
        self._last_seen_t: float | None = None

    def process(self, image_bgr: np.ndarray, t: float) -> PoseResult | None:
        import mediapipe as mp

        h, w = image_bgr.shape[:2]
        scale = min(1.0, self._max_side / max(h, w))
        small = cv2.resize(image_bgr, (int(w * scale), int(h * scale))) if scale < 1 else image_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ts_ms = max(int(t * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        res = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ts_ms
        )
        if not res.pose_landmarks:
            return None
        lms = res.pose_landmarks[0]
        norm = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float64)
        vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in lms])

        if self._filter is not None:
            if self._last_seen_t is not None and t - self._last_seen_t > 0.5:
                self._filter.reset()
            norm[:, :2] = self._filter(norm[:, :2], t)
        self._last_seen_t = t
        return PoseResult(norm=norm, visibility=vis, width=w, height=h, has_foot_landmarks=True)

    def close(self) -> None:
        self._landmarker.close()


def decode_yolo_pose_output(
    output: np.ndarray,
    img_w: int,
    img_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_thres: float = 0.35,
) -> tuple[np.ndarray, np.ndarray] | None:
    """解码 YOLOv8/YOLO11-Pose 输出 (1, 56, 8400) -> 映射为 MediaPipe 33 点 (norm, visibility)。"""
    preds = np.squeeze(output)
    if preds.ndim != 2:
        return None
    if preds.shape[0] == 56 and preds.shape[1] != 56:
        preds = preds.T  # (8400, 56)
    if preds.shape[1] < 56:
        return None

    scores = preds[:, 4]
    mask = scores >= conf_thres
    if not np.any(mask):
        return None
    cand = preds[mask]
    # 兼顾置信度与人体框面积，优先选主体人物
    areas = cand[:, 2] * cand[:, 3]
    best = cand[int(np.argmax(cand[:, 4] * np.sqrt(np.maximum(areas, 1.0))))]

    kpts = best[5:56].reshape(17, 3)  # x, y (in 640 letterbox), conf
    norm = np.zeros((NUM_LANDMARKS, 3), dtype=np.float64)
    vis = np.zeros((NUM_LANDMARKS,), dtype=np.float64)

    for coco_i, mp_i in enumerate(COCO17_TO_MP33):
        kx, ky, kc = float(kpts[coco_i, 0]), float(kpts[coco_i, 1]), float(kpts[coco_i, 2])
        ox = (kx - pad_x) / max(scale, 1e-6)
        oy = (ky - pad_y) / max(scale, 1e-6)
        norm[mp_i, 0] = np.clip(ox / max(img_w, 1), 0.0, 1.0)
        norm[mp_i, 1] = np.clip(oy / max(img_h, 1), 0.0, 1.0)
        vis[mp_i] = float(np.clip(kc, 0.0, 1.0))

    # 用脚踝位置填充足部节点但保持 visibility=0，避免下游索引越界
    for side in ("left", "right"):
        ank_i = LM[f"{side}_ankle"]
        norm[LM[f"{side}_heel"], :2] = norm[ank_i, :2]
        norm[LM[f"{side}_foot_index"], :2] = norm[ank_i, :2]
    return norm, vis


class YoloPoseEstimator(PoseEstimator):
    """可选高精度 YOLO11-Pose 后端（基于 ONNX Runtime，支持弱光与局部遮挡鲁棒追踪）。"""

    backend_id = "yolo_pose"

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.35,
        input_size: int = 640,
        smoothing: dict | None = None,
    ):
        import onnxruntime as ort

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"缺少 YOLO-Pose 模型 {model_path}，请运行 python backend/tools/download_models.py"
            )
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = set(ort.get_available_providers())
        use_providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self._sess = ort.InferenceSession(model_path.read_bytes(), providers=use_providers)
        self._input_name = self._sess.get_inputs()[0].name
        self._size = input_size
        self._conf = conf_threshold
        self._filter = OneEuroFilter(**smoothing) if smoothing else None
        self._last_seen_t: float | None = None

    def process(self, image_bgr: np.ndarray, t: float) -> PoseResult | None:
        h, w = image_bgr.shape[:2]
        sz = self._size
        scale = min(sz / max(w, 1), sz / max(h, 1))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image_bgr, (nw, nh))
        pad_x = (sz - nw) / 2.0
        pad_y = (sz - nh) / 2.0
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        top, left = int(round(pad_y)), int(round(pad_x))
        canvas[top:top + nh, left:left + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]  # (1, 3, 640, 640)
        out = self._sess.run(None, {self._input_name: tensor})[0]
        decoded = decode_yolo_pose_output(out, w, h, scale, left, top, self._conf)
        if decoded is None:
            return None
        norm, vis = decoded

        if self._filter is not None:
            if self._last_seen_t is not None and t - self._last_seen_t > 0.5:
                self._filter.reset()
            norm[:, :2] = self._filter(norm[:, :2], t)
        self._last_seen_t = t
        return PoseResult(norm=norm, visibility=vis, width=w, height=h, has_foot_landmarks=False)


def pose_connections() -> list[tuple[int, int]]:
    """复用 MediaPipe 官方骨架拓扑。"""
    try:
        from mediapipe.tasks.python.vision import PoseLandmarksConnections

        return [(c.start, c.end) for c in PoseLandmarksConnections.POSE_LANDMARKS]
    except Exception:  # pragma: no cover - 兜底拓扑
        return [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
                (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (28, 30),
                (29, 31), (30, 32), (27, 31), (28, 32)]


def available_pose_backends(cfg: dict[str, Any], backend_dir: Path) -> list[dict[str, Any]]:
    pose_cfg = cfg.get("pose", {})
    backends_cfg = pose_cfg.get("backends", {})
    items = [
        {
            "id": "mediapipe_full",
            "label": "MediaPipe Full（默认均衡）",
            "model": backends_cfg.get("mediapipe_full", pose_cfg.get("model", "models/pose_landmarker_full.task")),
            "desc": "CPU 实时流畅，提供完整 33 个全身含足部节点",
        },
        {
            "id": "mediapipe_lite",
            "label": "MediaPipe Lite（极速轻量）",
            "model": backends_cfg.get("mediapipe_lite", "models/pose_landmarker_lite.task"),
            "desc": "推理最快，适合低功耗笔记本",
        },
        {
            "id": "yolo_pose",
            "label": "YOLO11-Pose ONNX（弱光/遮挡鲁棒）",
            "model": backends_cfg.get("yolo_pose", "models/yolo11n-pose.onnx"),
            "desc": "基于 COCO-17 关键点与 ONNX Runtime，暗光和深色衣物下更稳定",
        },
    ]
    out = []
    for it in items:
        p = Path(it["model"])
        full = p if p.is_absolute() else (backend_dir / p)
        ort_ok = True
        if it["id"] == "yolo_pose":
            try:
                import onnxruntime  # noqa: F401
            except ImportError:
                ort_ok = False
        out.append({
            "id": it["id"],
            "label": it["label"],
            "desc": it["desc"],
            "available": full.exists() and ort_ok,
        })
    return out


def create_estimator(cfg: dict, backend_dir: Path, backend_id: str | None = None) -> PoseEstimator:
    pose_cfg = cfg["pose"]
    selected = backend_id or pose_cfg.get("default_backend", "mediapipe_full")
    backends_cfg = pose_cfg.get("backends", {})

    if selected == "yolo_pose":
        rel = backends_cfg.get("yolo_pose", "models/yolo11n-pose.onnx")
        return YoloPoseEstimator(
            model_path=(backend_dir / rel),
            conf_threshold=float(pose_cfg.get("yolo_conf_threshold", 0.35)),
            smoothing=cfg.get("smoothing"),
        )

    if selected == "mediapipe_lite":
        rel = backends_cfg.get("mediapipe_lite", "models/pose_landmarker_lite.task")
    else:
        selected = "mediapipe_full"
        rel = backends_cfg.get("mediapipe_full", pose_cfg.get("model", "models/pose_landmarker_full.task"))

    return MediaPipePoseEstimator(
        model_path=(backend_dir / rel),
        min_detection_confidence=pose_cfg.get("min_detection_confidence", 0.5),
        min_tracking_confidence=pose_cfg.get("min_tracking_confidence", 0.5),
        max_input_side=pose_cfg.get("max_input_side", 960),
        smoothing=cfg.get("smoothing"),
        backend_id=selected,
    )
