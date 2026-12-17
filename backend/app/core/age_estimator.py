"""准备期可选年龄段粗估（三档：youth / adult / senior）。

设计原则：
1. 仅在开练前正面准备阶段、人脸足够清晰近景时触发；
2. 只输出三档粗略分组（儿童青少年 / 青壮年 / 银发族）用于界面默认预选，绝不输出或保存具体预测岁数；
3. 模型文件缺失时优雅降级返回 unavailable，不影响主训练流程。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Adience 8 档中心年龄，用于概率加权期望
BRACKET_CENTERS = np.array([1.0, 5.0, 10.0, 17.5, 28.5, 40.5, 50.5, 68.0], dtype=np.float64)
MEAN_BGR = (78.4263377603, 87.7689143744, 114.895847746)
TIER_LABELS = {
    "youth": "青少年 (<18岁)",
    "adult": "青壮年/成年",
    "senior": "银发族 (55岁以上)",
}


def probs_to_tier(probs: np.ndarray) -> tuple[str, float]:
    """将 8 档分布映射为三档粗略分组与置信度。"""
    p = np.asarray(probs, dtype=np.float64).ravel()
    s = float(p.sum())
    if s <= 0 or p.size != 8:
        return "adult", 0.0
    p = p / s
    expected = float(np.dot(p, BRACKET_CENTERS))
    if expected < 18.5:
        tier = "youth"
        conf = float(p[:4].sum())
    elif expected >= 53.0:
        tier = "senior"
        conf = float(p[6:].sum())
    else:
        tier = "adult"
        conf = float(p[4:7].sum())
    return tier, round(conf, 2)


@dataclass
class AgeEstimate:
    ok: bool
    age_group: str | None = None
    label: str | None = None
    confidence: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "age_group": self.age_group,
            "label": self.label,
            "confidence": self.confidence,
            "reason": self.reason,
        }


class AgeGroupEstimator:
    """基于 MediaPipe FaceDetector + OpenCV DNN (age_googlenet.onnx) 的本地粗估器。"""

    def __init__(
        self,
        face_model: str | Path,
        age_model: str | Path,
        min_face_conf: float = 0.6,
        min_face_width_ratio: float = 0.08,
    ):
        self.face_path = Path(face_model)
        self.age_path = Path(age_model)
        self.min_face_conf = min_face_conf
        self.min_face_width_ratio = min_face_width_ratio
        self._detector = None
        self._net = None
        self._init_error: str | None = None

    @property
    def available(self) -> bool:
        return self.face_path.exists() and self.age_path.exists()

    def _ensure_loaded(self) -> bool:
        if self._detector is not None and self._net is not None:
            return True
        if self._init_error is not None:
            return False
        if not self.available:
            self._init_error = "年龄预估模型尚未下载"
            return False
        try:
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions, RunningMode

            opts = FaceDetectorOptions(
                base_options=BaseOptions(model_asset_buffer=self.face_path.read_bytes()),
                running_mode=RunningMode.IMAGE,
                min_detection_confidence=self.min_face_conf,
            )
            self._detector = FaceDetector.create_from_options(opts)
            # 使用字节缓冲加载，规避 Windows 中文路径下 OpenCV C++ 读文件失败的问题
            onnx_buf = np.frombuffer(self.age_path.read_bytes(), dtype=np.uint8)
            self._net = cv2.dnn.readNetFromONNX(onnx_buf)
            return True
        except Exception as e:  # noqa: BLE001
            self._init_error = str(e)
            return False

    def estimate(self, image_bgr: np.ndarray) -> AgeEstimate:
        if not self._ensure_loaded():
            return AgeEstimate(False, reason=self._init_error or "模型不可用")

        import mediapipe as mp

        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        res = self._detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        )
        if not res.detections:
            return AgeEstimate(False, reason="未检测到清晰正面人脸")

        det = max(res.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
        b = det.bounding_box
        if b.width / max(w, 1) < self.min_face_width_ratio:
            return AgeEstimate(False, reason="距离过远，请走近镜头正面准备时再试")

        # 适当外扩 15% 边距，与 Adience 裁剪对齐
        pad_x, pad_y = int(b.width * 0.15), int(b.height * 0.15)
        x1 = max(0, b.origin_x - pad_x)
        y1 = max(0, b.origin_y - pad_y)
        x2 = min(w, b.origin_x + b.width + pad_x)
        y2 = min(h, b.origin_y + b.height + pad_y)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return AgeEstimate(False, reason="人脸区域无效")

        blob = cv2.dnn.blobFromImage(crop, 1.0, (224, 224), MEAN_BGR, swapRB=False)
        self._net.setInput(blob)
        probs = self._net.forward()[0]
        tier, conf = probs_to_tier(probs)
        return AgeEstimate(True, age_group=tier, label=TIER_LABELS[tier], confidence=conf)

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None


class PrepAgeSampler:
    """准备期多次采样器：连续 3 帧有效预测投票后锁定结果并自动停用，兼顾稳健与性能。"""

    def __init__(self, estimator: AgeGroupEstimator, max_attempts: int = 15, votes_needed: int = 3):
        self.estimator = estimator
        self.max_attempts = max_attempts
        self.votes_needed = votes_needed
        self.attempts = 0
        self.done = False
        self._votes: list[AgeEstimate] = []
        self._last_t = -1e9

    def maybe_sample(self, image_bgr: np.ndarray, t: float) -> AgeEstimate | None:
        if self.done or not self.estimator.available:
            return None
        if t - self._last_t < 0.35:  # 节流，每 0.35s 采一帧即可
            return None
        self._last_t = t
        self.attempts += 1
        est = self.estimator.estimate(image_bgr)
        if est.ok and est.age_group:
            self._votes.append(est)
            if len(self._votes) >= self.votes_needed:
                counts: dict[str, int] = {}
                for v in self._votes:
                    counts[v.age_group] = counts.get(v.age_group, 0) + 1
                winner = max(counts, key=counts.get)
                avg_conf = round(
                    sum(v.confidence for v in self._votes if v.age_group == winner) / counts[winner], 2
                )
                self.done = True
                return AgeEstimate(True, age_group=winner, label=TIER_LABELS[winner], confidence=avg_conf)
        if self.attempts >= self.max_attempts:
            self.done = True
        return None
