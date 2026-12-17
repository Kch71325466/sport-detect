"""下载 MediaPipe 姿态/人脸模型与轻量年龄粗估 ONNX 模型到 backend/models/。"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MODELS = {
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
    ),
    "age_googlenet.onnx": (
        "https://huggingface.co/onnxmodelzoo/age_googlenet/resolve/main/age_googlenet.onnx"
    ),
    "yolo11n-pose.onnx": (
        "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11n-pose.onnx"
    ),
}


def main() -> int:
    models_dir = Path(__file__).resolve().parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        dst = models_dir / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[跳过] {dst} 已存在 ({dst.stat().st_size} bytes)")
            continue
        print(f"[下载] {name} ...")
        urllib.request.urlretrieve(url, dst)
        print(f"[完成] {dst} ({dst.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
