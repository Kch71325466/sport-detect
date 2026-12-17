"""命令行离线分析工具：支持全部 9 个动作、多姿态后端、多模型 VLM 路由与分龄参数。

用法（在项目根目录运行）：
  .venv\\Scripts\\python.exe backend/tools/analyze_video.py --video samples/squat_1.webm --exercise squat --backend yolo_pose --age adult --no-llm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.analysis import analyze_set
from app.config import exercise_config, exercise_configs, outputs_dir, settings
from app.core.camera import VideoFileSource
from app.core.exercises import create_analyzer
from app.core.framing import FramingChecker
from app.core.pose_estimator import create_estimator
from app.core.profile import resolve_effective_profile


def run_video(
    video_path: str | Path,
    exercise_id: str,
    age_group: str,
    mode: str | None = None,
    protect_joints: list[str] | None = None,
    pose_backend: str = "mediapipe_full",
    llm_tier: str = "cloud_fast",
    use_llm: bool = True,
    save_images: bool = True,
) -> dict:
    cfg = settings()
    ex_cfg = exercise_config(exercise_id)
    prof = resolve_effective_profile(age_group, mode=mode, protect_joints=protect_joints)
    src = VideoFileSource(video_path, realtime=False, loop=False)
    estimator = create_estimator(cfg, BACKEND_DIR, backend_id=pose_backend)
    framing = FramingChecker(ex_cfg, cfg.get("framing", {}))
    analyzer = create_analyzer(ex_cfg, prof, cfg.get("session", {}))

    view_counts: dict[str, int] = {}
    frames_seen = 0
    pose_frames = 0
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            frames_seen += 1
            pose = estimator.process(frame.image, frame.t)
            fstatus = framing.check(pose)
            if pose is None:
                analyzer.on_pose_lost(frame.t)
                continue
            pose_frames += 1
            if fstatus.view != "unknown":
                view_counts[fstatus.view] = view_counts.get(fstatus.view, 0) + 1
            analyzer.update(pose, frame.image, frame.t)
    finally:
        analyzer.force_finish()
        estimator.close()
        src.release()

    last_view = max(view_counts, key=view_counts.get) if view_counts else ex_cfg.get("camera_view", "side")
    reps = analyzer.take_set()
    if not reps:
        return {
            "ok": False,
            "frames_seen": frames_seen,
            "pose_frames": pose_frames,
            "counters": analyzer.counters(),
            "message": "未检测到完整动作周期（请检查动作类型或视频完整性）",
        }
    report = analyze_set(
        ex_cfg, prof, last_view, reps, outputs_dir(), set_index=1,
        use_llm=use_llm, llm_tier=llm_tier, save_images=save_images, pose_backend=pose_backend,
    )
    report["ok"] = True
    report["frames_seen"] = frames_seen
    report["pose_frames"] = pose_frames
    return report


def main() -> int:
    choices = sorted(exercise_configs().keys())
    parser = argparse.ArgumentParser(description="运动视频离线姿态分析（Phase 3 发布版）")
    parser.add_argument("--video", required=True, help="视频路径")
    parser.add_argument("--exercise", default="squat", choices=choices)
    parser.add_argument("--backend", default="mediapipe_full",
                        choices=["mediapipe_full", "mediapipe_lite", "yolo_pose"])
    parser.add_argument("--age", default="adult", choices=["youth", "adult", "middle_aged", "senior"])
    parser.add_argument("--mode", default=None, choices=["gentle", "standard", "strict"])
    parser.add_argument("--protect", nargs="*", default=[], choices=["knee", "lumbar", "shoulder", "wrist"])
    parser.add_argument("--tier", default="cloud_fast",
                        choices=["cloud_flagship", "cloud_fast", "local_ollama", "offline_rule"])
    parser.add_argument("--no-llm", action="store_true", help="强制使用离线规则诊断")
    parser.add_argument("--no-save", action="store_true", help="隐私模式：不保存图片与 JSON 到本地")
    args = parser.parse_args()

    res = run_video(
        args.video, args.exercise, args.age, mode=args.mode,
        protect_joints=args.protect, pose_backend=args.backend,
        llm_tier=args.tier, use_llm=not args.no_llm, save_images=not args.no_save,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
