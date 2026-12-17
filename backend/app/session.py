"""实时检测会话管理器（Phase 3 性能与多后端升级）：
- 实时摄像头采用独立抓帧线程与推理/状态机解耦，避免缓冲积压与延迟；
- 支持切换姿态后端 (mediapipe_full / mediapipe_lite / yolo_pose)；
- 支持多模型 VLM 路由档位与“不保存本地图片”隐私开关。
"""
from __future__ import annotations

import asyncio
import base64
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .analysis import analyze_set
from .config import (BACKEND_DIR, LLMSettings, exercise_config, llm_settings, outputs_dir,
                     resolve_path, settings)
from .core.age_estimator import AgeGroupEstimator, PrepAgeSampler
from .core.camera import Frame, FrameSource, open_source
from .core.exercises import ExerciseAnalyzer, RepRecord, create_analyzer
from .core.framing import FramingChecker
from .core.geometry import choose_side
from .core.pose_estimator import LM, PoseEstimator, create_estimator, side_index
from .core.profile import resolve_effective_profile
from .core.visualize import draw_angle_label, draw_skeleton, encode_jpeg
from .db import get_db


@dataclass
class SessionConfig:
    source: str                 # 'camera:0' 或 'file:...'
    exercise: str               # 9 个动作之一
    age_group: str              # 'youth' | 'adult' | 'middle_aged' | 'senior'
    mode: str | None = None
    protect_joints: list[str] = field(default_factory=list)
    profile_id: str | None = None
    pose_backend: str = "mediapipe_full"
    llm_tier: str = "cloud_fast"
    save_images: bool = True
    auto_age_estimate: bool = False
    use_llm: bool = True
    realtime: bool = True
    loop: bool = False
    weight_kg: float = 0.0
    plan_id: str | None = None
    llm_override: LLMSettings | None = None


class _AsyncCameraReader:
    """独立抓帧线程：始终保留最新一帧，防止高分辨率摄像头堆积导致实时画面延迟。"""

    def __init__(self, src: FrameSource, stop_event: threading.Event):
        self.src = src
        self._stop = stop_event
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._ended = False
        self._last_id = -1
        self.dropped = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            f = self.src.read()
            with self._cond:
                if f is None:
                    self._ended = True
                    self._cond.notify_all()
                    break
                if self._latest is not None:
                    self.dropped += 1
                self._latest = f
                self._cond.notify_all()

    def read(self) -> Frame | None:
        with self._cond:
            while not self._stop.is_set() and not self._ended:
                if self._latest is not None and self._latest.index != self._last_id:
                    f = self._latest
                    self._latest = None
                    self._last_id = f.index
                    return f
                self._cond.wait(timeout=0.1)
            return None

    def stop(self) -> None:
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)


class SessionManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue] = set()

        self.running = False
        self.config: SessionConfig | None = None
        self.effective_profile: dict[str, Any] | None = None
        self.analyzer: ExerciseAnalyzer | None = None
        self.last_view: str = "side"
        self._view_counts: dict[str, int] = {}
        self.reports: list[dict[str, Any]] = []
        self.latest_state: dict[str, Any] = {"running": False}
        self.latest_frame_bgr: np.ndarray | None = None
        self._set_counter = 0
        self._session_id: str | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def _broadcast(self, payload: dict[str, Any]) -> None:
        if self._loop is None:
            return
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            def _put(queue=q, item=payload):
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    pass
            self._loop.call_soon_threadsafe(_put)

    def start(self, cfg: SessionConfig) -> dict[str, Any]:
        self.stop()
        ex_cfg = exercise_config(cfg.exercise)
        prof = resolve_effective_profile(
            cfg.age_group,
            mode=cfg.mode,
            protect_joints=cfg.protect_joints,
            profile_id=cfg.profile_id or "default",
        )
        app_cfg = settings()

        src = open_source(cfg.source, realtime=cfg.realtime, loop=cfg.loop)
        try:
            estimator = create_estimator(app_cfg, BACKEND_DIR, backend_id=cfg.pose_backend)
        except Exception:
            src.release()
            raise

        self._stop_event.clear()
        self.config = cfg
        self.effective_profile = prof
        self.last_view = ex_cfg.get("camera_view", "side")
        self._view_counts = {}
        self.reports = []
        self._set_counter = 0
        self.latest_frame_bgr = None

        db = get_db()
        session_id = db.create_session(
            profile_id=cfg.profile_id,
            exercise_id=cfg.exercise,
            exercise_name=ex_cfg["name"],
            source_desc=src.description,
            age_group=prof["id"],
            mode=prof["mode"],
            protect_joints=prof["protect_joints"],
        )
        self._session_id = session_id

        framing = FramingChecker(ex_cfg, app_cfg.get("framing", {}))
        self.analyzer = create_analyzer(ex_cfg, prof, app_cfg.get("session", {}))
        self.running = True

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(cfg, app_cfg, ex_cfg, prof, session_id, src, estimator, framing, self.analyzer),
            daemon=True,
        )
        self._thread.start()
        return {
            "status": "started",
            "session_id": session_id,
            "source": src.description,
            "exercise": cfg.exercise,
            "pose_backend": cfg.pose_backend,
            "llm_tier": cfg.llm_tier,
            "age_group": prof["id"],
            "mode": prof["mode"],
            "protect_joints": prof["protect_joints"],
        }

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        self._thread = None
        self.latest_frame_bgr = None
        self.running = False

    def finish_current_set(self) -> dict[str, Any]:
        if not self.analyzer:
            return {"ok": False, "message": "当前没有运行中的检测会话"}
        with self._lock:
            self.analyzer.force_finish()
            reps = self.analyzer.take_set()
        if not reps:
            return {"ok": False, "message": "本组还没有检测到完整动作，先完成至少 1 次动作或 3 秒支撑再分析"}
        self._dispatch_diagnosis(reps)
        return {"ok": True, "reps": len(reps)}

    def _dispatch_diagnosis(self, reps: list[RepRecord]) -> None:
        cfg = self.config
        prof = self.effective_profile
        if cfg is None or prof is None:
            return
        ex_cfg = exercise_config(cfg.exercise)
        self._set_counter += 1
        set_idx = self._set_counter
        view = (
            max(self._view_counts, key=self._view_counts.get)
            if self._view_counts
            else self.last_view
        )
        self._view_counts = {}
        session_id = self._session_id

        self._broadcast({"type": "analyzing", "set_index": set_idx, "reps": len(reps)})

        def _worker():
            try:
                report = analyze_set(
                    ex_cfg, prof, view, reps, outputs_dir(), set_index=set_idx,
                    llm=cfg.llm_override, use_llm=cfg.use_llm,
                    llm_tier=cfg.llm_tier, save_images=cfg.save_images,
                    pose_backend=cfg.pose_backend,
                )
                saved = get_db().save_set_report(
                    report,
                    session_id=session_id,
                    profile_id=cfg.profile_id,
                    weight_kg=cfg.weight_kg,
                    plan_id=cfg.plan_id,
                )
                with self._lock:
                    self.reports.insert(0, saved)
                self._broadcast({"type": "diagnosis", "report": saved})
            except Exception as e:  # noqa: BLE001
                self._broadcast({"type": "error", "message": f"组后分析失败: {e}"})

        threading.Thread(target=_worker, daemon=True).start()

    def _build_age_sampler(self, cfg: SessionConfig, app_cfg: dict[str, Any]) -> PrepAgeSampler | None:
        if not cfg.auto_age_estimate:
            return None
        ae_cfg = app_cfg.get("age_estimator", {})
        est = AgeGroupEstimator(
            face_model=resolve_path(ae_cfg.get("face_model", "models/blaze_face_short_range.tflite")),
            age_model=resolve_path(ae_cfg.get("age_model", "models/age_googlenet.onnx")),
            min_face_conf=float(ae_cfg.get("min_face_confidence", 0.6)),
            min_face_width_ratio=float(ae_cfg.get("min_face_width_ratio", 0.08)),
        )
        if not est.available:
            return None
        return PrepAgeSampler(est, max_attempts=int(ae_cfg.get("max_attempts", 15)))

    def _draw_live_angles(self, vis: np.ndarray, pose, cfg: SessionConfig, live: dict[str, Any]) -> None:
        side = choose_side(pose)
        ex = cfg.exercise
        if ex in ("squat", "lunge"):
            val = live.get("knee_angle") if ex == "squat" else live.get("front_knee_angle")
            draw_angle_label(vis, pose, side_index(side, "knee"), val)
        elif ex == "plank":
            draw_angle_label(vis, pose, side_index(side, "hip"), live.get("body_angle"))
        elif ex in ("pushup", "bicep_curl"):
            draw_angle_label(vis, pose, side_index(side, "elbow"), live.get("elbow_angle"))
        elif ex == "rdl":
            draw_angle_label(vis, pose, side_index(side, "hip"), live.get("hip_angle"))
            draw_angle_label(vis, pose, side_index(side, "knee"), live.get("knee_angle"))
        elif ex == "lateral_raise":
            draw_angle_label(vis, pose, LM["left_shoulder"], live.get("arm_abduction"))
        elif ex in ("overhead_press", "pullup"):
            draw_angle_label(vis, pose, LM["left_elbow"], live.get("elbow_angle"))
            draw_angle_label(vis, pose, LM["right_elbow"], live.get("elbow_angle"))

    def _run_loop(
        self,
        cfg: SessionConfig,
        app_cfg: dict[str, Any],
        ex_cfg: dict[str, Any],
        prof: dict[str, Any],
        session_id: str,
        src: FrameSource,
        estimator: PoseEstimator,
        framing: FramingChecker,
        analyzer: ExerciseAnalyzer,
    ) -> None:
        sess_cfg = app_cfg.get("session", {})
        idle_timeout = float(sess_cfg.get("set_idle_timeout_sec", 5.0))
        stream_side = int(sess_cfg.get("stream_max_side", 960))
        jpeg_q = int(sess_cfg.get("stream_jpeg_quality", 75))
        age_sampler = self._build_age_sampler(cfg, app_cfg)
        cam_reader = _AsyncCameraReader(src, self._stop_event) if src.is_live else None

        fps_t0 = time.monotonic()
        fps_n = 0
        fps_val = 0.0
        reason = "stopped"

        try:
            while not self._stop_event.is_set():
                frame = cam_reader.read() if cam_reader is not None else src.read()
                if frame is None:
                    reason = "eof"
                    break

                self.latest_frame_bgr = frame.image
                t_inf0 = time.monotonic()
                pose = estimator.process(frame.image, frame.t)
                infer_ms = round((time.monotonic() - t_inf0) * 1000, 1)
                fstatus = framing.check(pose)

                if age_sampler is not None and not age_sampler.done and analyzer.phase in ("ready", "standing"):
                    if fstatus.view in ("front", "oblique", "unknown"):
                        suggestion = age_sampler.maybe_sample(frame.image, frame.t)
                        if suggestion and suggestion.ok:
                            self._broadcast({"type": "age_suggestion", **suggestion.to_dict()})

                events = []
                with self._lock:
                    if pose is None:
                        events += analyzer.on_pose_lost(frame.t)
                    else:
                        if fstatus.view != "unknown":
                            self.last_view = fstatus.view
                            self._view_counts[fstatus.view] = self._view_counts.get(fstatus.view, 0) + 1
                        events += analyzer.update(pose, frame.image, frame.t)
                    if analyzer.should_end_set(frame.t, idle_timeout):
                        ended_reps = analyzer.take_set()
                    else:
                        ended_reps = []

                # 检测高危代偿（如 RDL 重度前倾/弓腰），附加高危停止警示事件
                for e in list(events):
                    if e.type == "rep" and "lumbar_risk" in (e.data.get("issues") or []):
                        events.append(
                            type(e)("high_risk_alert", {"text": "检测到腰椎高风险代偿，请立即停止加量并调整姿势！"})
                        )

                if ended_reps:
                    self._dispatch_diagnosis(ended_reps)

                vis = frame.image.copy()
                if pose is not None:
                    draw_skeleton(vis, pose)
                    self._draw_live_angles(vis, pose, cfg, analyzer.live_metrics)

                h, w = vis.shape[:2]
                scale = min(1.0, stream_side / max(h, w))
                if scale < 1.0:
                    vis = cv2.resize(vis, (int(w * scale), int(h * scale)))
                jpg = encode_jpeg(vis, jpeg_q)

                fps_n += 1
                dt = time.monotonic() - fps_t0
                if dt >= 0.5:
                    fps_val = round(fps_n / dt, 1)
                    fps_t0 = time.monotonic()
                    fps_n = 0

                state = {
                    "type": "frame",
                    "running": True,
                    "session_id": session_id,
                    "t": round(frame.t, 2),
                    "fps": fps_val,
                    "infer_ms": infer_ms,
                    "pose_backend": cfg.pose_backend,
                    "exercise": cfg.exercise,
                    "age_group": prof["id"],
                    "mode": prof["mode"],
                    "framing": fstatus.to_dict(),
                    "analyzer": analyzer.live_state(),
                    "events": [{"type": e.type, "data": e.data} for e in events],
                    "image": base64.b64encode(jpg).decode("ascii") if jpg else "",
                }
                self.latest_state = {k: v for k, v in state.items() if k != "image"}
                self._broadcast(state)
                if not cfg.realtime:
                    time.sleep(0.002)

            if reason == "eof":
                with self._lock:
                    analyzer.force_finish()
                    leftover = analyzer.take_set()
                if leftover:
                    self._dispatch_diagnosis(leftover)
        except Exception as e:  # noqa: BLE001
            self._broadcast({"type": "error", "message": str(e)})
        finally:
            self.running = False
            self.latest_frame_bgr = None
            if cam_reader is not None:
                cam_reader.stop()
            get_db().finish_session(session_id)
            if age_sampler is not None:
                age_sampler.estimator.close()
            estimator.close()
            src.release()
            self._broadcast({"type": "session_ended", "reason": reason, "session_id": session_id})


manager = SessionManager()
