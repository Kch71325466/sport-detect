"""FastAPI + WebSocket 服务入口（Phase 3：多姿态后端、多模型 VLM 路由、洞察看板与隐私控制）。"""
from __future__ import annotations

import asyncio
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (BACKEND_DIR, FRONTEND_DIR, LLMSettings, exercise_configs, full_age_config,
                     llm_settings, outputs_dir, resolve_path, samples_dir, settings, uploads_dir)
from .core.age_estimator import AgeGroupEstimator
from .core.fitness import COOLDOWN_ROUTINES, EXERCISE_LIBRARY, MUSCLE_GROUPS, WARMUP_ROUTINES
from .core.pose_estimator import available_pose_backends
from .core.profile import resolve_effective_profile
from .db import get_db
from .llm.router import available_llm_tiers, probe_vlm_endpoint, resolve_llm_tier
from .session import SessionConfig, manager

VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_db()
    manager.bind_loop(asyncio.get_running_loop())
    yield
    manager.stop()


app = FastAPI(title="智能运动姿态检测系统（完整发布版）", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class LLMOverrideIn(BaseModel):
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    json_mode: bool = True


class StartSessionIn(BaseModel):
    source: str = "camera:0"
    exercise: str = "squat"
    age_group: str = "adult"
    mode: Optional[str] = None
    protect_joints: list[str] = Field(default_factory=list)
    profile_id: Optional[str] = None
    pose_backend: str = "mediapipe_full"
    llm_tier: str = "cloud_fast"
    save_images: bool = True
    auto_age_estimate: bool = False
    use_llm: bool = True
    realtime: bool = True
    loop: bool = False
    weight_kg: float = 0.0
    plan_id: Optional[str] = None
    llm_override: Optional[LLMOverrideIn] = None


class PlanItemIn(BaseModel):
    exercise_id: str
    sets: int = Field(default=3, ge=1, le=20)
    target_reps: int = Field(default=12, ge=1, le=600)
    rest_sec: int = Field(default=45, ge=5, le=300)
    weight_kg: float = Field(default=0.0, ge=0.0, le=500.0)


class WorkoutPlanIn(BaseModel):
    name: str
    tag: str = "自定义"
    description: str = ""
    est_minutes: int = Field(default=15, ge=1, le=240)
    target_age_groups: list[str] = Field(default_factory=lambda: ["adult"])
    items: list[PlanItemIn] = Field(min_length=1)


class PlanCompleteIn(BaseModel):
    plan_id: str
    plan_name: str
    profile_id: Optional[str] = "default"
    completed_sets: int = 0
    total_reps: int = 0
    total_calories: float = 0.0
    duration_sec: float = 0.0
    avg_score: Optional[float] = None


class BodyMetricIn(BaseModel):
    profile_id: str = "default"
    recorded_date: Optional[str] = None
    weight_kg: Optional[float] = Field(default=None, gt=15, lt=300)
    height_cm: Optional[float] = Field(default=None, gt=80, lt=260)
    body_fat_pct: Optional[float] = Field(default=None, ge=3, le=70)
    waist_cm: Optional[float] = Field(default=None, gt=35, lt=200)
    chest_cm: Optional[float] = Field(default=None, gt=45, lt=200)
    resting_hr: Optional[int] = Field(default=None, ge=30, le=180)
    note: str = ""


class FitnessGoalsIn(BaseModel):
    profile_id: str = "default"
    daily_sets: int = Field(default=4, ge=1, le=50)
    daily_calories: float = Field(default=150.0, ge=20, le=5000)
    daily_water_ml: int = Field(default=2000, ge=500, le=6000)
    weekly_days: int = Field(default=4, ge=1, le=7)
    target_weight_kg: Optional[float] = Field(default=None, gt=20, lt=250)


class WaterDeltaIn(BaseModel):
    profile_id: str = "default"
    delta_ml: int = 250
    check_date: Optional[str] = None


class DailyCheckinIn(BaseModel):
    profile_id: str = "default"
    check_date: Optional[str] = None
    water_ml: Optional[int] = Field(default=None, ge=0, le=10000)
    mood: Optional[str] = None
    note: Optional[str] = None


class ProfileIn(BaseModel):
    name: str
    age_group: str = "adult"
    mode: str = "standard"
    protect_joints: list[str] = Field(default_factory=list)


class ProfilePreviewIn(BaseModel):
    age_group: str = "adult"
    mode: Optional[str] = None
    protect_joints: list[str] = Field(default_factory=list)


class TestLLMIn(BaseModel):
    tier: str = "cloud_fast"
    override: Optional[LLMOverrideIn] = None


def _age_estimator_from_settings() -> AgeGroupEstimator:
    ae_cfg = settings().get("age_estimator", {})
    return AgeGroupEstimator(
        face_model=resolve_path(ae_cfg.get("face_model", "models/blaze_face_short_range.tflite")),
        age_model=resolve_path(ae_cfg.get("age_model", "models/age_googlenet.onnx")),
        min_face_conf=float(ae_cfg.get("min_face_confidence", 0.6)),
        min_face_width_ratio=float(ae_cfg.get("min_face_width_ratio", 0.08)),
    )


@app.get("/api/health")
async def health() -> dict[str, Any]:
    llm = llm_settings()
    return {
        "status": "ok",
        "version": "1.0.0",
        "running": manager.running,
        "llm_enabled": llm.enabled,
        "llm_model": llm.model if llm.enabled else None,
    }


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    llm = llm_settings()
    age_cfg = full_age_config()
    exercises = [
        {
            "id": cfg["id"],
            "name": cfg["name"],
            "type": cfg.get("type", "dynamic"),
            "camera_view": cfg.get("camera_view", "side"),
            "setup_hint": cfg.get("setup_hint", ""),
        }
        for cfg in exercise_configs().values()
    ]
    ages = [
        {
            "id": gid,
            "label": g["label"],
            "default_mode": g.get("default_mode", "standard"),
            "tone": g.get("tone", ""),
            "safety_rules": g.get("safety_rules", []),
            "thresholds": g.get("thresholds", {}),
        }
        for gid, g in age_cfg["age_groups"].items()
    ]
    modes = [
        {"id": mid, "label": m["label"], "desc": m.get("desc", "")}
        for mid, m in age_cfg.get("modes", {}).items()
    ]
    joints = [
        {"id": jid, "label": j["label"]}
        for jid, j in age_cfg.get("joint_protections", {}).items()
    ]
    sdir = samples_dir()
    samples = []
    if sdir.exists():
        for p in sorted(sdir.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                samples.append({"name": p.name, "source": f"file:{p.resolve()}"})

    ae = _age_estimator_from_settings()
    return {
        "exercises": exercises,
        "age_groups": ages,
        "modes": modes,
        "joint_protections": joints,
        "regressions": age_cfg.get("regressions", {}),
        "profiles": get_db().list_profiles(),
        "samples": samples,
        "pose_backends": available_pose_backends(settings(), BACKEND_DIR),
        "llm_tiers": available_llm_tiers(),
        "age_estimator_available": ae.available,
        "llm": {"enabled": llm.enabled, "model": llm.model, "base_url": llm.base_url},
        "idle_timeout_sec": settings().get("session", {}).get("set_idle_timeout_sec", 5.0),
    }


@app.post("/api/llm/test")
def test_llm(body: TestLLMIn) -> dict[str, Any]:
    ov = body.override.model_dump() if body.override else None
    return probe_vlm_endpoint(body.tier, ov)


@app.post("/api/profile/preview")
async def preview_profile(body: ProfilePreviewIn) -> dict[str, Any]:
    try:
        return resolve_effective_profile(body.age_group, body.mode, body.protect_joints)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


# ---------------------------------------------------------------- 档案 CRUD
@app.get("/api/profiles")
async def list_profiles() -> list[dict[str, Any]]:
    return get_db().list_profiles()


@app.post("/api/profiles")
async def create_profile(body: ProfileIn) -> dict[str, Any]:
    try:
        resolve_effective_profile(body.age_group, body.mode, body.protect_joints)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return get_db().create_profile(body.name, body.age_group, body.mode, body.protect_joints)


@app.put("/api/profiles/{profile_id}")
async def update_profile(profile_id: str, body: ProfileIn) -> dict[str, Any]:
    try:
        resolve_effective_profile(body.age_group, body.mode, body.protect_joints)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    updated = get_db().update_profile(profile_id, body.name, body.age_group, body.mode, body.protect_joints)
    if updated is None:
        raise HTTPException(status_code=404, detail="档案不存在")
    return updated


@app.delete("/api/profiles/{profile_id}")
async def delete_profile(profile_id: str) -> dict[str, Any]:
    if profile_id == "default":
        raise HTTPException(status_code=400, detail="默认档案不可删除")
    if not get_db().delete_profile(profile_id):
        raise HTTPException(status_code=404, detail="档案不存在")
    return {"ok": True}


# ---------------------------------------------------------------- 准备期年龄段粗估
@app.post("/api/age/estimate")
async def estimate_age_from_image(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无效图像文件")
    ae = _age_estimator_from_settings()
    try:
        return ae.estimate(img).to_dict()
    finally:
        ae.close()


@app.post("/api/age/estimate_live")
def estimate_age_from_live_frame() -> dict[str, Any]:
    frame = manager.latest_frame_bgr
    if frame is None:
        raise HTTPException(status_code=400, detail="请先启动摄像头或视频后再识别")
    ae = _age_estimator_from_settings()
    try:
        return ae.estimate(frame).to_dict()
    finally:
        ae.close()


# ---------------------------------------------------------------- 上传 & 会话控制
@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, str]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支持的视频格式: {suffix}")
    stem = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", Path(file.filename or "video").stem)[:40]
    dst = uploads_dir() / f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}{suffix}"
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    dst.write_bytes(data)
    return {"name": dst.name, "source": f"file:{dst.resolve()}"}


@app.post("/api/session/start")
def start_session(body: StartSessionIn) -> dict[str, Any]:
    override = None
    if body.llm_override and (body.llm_override.api_key or body.llm_override.base_url or body.llm_override.model):
        _, resolved = resolve_llm_tier(body.llm_tier, body.llm_override.model_dump())
        override = resolved
    try:
        return manager.start(
            SessionConfig(
                source=body.source,
                exercise=body.exercise,
                age_group=body.age_group,
                mode=body.mode,
                protect_joints=body.protect_joints,
                profile_id=body.profile_id,
                pose_backend=body.pose_backend,
                llm_tier=body.llm_tier,
                save_images=body.save_images,
                auto_age_estimate=body.auto_age_estimate,
                use_llm=body.use_llm and body.llm_tier != "offline_rule",
                realtime=body.realtime,
                loop=body.loop,
                weight_kg=max(0.0, float(body.weight_kg or 0.0)),
                plan_id=body.plan_id,
                llm_override=override,
            )
        )
    except (KeyError, ValueError, FileNotFoundError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/session/stop")
def stop_session() -> dict[str, str]:
    manager.stop()
    return {"status": "stopped"}


@app.post("/api/session/finish_set")
def finish_set() -> dict[str, Any]:
    res = manager.finish_current_set()
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("message", "无法结束本组"))
    return res


# ---------------------------------------------------------------- 历史记录、洞察看板与隐私清理
@app.get("/api/insights")
async def get_insights(
    exercise: Optional[str] = Query(default=None),
    profile_id: Optional[str] = Query(default=None),
    limit: int = Query(default=80, ge=5, le=300),
) -> dict[str, Any]:
    return get_db().get_insights(exercise_id=exercise or None, profile_id=profile_id or None, limit=limit)


@app.post("/api/privacy/clear")
def clear_all_privacy_data() -> dict[str, Any]:
    manager.stop()
    manager.reports = []
    db_res = get_db().clear_history()
    removed_files = 0
    for d in (outputs_dir(), uploads_dir()):
        if d.exists():
            for p in d.iterdir():
                if p.is_file():
                    p.unlink(missing_ok=True)
                    removed_files += 1
    return {**db_res, "removed_files": removed_files}


@app.get("/api/sessions")
async def list_sessions(
    exercise: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    return get_db().list_sessions(limit=limit, offset=offset, exercise_id=exercise or None)


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> dict[str, Any]:
    if not get_db().delete_session(session_id):
        raise HTTPException(status_code=404, detail="训练场次不存在")
    return {"ok": True}


@app.get("/api/reports")
async def list_reports(
    exercise: Optional[str] = Query(default=None),
    age_group: Optional[str] = Query(default=None),
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    rows = get_db().list_reports(
        limit=limit, offset=offset, exercise_id=exercise or None,
        age_group=age_group or None, session_id=session_id or None,
    )
    if rows:
        return rows
    return manager.reports[:limit] if not (exercise or age_group or session_id) else []


@app.get("/api/reports/export/csv")
async def export_reports_csv(exercise: Optional[str] = Query(default=None)) -> Response:
    csv_text = get_db().export_reports_csv(exercise_id=exercise or None)
    fname = f"pose_coach_log_{time.strftime('%Y%m%d')}.csv"
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/reports/{report_id}")
async def get_report(report_id: int) -> dict[str, Any]:
    rep = get_db().get_report(report_id)
    if rep is None:
        raise HTTPException(status_code=404, detail="报告不存在")
    return rep


@app.delete("/api/reports/{report_id}")
async def delete_report(report_id: int) -> dict[str, Any]:
    if not get_db().delete_report(report_id):
        raise HTTPException(status_code=404, detail="报告不存在")
    return {"ok": True}


# ---------------------------------------------------------------- 传统健身 App 功能：计划、百科、打卡、身体数据
@app.get("/api/fitness/library")
async def get_fitness_library() -> dict[str, Any]:
    ex_cfgs = exercise_configs()
    regs = full_age_config().get("regressions", {})
    items: list[dict[str, Any]] = []
    for ex_id, cfg in ex_cfgs.items():
        meta = EXERCISE_LIBRARY.get(ex_id, {})
        items.append({
            "id": ex_id,
            "name": cfg["name"],
            "type": cfg.get("type", "dynamic"),
            "camera_view": cfg.get("camera_view", "side"),
            "setup_hint": cfg.get("setup_hint", ""),
            "muscle_group": meta.get("muscle_group", "core"),
            "muscle_label": meta.get("muscle_label", "全身"),
            "target_muscles": meta.get("target_muscles", []),
            "difficulty": meta.get("difficulty", "入门"),
            "equipment": meta.get("equipment", "徒手"),
            "met": meta.get("met", 4.5),
            "supports_weight": meta.get("supports_weight", True),
            "breathing": meta.get("breathing", ""),
            "tips": meta.get("tips", []),
            "common_mistakes": meta.get("common_mistakes", []),
            "regressions": regs.get(ex_id, {}),
        })
    return {
        "muscle_groups": [{"id": k, "label": v} for k, v in MUSCLE_GROUPS.items()],
        "exercises": items,
        "warmup": WARMUP_ROUTINES,
        "cooldown": COOLDOWN_ROUTINES,
    }


@app.get("/api/plans")
async def list_workout_plans() -> list[dict[str, Any]]:
    return get_db().list_plans()


@app.post("/api/plans")
async def create_workout_plan(body: WorkoutPlanIn) -> dict[str, Any]:
    ex_cfgs = exercise_configs()
    for it in body.items:
        if it.exercise_id not in ex_cfgs:
            raise HTTPException(status_code=400, detail=f"未知动作: {it.exercise_id}")
    return get_db().create_plan(
        name=body.name,
        tag=body.tag,
        description=body.description,
        est_minutes=body.est_minutes,
        target_age_groups=body.target_age_groups,
        items=[it.model_dump() for it in body.items],
    )


@app.delete("/api/plans/{plan_id}")
async def delete_workout_plan(plan_id: str) -> dict[str, Any]:
    if not get_db().delete_plan(plan_id):
        raise HTTPException(status_code=400, detail="内置计划不可删除或计划不存在")
    return {"ok": True}


@app.post("/api/plans/complete")
async def complete_workout_plan(body: PlanCompleteIn) -> dict[str, Any]:
    return get_db().record_plan_completion(
        plan_id=body.plan_id,
        plan_name=body.plan_name,
        profile_id=body.profile_id,
        completed_sets=body.completed_sets,
        total_reps=body.total_reps,
        total_calories=body.total_calories,
        duration_sec=body.duration_sec,
        avg_score=body.avg_score,
    )


@app.get("/api/fitness/dashboard")
async def get_fitness_dashboard(
    profile_id: Optional[str] = Query(default=None),
    year: Optional[int] = Query(default=None, ge=2020, le=2100),
    month: Optional[int] = Query(default=None, ge=1, le=12),
) -> dict[str, Any]:
    return get_db().get_fitness_dashboard(profile_id=profile_id or None, year=year, month=month)


@app.get("/api/fitness/goals")
async def get_fitness_goals(profile_id: str = Query(default="default")) -> dict[str, Any]:
    return get_db().get_fitness_goals(profile_id)


@app.put("/api/fitness/goals")
async def update_fitness_goals(body: FitnessGoalsIn) -> dict[str, Any]:
    return get_db().save_fitness_goals(
        profile_id=body.profile_id,
        daily_sets=body.daily_sets,
        daily_calories=body.daily_calories,
        daily_water_ml=body.daily_water_ml,
        weekly_days=body.weekly_days,
        target_weight_kg=body.target_weight_kg,
    )


@app.post("/api/fitness/water")
async def add_water_intake(body: WaterDeltaIn) -> dict[str, Any]:
    return get_db().add_water(profile_id=body.profile_id, delta_ml=body.delta_ml, check_date=body.check_date)


@app.put("/api/fitness/checkin")
async def update_daily_checkin(body: DailyCheckinIn) -> dict[str, Any]:
    return get_db().save_daily_checkin(
        profile_id=body.profile_id,
        check_date=body.check_date,
        water_ml=body.water_ml,
        mood=body.mood,
        note=body.note,
    )


@app.get("/api/body-metrics")
async def list_body_metrics(
    profile_id: str = Query(default="default"),
    limit: int = Query(default=60, ge=1, le=365),
) -> list[dict[str, Any]]:
    return get_db().list_body_metrics(profile_id=profile_id, limit=limit)


@app.post("/api/body-metrics")
async def create_body_metric(body: BodyMetricIn) -> dict[str, Any]:
    if all(
        v is None
        for v in (body.weight_kg, body.height_cm, body.body_fat_pct, body.waist_cm, body.chest_cm, body.resting_hr)
    ):
        raise HTTPException(status_code=400, detail="请至少填写一项身体指标")
    return get_db().add_body_metric(
        profile_id=body.profile_id,
        recorded_date=body.recorded_date,
        weight_kg=body.weight_kg,
        height_cm=body.height_cm,
        body_fat_pct=body.body_fat_pct,
        waist_cm=body.waist_cm,
        chest_cm=body.chest_cm,
        resting_hr=body.resting_hr,
        note=body.note,
    )


@app.delete("/api/body-metrics/{metric_id}")
async def delete_body_metric(metric_id: int) -> dict[str, Any]:
    if not get_db().delete_body_metric(metric_id):
        raise HTTPException(status_code=404, detail="身体指标记录不存在")
    return {"ok": True}


@app.websocket("/ws/session")
async def ws_session(ws: WebSocket) -> None:
    await ws.accept()
    q = manager.subscribe()
    try:
        await ws.send_json({
            "type": "hello",
            "running": manager.running,
            "state": manager.latest_state,
            "reports": get_db().list_reports(limit=10) or manager.reports[:5],
        })
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=15.0)
                await ws.send_json(msg)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping", "running": manager.running})
    except WebSocketDisconnect:
        pass
    finally:
        manager.unsubscribe(q)


app.mount("/outputs", StaticFiles(directory=str(outputs_dir())), name="outputs")


@app.get("/")
def index():
    idx = FRONTEND_DIR / "index.html"
    if not idx.exists():
        return {"message": "前端页面尚未就绪，请检查 frontend/index.html"}
    return FileResponse(idx)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
