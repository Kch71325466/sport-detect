"""前期 MVP 单元测试与端到端集成测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.config import age_profile, exercise_config, settings  # noqa: E402
from app.core.exercises.plank import PlankAnalyzer  # noqa: E402
from app.core.exercises.squat import SquatAnalyzer  # noqa: E402
from app.core.framing import FramingChecker  # noqa: E402
from app.core.geometry import (angle_deg, estimate_view, incline_from_vertical,  # noqa: E402
                               signed_line_offset)
from app.core.pose_estimator import LM, PoseResult  # noqa: E402
from app.core.smoother import OneEuroFilter  # noqa: E402
from app.core.visualize import build_keyframe_grid  # noqa: E402
from app.llm.client import extract_json  # noqa: E402
from app.llm.prompt_builder import build_messages  # noqa: E402
from app.llm.rule_based import rule_based_diagnosis  # noqa: E402
from app.main import app  # noqa: E402


def _make_pose(points_norm: dict[str, tuple[float, float]], w: int = 640, h: int = 480) -> PoseResult:
    norm = np.zeros((33, 3), dtype=np.float64)
    vis = np.ones((33,), dtype=np.float64)
    for name, (x, y) in points_norm.items():
        norm[LM[name], :2] = [x, y]
    return PoseResult(norm=norm, visibility=vis, width=w, height=h)


def _squat_pose(knee_deg: float, lean_deg: float = 15.0) -> PoseResult:
    """构造侧面深蹲姿态（像素坐标比例换算到 640x640）。"""
    import math

    # 固定踝在 (0.5, 0.85)，小腿长 0.22，大腿长 0.22，躯干长 0.25
    ankle = np.array([0.50, 0.85])
    # 设小腿前倾角 15°（向左前）
    shin_ang = math.radians(15)
    knee = ankle + 0.22 * np.array([-math.sin(shin_ang), -math.cos(shin_ang)])
    # 大腿相对小腿逆时针偏转 knee_deg：若 knee_deg=175 几乎竖直；knee_deg=90 水平向后
    # 向量 knee->ankle 是 (sin(15), cos(15))，顺时针转 knee_deg 即向后上方
    v_ka = ankle - knee
    th = math.radians(knee_deg)
    # 2D 屏幕坐标(y向下)：顺时针旋转 +th 把向下向量转到右侧(x+)上方(y-)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    u = rot @ (v_ka / np.linalg.norm(v_ka))
    hip = knee + 0.22 * u

    la = math.radians(lean_deg)
    shoulder = hip + 0.25 * np.array([-math.sin(la), -math.cos(la)])
    ear = shoulder + 0.08 * np.array([-math.sin(la), -math.cos(la)])
    pts = {
        "left_ear": tuple(ear), "right_ear": tuple(ear + [0.01, 0]),
        "left_shoulder": tuple(shoulder), "right_shoulder": tuple(shoulder + [0.02, 0]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0.02, 0]),
        "left_knee": tuple(knee), "right_knee": tuple(knee + [0.02, 0]),
        "left_ankle": tuple(ankle), "right_ankle": tuple(ankle + [0.02, 0]),
        "left_heel": (0.51, 0.86), "right_heel": (0.53, 0.86),
        "left_foot_index": (0.45, 0.86), "right_foot_index": (0.47, 0.86),
    }
    return _make_pose(pts, 640, 640)


def _plank_pose(hip_sag_y: float = 0.0, facing_left: bool = True) -> PoseResult:
    sign = -1.0 if facing_left else 1.0
    sh = np.array([0.5 + 0.20 * sign, 0.60])
    an = np.array([0.5 - 0.25 * sign, 0.60])
    hip = np.array([0.5 - 0.02 * sign, 0.60 + hip_sag_y])
    knee = (hip + an) / 2
    ear = sh + np.array([0.07 * sign, -0.02])
    elbow = sh + np.array([0.0, 0.12])
    pts = {
        "left_ear": tuple(ear), "right_ear": tuple(ear + [0, 0.01]),
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0, 0.01]),
        "left_elbow": tuple(elbow), "right_elbow": tuple(elbow + [0, 0.01]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0, 0.01]),
        "left_knee": tuple(knee), "right_knee": tuple(knee + [0, 0.01]),
        "left_ankle": tuple(an), "right_ankle": tuple(an + [0, 0.01]),
    }
    return _make_pose(pts, 640, 480)


def test_geometry_and_smoother():
    assert abs(angle_deg([1, 0], [0, 0], [0, 1]) - 90.0) < 1e-6
    assert abs(incline_from_vertical([100, 100], [100, 200]) - 0.0) < 1e-6
    # 塌腰（y 更大）两种朝向均应为正值
    assert signed_line_offset([300, 230], [200, 200], [400, 200]) > 0
    assert signed_line_offset([300, 230], [400, 200], [200, 200]) > 0
    # 撅臀（y 更小）应为负值
    assert signed_line_offset([300, 170], [400, 200], [200, 200]) < 0

    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    vals = [f(np.array([1.0 + (0.05 if i % 2 else -0.05)]), i * 0.03) for i in range(10)]
    assert abs(vals[-1][0] - 1.0) < 0.05


def test_framing_checker():
    ex = exercise_config("squat")
    fc = FramingChecker(ex, {"min_visibility": 0.5, "min_body_height": 0.35,
                             "max_body_height": 0.97, "edge_margin": 0.01, "stable_frames": 3})
    assert not fc.check(None).ok
    p = _squat_pose(175)
    for _ in range(2):
        st = fc.check(p)
        assert st.ok and not st.ready
    assert fc.check(p).ready
    view, _ = estimate_view(p)
    assert view == "side"


def test_squat_age_differentiation_and_grid():
    ex = exercise_config("squat")
    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    # 构造一个最低点膝角约 112° 的半蹲序列
    seq = [175, 172, 150, 128, 112, 128, 152, 174]

    adult_az = SquatAnalyzer(ex, age_profile("adult"))
    senior_az = SquatAnalyzer(ex, age_profile("senior"))
    for i, ang in enumerate(seq):
        p = _squat_pose(ang)
        t = i * 0.25
        adult_az.update(p, blank, t)
        senior_az.update(p, blank, t)

    assert len(adult_az.reps) == 1
    assert "depth" in adult_az.reps[0].issues       # 成人标准 ≤95°，112° 判深度不足
    assert len(senior_az.reps) == 1
    assert "depth" not in senior_az.reps[0].issues  # 银发标准 ≤120°，半蹲达标

    grid = build_keyframe_grid(adult_az.reps[0].keyframes, "squat", adult_az.reps[0].side, "test")
    assert grid.shape[0] > 0 and grid.shape[1] > 0


def test_plank_analyzer_sag_detection():
    ex = exercise_config("plank")
    az = PlankAnalyzer(ex, age_profile("adult"))
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(18):  # 0.0 .. 4.25s（含 0.5s 入姿确认）
        p = _plank_pose(hip_sag_y=0.05)
        az.update(p, blank, i * 0.25)
    ev = az.force_finish()
    assert len(ev) == 1
    assert "hip_sag" in az.reps[0].issues
    assert len(az.reps[0].keyframes) == 6


def test_prompt_and_rule_fallback():
    ex = exercise_config("squat")
    prof = age_profile("senior")
    rep_sum = {
        "index": 1, "duration_sec": 2.4, "counted": True, "score": 55,
        "issues": ["depth", "heel_lift", "early_hip_rise"],
        "metrics": {"min_knee_angle_deg": 115.0, "depth_pass_threshold_deg": 120},
    }
    msgs = build_messages(ex, prof, "side", rep_sum, {"reps": 1}, None)
    assert "not_visible" in msgs[1]["content"][0]["text"]
    assert "银发族" in msgs[1]["content"][0]["text"]

    diag = rule_based_diagnosis(ex, prof, "side", rep_sum, {"reps": 1})
    assert diag.regression_suggestion is not None
    assert diag.safety_note is not None
    assert any(c.id == "knee_valgus" and c.status == "not_visible" for c in diag.checklist)
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_e2e_sample_squat_video():
    sys.path.insert(0, str(BACKEND / "tools"))
    from analyze_video import run_video  # noqa: E402

    sample = ROOT / "samples" / "squat_1.webm"
    if not sample.exists():
        pytest.skip("示例视频不存在")
    report = run_video(sample, "squat", "adult", use_llm=False)
    assert report["ok"] is True
    assert report["set_summary"]["reps"] == 4
    # 校准站立小腿归一化后，标准深蹲视频不应误报脚跟离地
    assert "heel_lift" not in report["representative"]["issues"]
    grid_path = ROOT / "data" / "outputs" / report["grid_file"]
    assert grid_path.exists() and grid_path.stat().st_size > 10000


def test_api_endpoints():
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        cfg = client.get("/api/config").json()
        assert {"squat", "plank"}.issubset({e["id"] for e in cfg["exercises"]})
        assert len(cfg["age_groups"]) == 4
        assert client.get("/api/reports").status_code == 200
        assert client.get("/").status_code == 200
