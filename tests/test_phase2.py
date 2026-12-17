"""第二阶段（中期）自动化测试：
1. 7 个配置化动作引擎 + 状态机 + 2×3 关键帧拼图
2. 分龄 + 模式 + 保护关节双层适配与“青壮年 vs 银发族”验收对比
3. 智能代表动作筛选器（12 次动作压缩 >= 80% 成本）
4. 准备期三档年龄粗估（无具体岁数泄露）
5. SQLite CRUD + Phase 2 REST API
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.analysis import analyze_set, select_representatives  # noqa: E402
from app.config import exercise_config, exercise_configs, resolve_path, settings  # noqa: E402
from app.core.age_estimator import AgeGroupEstimator, probs_to_tier  # noqa: E402
from app.core.exercises import ANALYZERS, create_analyzer  # noqa: E402
from app.core.framing import FramingChecker  # noqa: E402
from app.core.keyframe_grid import build_keyframe_grid  # noqa: E402
from app.core.pose_estimator import LM, PoseResult  # noqa: E402
from app.core.profile import resolve_effective_profile  # noqa: E402
from app.db.database import Database  # noqa: E402
from app.llm.prompt_builder import build_messages  # noqa: E402
from app.llm.rule_based import rule_based_diagnosis  # noqa: E402
from app.main import app  # noqa: E402


def _pose(pts: dict[str, tuple[float, float]], w: int = 640, h: int = 640,
          vis_override: dict[str, float] | None = None) -> PoseResult:
    norm = np.zeros((33, 3), dtype=np.float64)
    vis = np.ones((33,), dtype=np.float64)
    for k, (x, y) in pts.items():
        norm[LM[k], :2] = [x, y]
    if vis_override:
        for k, v in vis_override.items():
            vis[LM[k]] = v
    return PoseResult(norm=norm, visibility=vis, width=w, height=h)


def _squat_pose(knee_deg: float, lean_deg: float = 15.0) -> PoseResult:
    ankle = np.array([0.50, 0.85])
    sa = math.radians(15)
    knee = ankle + 0.22 * np.array([-math.sin(sa), -math.cos(sa)])
    v_ka = ankle - knee
    th = math.radians(knee_deg)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    hip = knee + 0.22 * (rot @ (v_ka / np.linalg.norm(v_ka)))
    la = math.radians(lean_deg)
    sh = hip + 0.25 * np.array([-math.sin(la), -math.cos(la)])
    ear = sh + 0.08 * np.array([-math.sin(la), -math.cos(la)])
    return _pose({
        "nose": tuple(ear + [-0.03, 0]),
        "left_ear": tuple(ear), "right_ear": tuple(ear + [0.01, 0]),
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0.02, 0]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0.02, 0]),
        "left_knee": tuple(knee), "right_knee": tuple(knee + [0.02, 0]),
        "left_ankle": tuple(ankle), "right_ankle": tuple(ankle + [0.02, 0]),
        "left_heel": (0.51, 0.86), "right_heel": (0.53, 0.86),
        "left_foot_index": (0.45, 0.86), "right_foot_index": (0.47, 0.86),
    })


def _pushup_pose(elbow_deg: float, hip_sag: float = 0.0) -> PoseResult:
    # 侧面朝左撑地：手在左，脚在右
    wrist = np.array([0.28, 0.72])
    sh = np.array([0.32, 0.45])
    # 用肘角近似调整肘部位置
    # 直臂时肩-肘-腕近直线；弯肘时手肘向后弯
    bend = max(0.0, 180.0 - elbow_deg)
    mid = (sh + wrist) / 2
    offset_x = 0.14 * math.sin(math.radians(bend / 2))
    elbow = mid + np.array([offset_x, 0.0])
    # 简化精确三点造角：直接以 elbow 为顶点，令 shoulder 和 wrist 成 elbow_deg
    elbow = np.array([0.31 + 0.08 * (1 - elbow_deg / 180), 0.58])
    rad = math.radians(elbow_deg)
    v_ew = np.array([0.0, 0.14])
    wrist = elbow + v_ew
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    sh = elbow + 0.14 * (rot @ np.array([0.0, 1.0]))
    an = sh + np.array([0.45, 0.05])
    hip = (sh + an) / 2 + np.array([0.0, hip_sag])
    knee = (hip + an) / 2
    ear = sh + np.array([-0.06, -0.02])
    return _pose({
        "left_ear": tuple(ear), "right_ear": tuple(ear + [0, 0.01]),
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0, 0.01]),
        "left_elbow": tuple(elbow), "right_elbow": tuple(elbow + [0, 0.01]),
        "left_wrist": tuple(wrist), "right_wrist": tuple(wrist + [0, 0.01]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0, 0.01]),
        "left_knee": tuple(knee), "right_knee": tuple(knee + [0, 0.01]),
        "left_ankle": tuple(an), "right_ankle": tuple(an + [0, 0.01]),
    })


def _curl_pose(elbow_deg: float, swing_deg: float = 5.0, lean_deg: float = 5.0) -> PoseResult:
    hip = np.array([0.50, 0.65])
    la = math.radians(lean_deg)
    sh = hip + 0.25 * np.array([math.sin(la), -math.cos(la)])
    sa = math.radians(swing_deg)
    elbow = sh + 0.18 * np.array([-math.sin(sa), math.cos(sa)])  # 朝左前摆动
    v_es = (sh - elbow) / np.linalg.norm(sh - elbow)
    th = math.radians(elbow_deg)
    # 顺/逆时针转 elbow_deg 使前臂朝左前弯曲
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    wrist = elbow + 0.17 * (rot @ v_es)
    return _pose({
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0.02, 0]),
        "left_elbow": tuple(elbow), "right_elbow": tuple(elbow + [0.02, 0]),
        "left_wrist": tuple(wrist), "right_wrist": tuple(wrist + [0.02, 0]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0.02, 0]),
    })


def _lunge_pose(front_knee_deg: float, lean_deg: float = 10.0, kot_x: float = 0.0) -> PoseResult:
    # 朝左分腿蹲：左腿在前，右腿在后
    f_ank = np.array([0.38, 0.86])
    f_knee = np.array([0.38 - kot_x, 0.66])
    v_ka = f_ank - f_knee
    th = math.radians(front_knee_deg)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    hip = f_knee + 0.21 * (rot @ (v_ka / np.linalg.norm(v_ka)))
    la = math.radians(lean_deg)
    sh = hip + 0.24 * np.array([-math.sin(la), -math.cos(la)])
    b_knee = hip + np.array([0.14, 0.14])
    b_ank = b_knee + np.array([0.15, 0.04])
    return _pose({
        "nose": tuple(sh + [-0.05, -0.07]),
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0.02, 0]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0.02, 0]),
        "left_knee": tuple(f_knee), "right_knee": tuple(b_knee),
        "left_ankle": tuple(f_ank), "right_ankle": tuple(b_ank),
    })


def _lateral_raise_pose(l_abd: float, r_abd: float, shrug: float = 0.0) -> PoseResult:
    ls, rs = np.array([0.60, 0.35 - shrug]), np.array([0.40, 0.35 - shrug])
    le, re = np.array([0.56, 0.24]), np.array([0.44, 0.24])
    lw = ls + 0.26 * np.array([math.sin(math.radians(l_abd)), math.cos(math.radians(l_abd))])
    rw = rs + 0.26 * np.array([-math.sin(math.radians(r_abd)), math.cos(math.radians(r_abd))])
    lel = (ls + lw) / 2
    rel = (rs + rw) / 2
    return _pose({
        "left_ear": tuple(le), "right_ear": tuple(re),
        "left_shoulder": tuple(ls), "right_shoulder": tuple(rs),
        "left_elbow": tuple(lel), "right_elbow": tuple(rel),
        "left_wrist": tuple(lw), "right_wrist": tuple(rw),
        "left_hip": (0.57, 0.65), "right_hip": (0.43, 0.65),
    })


def _press_pose(l_elb: float, r_elb: float, hands_down: bool = False) -> PoseResult:
    ls, rs = np.array([0.58, 0.42]), np.array([0.42, 0.42])
    le, re = np.array([0.55, 0.32]), np.array([0.45, 0.32])
    if hands_down:
        return _pose({
            "left_ear": tuple(le), "right_ear": tuple(re),
            "left_shoulder": tuple(ls), "right_shoulder": tuple(rs),
            "left_elbow": (0.60, 0.56), "right_elbow": (0.40, 0.56),
            "left_wrist": (0.61, 0.70), "right_wrist": (0.39, 0.70),
            "left_hip": (0.56, 0.72), "right_hip": (0.44, 0.72),
        })
    # 肩旁蓄力/上推：手肘在肩外下方，手腕向上转
    lel = ls + np.array([0.11, -0.02 * (l_elb / 180.0)])
    rel = rs + np.array([-0.11, -0.02 * (r_elb / 180.0)])
    # 向量 elbow -> shoulder: (-1, ~0)，绕肘旋转 l_elb 度使手腕向上举
    v_ls = (ls - lel) / np.linalg.norm(ls - lel)
    th_l = math.radians(l_elb)
    rot_l = np.array([[math.cos(th_l), -math.sin(th_l)], [math.sin(th_l), math.cos(th_l)]])
    lw = lel + 0.13 * (rot_l @ v_ls)

    v_rs = (rs - rel) / np.linalg.norm(rs - rel)
    th_r = math.radians(r_elb)
    rot_r = np.array([[math.cos(th_r), math.sin(th_r)], [-math.sin(th_r), math.cos(th_r)]])
    rw = rel + 0.13 * (rot_r @ v_rs)
    return _pose({
        "left_ear": tuple(le), "right_ear": tuple(re),
        "left_shoulder": tuple(ls), "right_shoulder": tuple(rs),
        "left_elbow": tuple(lel), "right_elbow": tuple(rel),
        "left_wrist": tuple(lw), "right_wrist": tuple(rw),
        "left_hip": (0.56, 0.72), "right_hip": (0.44, 0.72),
    })


def test_all_7_exercises_registered_and_configured():
    cfgs = exercise_configs()
    expected = {"squat", "plank", "pushup", "bicep_curl", "lunge", "lateral_raise", "overhead_press"}
    assert expected.issubset(cfgs.keys())
    assert expected.issubset(ANALYZERS.keys())
    prof = resolve_effective_profile("adult")
    for eid in expected:
        az = create_analyzer(cfgs[eid], prof)
        assert az is not None


def test_5_new_exercises_cycles_issues_and_grids():
    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    prof = resolve_effective_profile("adult")

    # 1. 俯卧撑：带塌腰问题
    push = create_analyzer(exercise_config("pushup"), prof)
    for i, a in enumerate([165, 160, 125, 90, 125, 160]):
        push.update(_pushup_pose(a, hip_sag=0.045), blank, i * 0.25)
    assert len(push.reps) == 1
    assert "hip_sag" in push.reps[0].issues
    assert build_keyframe_grid(push.reps[0].keyframes, "pushup", push.reps[0].side).size > 0

    # 2. 二头弯举：带大臂前摆 + 甩腰借力
    curl = create_analyzer(exercise_config("bicep_curl"), prof)
    curl_seq = [(165, 4, 4), (160, 5, 4), (105, 18, 12), (48, 28, 18), (110, 14, 10), (160, 5, 4)]
    for i, (ang, sw, ln) in enumerate(curl_seq):
        curl.update(_curl_pose(ang, swing_deg=sw, lean_deg=ln), blank, i * 0.3)
    assert len(curl.reps) == 1
    assert "elbow_drift" in curl.reps[0].issues
    assert "torso_sway" in curl.reps[0].issues
    assert build_keyframe_grid(curl.reps[0].keyframes, "bicep_curl", curl.reps[0].side).size > 0

    # 3. 箭步蹲：前膝超伸 + 深度
    lunge = create_analyzer(exercise_config("lunge"), prof)
    for i, (ang, kot) in enumerate([(170, 0.0), (162, 0.02), (125, 0.06), (92, 0.12), (130, 0.05), (168, 0.0)]):
        lunge.update(_lunge_pose(ang, kot_x=kot), blank, i * 0.3)
    assert len(lunge.reps) == 1
    assert "knee_forward" in lunge.reps[0].issues
    assert build_keyframe_grid(lunge.reps[0].keyframes, "lunge", lunge.reps[0].side).size > 0

    # 4. 侧平举（正面）：左右不对称 + 耸肩
    lat_cfg = exercise_config("lateral_raise")
    fc = FramingChecker(lat_cfg, {"min_visibility": 0.5, "min_body_height": 0.25, "max_body_height": 0.97, "stable_frames": 1})
    assert not fc.check(_lateral_raise_pose(15, 15)).ready or fc.check(_lateral_raise_pose(15, 15)).view == "front"
    lat = create_analyzer(lat_cfg, prof)
    lat_seq = [(15, 15, 0.0), (20, 20, 0.0), (65, 50, 0.02), (90, 70, 0.05), (55, 45, 0.02), (18, 18, 0.0)]
    for i, (la, ra, sh) in enumerate(lat_seq):
        lat.update(_lateral_raise_pose(la, ra, shrug=sh), blank, i * 0.3)
    assert len(lat.reps) == 1
    assert "asymmetry" in lat.reps[0].issues
    assert "shrug" in lat.reps[0].issues
    assert build_keyframe_grid(lat.reps[0].keyframes, "lateral_raise", "both").size > 0

    # 5. 过头推举：手臂垂放不应误计，架位推起正常计数
    op = create_analyzer(exercise_config("overhead_press"), prof)
    for i in range(4):
        op.update(_press_pose(170, 170, hands_down=True), blank, i * 0.2)
    assert len(op.reps) == 0
    for i, (le, re) in enumerate([(85, 85), (95, 95), (135, 130), (170, 168), (130, 128), (92, 92)]):
        op.update(_press_pose(le, re, hands_down=False), blank, 2.0 + i * 0.35)
    assert len(op.reps) == 1
    assert build_keyframe_grid(op.reps[0].keyframes, "overhead_press", "both").size > 0


def test_senior_vs_adult_acceptance_and_joint_protection():
    """验收用例：同一组半蹲视频（~112°），青壮年(strict) 与 银发族(gentle+护膝) 触发不同阈值、评价与降阶建议。"""
    ex = exercise_config("squat")
    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    seq = [175, 172, 145, 114, 145, 174]

    adult_prof = resolve_effective_profile("adult", mode="strict")
    senior_prof = resolve_effective_profile("senior", mode="gentle", protect_joints=["knee"])
    assert adult_prof["thresholds"]["squat_pass_knee_angle"] < senior_prof["thresholds"]["squat_pass_knee_angle"]

    az_adult = create_analyzer(ex, adult_prof)
    az_senior = create_analyzer(ex, senior_prof)
    for i, ang in enumerate(seq):
        p = _squat_pose(ang)
        az_adult.update(p, blank, i * 0.25)
        az_senior.update(p, blank, i * 0.25)

    assert len(az_adult.reps) == 1 and "depth" in az_adult.reps[0].issues
    assert len(az_senior.reps) == 1 and "depth" not in az_senior.reps[0].issues

    diag_adult = rule_based_diagnosis(ex, adult_prof, "side", az_adult.reps[0].summary(), {"reps": 1})
    diag_senior = rule_based_diagnosis(ex, senior_prof, "side", az_senior.reps[0].summary(), {"reps": 1})
    assert any(c.id == "depth" and c.status == "error" for c in diag_adult.checklist)
    assert any(c.id == "depth" and c.status == "pass" for c in diag_senior.checklist)
    assert diag_senior.safety_note is not None

    # 若银发族出现早安蹲 + 脚跟离地，应自动推荐降阶动作
    bad_rep = az_senior.reps[0].summary()
    bad_rep["issues"] = ["heel_lift", "early_hip_rise"]
    bad_rep["score"] = 60
    diag_reg = rule_based_diagnosis(ex, senior_prof, "side", bad_rep, {"reps": 1})
    assert diag_reg.regression_suggestion is not None and "扶椅背" in diag_reg.regression_suggestion

    # 验证 Prompt 注入训练模式、保护关节与降阶选项
    msgs = build_messages(ex, senior_prof, "side", bad_rep, {"reps": 1}, [])
    prompt_txt = msgs[1]["content"][0]["text"]
    assert "膝盖保护" in prompt_txt and "温和康复" in prompt_txt and "扶椅背" in prompt_txt


def test_smart_representative_cost_compression(tmp_path: Path):
    """组内 12 次动作时，智能筛选器最多挑出 2 次送检（节省 ≥ 80% 调用成本）。"""
    ex = exercise_config("squat")
    prof = resolve_effective_profile("adult")
    az = create_analyzer(ex, prof)
    blank = np.zeros((240, 240, 3), dtype=np.uint8)
    t = 0.0
    for rep_i in range(12):
        # 故意让第 5 次蹲得太浅（115°），第 10 次下放极快
        bottom = 115 if rep_i == 4 else 82
        dt = 0.16 if rep_i == 9 else 0.25  # 5*0.16=0.80s (>min_rep_sec=0.6s)，离心 0.48s 触发过快
        for ang in [175, 172, 145, bottom, 145, 174]:
            az.update(_squat_pose(ang), blank, t)
            t += dt
    assert len(az.reps) == 12
    picks = select_representatives(az.reps, max_picks=2, multi_min=4)
    assert 1 <= len(picks) <= 2

    report = analyze_set(ex, prof, "side", az.reps, tmp_path, set_index=1, use_llm=False)
    assert report["cost_compression"]["total_reps"] == 12
    assert report["cost_compression"]["analyzed_reps"] <= 2
    assert report["cost_compression"]["saved_ratio"] >= 0.80
    for gf in report["grid_files"]:
        assert (tmp_path / gf).exists()


def test_age_estimator_coarse_tiers_and_sample():
    # 仅输出三档，绝不输出具体岁数
    p_youth = np.array([0.0, 0.1, 0.7, 0.2, 0.0, 0.0, 0.0, 0.0])
    p_adult = np.array([0.0, 0.0, 0.0, 0.05, 0.9, 0.05, 0.0, 0.0])
    p_senior = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.15, 0.80])
    assert probs_to_tier(p_youth)[0] == "youth"
    assert probs_to_tier(p_adult)[0] == "adult"
    assert probs_to_tier(p_senior)[0] == "senior"

    sample = ROOT / "samples" / "squat_1.webm"
    if not sample.exists():
        pytest.skip("示例视频不存在")
    ae_cfg = settings()["age_estimator"]
    est = AgeGroupEstimator(
        resolve_path(ae_cfg["face_model"]),
        resolve_path(ae_cfg["age_model"]),
        min_face_conf=0.4,
        min_face_width_ratio=0.05,
    )
    if not est.available:
        pytest.skip("年龄粗估模型未下载")
    cap = cv2.VideoCapture(str(sample))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
    ok, frame = cap.read()
    cap.release()
    assert ok
    res = est.estimate(frame)
    est.close()
    assert res.ok and res.age_group == "adult"
    d = res.to_dict()
    assert "age" not in d  # 不暴露具体预测岁数


def test_sqlite_crud_and_api_phase2(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    p = db.create_profile("爸爸（护膝）", "senior", "gentle", ["knee", "lumbar"])
    assert p["age_group"] == "senior" and "knee" in p["protect_joints"]
    p2 = db.update_profile(p["id"], "爸爸（护膝更新）", "senior", "gentle", ["knee"])
    assert p2 is not None and p2["name"] == "爸爸（护膝更新）"

    sid = db.create_session(p["id"], "squat", "徒手深蹲", "测试视频", "senior", "gentle", ["knee"])
    ex = exercise_config("squat")
    prof = resolve_effective_profile("senior", "gentle", ["knee"])
    rep_sum = {"index": 1, "duration_sec": 2.0, "counted": True, "score": 90.0, "issues": [], "metrics": {}}
    diag = rule_based_diagnosis(ex, prof, "side", rep_sum, {"units": 1, "avg_local_score": 90.0})
    saved = db.save_set_report(
        {
            "set_index": 1,
            "exercise": "squat",
            "exercise_name": "徒手深蹲",
            "age_group": "senior",
            "age_label": prof["label"],
            "mode": "gentle",
            "mode_label": prof["mode_label"],
            "protect_joints": ["knee"],
            "view": "side",
            "grid_file": "dummy.jpg",
            "grid_files": ["dummy.jpg"],
            "reps": [rep_sum],
            "set_summary": {"units": 1, "avg_local_score": 90.0},
            "source": "rule",
            "diagnosis": diag.model_dump(),
        },
        session_id=sid,
        profile_id=p["id"],
    )
    assert saved["id"] > 0
    assert len(db.list_reports(exercise_id="squat", age_group="senior")) == 1
    assert db.get_report(saved["id"]) is not None
    db.finish_session(sid)
    assert len(db.list_sessions()) == 1
    assert db.delete_report(saved["id"]) is True
    assert db.delete_session(sid) is True
    assert db.delete_profile(p["id"]) is True

    # REST API 路由检查
    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        assert len(cfg["exercises"]) >= 7
        assert len(cfg["modes"]) == 3
        assert len(cfg["joint_protections"]) == 4

        prev = client.post("/api/profile/preview", json={
            "age_group": "senior", "mode": "gentle", "protect_joints": ["knee"]
        })
        assert prev.status_code == 200
        assert prev.json()["thresholds"]["squat_pass_knee_angle"] == 142

        created = client.post("/api/profiles", json={
            "name": "API测试档案", "age_group": "middle_aged", "mode": "standard", "protect_joints": ["lumbar"]
        }).json()
        pid = created["id"]
        assert client.put(f"/api/profiles/{pid}", json={
            "name": "API测试档案2", "age_group": "middle_aged", "mode": "gentle", "protect_joints": ["lumbar"]
        }).status_code == 200
        assert client.delete(f"/api/profiles/{pid}").status_code == 200
