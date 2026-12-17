"""90 条标准评测基准生成器（9 个动作 × 10 种正误/分龄/视角变体），含轻微关键点抖动噪声。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.pose_estimator import LM, PoseResult


@dataclass
class EvalCase:
    case_id: str
    exercise: str
    age_group: str
    mode: str
    view: str
    frames: list[tuple[float, PoseResult]]
    expected_reps: int
    expected_issues: set[str] = field(default_factory=set)
    protect_joints: list[str] = field(default_factory=list)
    expected_not_visible: set[str] = field(default_factory=set)


def _pose(pts: dict[str, tuple[float, float]], rng: np.random.Generator | None = None,
          noise: float = 0.002, w: int = 640, h: int = 640) -> PoseResult:
    norm = np.zeros((33, 3), dtype=np.float64)
    vis = np.ones((33,), dtype=np.float64)
    for k, (x, y) in pts.items():
        dx = float(rng.normal(0.0, noise)) if rng is not None else 0.0
        dy = float(rng.normal(0.0, noise)) if rng is not None else 0.0
        norm[LM[k], :2] = [x + dx, y + dy]
    return PoseResult(norm=norm, visibility=vis, width=w, height=h)


def _squat_p(knee_deg: float, lean_deg: float = 18.0, heel_lift: float = 0.0, rng=None) -> PoseResult:
    ankle = np.array([0.50, 0.85])
    sa = math.radians(15)
    knee = ankle + 0.22 * np.array([-math.sin(sa), -math.cos(sa)])
    th = math.radians(knee_deg)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    hip = knee + 0.22 * (rot @ ((ankle - knee) / np.linalg.norm(ankle - knee)))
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
        "left_heel": (0.51, 0.86 - heel_lift), "right_heel": (0.53, 0.86 - heel_lift),
        "left_foot_index": (0.45, 0.86), "right_foot_index": (0.47, 0.86),
    }, rng=rng)


def _plank_p(hip_off: float = 0.0, neck_drop: float = 0.0, rng=None) -> PoseResult:
    sh = np.array([0.30, 0.60])
    an = np.array([0.75, 0.60])
    hip = np.array([0.52, 0.60 + hip_off])
    knee = (hip + an) / 2
    ear = sh + np.array([-0.06, -0.01 + neck_drop])
    elbow = sh + np.array([0.0, 0.12])
    return _pose({
        "left_ear": tuple(ear), "right_ear": tuple(ear + [0, 0.01]),
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0, 0.01]),
        "left_elbow": tuple(elbow), "right_elbow": tuple(elbow + [0, 0.01]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0, 0.01]),
        "left_knee": tuple(knee), "right_knee": tuple(knee + [0, 0.01]),
        "left_ankle": tuple(an), "right_ankle": tuple(an + [0, 0.01]),
    }, rng=rng, h=480)


def _pushup_p(elb_deg: float, hip_off: float = 0.0, neck_drop: float = 0.0, rng=None) -> PoseResult:
    elbow = np.array([0.31 + 0.08 * (1 - elb_deg / 180), 0.58])
    wrist = elbow + np.array([0.0, 0.14])
    rad = math.radians(elb_deg)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    sh = elbow + 0.14 * (rot @ np.array([0.0, 1.0]))
    an = sh + np.array([0.45, 0.05])
    hip = (sh + an) / 2 + np.array([0.0, hip_off])
    knee = (hip + an) / 2
    ear = sh + np.array([-0.06, -0.01 + neck_drop])
    return _pose({
        "left_ear": tuple(ear), "right_ear": tuple(ear + [0, 0.01]),
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0, 0.01]),
        "left_elbow": tuple(elbow), "right_elbow": tuple(elbow + [0, 0.01]),
        "left_wrist": tuple(wrist), "right_wrist": tuple(wrist + [0, 0.01]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0, 0.01]),
        "left_knee": tuple(knee), "right_knee": tuple(knee + [0, 0.01]),
        "left_ankle": tuple(an), "right_ankle": tuple(an + [0, 0.01]),
    }, rng=rng)


def _curl_p(elb_deg: float, swing_deg: float = 5.0, lean_deg: float = 4.0, rng=None) -> PoseResult:
    hip = np.array([0.50, 0.65])
    la = math.radians(lean_deg)
    sh = hip + 0.25 * np.array([math.sin(la), -math.cos(la)])
    sa = math.radians(swing_deg)
    elbow = sh + 0.18 * np.array([-math.sin(sa), math.cos(sa)])
    v_es = (sh - elbow) / np.linalg.norm(sh - elbow)
    th = math.radians(elb_deg)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    wrist = elbow + 0.17 * (rot @ v_es)
    return _pose({
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0.02, 0]),
        "left_elbow": tuple(elbow), "right_elbow": tuple(elbow + [0.02, 0]),
        "left_wrist": tuple(wrist), "right_wrist": tuple(wrist + [0.02, 0]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0.02, 0]),
    }, rng=rng)


def _lunge_p(fk_deg: float, lean_deg: float = 8.0, kot_x: float = 0.0, rng=None) -> PoseResult:
    f_ank = np.array([0.38, 0.86])
    f_knee = np.array([0.38 - kot_x, 0.66])
    th = math.radians(fk_deg)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    hip = f_knee + 0.21 * (rot @ ((f_ank - f_knee) / np.linalg.norm(f_ank - f_knee)))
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
    }, rng=rng)


def _lat_p(l_abd: float, r_abd: float, shrug: float = 0.0, tilt_deg: float = 0.0, rng=None) -> PoseResult:
    ta = math.radians(tilt_deg)
    mid_hip = np.array([0.50, 0.65])
    mid_sh = mid_hip + 0.30 * np.array([math.sin(ta), -math.cos(ta)])
    ls = mid_sh + np.array([0.10, -shrug])
    rs = mid_sh + np.array([-0.10, -shrug])
    le, re = mid_sh + np.array([0.06, -0.11]), mid_sh + np.array([-0.06, -0.11])
    lw = ls + 0.26 * np.array([math.sin(math.radians(l_abd)), math.cos(math.radians(l_abd))])
    rw = rs + 0.26 * np.array([-math.sin(math.radians(r_abd)), math.cos(math.radians(r_abd))])
    return _pose({
        "left_ear": tuple(le), "right_ear": tuple(re),
        "left_shoulder": tuple(ls), "right_shoulder": tuple(rs),
        "left_elbow": tuple((ls + lw) / 2), "right_elbow": tuple((rs + rw) / 2),
        "left_wrist": tuple(lw), "right_wrist": tuple(rw),
        "left_hip": tuple(mid_hip + [0.07, 0]), "right_hip": tuple(mid_hip + [-0.07, 0]),
    }, rng=rng)


def _press_p(l_elb: float, r_elb: float, shrug: float = 0.0, tilt_deg: float = 0.0, rng=None) -> PoseResult:
    ta = math.radians(tilt_deg)
    mid_hip = np.array([0.50, 0.72])
    mid_sh = mid_hip + 0.30 * np.array([math.sin(ta), -math.cos(ta)])
    ls, rs = mid_sh + np.array([0.08, -shrug]), mid_sh + np.array([-0.08, -shrug])
    le, re = mid_sh + np.array([0.05, -0.10]), mid_sh + np.array([-0.05, -0.10])
    lel = ls + np.array([0.11, -0.02 * (l_elb / 180.0)])
    rel = rs + np.array([-0.11, -0.02 * (r_elb / 180.0)])
    rot_l = np.array([[math.cos(math.radians(l_elb)), -math.sin(math.radians(l_elb))],
                      [math.sin(math.radians(l_elb)), math.cos(math.radians(l_elb))]])
    lw = lel + 0.13 * (rot_l @ ((ls - lel) / np.linalg.norm(ls - lel)))
    rot_r = np.array([[math.cos(math.radians(r_elb)), math.sin(math.radians(r_elb))],
                      [-math.sin(math.radians(r_elb)), math.cos(math.radians(r_elb))]])
    rw = rel + 0.13 * (rot_r @ ((rs - rel) / np.linalg.norm(rs - rel)))
    return _pose({
        "left_ear": tuple(le), "right_ear": tuple(re),
        "left_shoulder": tuple(ls), "right_shoulder": tuple(rs),
        "left_elbow": tuple(lel), "right_elbow": tuple(rel),
        "left_wrist": tuple(lw), "right_wrist": tuple(rw),
        "left_hip": tuple(mid_hip + [0.06, 0]), "right_hip": tuple(mid_hip + [-0.06, 0]),
    }, rng=rng)


def _rdl_p(hip_deg: float, knee_deg: float = 160.0, wrist_fwd: float = 0.02, rng=None) -> PoseResult:
    ankle = np.array([0.50, 0.86])
    # 小腿基本垂直或微倾
    sa = math.radians(max(2.0, (180.0 - knee_deg) * 0.45))
    knee = ankle + 0.22 * np.array([-math.sin(sa), -math.cos(sa)])
    th_k = math.radians(knee_deg)
    rot_k = np.array([[math.cos(th_k), math.sin(th_k)], [-math.sin(th_k), math.cos(th_k)]])
    hip = knee + 0.22 * (rot_k @ ((ankle - knee) / np.linalg.norm(ankle - knee)))
    # 躯干相对于大腿逆/顺时针成 hip_deg（下折时躯干朝左前倾）
    th_h = math.radians(hip_deg)
    rot_h = np.array([[math.cos(th_h), -math.sin(th_h)], [math.sin(th_h), math.cos(th_h)]])
    sh = hip + 0.26 * (rot_h @ ((knee - hip) / np.linalg.norm(knee - hip)))
    wrist = np.array([knee[0] - wrist_fwd, min(0.84, sh[1] + 0.20)])
    return _pose({
        "left_shoulder": tuple(sh), "right_shoulder": tuple(sh + [0.02, 0]),
        "left_elbow": tuple((sh + wrist) / 2), "right_elbow": tuple((sh + wrist) / 2 + [0.02, 0]),
        "left_wrist": tuple(wrist), "right_wrist": tuple(wrist + [0.02, 0]),
        "left_hip": tuple(hip), "right_hip": tuple(hip + [0.02, 0]),
        "left_knee": tuple(knee), "right_knee": tuple(knee + [0.02, 0]),
        "left_ankle": tuple(ankle), "right_ankle": tuple(ankle + [0.02, 0]),
    }, rng=rng)


def _pullup_p(elb_deg: float, chin_above: float = 0.05, tilt_deg: float = 0.0, asym_diff: float = 0.0, rng=None) -> PoseResult:
    # 悬挂单杠：手腕固定于 y=0.28，身体随 elb_deg 弯曲向上抬起
    lw, rw = np.array([0.62, 0.28]), np.array([0.38, 0.28])
    l_elb = elb_deg
    r_elb = max(35.0, elb_deg - asym_diff)
    # 简化构造：elbow 位于手腕下方，肩随屈肘向上拉近手腕
    lel = lw + np.array([0.04, 0.14])
    rel = rw + np.array([-0.04, 0.14])
    rot_l = np.array([[math.cos(math.radians(l_elb)), -math.sin(math.radians(l_elb))],
                      [math.sin(math.radians(l_elb)), math.cos(math.radians(l_elb))]])
    ls = lel + 0.14 * (rot_l @ ((lw - lel) / np.linalg.norm(lw - lel)))
    rot_r = np.array([[math.cos(math.radians(r_elb)), math.sin(math.radians(r_elb))],
                      [-math.sin(math.radians(r_elb)), math.cos(math.radians(r_elb))]])
    rs = rel + 0.14 * (rot_r @ ((rw - rel) / np.linalg.norm(rw - rel)))
    mid_sh = (ls + rs) / 2
    ta = math.radians(tilt_deg)
    mid_hip = mid_sh + 0.28 * np.array([math.sin(ta), math.cos(ta)])
    nose_y = float(lw[1]) - chin_above * 0.14
    return _pose({
        "nose": (float(mid_sh[0]), nose_y),
        "left_ear": (float(mid_sh[0] + 0.03), nose_y - 0.01),
        "right_ear": (float(mid_sh[0] - 0.03), nose_y - 0.01),
        "left_shoulder": tuple(ls), "right_shoulder": tuple(rs),
        "left_elbow": tuple(lel), "right_elbow": tuple(rel),
        "left_wrist": tuple(lw), "right_wrist": tuple(rw),
        "left_hip": tuple(mid_hip + [0.06, 0]), "right_hip": tuple(mid_hip + [-0.06, 0]),
    }, rng=rng)


def _seq(fn, params_list: list[tuple], dt: float = 0.25, t0: float = 0.0) -> list[tuple[float, PoseResult]]:
    return [(t0 + i * dt, fn(*args)) for i, args in enumerate(params_list)]


def build_benchmark_cases(seed: int = 42) -> list[EvalCase]:
    rng = np.random.default_rng(seed)
    cases: list[EvalCase] = []

    # ---- 1. Squat (10 cases) ----
    sq_good = [(174, 15, 0.0), (170, 18, 0.0), (140, 22, 0.0), (85, 25, 0.0), (138, 22, 0.0), (173, 15, 0.0)]
    cases.append(EvalCase("squat_good_1rep", "squat", "adult", "strict", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), sq_good, 0.45), 1, set(), expected_not_visible={"knee_valgus"}))
    cases.append(EvalCase("squat_good_3rep", "squat", "adult", "standard", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), sq_good * 3, 0.45), 3, set(), expected_not_visible={"knee_valgus"}))
    cases.append(EvalCase("squat_shallow_adult", "squat", "adult", "strict", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), [(174,15,0),(168,18,0),(142,20,0),(114,22,0),(142,20,0),(173,15,0)], 0.45), 1, {"depth"}))
    cases.append(EvalCase("squat_shallow_senior_ok", "squat", "senior", "gentle", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), [(174,15,0),(168,18,0),(142,20,0),(114,22,0),(142,20,0),(173,15,0)], 0.45), 1, set(), protect_joints=["knee"]))
    cases.append(EvalCase("squat_partial_uncounted", "squat", "adult", "standard", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), [(174,15,0),(168,15,0),(155,15,0),(149,15,0),(158,15,0),(174,15,0)], 0.45), 0, set()))
    cases.append(EvalCase("squat_fast_ecc", "squat", "adult", "standard", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), sq_good, 0.20), 1, {"tempo_fast"}))
    cases.append(EvalCase("squat_heel_lift", "squat", "adult", "standard", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), [(174,15,0),(168,15,0),(130,20,0.02),(86,24,0.045),(130,20,0.02),(173,15,0)], 0.45), 1, {"heel_lift"}))
    cases.append(EvalCase("squat_early_hip_rise", "squat", "adult", "standard", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), [(174,15,0),(168,18,0),(130,22,0),(85,22,0),(115,42,0),(173,15,0)], 0.45), 1, {"early_hip_rise"}))
    cases.append(EvalCase("squat_excess_lean", "squat", "adult", "strict", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), [(174,15,0),(168,25,0),(130,40,0),(85,52,0),(130,38,0),(173,15,0)], 0.45), 1, {"excessive_lean"}))
    cases.append(EvalCase("squat_middle_aged_ok", "squat", "middle_aged", "standard", "side", _seq(lambda a, l, h: _squat_p(a, l, h, rng), [(174,15,0),(168,18,0),(135,22,0),(102,25,0),(135,22,0),(173,15,0)], 0.45), 1, set()))

    # ---- 2. Plank (10 cases) ----
    for cid, age, mode, off, nd, exp_cnt, exp_iss in [
        ("plank_good_adult", "adult", "strict", 0.0, 0.0, 1, set()),
        ("plank_good_senior", "senior", "gentle", 0.02, 0.0, 1, set()),
        ("plank_sag_1", "adult", "standard", 0.055, 0.0, 1, {"hip_sag"}),
        ("plank_sag_lumbar", "middle_aged", "standard", 0.045, 0.0, 1, {"hip_sag"}),
        ("plank_pike_1", "adult", "standard", -0.07, 0.0, 1, {"hip_pike"}),
        ("plank_pike_2", "youth", "standard", -0.075, 0.0, 1, {"hip_pike"}),
        ("plank_neck_drop", "adult", "standard", 0.0, 0.07, 1, {"neck"}),
        ("plank_sag_and_neck", "adult", "strict", 0.055, 0.07, 1, {"hip_sag", "neck"}),
        ("plank_too_short", "adult", "standard", 0.0, 0.0, 0, set()),
        ("plank_youth_ok", "youth", "standard", 0.01, 0.0, 1, set()),
    ]:
        n_frames = 8 if cid == "plank_too_short" else 18
        cases.append(EvalCase(cid, "plank", age, mode, "side", _seq(lambda o, n: _plank_p(o, n, rng), [(off, nd)] * n_frames, 0.25), exp_cnt, exp_iss))

    # ---- 3. Pushup (10 cases) ----
    pu_good = [(165,0,0),(160,0,0),(125,0,0),(85,0,0),(125,0,0),(160,0,0)]
    cases.append(EvalCase("pushup_good_1", "pushup", "adult", "strict", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), pu_good, 0.45), 1, set(), expected_not_visible={"elbow_flare"}))
    cases.append(EvalCase("pushup_good_3", "pushup", "adult", "standard", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), pu_good*3, 0.45), 3, set()))
    cases.append(EvalCase("pushup_shallow", "pushup", "adult", "strict", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), [(165,0,0),(160,0,0),(130,0,0),(112,0,0),(130,0,0),(160,0,0)], 0.45), 1, {"depth"}))
    cases.append(EvalCase("pushup_shallow_senior_ok", "pushup", "senior", "gentle", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), [(165,0,0),(160,0,0),(130,0,0),(112,0,0),(130,0,0),(160,0,0)], 0.45), 1, set()))
    cases.append(EvalCase("pushup_partial_uncounted", "pushup", "adult", "strict", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), [(165,0,0),(160,0,0),(148,0,0),(142,0,0),(150,0,0),(162,0,0)], 0.45), 0, set()))
    cases.append(EvalCase("pushup_sag", "pushup", "adult", "standard", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), [(165,0.05,0),(160,0.05,0),(120,0.05,0),(88,0.05,0),(120,0.05,0),(160,0.05,0)], 0.45), 1, {"hip_sag"}))
    cases.append(EvalCase("pushup_pike", "pushup", "adult", "standard", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), [(165,-0.06,0),(160,-0.06,0),(120,-0.06,0),(88,-0.06,0),(120,-0.06,0),(160,-0.06,0)], 0.45), 1, {"hip_pike"}))
    cases.append(EvalCase("pushup_fast", "pushup", "adult", "standard", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), pu_good, 0.20), 1, {"tempo_fast"}))
    cases.append(EvalCase("pushup_neck", "pushup", "adult", "standard", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), [(165,0,0.08),(160,0,0.08),(120,0,0.08),(88,0,0.08),(120,0,0.08),(160,0,0.08)], 0.45), 1, {"neck"}))
    cases.append(EvalCase("pushup_youth_ok", "pushup", "youth", "standard", "side", _seq(lambda a,o,n: _pushup_p(a,o,n,rng), pu_good, 0.45), 1, set()))

    # ---- 4. Bicep Curl (10 cases) ----
    bc_good = [(165,4,4),(160,4,4),(105,6,4),(45,7,5),(105,6,4),(162,4,4)]
    cases.append(EvalCase("curl_good_1", "bicep_curl", "adult", "strict", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), bc_good, 0.50), 1, set(), expected_not_visible={"symmetry"}))
    cases.append(EvalCase("curl_good_3", "bicep_curl", "adult", "standard", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), bc_good*3, 0.50), 3, set()))
    cases.append(EvalCase("curl_shallow_peak", "bicep_curl", "adult", "strict", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), [(165,4,4),(160,4,4),(110,6,4),(72,7,5),(110,6,4),(162,4,4)], 0.50), 1, {"peak_flexion"}))
    cases.append(EvalCase("curl_partial_uncounted", "bicep_curl", "adult", "strict", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), [(165,4,4),(160,4,4),(130,5,4),(115,5,4),(130,5,4),(160,4,4)], 0.50), 0, set()))
    cases.append(EvalCase("curl_elbow_drift", "bicep_curl", "adult", "standard", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), [(165,4,4),(160,5,4),(105,20,5),(45,30,5),(105,18,5),(160,5,4)], 0.50), 1, {"elbow_drift"}))
    cases.append(EvalCase("curl_torso_sway", "bicep_curl", "adult", "standard", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), [(165,4,3),(160,5,4),(105,8,15),(45,9,20),(105,8,12),(160,4,3)], 0.50), 1, {"torso_sway"}))
    cases.append(EvalCase("curl_fast_ecc", "bicep_curl", "adult", "standard", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), bc_good, 0.22), 1, {"tempo_fast"}))
    cases.append(EvalCase("curl_drift_and_sway", "bicep_curl", "middle_aged", "standard", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), [(165,4,3),(160,5,4),(105,22,15),(45,30,20),(105,18,12),(160,4,3)], 0.50), 1, {"elbow_drift", "torso_sway"}))
    cases.append(EvalCase("curl_senior_ok", "bicep_curl", "senior", "gentle", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), [(165,4,4),(160,4,4),(110,6,4),(62,7,5),(110,6,4),(162,4,4)], 0.50), 1, set()))
    cases.append(EvalCase("curl_youth_ok", "bicep_curl", "youth", "standard", "side", _seq(lambda a,s,l: _curl_p(a,s,l,rng), bc_good, 0.50), 1, set()))

    # ---- 5. Lunge (10 cases) ----
    lu_good = [(170,8,0),(165,8,0),(128,10,0),(88,12,0),(130,10,0),(168,8,0)]
    cases.append(EvalCase("lunge_good_1", "lunge", "adult", "strict", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), lu_good, 0.45), 1, set(), expected_not_visible={"knee_alignment"}))
    cases.append(EvalCase("lunge_good_3", "lunge", "adult", "standard", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), lu_good*3, 0.45), 3, set()))
    cases.append(EvalCase("lunge_shallow_adult", "lunge", "adult", "strict", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), [(170,8,0),(165,8,0),(135,10,0),(114,12,0),(135,10,0),(168,8,0)], 0.45), 1, {"depth"}))
    cases.append(EvalCase("lunge_shallow_senior_ok", "lunge", "senior", "gentle", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), [(170,8,0),(165,8,0),(135,10,0),(114,12,0),(135,10,0),(168,8,0)], 0.45), 1, set(), protect_joints=["knee"]))
    cases.append(EvalCase("lunge_partial_uncounted", "lunge", "adult", "standard", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), [(170,8,0),(165,8,0),(152,8,0),(148,8,0),(155,8,0),(168,8,0)], 0.45), 0, set()))
    cases.append(EvalCase("lunge_knee_forward", "lunge", "adult", "standard", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), [(170,8,0),(165,8,0),(125,10,0.06),(90,12,0.12),(130,10,0.05),(168,8,0)], 0.45), 1, {"knee_forward"}))
    cases.append(EvalCase("lunge_torso_lean", "lunge", "adult", "strict", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), [(170,15,0),(165,20,0),(125,38,0),(88,50,0),(125,35,0),(168,15,0)], 0.45), 1, {"torso_lean"}))
    cases.append(EvalCase("lunge_fast", "lunge", "adult", "standard", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), lu_good, 0.22), 1, {"tempo_fast"}))
    cases.append(EvalCase("lunge_lean_and_kot", "lunge", "middle_aged", "standard", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), [(170,15,0),(165,20,0),(125,40,0.06),(88,54,0.12),(125,38,0.05),(168,15,0)], 0.45), 1, {"torso_lean", "knee_forward"}))
    cases.append(EvalCase("lunge_youth_ok", "lunge", "youth", "standard", "side", _seq(lambda a,l,k: _lunge_p(a,l,k,rng), lu_good, 0.45), 1, set()))

    # ---- 6. Lateral Raise (10 cases, front) ----
    lr_good = [(15,15,0,0),(20,20,0,0),(55,55,0,0),(84,84,0,0),(55,55,0,0),(18,18,0,0)]
    cases.append(EvalCase("lat_good_1", "lateral_raise", "adult", "strict", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), lr_good, 0.35), 1, set(), expected_not_visible={"elbow_lead"}))
    cases.append(EvalCase("lat_good_3", "lateral_raise", "adult", "standard", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), lr_good*3, 0.35), 3, set()))
    cases.append(EvalCase("lat_short", "lateral_raise", "adult", "strict", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,0),(45,45,0,0),(62,62,0,0),(45,45,0,0),(18,18,0,0)], 0.35), 1, {"height_short"}))
    cases.append(EvalCase("lat_over_raise", "lateral_raise", "adult", "standard", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,0),(65,65,0,0),(112,112,0,0),(65,65,0,0),(18,18,0,0)], 0.35), 1, {"over_raise"}))
    cases.append(EvalCase("lat_partial_uncounted", "lateral_raise", "adult", "standard", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,0),(38,38,0,0),(45,45,0,0),(36,36,0,0),(18,18,0,0)], 0.35), 0, set()))
    cases.append(EvalCase("lat_shrug", "lateral_raise", "adult", "standard", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,0),(55,55,0.02,0),(84,84,0.045,0),(55,55,0.02,0),(18,18,0,0)], 0.35), 1, {"shrug"}))
    cases.append(EvalCase("lat_asymmetry", "lateral_raise", "adult", "standard", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,0),(65,45,0,0),(90,66,0,0),(60,42,0,0),(18,18,0,0)], 0.35), 1, {"asymmetry"}))
    cases.append(EvalCase("lat_torso_sway", "lateral_raise", "adult", "strict", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,1),(55,55,0,10),(84,84,0,15),(55,55,0,8),(18,18,0,0)], 0.35), 1, {"torso_sway"}))
    cases.append(EvalCase("lat_shoulder_protect_over", "lateral_raise", "middle_aged", "standard", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,0),(65,65,0,0),(96,96,0,0),(65,65,0,0),(18,18,0,0)], 0.35), 1, {"over_raise"}, protect_joints=["shoulder"]))
    cases.append(EvalCase("lat_senior_ok", "lateral_raise", "senior", "gentle", "front", _seq(lambda l,r,s,t: _lat_p(l,r,s,t,rng), [(15,15,0,0),(20,20,0,0),(45,45,0,0),(64,64,0,0),(45,45,0,0),(18,18,0,0)], 0.35), 1, set()))

    # ---- 7. Overhead Press (10 cases, front) ----
    op_good = [(85,85,0,0),(95,95,0,0),(135,135,0,0),(170,170,0,0),(135,135,0,0),(90,90,0,0)]
    cases.append(EvalCase("press_good_1", "overhead_press", "adult", "strict", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), op_good, 0.45), 1, set(), expected_not_visible={"bar_path_back"}))
    cases.append(EvalCase("press_good_3", "overhead_press", "adult", "standard", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), op_good*3, 0.45), 3, set()))
    cases.append(EvalCase("press_lockout_short", "overhead_press", "adult", "strict", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), [(85,85,0,0),(95,95,0,0),(125,125,0,0),(148,148,0,0),(125,125,0,0),(90,90,0,0)], 0.45), 1, {"lockout"}))
    cases.append(EvalCase("press_senior_ok", "overhead_press", "senior", "gentle", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), [(85,85,0,0),(95,95,0,0),(125,125,0,0),(148,148,0,0),(125,125,0,0),(90,90,0,0)], 0.45), 1, set()))
    cases.append(EvalCase("press_partial_uncounted", "overhead_press", "adult", "strict", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), [(85,85,0,0),(95,95,0,0),(118,118,0,0),(125,125,0,0),(115,115,0,0),(90,90,0,0)], 0.45), 0, set()))
    cases.append(EvalCase("press_asymmetry", "overhead_press", "adult", "standard", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), [(85,85,0,0),(95,95,0,0),(145,120,0,0),(172,152,0,0),(140,120,0,0),(90,90,0,0)], 0.45), 1, {"asymmetry"}))
    cases.append(EvalCase("press_shrug", "overhead_press", "adult", "standard", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), [(85,85,0,0),(95,95,0,0),(135,135,0.02,0),(170,170,0.045,0),(135,135,0.02,0),(90,90,0,0)], 0.45), 1, {"shrug"}))
    cases.append(EvalCase("press_sway", "overhead_press", "adult", "strict", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), [(85,85,0,0),(95,95,0,1),(135,135,0,9),(170,170,0,14),(135,135,0,7),(90,90,0,0)], 0.45), 1, {"torso_sway"}))
    cases.append(EvalCase("press_fast", "overhead_press", "adult", "standard", "front", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), op_good, 0.22), 1, {"tempo_fast"}))
    cases.append(EvalCase("press_oblique_no_hallucinate", "overhead_press", "adult", "standard", "oblique", _seq(lambda l,r,s,t: _press_p(l,r,s,t,rng), op_good, 0.45), 1, set(), expected_not_visible={"symmetry", "no_shrug"}))

    # ---- 8. RDL (10 cases, side) ----
    rdl_good = [(168,162,0.02),(162,160,0.02),(125,158,0.02),(88,155,0.02),(128,158,0.02),(165,162,0.02)]
    cases.append(EvalCase("rdl_good_1", "rdl", "adult", "strict", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), rdl_good, 0.50), 1, set(), expected_not_visible={"stance_symmetry"}))
    cases.append(EvalCase("rdl_good_3", "rdl", "adult", "standard", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), rdl_good*3, 0.50), 3, set()))
    cases.append(EvalCase("rdl_hinge_short", "rdl", "adult", "strict", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), [(168,162,0.02),(162,160,0.02),(135,158,0.02),(114,158,0.02),(138,158,0.02),(165,162,0.02)], 0.50), 1, {"hinge_depth"}))
    cases.append(EvalCase("rdl_senior_ok", "rdl", "senior", "gentle", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), [(168,162,0.02),(162,160,0.02),(135,158,0.02),(114,158,0.02),(138,158,0.02),(165,162,0.02)], 0.50), 1, set()))
    cases.append(EvalCase("rdl_partial_uncounted", "rdl", "adult", "standard", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), [(168,162,0.02),(162,160,0.02),(148,160,0.02),(142,160,0.02),(150,160,0.02),(166,162,0.02)], 0.50), 0, set()))
    cases.append(EvalCase("rdl_squat_like", "rdl", "adult", "standard", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), [(168,162,0.02),(162,155,0.02),(125,130,0.02),(90,108,0.02),(130,135,0.02),(165,162,0.02)], 0.50), 1, {"squat_like"}))
    cases.append(EvalCase("rdl_bar_drift", "rdl", "adult", "standard", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), [(168,162,0.02),(162,160,0.04),(125,158,0.10),(90,155,0.14),(128,158,0.08),(165,162,0.02)], 0.50), 1, {"bar_drift"}))
    cases.append(EvalCase("rdl_lumbar_risk", "rdl", "adult", "standard", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), [(168,168,0.02),(160,168,0.02),(105,168,0.02),(65,168,0.02),(110,168,0.02),(165,168,0.02)], 0.50), 1, {"lumbar_risk"}))
    cases.append(EvalCase("rdl_fast", "rdl", "adult", "standard", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), rdl_good, 0.25), 1, {"tempo_fast"}))
    cases.append(EvalCase("rdl_youth_ok", "rdl", "youth", "standard", "side", _seq(lambda h,k,w: _rdl_p(h,k,w,rng), rdl_good, 0.50), 1, set()))

    # ---- 9. Pullup (10 cases, front) ----
    pu_up_good = [(160,-0.8,0,0),(152,-0.7,0,0),(105,-0.2,0,0),(55,0.18,0,0),(108,-0.2,0,0),(158,-0.8,0,0)]
    cases.append(EvalCase("pullup_good_1", "pullup", "adult", "strict", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), pu_up_good, 0.35), 1, set()))
    cases.append(EvalCase("pullup_good_3", "pullup", "adult", "standard", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), pu_up_good*3, 0.35), 3, set()))
    cases.append(EvalCase("pullup_chin_short", "pullup", "adult", "strict", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), [(160,-0.8,0,0),(152,-0.7,0,0),(115,-0.3,0,0),(90,-0.20,0,0),(118,-0.3,0,0),(158,-0.8,0,0)], 0.35), 1, {"chin_over_bar"}))
    cases.append(EvalCase("pullup_senior_ok", "pullup", "senior", "gentle", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), [(160,-0.8,0,0),(152,-0.7,0,0),(115,-0.3,0,0),(88,-0.02,0,0),(118,-0.3,0,0),(158,-0.8,0,0)], 0.35), 1, set()))
    cases.append(EvalCase("pullup_partial_uncounted", "pullup", "adult", "strict", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), [(160,-0.8,0,0),(152,-0.7,0,0),(130,-0.5,0,0),(122,-0.4,0,0),(132,-0.5,0,0),(158,-0.8,0,0)], 0.35), 0, set()))
    cases.append(EvalCase("pullup_kipping", "pullup", "adult", "standard", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), [(160,-0.8,0,0),(152,-0.7,-4,0),(105,-0.2,14,0),(55,0.18,22,0),(108,-0.2,10,0),(158,-0.8,0,0)], 0.35), 1, {"kipping_swing"}))
    cases.append(EvalCase("pullup_asymmetry", "pullup", "adult", "standard", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), [(160,-0.8,0,0),(152,-0.7,0,5),(105,-0.2,0,16),(55,0.18,0,22),(108,-0.2,0,12),(158,-0.8,0,0)], 0.35), 1, {"asymmetry"}))
    cases.append(EvalCase("pullup_side_no_hallucinate", "pullup", "adult", "standard", "side", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), pu_up_good, 0.35), 1, set(), expected_not_visible={"symmetry", "shoulder_depression"}))
    cases.append(EvalCase("pullup_half_extension_bottom", "pullup", "adult", "standard", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), [(142,-0.7,0,0),(139,-0.6,0,0),(100,-0.2,0,0),(55,0.18,0,0),(105,-0.2,0,0),(139,-0.6,0,0)], 0.35), 1, {"bottom_extension"}))
    cases.append(EvalCase("pullup_youth_ok", "pullup", "youth", "standard", "front", _seq(lambda e,c,t,a: _pullup_p(e,c,t,a,rng), pu_up_good, 0.35), 1, set()))

    return cases
