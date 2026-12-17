"""第三阶段（后期）自动化测试：
1. YOLO11-Pose ONNX 多后端推理与解码映射
2. 多模型 VLM 路由与 Few-shot Prompt
3. 进阶动作（RDL 硬拉高危警示 + 引体向上仰拍提示与单臂遮挡容错）
4. 个人成长洞察看板聚合与隐私开关（无图模式 / 一键清空）
5. 90 用例离线回归基准四项验收指标验证
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
EVAL_DIR = BACKEND / "eval"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(EVAL_DIR))

from app.analysis import analyze_set  # noqa: E402
from app.config import exercise_config, exercise_configs, settings  # noqa: E402
from app.core.exercises import create_analyzer  # noqa: E402
from app.core.pose_estimator import (available_pose_backends, create_estimator,  # noqa: E402
                                     decode_yolo_pose_output)
from app.core.profile import resolve_effective_profile  # noqa: E402
from app.db.database import Database  # noqa: E402
from app.llm.prompt_builder import build_messages  # noqa: E402
from app.llm.router import available_llm_tiers, probe_vlm_endpoint, resolve_llm_tier  # noqa: E402
from app.llm.rule_based import rule_based_diagnosis  # noqa: E402
from app.main import app  # noqa: E402
from run_eval import eval_synthetic_suite  # noqa: E402
from scenarios import _pullup_p, _rdl_p  # noqa: E402


def test_yolo_pose_decoder_and_real_video():
    # 验证合成 (1, 56, 8400) 输出解码为 33 点 PoseResult 拓扑
    out = np.zeros((1, 56, 10), dtype=np.float32)
    out[0, 2, 0] = 200.0
    out[0, 3, 0] = 400.0
    out[0, 4, 0] = 0.92
    # 设置左右肩(5,6)与左右膝(13,14)
    out[0, 5 + 5 * 3: 5 + 5 * 3 + 3, 0] = [360.0, 200.0, 0.95]
    out[0, 5 + 6 * 3: 5 + 6 * 3 + 3, 0] = [280.0, 200.0, 0.94]
    out[0, 5 + 15 * 3: 5 + 15 * 3 + 3, 0] = [360.0, 520.0, 0.90]
    decoded = decode_yolo_pose_output(out, img_w=640, img_h=640, scale=1.0, pad_x=0.0, pad_y=0.0)
    assert decoded is not None
    norm, vis = decoded
    assert norm.shape == (33, 3) and vis[11] > 0.9 and vis[29] == 0.0

    # 若本地已下载 yolo11n-pose.onnx，验证端到端推理初始化与可用性列表
    backends = available_pose_backends(settings(), BACKEND)
    yolo_info = next(b for b in backends if b["id"] == "yolo_pose")
    if yolo_info["available"]:
        est = create_estimator(settings(), BACKEND, backend_id="yolo_pose")
        assert est.backend_id == "yolo_pose"
        res = est.process(np.zeros((480, 640, 3), dtype=np.uint8), 0.1)
        assert res is None  # 纯黑画面无人


def test_vlm_router_and_few_shot_prompt():
    tiers = available_llm_tiers()
    assert {t["id"] for t in tiers} == {"cloud_flagship", "cloud_fast", "local_ollama", "offline_rule"}

    t_id, cfg = resolve_llm_tier("local_ollama")
    assert t_id == "local_ollama" and cfg is not None and "11434" in cfg.base_url
    t_off, cfg_off = resolve_llm_tier("offline_rule")
    assert t_off == "offline_rule" and cfg_off is None
    assert probe_vlm_endpoint("offline_rule")["ok"] is True

    msgs = build_messages(
        exercise_config("rdl"),
        resolve_effective_profile("adult", mode="standard", protect_joints=["lumbar"]),
        "side",
        {"index": 1, "issues": [], "metrics": {"min_hip_angle_deg": 90}},
        {"units": 1},
        [],
    )
    assert "判分标定示例" in msgs[0]["content"]
    assert "拒绝过度挑刺" in msgs[0]["content"]


def test_advanced_rdl_and_pullup_occlusion_and_risk():
    cfgs = exercise_configs()
    assert {"rdl", "pullup"}.issubset(cfgs.keys())
    blank = np.zeros((320, 320, 3), dtype=np.uint8)

    # RDL：测试腰椎保护 + 重度前倾高危警示
    prof_lumbar = resolve_effective_profile("middle_aged", mode="standard", protect_joints=["lumbar"])
    rdl = create_analyzer(cfgs["rdl"], prof_lumbar)
    for i, h_ang in enumerate([168, 162, 108, 65, 110, 165]):
        rdl.update(_rdl_p(h_ang, knee_deg=168, wrist_fwd=0.02), blank, i * 0.45)
    assert len(rdl.reps) == 1
    assert "lumbar_risk" in rdl.reps[0].issues
    assert rdl.reps[0].metrics["high_risk_lumbar"] is True
    diag = rule_based_diagnosis(cfgs["rdl"], prof_lumbar, "side", rdl.reps[0].summary(), {"units": 1})
    assert diag.safety_note and "高风险警示" in diag.safety_note
    assert diag.regression_suggestion is not None

    # Pullup：测试仰拍（手腕靠顶部）+ 单臂短时遮挡容错
    pull = create_analyzer(cfgs["pullup"], resolve_effective_profile("adult"))
    seq = [(158, -0.8, 0, 0), (150, -0.7, 0, 0), (105, -0.2, 0, 0), (55, 0.18, 0, 0), (108, -0.2, 0, 0), (156, -0.8, 0, 0)]
    for i, (e, c, t_deg, a_deg) in enumerate(seq):
        p = _pullup_p(e, c, t_deg, a_deg)
        # 模拟仰拍（手腕 y=0.14）以及上升段右手腕短暂遮挡（vis=0.15）
        p.norm[[15, 16], 1] = 0.14
        if i in (2, 3):
            p.visibility[[14, 16]] = 0.15
        pull.update(p, blank, i * 0.4)
    assert len(pull.reps) == 1
    assert pull.reps[0].metrics["upward_perspective_hint"] is True


def test_insights_aggregation_and_privacy_no_save(tmp_path: Path):
    db = Database(tmp_path / "ins.db")
    ex_sq = exercise_config("squat")
    prof = resolve_effective_profile("adult")

    # 模拟 4 组连续进步记录
    for idx, (sc, knee) in enumerate([(70, 108.0), (80, 99.0), (90, 92.0), (95, 86.0)], start=1):
        rep_s = {"index": 1, "duration_sec": 2.1, "counted": True, "score": sc,
                 "issues": ["depth"] if sc < 90 else [], "metrics": {"min_knee_angle_deg": knee}}
        diag = rule_based_diagnosis(ex_sq, prof, "side", rep_s, {"units": 1})
        db.save_set_report({
            "set_index": idx, "exercise": "squat", "exercise_name": "徒手深蹲",
            "age_group": "adult", "mode": "strict", "protect_joints": [],
            "view": "side", "grid_file": None, "grid_files": [],
            "reps": [rep_s], "set_summary": {"units": 1, "issue_frequency": {"下蹲深度不足": 1} if sc < 90 else {}},
            "source": "rule", "diagnosis": diag.model_dump(),
        })

    ins = db.get_insights()
    assert ins["total_sets"] == 4
    assert ins["score_delta"] is not None and ins["score_delta"] > 0
    assert len(ins["rom_trends"]) == 1 and ins["rom_trends"][0]["points"][-1]["value"] == 86.0
    assert ins["top_issues"][0]["issue"] == "下蹲深度不足"

    # 测试隐私模式 save_images=False：不在磁盘写图片/JSON
    az = create_analyzer(ex_sq, prof)
    blank = np.zeros((240, 240, 3), dtype=np.uint8)
    from test_phase1 import _squat_pose  # noqa: E402
    for i, ang in enumerate([174, 170, 140, 88, 140, 173]):
        az.update(_squat_pose(ang), blank, i * 0.45)
    rep = analyze_set(ex_sq, prof, "side", az.reps, tmp_path, set_index=1, use_llm=False, save_images=False)
    assert rep["grid_file"] is None and rep["grid_files"] == []
    assert list(tmp_path.glob("*.jpg")) == [] and list(tmp_path.glob("*.json")) == []

    # 清空历史测试
    cleared = db.clear_history()
    assert cleared["deleted_reports"] == 4
    assert db.get_insights()["total_sets"] == 0


def test_offline_benchmark_acceptance_thresholds():
    res = eval_synthetic_suite()
    assert res["total_cases"] == 90
    assert res["count_accuracy"] >= 0.95
    assert res["error_recall"] >= 0.85
    assert res["false_positive_rate"] <= 0.05
    assert res["invisible_hallucination_rate"] <= 0.05


def test_phase3_api_routes():
    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        assert len(cfg["exercises"]) == 9
        assert len(cfg["pose_backends"]) == 3
        assert len(cfg["llm_tiers"]) == 4

        ins = client.get("/api/insights")
        assert ins.status_code == 200 and "score_trend" in ins.json()

        t_off = client.post("/api/llm/test", json={"tier": "offline_rule"})
        assert t_off.status_code == 200 and t_off.json()["ok"] is True
