"""传统健身 App 扩展功能单元测试与 API 集成测试。"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.core.fitness import (  # noqa: E402
    EXERCISE_LIBRARY,
    build_month_calendar,
    compute_body_health,
    compute_streaks,
    estimate_set_fitness_metrics,
)
from app.db.database import Database  # noqa: E402
from app.main import app  # noqa: E402


def test_calorie_volume_and_body_health():
    bw_sq = estimate_set_fitness_metrics("squat", rep_count=12, weight_kg=0, body_weight_kg=65)
    weighted_sq = estimate_set_fitness_metrics("squat", rep_count=12, weight_kg=20, body_weight_kg=65)
    assert bw_sq["calories"] > 0
    assert bw_sq["volume_kg"] == 0.0
    assert weighted_sq["volume_kg"] == 240.0
    assert weighted_sq["calories"] > bw_sq["calories"]

    plank = estimate_set_fitness_metrics(
        "plank", rep_count=1, reps_data=[{"metrics": {"hold_sec": 60.0}}], body_weight_kg=70
    )
    assert plank["duration_sec"] == 60.0
    assert plank["calories"] > 3.0

    health = compute_body_health(weight_kg=68.0, height_cm=175.0, age_group="adult")
    assert health["bmi"] == 22.2
    assert health["bmi_category"] == "正常健康"
    assert health["bmr_est_kcal"] is not None and health["bmr_est_kcal"] > 1200
    assert 1500 <= health["recommended_water_ml"] <= 3500
    assert len(EXERCISE_LIBRARY) == 9


def test_streaks_and_calendar():
    today = date(2026, 12, 16)
    dates = {
        (today - timedelta(days=2)).isoformat(),
        (today - timedelta(days=1)).isoformat(),
        today.isoformat(),
        "2026-12-01",
        "2026-12-02",
    }
    st = compute_streaks(dates, today=today)
    assert st["current_streak"] == 3
    assert st["longest_streak"] == 3
    assert st["active_days_total"] == 5

    cal = build_month_calendar({today.isoformat(): {"sets": 4, "reps": 40, "calories": 32.5}}, year=2026, month=12)
    assert cal["year"] == 2026 and cal["month"] == 12
    assert len(cal["days"]) == 31
    d16 = next(d for d in cal["days"] if d["day"] == 16)
    assert d16["sets"] == 4 and d16["level"] == 3


def test_sqlite_fitness_persistence_prs_badges_and_csv(tmp_path: Path):
    db = Database(tmp_path / "fitness_test.db")
    plans = db.list_plans()
    assert len(plans) >= 5
    assert db.delete_plan(plans[0]["id"]) is False  # 内置计划不可删

    custom = db.create_plan(
        name="自建测试计划",
        tag="测试",
        description="单元测试",
        est_minutes=12,
        target_age_groups=["adult"],
        items=[{"exercise_id": "squat", "sets": 2, "target_reps": 10, "rest_sec": 30, "weight_kg": 10}],
    )
    assert custom["id"].startswith("plan_")
    assert db.delete_plan(custom["id"]) is True

    # 身体指标 & BMI 自动继承身高
    m1 = db.add_body_metric(profile_id="default", weight_kg=70.0, height_cm=175.0, body_fat_pct=18.5)
    assert m1["bmi"] == 22.9
    m2 = db.add_body_metric(profile_id="default", weight_kg=69.0)
    assert m2["height_cm"] == 175.0 and m2["bmi"] == 22.5

    # 目标与饮水打卡
    g = db.save_fitness_goals(profile_id="default", daily_sets=5, daily_calories=200, daily_water_ml=2200)
    assert g["daily_sets"] == 5
    w1 = db.add_water("default", 250)
    w2 = db.add_water("default", 500)
    assert w1["water_ml"] == 250 and w2["water_ml"] == 750

    # 两组报告：第 2 组刷新评分、次数、负重与容量 PR
    base_rep = {
        "exercise": "squat", "exercise_name": "深蹲", "set_index": 1,
        "age_group": "adult", "mode": "standard", "view": "side",
        "source": "rule", "grid_file": "", "reps": [{"duration_sec": 3.0}] * 8,
        "set_summary": {"units": 8, "reps": 8, "avg_local_score": 82.0},
        "diagnosis": {"score": 82, "summary": "不错"},
    }
    r1 = db.save_set_report(base_rep, profile_id="default", weight_kg=10.0)
    assert r1["fitness"]["calories"] > 0 and r1["fitness"]["volume_kg"] == 80.0
    assert r1["fitness"]["new_prs"] == []

    better_rep = dict(base_rep, set_index=2, reps=[{"duration_sec": 3.0}] * 12,
                      set_summary={"units": 12, "reps": 12, "avg_local_score": 96.0},
                      diagnosis={"score": 96, "summary": "教科书级别"})
    r2 = db.save_set_report(better_rep, profile_id="default", weight_kg=15.0)
    assert len(r2["fitness"]["new_prs"]) >= 3  # 最高评分 / 单组最多次数 / 最大负重 / 最大容量

    db.record_plan_completion(
        plan_id="plan_fullbody_burn", plan_name="全身高效燃脂循环", profile_id="default",
        completed_sets=4, total_reps=40, total_calories=45.0, duration_sec=600, avg_score=90.0,
    )

    dash = db.get_fitness_dashboard(profile_id="default")
    assert dash["today"]["sets"] == 2
    assert dash["today"]["water_ml"] == 750
    assert dash["body"]["health"]["bmi"] == 22.5
    assert len(dash["prs"]) == 1 and dash["prs"][0]["max_weight_kg"] == 15.0
    unlocked_ids = {b["id"] for b in dash["badges"] if b["unlocked"]}
    assert {"first_set", "perfect_form", "plan_master"}.issubset(unlocked_ids)

    csv_text = db.export_reports_csv()
    assert csv_text.startswith("\ufeffID,时间,动作")
    assert "深蹲" in csv_text


def test_fitness_api_endpoints():
    with TestClient(app) as client:
        lib = client.get("/api/fitness/library")
        assert lib.status_code == 200
        lib_data = lib.json()
        assert len(lib_data["exercises"]) == 9
        assert len(lib_data["warmup"]) >= 4 and len(lib_data["cooldown"]) >= 4

        plans = client.get("/api/plans")
        assert plans.status_code == 200 and len(plans.json()) >= 5

        created = client.post("/api/plans", json={
            "name": "API 测试计划",
            "tag": "测试",
            "est_minutes": 10,
            "target_age_groups": ["adult"],
            "items": [{"exercise_id": "squat", "sets": 2, "target_reps": 10, "rest_sec": 30, "weight_kg": 0}],
        })
        assert created.status_code == 200
        pid = created.json()["id"]
        assert client.delete(f"/api/plans/{pid}").status_code == 200

        dash = client.get("/api/fitness/dashboard")
        assert dash.status_code == 200 and len(dash.json()["badges"]) == 10

        bm = client.post("/api/body-metrics", json={"profile_id": "default", "weight_kg": 66.5, "height_cm": 172})
        assert bm.status_code == 200
        mid = bm.json()["id"]
        assert client.delete(f"/api/body-metrics/{mid}").status_code == 200

        csv_res = client.get("/api/reports/export/csv")
        assert csv_res.status_code == 200
        assert "text/csv" in csv_res.headers["content-type"]

        js_res = client.get("/fitness.js")
        assert js_res.status_code == 200 and "startGuidedPlan" in js_res.text
