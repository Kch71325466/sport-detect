"""SQLite 持久化层：用户档案、训练场次、单组诊断与拼图记录的 CRUD。"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from ..config import db_path
from ..core.fitness import (
    BUILTIN_PLANS,
    build_month_calendar,
    compute_badges,
    compute_body_health,
    compute_personal_records,
    compute_streaks,
    estimate_set_fitness_metrics,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    age_group TEXT NOT NULL,
    mode TEXT NOT NULL,
    protect_joints TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_sessions (
    id TEXT PRIMARY KEY,
    profile_id TEXT,
    exercise_id TEXT NOT NULL,
    exercise_name TEXT NOT NULL,
    source_desc TEXT NOT NULL,
    age_group TEXT NOT NULL,
    mode TEXT NOT NULL,
    protect_joints TEXT NOT NULL DEFAULT '[]',
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS set_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT REFERENCES training_sessions(id) ON DELETE CASCADE,
    profile_id TEXT,
    set_index INTEGER NOT NULL,
    exercise_id TEXT NOT NULL,
    exercise_name TEXT NOT NULL,
    age_group TEXT NOT NULL,
    mode TEXT NOT NULL,
    protect_joints TEXT NOT NULL DEFAULT '[]',
    view TEXT NOT NULL,
    rep_count INTEGER NOT NULL,
    avg_local_score REAL,
    final_score INTEGER NOT NULL,
    source TEXT NOT NULL,
    model TEXT,
    latency_ms INTEGER,
    grid_file TEXT NOT NULL,
    grid_files TEXT NOT NULL DEFAULT '[]',
    weight_kg REAL NOT NULL DEFAULT 0,
    volume_kg REAL NOT NULL DEFAULT 0,
    calories REAL NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0,
    plan_id TEXT,
    report_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workout_plans (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tag TEXT NOT NULL DEFAULT '自定义',
    description TEXT NOT NULL DEFAULT '',
    est_minutes INTEGER NOT NULL DEFAULT 15,
    target_age_groups TEXT NOT NULL DEFAULT '[]',
    items_json TEXT NOT NULL DEFAULT '[]',
    is_builtin INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plan_completions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id TEXT NOT NULL,
    plan_name TEXT NOT NULL,
    profile_id TEXT,
    completed_sets INTEGER NOT NULL DEFAULT 0,
    total_reps INTEGER NOT NULL DEFAULT 0,
    total_calories REAL NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0,
    avg_score REAL,
    completed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS body_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id TEXT NOT NULL DEFAULT 'default',
    recorded_date TEXT NOT NULL,
    weight_kg REAL,
    height_cm REAL,
    body_fat_pct REAL,
    waist_cm REAL,
    chest_cm REAL,
    resting_hr INTEGER,
    bmi REAL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_checkins (
    profile_id TEXT NOT NULL DEFAULT 'default',
    check_date TEXT NOT NULL,
    water_ml INTEGER NOT NULL DEFAULT 0,
    mood TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (profile_id, check_date)
);

CREATE TABLE IF NOT EXISTS fitness_goals (
    profile_id TEXT PRIMARY KEY,
    daily_sets INTEGER NOT NULL DEFAULT 4,
    daily_calories REAL NOT NULL DEFAULT 150,
    daily_water_ml INTEGER NOT NULL DEFAULT 2000,
    weekly_days INTEGER NOT NULL DEFAULT 4,
    target_weight_kg REAL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_set_records_created ON set_records(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_set_records_exercise ON set_records(exercise_id);
CREATE INDEX IF NOT EXISTS idx_set_records_session ON set_records(session_id);
CREATE INDEX IF NOT EXISTS idx_body_metrics_profile_date ON body_metrics(profile_id, recorded_date DESC, id DESC);
"""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Database:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)
            # 兼容旧库增量迁移 set_records 新增列
            existing_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(set_records)").fetchall()
            }
            migrations = [
                ("weight_kg", "REAL NOT NULL DEFAULT 0"),
                ("volume_kg", "REAL NOT NULL DEFAULT 0"),
                ("calories", "REAL NOT NULL DEFAULT 0"),
                ("duration_sec", "REAL NOT NULL DEFAULT 0"),
                ("plan_id", "TEXT"),
            ]
            for col, ddl in migrations:
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE set_records ADD COLUMN {col} {ddl}")

            now = _now_iso()
            cnt = conn.execute("SELECT COUNT(*) FROM user_profiles").fetchone()[0]
            if cnt == 0:
                conn.execute(
                    "INSERT INTO user_profiles (id, name, age_group, mode, protect_joints, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("default", "默认训练者", "adult", "standard", "[]", now, now),
                )
            # 初始化 5 套内置分龄/分目标课程计划（不覆盖用户已有修改）
            for plan in BUILTIN_PLANS:
                exists = conn.execute("SELECT 1 FROM workout_plans WHERE id = ?", (plan["id"],)).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT INTO workout_plans (
                            id, name, tag, description, est_minutes, target_age_groups,
                            items_json, is_builtin, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            plan["id"],
                            plan["name"],
                            plan["tag"],
                            plan["description"],
                            int(plan["est_minutes"]),
                            json.dumps(plan["target_age_groups"], ensure_ascii=False),
                            json.dumps(plan["items"], ensure_ascii=False),
                            now,
                            now,
                        ),
                    )

    # ---------------------------------------------------------------- Profiles
    @staticmethod
    def _row_to_profile(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "name": r["name"],
            "age_group": r["age_group"],
            "mode": r["mode"],
            "protect_joints": json.loads(r["protect_joints"] or "[]"),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM user_profiles ORDER BY created_at ASC").fetchall()
            return [self._row_to_profile(r) for r in rows]

    def get_profile(self, profile_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM user_profiles WHERE id = ?", (profile_id,)).fetchone()
            return self._row_to_profile(r) if r else None

    def create_profile(
        self, name: str, age_group: str, mode: str, protect_joints: list[str]
    ) -> dict[str, Any]:
        pid = f"p_{uuid.uuid4().hex[:8]}"
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO user_profiles (id, name, age_group, mode, protect_joints, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (pid, name.strip() or "未命名档案", age_group, mode,
                 json.dumps(protect_joints, ensure_ascii=False), now, now),
            )
        return self.get_profile(pid)  # type: ignore[return-value]

    def update_profile(
        self, profile_id: str, name: str, age_group: str, mode: str, protect_joints: list[str]
    ) -> dict[str, Any] | None:
        now = _now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE user_profiles SET name=?, age_group=?, mode=?, protect_joints=?, updated_at=? WHERE id=?",
                (name.strip() or "未命名档案", age_group, mode,
                 json.dumps(protect_joints, ensure_ascii=False), now, profile_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_profile(profile_id)

    def delete_profile(self, profile_id: str) -> bool:
        if profile_id == "default":
            return False
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM user_profiles WHERE id = ?", (profile_id,))
            return cur.rowcount > 0

    # ---------------------------------------------------------------- Sessions
    def create_session(
        self,
        profile_id: str | None,
        exercise_id: str,
        exercise_name: str,
        source_desc: str,
        age_group: str,
        mode: str,
        protect_joints: list[str],
    ) -> str:
        sid = f"s_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO training_sessions "
                "(id, profile_id, exercise_id, exercise_name, source_desc, age_group, mode, protect_joints, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, profile_id, exercise_id, exercise_name, source_desc, age_group, mode,
                 json.dumps(protect_joints, ensure_ascii=False), _now_iso()),
            )
        return sid

    def finish_session(self, session_id: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE training_sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
                (_now_iso(), session_id),
            )

    def list_sessions(self, limit: int = 30, offset: int = 0, exercise_id: str | None = None) -> list[dict[str, Any]]:
        where = "WHERE s.exercise_id = ?" if exercise_id else ""
        params: list[Any] = [exercise_id] if exercise_id else []
        params.extend([limit, offset])
        sql = f"""
            SELECT s.*, COUNT(r.id) AS set_count, ROUND(AVG(r.final_score), 1) AS avg_score
            FROM training_sessions s
            LEFT JOIN set_records r ON r.session_id = s.id
            {where}
            GROUP BY s.id
            ORDER BY s.started_at DESC
            LIMIT ? OFFSET ?
        """
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [
                {
                    "id": r["id"],
                    "profile_id": r["profile_id"],
                    "exercise_id": r["exercise_id"],
                    "exercise_name": r["exercise_name"],
                    "source_desc": r["source_desc"],
                    "age_group": r["age_group"],
                    "mode": r["mode"],
                    "protect_joints": json.loads(r["protect_joints"] or "[]"),
                    "started_at": r["started_at"],
                    "ended_at": r["ended_at"],
                    "set_count": r["set_count"],
                    "avg_score": r["avg_score"],
                }
                for r in rows
            ]

    def delete_session(self, session_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM training_sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    # ---------------------------------------------------------------- Set Reports
    def save_set_report(
        self,
        report: dict[str, Any],
        session_id: str | None = None,
        profile_id: str | None = None,
        weight_kg: float | None = None,
        plan_id: str | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        diag = report.get("diagnosis") or {}
        summary = report.get("set_summary") or {}
        rep_count = int(summary.get("units") or len(report.get("reps") or []))
        avg_local = summary.get("avg_local_score")
        final_score = int(diag.get("score") or 0)
        grid_files = report.get("grid_files") or ([report["grid_file"]] if report.get("grid_file") else [])
        protect_joints = report.get("protect_joints") or []

        eff_profile = profile_id or "default"
        latest_body = self.latest_body_metric(eff_profile)
        body_weight = float(latest_body["weight_kg"]) if (latest_body and latest_body.get("weight_kg")) else 65.0
        w_val = float(weight_kg if weight_kg is not None else (report.get("weight_kg") or 0.0))
        p_id = plan_id if plan_id is not None else report.get("plan_id")

        fit = estimate_set_fitness_metrics(
            report["exercise"],
            rep_count,
            reps_data=report.get("reps") or [],
            weight_kg=w_val,
            body_weight_kg=body_weight,
        )

        # 检测是否刷新个人最佳纪录（PR）
        new_prs: list[str] = []
        with self._conn() as conn:
            prev = conn.execute(
                """
                SELECT COUNT(*) AS cnt, MAX(final_score) AS best_score,
                       MAX(rep_count) AS max_reps, MAX(duration_sec) AS max_dur,
                       MAX(weight_kg) AS max_w, MAX(volume_kg) AS max_vol
                FROM set_records WHERE exercise_id = ?
                """,
                (report["exercise"],),
            ).fetchone()
            if prev and int(prev["cnt"] or 0) > 0:
                if final_score > int(prev["best_score"] or 0):
                    new_prs.append(f"历史最高评分 {final_score}分")
                if report["exercise"] == "plank":
                    if fit["duration_sec"] > float(prev["max_dur"] or 0.0) + 0.5:
                        new_prs.append(f"最长支撑 {fit['duration_sec']}秒")
                else:
                    if rep_count > int(prev["max_reps"] or 0):
                        new_prs.append(f"单组最多次数 {rep_count}次")
                if fit["weight_kg"] > 0 and fit["weight_kg"] > float(prev["max_w"] or 0.0):
                    new_prs.append(f"最大负重 {fit['weight_kg']}kg")
                if fit["volume_kg"] > 0 and fit["volume_kg"] > float(prev["max_vol"] or 0.0):
                    new_prs.append(f"单组最大容量 {fit['volume_kg']}kg")

            enriched = dict(report)
            enriched["fitness"] = {**fit, "plan_id": p_id, "new_prs": new_prs}

            cur = conn.execute(
                """
                INSERT INTO set_records (
                    session_id, profile_id, set_index, exercise_id, exercise_name,
                    age_group, mode, protect_joints, view, rep_count, avg_local_score,
                    final_score, source, model, latency_ms, grid_file, grid_files,
                    weight_kg, volume_kg, calories, duration_sec, plan_id, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    profile_id,
                    int(report.get("set_index", 1)),
                    report["exercise"],
                    report.get("exercise_name", report["exercise"]),
                    report.get("age_group", "adult"),
                    report.get("mode", "standard"),
                    json.dumps(protect_joints, ensure_ascii=False),
                    report.get("view", "side"),
                    rep_count,
                    avg_local,
                    final_score,
                    report.get("source", "rule"),
                    report.get("model"),
                    report.get("latency_ms"),
                    report.get("grid_file") or "",
                    json.dumps(grid_files, ensure_ascii=False),
                    fit["weight_kg"],
                    fit["volume_kg"],
                    fit["calories"],
                    fit["duration_sec"],
                    p_id,
                    json.dumps(enriched, ensure_ascii=False),
                    now,
                ),
            )
            rid = cur.lastrowid

        enriched["id"] = rid
        enriched["session_id"] = session_id
        enriched["profile_id"] = profile_id
        enriched["created_at"] = now
        return enriched

    @staticmethod
    def _row_to_report(r: sqlite3.Row) -> dict[str, Any]:
        rep = json.loads(r["report_json"])
        rep["id"] = r["id"]
        rep["session_id"] = r["session_id"]
        rep["profile_id"] = r["profile_id"]
        rep["created_at"] = r["created_at"]
        if "fitness" not in rep:
            rep["fitness"] = {
                "weight_kg": float(r["weight_kg"] or 0.0),
                "volume_kg": float(r["volume_kg"] or 0.0),
                "calories": float(r["calories"] or 0.0),
                "duration_sec": float(r["duration_sec"] or 0.0),
                "plan_id": r["plan_id"],
                "new_prs": [],
            }
        return rep

    def list_reports(
        self,
        limit: int = 30,
        offset: int = 0,
        exercise_id: str | None = None,
        age_group: str | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if exercise_id:
            clauses.append("exercise_id = ?")
            params.append(exercise_id)
        if age_group:
            clauses.append("age_group = ?")
            params.append(age_group)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.extend([limit, offset])
        sql = f"SELECT * FROM set_records {where} ORDER BY id DESC LIMIT ? OFFSET ?"
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_report(r) for r in rows]

    def get_report(self, report_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM set_records WHERE id = ?", (report_id,)).fetchone()
            return self._row_to_report(r) if r else None

    def delete_report(self, report_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM set_records WHERE id = ?", (report_id,))
            return cur.rowcount > 0

    def clear_history(self) -> dict[str, int]:
        with self._conn() as conn:
            r_cnt = conn.execute("DELETE FROM set_records").rowcount
            s_cnt = conn.execute("DELETE FROM training_sessions").rowcount
            p_cnt = conn.execute("DELETE FROM plan_completions").rowcount
            return {"deleted_reports": r_cnt, "deleted_sessions": s_cnt, "deleted_plan_logs": p_cnt}

    # ---------------------------------------------------------------- 个人训练洞察看板
    def get_insights(
        self,
        exercise_id: str | None = None,
        profile_id: str | None = None,
        limit: int = 80,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if exercise_id:
            clauses.append("exercise_id = ?")
            params.append(exercise_id)
        if profile_id:
            clauses.append("profile_id = ?")
            params.append(profile_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        sql = f"SELECT * FROM set_records {where} ORDER BY id DESC LIMIT ?"
        with self._conn() as conn:
            rows = list(reversed(conn.execute(sql, params).fetchall()))

        rom_key_map = {
            "squat": ("min_knee_angle_deg", "最低膝角 (°)", "lower_better"),
            "plank": ("hold_sec", "支撑时长 (s)", "higher_better"),
            "pushup": ("min_elbow_angle_deg", "最低肘角 (°)", "lower_better"),
            "bicep_curl": ("min_elbow_angle_deg", "顶峰弯举肘角 (°)", "lower_better"),
            "lunge": ("min_front_knee_angle_deg", "前腿最低膝角 (°)", "lower_better"),
            "lateral_raise": ("max_arm_abduction_deg", "最大外展角 (°)", "higher_better"),
            "overhead_press": ("max_elbow_angle_deg", "顶峰推举肘角 (°)", "higher_better"),
            "rdl": ("min_hip_angle_deg", "最低折髋角 (°)", "lower_better"),
            "pullup": ("min_elbow_angle_deg", "顶峰拉起肘角 (°)", "lower_better"),
        }

        score_trend: list[dict[str, Any]] = []
        rom_series: dict[str, dict[str, Any]] = {}
        issue_counts: dict[str, int] = {}
        total_reps = 0
        scores: list[int] = []

        for r in rows:
            rep = json.loads(r["report_json"])
            ex = r["exercise_id"]
            sc = int(r["final_score"])
            scores.append(sc)
            total_reps += int(r["rep_count"])
            score_trend.append({
                "id": r["id"],
                "date": r["created_at"],
                "exercise": ex,
                "exercise_name": r["exercise_name"],
                "score": sc,
            })

            # 高频问题统计
            freq = (rep.get("set_summary") or {}).get("issue_frequency") or {}
            if freq:
                for k, v in freq.items():
                    issue_counts[k] = issue_counts.get(k, 0) + int(v)
            else:
                for it in (rep.get("diagnosis") or {}).get("top_issues") or []:
                    name = it.get("issue")
                    if name:
                        issue_counts[name] = issue_counts.get(name, 0) + 1

            # 关节活动度 / 时长曲线
            if ex in rom_key_map:
                m_key, m_label, direction = rom_key_map[ex]
                vals = [
                    x["metrics"].get(m_key)
                    for x in (rep.get("reps") or [])
                    if isinstance(x.get("metrics"), dict) and x["metrics"].get(m_key) is not None
                ]
                if vals:
                    val = round(sum(vals) / len(vals), 1)
                    bucket = rom_series.setdefault(ex, {
                        "exercise": ex,
                        "exercise_name": r["exercise_name"],
                        "metric_label": m_label,
                        "direction": direction,
                        "points": [],
                    })
                    bucket["points"].append({"id": r["id"], "date": r["created_at"], "value": val})

        top_issues = [
            {"issue": k, "count": v}
            for k, v in sorted(issue_counts.items(), key=lambda x: -x[1])[:3]
        ]
        avg_score = round(sum(scores) / len(scores), 1) if scores else None
        score_delta = None
        if len(scores) >= 4:
            mid = len(scores) // 2
            score_delta = round(sum(scores[mid:]) / len(scores[mid:]) - sum(scores[:mid]) / mid, 1)

        return {
            "total_sets": len(rows),
            "total_reps": total_reps,
            "avg_score": avg_score,
            "score_delta": score_delta,
            "score_trend": score_trend,
            "rom_trends": list(rom_series.values()),
            "top_issues": top_issues,
        }

    # ---------------------------------------------------------------- 训练计划与完赛记录
    @staticmethod
    def _row_to_plan(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "name": r["name"],
            "tag": r["tag"],
            "description": r["description"],
            "est_minutes": int(r["est_minutes"]),
            "target_age_groups": json.loads(r["target_age_groups"] or "[]"),
            "items": json.loads(r["items_json"] or "[]"),
            "is_builtin": bool(r["is_builtin"]),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def list_plans(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM workout_plans ORDER BY is_builtin DESC, updated_at DESC"
            ).fetchall()
            return [self._row_to_plan(r) for r in rows]

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM workout_plans WHERE id = ?", (plan_id,)).fetchone()
            return self._row_to_plan(r) if r else None

    def create_plan(
        self,
        name: str,
        tag: str,
        description: str,
        est_minutes: int,
        target_age_groups: list[str],
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        pid = f"plan_{uuid.uuid4().hex[:8]}"
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO workout_plans (
                    id, name, tag, description, est_minutes, target_age_groups,
                    items_json, is_builtin, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    pid,
                    name.strip() or "自定义训练计划",
                    tag.strip() or "自定义",
                    description.strip(),
                    max(1, int(est_minutes or 15)),
                    json.dumps(target_age_groups or ["adult"], ensure_ascii=False),
                    json.dumps(items, ensure_ascii=False),
                    now,
                    now,
                ),
            )
        return self.get_plan(pid)  # type: ignore[return-value]

    def delete_plan(self, plan_id: str) -> bool:
        with self._conn() as conn:
            r = conn.execute("SELECT is_builtin FROM workout_plans WHERE id = ?", (plan_id,)).fetchone()
            if not r or r["is_builtin"]:
                return False
            cur = conn.execute("DELETE FROM workout_plans WHERE id = ?", (plan_id,))
            return cur.rowcount > 0

    def record_plan_completion(
        self,
        plan_id: str,
        plan_name: str,
        profile_id: str | None,
        completed_sets: int,
        total_reps: int,
        total_calories: float,
        duration_sec: float,
        avg_score: float | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO plan_completions (
                    plan_id, plan_name, profile_id, completed_sets, total_reps,
                    total_calories, duration_sec, avg_score, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan_id,
                    plan_name,
                    profile_id or "default",
                    int(completed_sets),
                    int(total_reps),
                    round(float(total_calories), 1),
                    round(float(duration_sec), 1),
                    round(float(avg_score), 1) if avg_score is not None else None,
                    now,
                ),
            )
            cid = cur.lastrowid
        return {
            "id": cid,
            "plan_id": plan_id,
            "plan_name": plan_name,
            "profile_id": profile_id or "default",
            "completed_sets": int(completed_sets),
            "total_reps": int(total_reps),
            "total_calories": round(float(total_calories), 1),
            "duration_sec": round(float(duration_sec), 1),
            "avg_score": round(float(avg_score), 1) if avg_score is not None else None,
            "completed_at": now,
        }

    def list_plan_completions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM plan_completions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------------------------------------------------------- 身体数据记录
    def add_body_metric(
        self,
        profile_id: str = "default",
        recorded_date: str | None = None,
        weight_kg: float | None = None,
        height_cm: float | None = None,
        body_fat_pct: float | None = None,
        waist_cm: float | None = None,
        chest_cm: float | None = None,
        resting_hr: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        pid = profile_id or "default"
        rec_date = (recorded_date or date.today().isoformat())[:10]
        # 若未填身高但历史记录有身高，自动沿用以计算 BMI
        if height_cm is None:
            latest = self.latest_body_metric(pid)
            if latest and latest.get("height_cm"):
                height_cm = float(latest["height_cm"])
        health = compute_body_health(weight_kg, height_cm)
        now = _now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO body_metrics (
                    profile_id, recorded_date, weight_kg, height_cm, body_fat_pct,
                    waist_cm, chest_cm, resting_hr, bmi, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    rec_date,
                    round(float(weight_kg), 1) if weight_kg is not None else None,
                    round(float(height_cm), 1) if height_cm is not None else None,
                    round(float(body_fat_pct), 1) if body_fat_pct is not None else None,
                    round(float(waist_cm), 1) if waist_cm is not None else None,
                    round(float(chest_cm), 1) if chest_cm is not None else None,
                    int(resting_hr) if resting_hr is not None else None,
                    health["bmi"],
                    note.strip(),
                    now,
                ),
            )
            mid = cur.lastrowid
            row = conn.execute("SELECT * FROM body_metrics WHERE id = ?", (mid,)).fetchone()
            return dict(row)

    def latest_body_metric(self, profile_id: str = "default") -> dict[str, Any] | None:
        pid = profile_id or "default"
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM body_metrics WHERE profile_id = ? ORDER BY recorded_date DESC, id DESC LIMIT 1",
                (pid,),
            ).fetchone()
            return dict(row) if row else None

    def list_body_metrics(self, profile_id: str = "default", limit: int = 60) -> list[dict[str, Any]]:
        pid = profile_id or "default"
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM body_metrics WHERE profile_id = ? ORDER BY recorded_date DESC, id DESC LIMIT ?",
                (pid, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_body_metric(self, metric_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM body_metrics WHERE id = ?", (metric_id,))
            return cur.rowcount > 0

    # ---------------------------------------------------------------- 每日目标 & 饮水打卡
    def get_fitness_goals(self, profile_id: str = "default") -> dict[str, Any]:
        pid = profile_id or "default"
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM fitness_goals WHERE profile_id = ?", (pid,)).fetchone()
            if r:
                return dict(r)
        return {
            "profile_id": pid,
            "daily_sets": 4,
            "daily_calories": 150.0,
            "daily_water_ml": 2000,
            "weekly_days": 4,
            "target_weight_kg": None,
            "updated_at": _now_iso(),
        }

    def save_fitness_goals(
        self,
        profile_id: str = "default",
        daily_sets: int = 4,
        daily_calories: float = 150.0,
        daily_water_ml: int = 2000,
        weekly_days: int = 4,
        target_weight_kg: float | None = None,
    ) -> dict[str, Any]:
        pid = profile_id or "default"
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO fitness_goals (
                    profile_id, daily_sets, daily_calories, daily_water_ml,
                    weekly_days, target_weight_kg, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    daily_sets=excluded.daily_sets,
                    daily_calories=excluded.daily_calories,
                    daily_water_ml=excluded.daily_water_ml,
                    weekly_days=excluded.weekly_days,
                    target_weight_kg=excluded.target_weight_kg,
                    updated_at=excluded.updated_at
                """,
                (
                    pid,
                    max(1, int(daily_sets)),
                    max(20.0, float(daily_calories)),
                    max(500, int(daily_water_ml)),
                    max(1, min(7, int(weekly_days))),
                    round(float(target_weight_kg), 1) if target_weight_kg is not None else None,
                    now,
                ),
            )
        return self.get_fitness_goals(pid)

    def get_daily_checkin(self, profile_id: str = "default", check_date: str | None = None) -> dict[str, Any]:
        pid = profile_id or "default"
        d = (check_date or date.today().isoformat())[:10]
        with self._conn() as conn:
            r = conn.execute(
                "SELECT * FROM daily_checkins WHERE profile_id = ? AND check_date = ?",
                (pid, d),
            ).fetchone()
            if r:
                return dict(r)
        return {"profile_id": pid, "check_date": d, "water_ml": 0, "mood": "", "note": "", "updated_at": ""}

    def add_water(self, profile_id: str = "default", delta_ml: int = 250, check_date: str | None = None) -> dict[str, Any]:
        pid = profile_id or "default"
        d = (check_date or date.today().isoformat())[:10]
        cur = self.get_daily_checkin(pid, d)
        new_water = max(0, int(cur["water_ml"]) + int(delta_ml))
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO daily_checkins (profile_id, check_date, water_ml, mood, note, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id, check_date) DO UPDATE SET
                    water_ml=excluded.water_ml,
                    updated_at=excluded.updated_at
                """,
                (pid, d, new_water, cur.get("mood", ""), cur.get("note", ""), now),
            )
        return self.get_daily_checkin(pid, d)

    def save_daily_checkin(
        self,
        profile_id: str = "default",
        check_date: str | None = None,
        water_ml: int | None = None,
        mood: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        pid = profile_id or "default"
        d = (check_date or date.today().isoformat())[:10]
        cur = self.get_daily_checkin(pid, d)
        w = max(0, int(water_ml)) if water_ml is not None else int(cur["water_ml"])
        m = mood if mood is not None else cur.get("mood", "")
        n = note if note is not None else cur.get("note", "")
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO daily_checkins (profile_id, check_date, water_ml, mood, note, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id, check_date) DO UPDATE SET
                    water_ml=excluded.water_ml,
                    mood=excluded.mood,
                    note=excluded.note,
                    updated_at=excluded.updated_at
                """,
                (pid, d, w, m, n, now),
            )
        return self.get_daily_checkin(pid, d)

    # ---------------------------------------------------------------- 健身总览仪表盘 & CSV 导出
    def get_fitness_dashboard(
        self,
        profile_id: str | None = None,
        year: int | None = None,
        month: int | None = None,
    ) -> dict[str, Any]:
        eff_pid = profile_id or "default"
        prof = self.get_profile(eff_pid)
        age_group = prof["age_group"] if prof else "adult"
        goals = self.get_fitness_goals(eff_pid)
        today_str = date.today().isoformat()
        today_chk = self.get_daily_checkin(eff_pid, today_str)
        latest_body = self.latest_body_metric(eff_pid)
        body_history = list(reversed(self.list_body_metrics(eff_pid, limit=30)))
        health = compute_body_health(
            latest_body.get("weight_kg") if latest_body else None,
            latest_body.get("height_cm") if latest_body else None,
            age_group=age_group,
        )

        with self._conn() as conn:
            if profile_id:
                set_rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM set_records WHERE profile_id = ? OR profile_id IS NULL ORDER BY created_at ASC, id ASC",
                        (profile_id,),
                    ).fetchall()
                ]
                plan_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM plan_completions WHERE profile_id = ? OR profile_id IS NULL",
                        (profile_id,),
                    ).fetchone()[0]
                )
            else:
                set_rows = [
                    dict(r)
                    for r in conn.execute("SELECT * FROM set_records ORDER BY created_at ASC, id ASC").fetchall()
                ]
                plan_cnt = int(conn.execute("SELECT COUNT(*) FROM plan_completions").fetchone()[0])
            water_days = int(
                conn.execute(
                    "SELECT COUNT(*) FROM daily_checkins WHERE profile_id = ? AND water_ml >= ?",
                    (eff_pid, int(goals["daily_water_ml"])),
                ).fetchone()[0]
            )

        # 按天聚合训练量
        daily_stats: dict[str, dict[str, Any]] = {}
        for r in set_rows:
            d = (r.get("created_at") or "")[:10]
            if len(d) != 10:
                continue
            b = daily_stats.setdefault(d, {"sets": 0, "reps": 0, "calories": 0.0, "duration_sec": 0.0})
            b["sets"] += 1
            b["reps"] += int(r.get("rep_count", 0))
            b["calories"] = round(b["calories"] + float(r.get("calories", 0.0)), 1)
            b["duration_sec"] = round(b["duration_sec"] + float(r.get("duration_sec", 0.0)), 1)

        today_agg = daily_stats.get(today_str, {"sets": 0, "reps": 0, "calories": 0.0, "duration_sec": 0.0})
        streaks = compute_streaks(set(daily_stats.keys()))
        calendar = build_month_calendar(daily_stats, year=year, month=month)
        prs = compute_personal_records(set_rows)
        badges = compute_badges(set_rows, streaks, plan_cnt, water_days)
        total_calories = round(sum(float(r.get("calories", 0.0)) for r in set_rows), 1)
        total_duration_min = round(sum(float(r.get("duration_sec", 0.0)) for r in set_rows) / 60.0, 1)
        total_volume_kg = round(sum(float(r.get("volume_kg", 0.0)) for r in set_rows), 1)

        return {
            "profile_id": eff_pid,
            "today": {
                "date": today_str,
                **today_agg,
                "water_ml": int(today_chk["water_ml"]),
                "mood": today_chk.get("mood", ""),
                "note": today_chk.get("note", ""),
            },
            "goals": goals,
            "totals": {
                "sets": len(set_rows),
                "reps": sum(int(r.get("rep_count", 0)) for r in set_rows),
                "calories": total_calories,
                "duration_min": total_duration_min,
                "volume_kg": total_volume_kg,
                "plans_completed": plan_cnt,
            },
            "streaks": streaks,
            "calendar": calendar,
            "prs": prs,
            "badges": badges,
            "body": {
                "latest": latest_body,
                "health": health,
                "history": body_history,
            },
            "recent_plans": self.list_plan_completions(limit=10),
        }

    def export_reports_csv(self, exercise_id: str | None = None) -> str:
        where = "WHERE exercise_id = ?" if exercise_id else ""
        params = [exercise_id] if exercise_id else []
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM set_records {where} ORDER BY created_at DESC, id DESC",
                params,
            ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "ID", "时间", "动作", "动作ID", "年龄段", "模式", "视角",
            "次数/组", "负重(kg)", "训练容量(kg)", "估算消耗(kcal)", "有效时长(s)",
            "综合评分", "诊断来源", "模型", "计划ID",
        ])
        for r in rows:
            writer.writerow([
                r["id"], r["created_at"], r["exercise_name"], r["exercise_id"],
                r["age_group"], r["mode"], r["view"], r["rep_count"],
                r["weight_kg"], r["volume_kg"], r["calories"], r["duration_sec"],
                r["final_score"], r["source"], r["model"] or "", r["plan_id"] or "",
            ])
        return "\ufeff" + buf.getvalue()


_DB: Database | None = None


def get_db() -> Database:
    global _DB
    if _DB is None:
        _DB = Database()
    return _DB
