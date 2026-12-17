"""自动化离线回归评测脚本：
输出三项核心验收指标：
1. 动作计数准确率 (target >= 95%)
2. 核心错误检出率 Recall (target >= 85%) & Precision
3. 不可见维度幻觉率 / 错误误报率 (target <= 5%)

用法：
  .venv\\Scripts\\python.exe backend/eval/run_eval.py
  .venv\\Scripts\\python.exe backend/eval/run_eval.py --backend yolo_pose
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parent
ROOT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import exercise_config, settings  # noqa: E402
from app.core.camera import VideoFileSource  # noqa: E402
from app.core.exercises import ISSUE_TEXTS, create_analyzer  # noqa: E402
from app.core.framing import FramingChecker  # noqa: E402
from app.core.pose_estimator import create_estimator  # noqa: E402
from app.core.profile import resolve_effective_profile  # noqa: E402
from app.llm.rule_based import rule_based_diagnosis  # noqa: E402
from scenarios import build_benchmark_cases  # noqa: E402


def eval_synthetic_suite() -> dict[str, Any]:
    cases = build_benchmark_cases()
    blank = np.zeros((320, 320, 3), dtype=np.uint8)

    count_ok = 0
    tp = fp = fn = tn = 0
    invisible_total = 0
    invisible_hallucinations = 0
    details: list[dict[str, Any]] = []

    for c in cases:
        ex_cfg = exercise_config(c.exercise)
        prof = resolve_effective_profile(c.age_group, mode=c.mode, protect_joints=c.protect_joints)
        az = create_analyzer(ex_cfg, prof)
        for t, pose in c.frames:
            az.update(pose, blank, t)
        az.force_finish()

        pred_cnt = len(az.reps)
        cnt_match = pred_cnt == c.expected_reps
        if cnt_match:
            count_ok += 1

        pred_issues: set[str] = set()
        for r in az.reps:
            pred_issues.update(r.issues)

        # 检查诊断结构中的“不可见维度幻觉率”
        rep_sum = (
            az.reps[0].summary()
            if az.reps
            else {"index": 0, "duration_sec": 0, "counted": False, "score": 100, "issues": [], "metrics": {}}
        )
        diag = rule_based_diagnosis(ex_cfg, prof, c.view, rep_sum, {"units": pred_cnt})
        chk_by_id = {it.id: it.status for it in diag.checklist}

        # 从诊断核对表和有效错误统计中滤掉视角不可见的误报
        from app.llm.rule_based import RUBRIC_MAPS
        rmap = RUBRIC_MAPS.get(c.exercise, {})
        invisible_issue_ids = {
            rmap[rid][0]
            for rid, st in chk_by_id.items()
            if st == "not_visible" and rid in rmap
        }
        visible_pred_issues = pred_issues - invisible_issue_ids

        for rid in c.expected_not_visible:
            invisible_total += 1
            if chk_by_id.get(rid) != "not_visible":
                invisible_hallucinations += 1

        # 精确统计 TP / FP / FN / TN
        universe = set(ISSUE_TEXTS.get(c.exercise, {}).keys())
        for iss in universe:
            in_exp = iss in c.expected_issues
            in_pred = iss in visible_pred_issues
            if in_exp and in_pred:
                tp += 1
            elif not in_exp and in_pred:
                fp += 1
            elif in_exp and not in_pred:
                fn += 1
            else:
                tn += 1

        if not cnt_match or visible_pred_issues != c.expected_issues:
            details.append({
                "case_id": c.case_id,
                "expected_reps": c.expected_reps,
                "pred_reps": pred_cnt,
                "expected_issues": sorted(c.expected_issues),
                "pred_issues": sorted(visible_pred_issues),
            })

    total = len(cases)
    count_acc = round(count_ok / total, 4)
    recall = round(tp / max(tp + fn, 1), 4)
    precision = round(tp / max(tp + fp, 1), 4)
    fpr = round(fp / max(fp + tn, 1), 4)
    halluc_rate = round(invisible_hallucinations / max(invisible_total, 1), 4)
    return {
        "total_cases": total,
        "count_accuracy": count_acc,
        "error_recall": recall,
        "error_precision": precision,
        "false_positive_rate": fpr,
        "invisible_hallucination_rate": halluc_rate,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "mismatches": details,
    }


def eval_real_videos(pose_backend: str) -> list[dict[str, Any]]:
    manifest = json.loads((EVAL_DIR / "video_manifest.json").read_text(encoding="utf-8"))
    cfg = settings()
    results: list[dict[str, Any]] = []

    for item in manifest:
        vpath = ROOT_DIR / item["video"]
        if not vpath.exists():
            continue
        ex_cfg = exercise_config(item["exercise"])
        prof = resolve_effective_profile(item["age_group"], mode=item.get("mode"))
        src = VideoFileSource(vpath, realtime=False)
        est = create_estimator(cfg, BACKEND_DIR, backend_id=pose_backend)
        framing = FramingChecker(ex_cfg, cfg.get("framing", {}))
        az = create_analyzer(ex_cfg, prof, cfg.get("session", {}))

        view_counts: dict[str, int] = {}
        try:
            while True:
                fr = src.read()
                if fr is None:
                    break
                pose = est.process(fr.image, fr.t)
                fs = framing.check(pose)
                if pose is None:
                    az.on_pose_lost(fr.t)
                else:
                    if fs.view != "unknown":
                        view_counts[fs.view] = view_counts.get(fs.view, 0) + 1
                    az.update(pose, fr.image, fr.t)
        finally:
            az.force_finish()
            est.close()
            src.release()

        view = max(view_counts, key=view_counts.get) if view_counts else ex_cfg.get("camera_view", "side")
        reps = az.reps
        pred_cnt = len(reps)
        rep_sum = reps[0].summary() if reps else {"index": 0, "score": 0, "issues": [], "metrics": {}}
        diag = rule_based_diagnosis(ex_cfg, prof, view, rep_sum, {"units": pred_cnt})
        chk = {c.id: c.status for c in diag.checklist}
        forbidden_hit = [i for i in item.get("forbidden_issues", []) if any(i in r.issues for r in reps)]
        nv_ok = all(chk.get(k) == "not_visible" for k in item.get("expected_not_visible", []))
        results.append({
            "id": item["id"],
            "video": item["video"],
            "pose_backend": pose_backend,
            "view": view,
            "expected_reps": item["expected_reps"],
            "pred_reps": pred_cnt,
            "count_pass": pred_cnt == item["expected_reps"],
            "forbidden_hit": forbidden_hit,
            "not_visible_ok": nv_ok,
            "score": diag.score,
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="运动姿态检测自动化离线评测")
    parser.add_argument("--backend", default="mediapipe_full",
                        choices=["mediapipe_full", "mediapipe_lite", "yolo_pose"])
    parser.add_argument("--skip-videos", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    synth = eval_synthetic_suite()
    real = [] if args.skip_videos else eval_real_videos(args.backend)
    elapsed = round(time.monotonic() - t0, 2)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "pose_backend": args.backend,
        "synthetic_benchmark": synth,
        "real_videos": real,
        "acceptance": {
            "count_accuracy_ok": synth["count_accuracy"] >= 0.95,
            "error_recall_ok": synth["error_recall"] >= 0.85,
            "false_positive_ok": synth["false_positive_rate"] <= 0.05,
            "hallucination_ok": synth["invisible_hallucination_rate"] <= 0.05,
        },
    }

    rdir = EVAL_DIR / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "latest_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# 离线回归评测报告",
        f"- 评测时间：{report['timestamp']}（耗时 {elapsed}s）",
        f"- 姿态后端：`{args.backend}`",
        "",
        "## 一、90 用例综合基准（9 动作 × 10 场景）",
        f"| 指标 | 实测结果 | 验收目标 | 状态 |",
        f"| :--- | :---: | :---: | :---: |",
        f"| 动作计数准确率 | {synth['count_accuracy']*100:.1f}% | ≥ 95.0% | {'PASS' if report['acceptance']['count_accuracy_ok'] else 'FAIL'} |",
        f"| 核心错误检出率 (Recall) | {synth['error_recall']*100:.1f}% | ≥ 85.0% | {'PASS' if report['acceptance']['error_recall_ok'] else 'FAIL'} |",
        f"| 错误误报率 (FPR) | {synth['false_positive_rate']*100:.2f}% | ≤ 5.0% | {'PASS' if report['acceptance']['false_positive_ok'] else 'FAIL'} |",
        f"| 不可见维度幻觉率 | {synth['invisible_hallucination_rate']*100:.2f}% | ≤ 5.0% | {'PASS' if report['acceptance']['hallucination_ok'] else 'FAIL'} |",
        "",
        "## 二、真实示例视频端到端验证",
    ]
    for rv in real:
        md_lines.append(
            f"- `{rv['id']}` ({rv['video']}): 计数 {rv['pred_reps']}/{rv['expected_reps']} "
            f"{'✓' if rv['count_pass'] else '✗'} | 视角 `{rv['view']}` | 禁用误报 `{rv['forbidden_hit']}` | "
            f"不可见约束 `{'✓' if rv['not_visible_ok'] else '✗'}` | 评分 {rv['score']}"
        )
    (rdir / "latest_eval.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    all_ok = all(report["acceptance"].values()) and all(r["count_pass"] and not r["forbidden_hit"] and r["not_visible_ok"] for r in real)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
