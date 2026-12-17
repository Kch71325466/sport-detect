"""组后诊断服务：智能筛选 → 2×3 拼图（支持隐私无落盘）→ 多模型 VLM 路由 / 离线规则 → 落盘。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import LLMSettings, llm_settings, settings
from .core.exercises import ISSUE_TEXTS, RepRecord
from .core.keyframe_grid import build_keyframe_grid
from .core.visualize import encode_jpeg, save_jpeg
from .llm.client import VLMClient, VLMError, image_to_data_url
from .llm.prompt_builder import build_messages
from .llm.router import resolve_llm_tier
from .llm.rule_based import rule_based_diagnosis


def _deviation_score(rep: RepRecord, reps: list[RepRecord]) -> float:
    eccs = [r.metrics.get("eccentric_sec") for r in reps if r.metrics.get("eccentric_sec") is not None]
    med_ecc = float(np.median(eccs)) if eccs else 1.0
    ecc = float(rep.metrics.get("eccentric_sec") or med_ecc)
    ecc_dev = abs(ecc - med_ecc) / max(med_ecc, 0.3)
    issue_bonus = len(rep.issues) * 0.5
    return ecc_dev + issue_bonus + (100.0 - rep.score) / 100.0


def select_representatives(
    reps: list[RepRecord], max_picks: int = 2, multi_min: int = 4
) -> list[tuple[RepRecord, str]]:
    pool = [r for r in reps if r.counted] or list(reps)
    if not pool:
        return []

    primary = min(reversed(pool), key=lambda r: r.score)
    reason1 = "综合评分最低（存在明显待改进项）" if primary.issues else "本组典型代表动作（状态稳健）"
    picks: list[tuple[RepRecord, str]] = [(primary, reason1)]

    if len(pool) >= multi_min and max_picks >= 2:
        rest = [r for r in pool if r.index != primary.index]
        if rest:
            secondary = max(rest, key=lambda r: _deviation_score(r, pool))
            diff_issues = set(secondary.issues) - set(primary.issues)
            if diff_issues or _deviation_score(secondary, pool) >= 0.35 or len(pool) >= 6:
                reason2 = (
                    "包含不同问题维度（" + "、".join(diff_issues) + "）"
                    if diff_issues
                    else "节奏/偏移相对全组偏差显著（含后程变化）"
                )
                picks.append((secondary, reason2))
    return picks


def pick_representative(reps: list[RepRecord]) -> RepRecord:
    return select_representatives(reps, max_picks=1)[0][0]


def summarize_set(exercise_id: str, reps: list[RepRecord]) -> dict[str, Any]:
    texts = ISSUE_TEXTS.get(exercise_id, {})
    freq: dict[str, int] = {}
    for r in reps:
        for i in r.issues:
            freq[i] = freq.get(i, 0) + 1
    summary: dict[str, Any] = {
        "units": len(reps),
        "issue_frequency": {texts.get(k, k): v for k, v in sorted(freq.items(), key=lambda x: -x[1])},
        "avg_local_score": round(float(np.mean([r.score for r in reps])), 1) if reps else None,
    }
    if exercise_id == "plank":
        summary["hold_sec"] = [r.metrics.get("hold_sec") for r in reps]
        return summary

    summary["reps"] = len(reps)
    range_keys = (
        "min_knee_angle_deg", "min_front_knee_angle_deg", "min_elbow_angle_deg",
        "min_hip_angle_deg", "max_elbow_angle_deg", "max_arm_abduction_deg",
        "eccentric_sec", "concentric_sec", "max_torso_lean_deg", "max_asymmetry_deg",
        "peak_chin_above_wrist_ratio",
    )
    for key in range_keys:
        vals = [r.metrics.get(key) for r in reps if r.metrics.get(key) is not None]
        if vals:
            summary[f"{key}_range"] = [round(min(vals), 2), round(max(vals), 2)]
    return summary


def _shrink_for_llm(grid: np.ndarray, max_side: int) -> np.ndarray:
    h, w = grid.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    return cv2.resize(grid, (int(w * scale), int(h * scale))) if scale < 1.0 else grid


def analyze_set(
    exercise_cfg: dict[str, Any],
    profile: dict[str, Any],
    view: str,
    reps: list[RepRecord],
    out_dir: Path,
    set_index: int,
    llm: LLMSettings | None = None,
    use_llm: bool = True,
    llm_tier: str | None = None,
    save_images: bool = True,
    pose_backend: str = "mediapipe_full",
) -> dict[str, Any]:
    ex_id = exercise_cfg["id"]
    cfg_all = settings()
    an_cfg = cfg_all.get("analysis", {})
    selected = select_representatives(
        reps,
        max_picks=int(an_cfg.get("max_representatives", 2)),
        multi_min=int(an_cfg.get("multi_rep_min_count", 4)),
    )

    grid_cfg = cfg_all.get("grid", {})
    llm_max_side = int(an_cfg.get("llm_max_image_side", 1024))
    llm_q = int(an_cfg.get("llm_jpeg_quality", 82))
    stamp = time.strftime("%H%M%S")
    unit = "次" if exercise_cfg.get("type") == "dynamic" else "组支撑"

    grid_files: list[str] = []
    image_urls: list[str] = []
    rep_summaries: list[dict[str, Any]] = []
    texts = ISSUE_TEXTS.get(ex_id, {})

    for k, (rep, reason) in enumerate(selected, start=1):
        title = (
            f"{exercise_cfg['name']} · 第{set_index}组 · 第{rep.index}{unit}"
            f" · {profile.get('label')} ({profile.get('mode_label', '')})"
        )
        grid = build_keyframe_grid(
            rep.keyframes, ex_id, rep.side, title=title, tile_width=grid_cfg.get("tile_width", 400)
        )
        suffix = "" if k == 1 else f"_r{k}"
        fname = f"set{set_index:02d}_{ex_id}_{stamp}{suffix}.jpg"
        if save_images:
            save_jpeg(grid, out_dir / fname, grid_cfg.get("jpeg_quality", 88))
            grid_files.append(fname)

        image_urls.append(image_to_data_url(encode_jpeg(_shrink_for_llm(grid, llm_max_side), llm_q)))

        rs = rep.summary()
        rs["issues_local"] = [texts.get(i, i) for i in rep.issues]
        rs["selection_reason"] = reason
        rs["grid_file"] = fname if save_images else None
        rep_summaries.append(rs)

    primary_rep_summary = rep_summaries[0]
    set_summary = summarize_set(ex_id, reps)
    n_total = len(reps)
    n_picked = len(selected)
    cost_comp = {
        "total_reps": n_total,
        "analyzed_reps": n_picked,
        "saved_ratio": round(1.0 - n_picked / max(n_total, 1), 2),
    }

    # 多模型路由决策
    eff_tier = llm_tier or ("cloud_fast" if use_llm else "offline_rule")
    if llm is not None:
        resolved_llm = llm
    elif not use_llm:
        eff_tier = "offline_rule"
        resolved_llm = None
    else:
        eff_tier, resolved_llm = resolve_llm_tier(eff_tier)
        if resolved_llm is None:
            resolved_llm = llm_settings()

    high_risk = any("lumbar_risk" in r.issues or r.metrics.get("high_risk_lumbar") for r in reps)

    report: dict[str, Any] = {
        "set_index": set_index,
        "exercise": ex_id,
        "exercise_name": exercise_cfg["name"],
        "age_group": profile.get("id"),
        "age_label": profile.get("label"),
        "mode": profile.get("mode", "standard"),
        "mode_label": profile.get("mode_label", "日常标准"),
        "protect_joints": profile.get("protect_joints", []),
        "protect_joint_labels": profile.get("protect_joint_labels", []),
        "pose_backend": pose_backend,
        "view": view,
        "save_images": save_images,
        "grid_file": grid_files[0] if grid_files else None,
        "grid_files": grid_files,
        "representative": primary_rep_summary,
        "representatives": rep_summaries,
        "cost_compression": cost_comp,
        "reps": [r.summary() for r in reps],
        "set_summary": set_summary,
        "high_risk_alert": high_risk,
        "llm_tier": eff_tier,
        "source": "rule",
        "model": None,
        "latency_ms": None,
        "error": None,
    }

    diagnosis = None
    if use_llm and eff_tier != "offline_rule" and resolved_llm and resolved_llm.enabled:
        try:
            messages = build_messages(
                exercise_cfg, profile, view, primary_rep_summary, set_summary,
                image_urls, representatives=rep_summaries,
            )
            res = VLMClient(resolved_llm).diagnose(messages)
            diagnosis = res.diagnosis
            report.update(source="llm", model=res.model, latency_ms=res.latency_ms)
        except (VLMError, Exception) as e:  # noqa: BLE001
            report["error"] = str(e)[:300]
    if diagnosis is None:
        diagnosis = rule_based_diagnosis(exercise_cfg, profile, view, primary_rep_summary, set_summary)
    report["diagnosis"] = diagnosis.model_dump()

    if save_images:
        (out_dir / f"set{set_index:02d}_{ex_id}_{stamp}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report
