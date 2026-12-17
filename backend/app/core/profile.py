"""用户画像与双层分龄策略解析器。

综合 年龄段 (age_group) + 训练模式 (mode: gentle/standard/strict) + 重点保护关节 (protect_joints)，
产出统一的生效配置，同时作用于本地 CV 阈值与 VLM/离线诊断规则。
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel, Field

from ..config import full_age_config


class UserProfile(BaseModel):
    id: str = "default"
    name: str = "默认训练者"
    age_group: str = "adult"
    mode: str | None = None
    protect_joints: list[str] = Field(default_factory=list)


def resolve_effective_profile(
    age_group: str,
    mode: str | None = None,
    protect_joints: list[str] | None = None,
    profile_id: str = "default",
    profile_name: str = "",
) -> dict[str, Any]:
    cfg = full_age_config()
    groups = cfg["age_groups"]
    if age_group not in groups:
        raise KeyError(f"未知年龄段: {age_group}，可选: {list(groups)}")

    base = groups[age_group]
    modes = cfg.get("modes", {})
    joints_cfg = cfg.get("joint_protections", {})

    eff_mode = mode or base.get("default_mode", "standard")
    if eff_mode not in modes:
        raise KeyError(f"未知训练模式: {eff_mode}，可选: {list(modes)}")

    eff_joints = []
    for j in (protect_joints or []):
        if j in joints_cfg and j not in eff_joints:
            eff_joints.append(j)

    th: dict[str, Any] = deepcopy(base.get("thresholds", {}))
    safety_rules: list[str] = list(base.get("safety_rules", []))

    # 1) 叠加训练模式调整
    m_cfg = modes[eff_mode]
    for k, delta in (m_cfg.get("deltas") or {}).items():
        if k in th and isinstance(th[k], (int, float)):
            th[k] = round(th[k] + delta, 4) if isinstance(th[k], float) else th[k] + delta
    for k, val in (m_cfg.get("override") or {}).items():
        th[k] = val
    safety_rules.extend(m_cfg.get("rules") or [])

    # 2) 叠加重点保护关节调整（安全优先：如选了膝盖保护，即使 strict 模式也不催深蹲）
    protect_labels: list[str] = []
    for j in eff_joints:
        jc = joints_cfg[j]
        protect_labels.append(jc["label"])
        for k, delta in (jc.get("deltas") or {}).items():
            if k in th and isinstance(th[k], (int, float)):
                th[k] = round(th[k] + delta, 4) if isinstance(th[k], float) else th[k] + delta
        for k, val in (jc.get("override") or {}).items():
            th[k] = val
        safety_rules.extend(jc.get("rules") or [])

    # 3) 护栏裁剪，防止多次叠加出现离谱阈值
    if "plank_sag_ratio" in th:
        th["plank_sag_ratio"] = max(0.03, th["plank_sag_ratio"])
    if "max_torso_lean" in th:
        th["max_torso_lean"] = max(30, th["max_torso_lean"])
    if "max_torso_sway" in th:
        th["max_torso_sway"] = max(6, th["max_torso_sway"])

    return {
        "id": age_group,
        "profile_id": profile_id,
        "profile_name": profile_name or base["label"],
        "label": base["label"],
        "mode": eff_mode,
        "mode_label": m_cfg["label"],
        "protect_joints": eff_joints,
        "protect_joint_labels": protect_labels,
        "thresholds": th,
        "tone": base.get("tone", ""),
        "safety_rules": safety_rules,
        "regressions": deepcopy(cfg.get("regressions", {})),
    }
