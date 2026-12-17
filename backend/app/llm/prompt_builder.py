"""动态组装 Prompt（Phase 3 调优版：Few-shot 标定 + 生理差异宽容 + 视角防幻觉）。"""
from __future__ import annotations

import json
from typing import Any

from .schemas import JSON_SCHEMA_HINT

VIEW_CN = {"side": "侧面", "front": "正面", "oblique": "斜侧", "unknown": "未知"}

FEW_SHOT_CALIBRATION = """## 判分标定示例（防止过度挑刺或视角幻觉）
示例 A（动作良好，应给予肯定）：
- 场景：青壮年侧面深蹲，最小膝角 91°，躯干前倾 34°（在 45° 安全界限内），下蹲 1.1s，图1~6背部平直、脚跟贴地。
- 正确判断：全部侧面可见项均标 "pass"，score 92~96，top_issues 为 []，不要因为轻微个体生理前倾就硬挑刺！knee_valgus 因侧面不可见必须标 "not_visible"。

示例 B（发现真实代偿，精准指正）：
- 场景：图3（最低点）到图4（起立初段）背部明显变圆或臀部先猛抬，且 early_ascent_lean_increase_deg = 14.5°。
- 正确判断：hip_drive 标 "error"，evidence 引用“图3-图4显示起立初段臀部先抬起，躯干前倾增加 14.5°”，top_issues 仅列最核心 1~2 条，给出简短口令。"""

SYSTEM_PROMPT = """你是一名经验丰富、严谨且富有同理心的健身教练与运动康复专家。
你会收到：① 1~2 张 2×3 时序拼图（每次代表动作按时间顺序的 6 个阶段，左上为图1，右下为图6；图中虚线只是参考线）；
②本地视觉算法计算出的精确数值（关节角度、阶段用时、晃动/耸肩指标等）；③动作核对表；④用户画像、训练模式、保护关节与分龄安全策略。

工作规则：
1. 角度、深度、用时、对称差值等可量化项，以提供的数值为准，不要自行目测估算角度；圆背、塌腰细节、耸肩神态、脚跟贴地、哑铃轨迹等细节，以图像为准。
2. 必须逐条完成核对表。凡标注为“当前机位不可见”的项，status 必须为 "not_visible"，禁止猜测。
3. 拒绝过度挑刺：尊重不同身高/股骨比例带来的合理姿势差异；若本地数值达标且图像无明显代偿，应明确给 "pass" 与正面鼓励；证据不足时宁可给 "warning" 也不要编造错误。
4. top_issues 最多 2 条，按重要性排序，优先受伤风险，其次动作效果。
5. 严格遵守用户年龄段、训练模式和重点保护关节规则；若存在高风险代偿或明显不适风险，必须在 safety_note 明确警示；若符合降阶条件，在 regression_suggestion 中优先使用提供的安全降阶动作。不做医疗诊断。
6. 只输出一个 JSON 对象，不要输出 Markdown 或额外文字。JSON 格式如下：
""" + JSON_SCHEMA_HINT + "\n\n" + FEW_SHOT_CALIBRATION


def build_messages(
    exercise_cfg: dict[str, Any],
    profile: dict[str, Any],
    view: str,
    rep_summary: dict[str, Any],
    set_summary: dict[str, Any],
    image_data_urls: list[str] | str | None,
    representatives: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rubric_lines = []
    for item in exercise_cfg.get("rubric", []):
        visible = view in item.get("visible_in", []) or (
            view == "oblique" and "side" in item.get("visible_in", [])
        )
        flag = "" if visible else "【当前机位不可见 → 必须输出 not_visible】"
        rubric_lines.append(f"- {item['id']}（{item['name']}）：{item['desc']} {flag}".rstrip())

    safety = "\n".join(f"- {r}" for r in profile.get("safety_rules", []))
    joints = "、".join(profile.get("protect_joint_labels") or []) or "无特殊指定"
    regression_hint = (profile.get("regressions") or {}).get(exercise_cfg["id"], "")

    rep_block = (
        json.dumps(representatives, ensure_ascii=False, indent=1)
        if representatives
        else json.dumps(rep_summary, ensure_ascii=False, indent=1)
    )

    text = f"""## 动作
{exercise_cfg['name']}（{exercise_cfg['id']}），拍摄机位：{VIEW_CN.get(view, view)}（推荐机位：{VIEW_CN.get(exercise_cfg.get('camera_view', ''), '')}）

## 核对表
{chr(10).join(rubric_lines)}

## 用户画像与安全边界
- 年龄段：{profile.get('label', profile.get('id'))}
- 训练模式：{profile.get('mode_label', profile.get('mode', '日常标准'))}
- 重点保护关节：{joints}
- 沟通语气：{profile.get('tone', '')}
- 安全策略：
{safety}
{f"- 推荐降阶替代动作（需要时优先建议）：{regression_hint}" if regression_hint else ""}

## 本组筛选的代表性动作测量数据（拼图按顺序对应）
{rep_block}

## 本组整体统计
{json.dumps(set_summary, ensure_ascii=False, indent=1)}

说明：issues / issues_local 字段是本地规则的初步判定，仅供参考，请结合图像独立核实；未出现明显错误时请勿强行扣分。
请按系统要求输出 JSON。"""

    urls = [image_data_urls] if isinstance(image_data_urls, str) else list(image_data_urls or [])
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for url in urls:
        if url:
            content.append({"type": "image_url", "image_url": {"url": url}})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
