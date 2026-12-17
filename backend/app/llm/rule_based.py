"""离线规则诊断（支持全部 7 个核心动作 + 分龄/模式/保护关节策略）：
未配置大模型或调用失败时的兜底，输出与大模型完全一致的 JSON 结构。
只覆盖本地数值能判断的项；纯视觉项标记为 unchecked，保证“不知道就不乱说”。
"""
from __future__ import annotations

from typing import Any

from .schemas import ChecklistItem, Diagnosis, Issue

# 动作 -> {rubric_id: (local_issue_id, 命中时的状态)}
RUBRIC_MAPS: dict[str, dict[str, tuple[str, str]]] = {
    "squat": {
        "depth": ("depth", "error"),
        "heel_contact": ("heel_lift", "error"),
        "hip_drive": ("early_hip_rise", "error"),
        "tempo": ("tempo_fast", "warning"),
        "back_neutral": ("excessive_lean", "warning"),
    },
    "plank": {
        "hip_sag": ("hip_sag", "error"),
        "hip_pike": ("hip_pike", "error"),
        "neck": ("neck", "warning"),
        "stability": ("unstable", "warning"),
    },
    "pushup": {
        "depth": ("depth", "error"),
        "neck": ("neck", "warning"),
        "tempo": ("tempo_fast", "warning"),
    },
    "bicep_curl": {
        "peak_flexion": ("peak_flexion", "warning"),
        "elbow_stability": ("elbow_drift", "error"),
        "torso_stability": ("torso_sway", "error"),
        "bottom_extension": ("bottom_extension", "warning"),
        "tempo": ("tempo_fast", "warning"),
    },
    "lunge": {
        "depth": ("depth", "error"),
        "torso_upright": ("torso_lean", "warning"),
        "knee_position": ("knee_forward", "error"),
        "tempo": ("tempo_fast", "warning"),
    },
    "lateral_raise": {
        "no_shrug": ("shrug", "error"),
        "symmetry": ("asymmetry", "warning"),
        "torso_stability": ("torso_sway", "error"),
    },
    "overhead_press": {
        "lockout": ("lockout", "warning"),
        "symmetry": ("asymmetry", "warning"),
        "no_shrug": ("shrug", "error"),
        "torso_stability": ("torso_sway", "error"),
    },
    "rdl": {
        "hinge_depth": ("hinge_depth", "warning"),
        "back_neutral": ("lumbar_risk", "error"),
        "knee_control": ("squat_like", "error"),
        "bar_close_to_leg": ("bar_drift", "warning"),
        "tempo": ("tempo_fast", "warning"),
    },
    "pullup": {
        "chin_over_bar": ("chin_over_bar", "warning"),
        "full_extension": ("bottom_extension", "warning"),
        "symmetry": ("asymmetry", "warning"),
        "no_kipping": ("kipping_swing", "error"),
    },
}

CUES: dict[str, tuple[str, str, str]] = {
    "depth": ("动作幅度不足", "在安全无痛范围内尽量把动作做完整", "幅度过小会降低目标肌群刺激"),
    "heel_lift": ("脚跟离地", "脚跟踩稳，重心放在足中", "重心前移会明显增加膝关节压力"),
    "early_hip_rise": ("起立时臀部先抬（早安蹲）", "起立时胸口和臀部一起上升", "会把过多压力转移到下背部"),
    "tempo_fast": ("离心下放过快", "下放时心里默数两秒，稳稳控制住", "失控下放容易拉伤且训练效果差"),
    "excessive_lean": ("躯干前倾过大", "挺胸收腹，目视前方", "过度前倾会增加腰椎剪切力"),
    "hip_sag": ("塌腰", "收紧腹部，夹紧臀部", "塌腰会让腰椎承受多余压力"),
    "hip_pike": ("撅臀", "臀部放低，让肩髋踝成一条直线", "撅臀会削弱核心稳定训练效果"),
    "neck": ("头颈未保持中立", "眼睛看向地面，颈部保持自然延伸", "过度低头或仰头易引起颈部酸痛"),
    "unstable": ("后半程稳定性下降", "感觉撑不住时及时休息，宁缺毋滥", "体态崩塌后硬撑容易代偿受伤"),
    "hip_pike_pushup": ("俯卧撑撅臀", "收紧核心，身体保持平板", "臀部过高会减少上肢和核心参与"),
    "peak_flexion": ("顶峰弯举不够充分", "向上弯举再拉近肩膀一些", "充分收缩有助于更好激活肱二头肌"),
    "bottom_extension": ("底部未伸直还原", "每次下放到底，手臂接近伸直", "半程动作会限制肌肉伸展刺激"),
    "elbow_drift": ("大臂与手肘前移借力", "大臂夹紧体侧，手肘像钉住一样固定", "手肘前甩会把负荷分流到肩前束"),
    "torso_sway": ("躯干借力晃动", "双脚踩稳收紧核心，保持躯干直立", "借力甩腰容易损伤腰椎"),
    "torso_lean": ("躯干前倾过多", "挺胸收腹，保持上半身尽量竖直", "过度前趴会加重下背部与前膝负担"),
    "knee_forward": ("前膝过度前冲", "重心垂直向下蹲，前小腿尽量接近垂直", "过度前移会加大髌腱压力"),
    "height_short": ("抬举高度不足", "双臂向外抬至接近肩部水平高度", "抬起幅度过小难以充分刺激三角肌中束"),
    "over_raise": ("手臂抬举过高", "抬到与地面平行即可，避免举过肩高", "抬得过高容易造成肩峰撞击不适"),
    "shrug": ("明显耸肩代偿", "主动沉肩远离耳朵，避免颈肩紧张借力", "耸肩会让上斜方肌过度代偿导致肩颈僵硬"),
    "asymmetry": ("左右双臂不对称", "放慢速度，对着镜子/画面让左右手保持同高", "长期单侧代偿容易引起体态和肌力失衡"),
    "lockout": ("顶峰推举未锁定", "向上推至双臂接近伸直并稳住", "推举不充分会影响肩部全程发力"),
    "hinge_depth": ("屈髋幅度不足", "臀部往后顶、膝微屈，让哑铃沿大腿下放至膝下", "幅度过小会减弱腘绳肌与臀部拉伸刺激"),
    "squat_like": ("屈膝过多做成了深蹲", "小腿尽量保持垂直，重心后移以屈髋为主", "屈膝过多会把负荷从后链转移到股四头肌"),
    "bar_drift": ("哑铃离开腿部向前飘", "肩胛下压，哑铃紧贴大腿前侧和小腿滑动", "负重远离重心会成倍放大下背部剪切力"),
    "lumbar_risk": ("高危动作预警：过度前倾/疑似弓腰", "立即停止加大重量，收紧核心挺直腰背并减小幅度", "弓腰硬拉极易导致腰椎间盘突出或急性拉伤"),
    "chin_over_bar": ("顶峰拉起未过杠", "沉肩夹紧肩胛，尝试把胸口拉向单杠", "全幅度拉起能更好激活背阔肌与中下斜方肌"),
    "bottom_extension": ("底部手臂未伸直", "下放到接近直臂悬挂后再做下一次", "半程引体容易导致小臂紧张且背部刺激不足"),
    "kipping_swing": ("身体晃动甩腿借力", "核心微收紧、双脚并拢微前伸控制摆动", "惯性甩动会降低背部募集并拉扯肩关节"),
}

DEFAULT_REGRESSIONS = {
    "squat": "扶椅背做半蹲，或坐到椅子上再站起（坐站练习）",
    "plank": "改为跪姿平板支撑，或双手扶桌面做上斜平板支撑",
    "pushup": "改为跪姿俯卧撑，或双手扶墙/高台做上斜俯卧撑",
    "bicep_curl": "背部靠墙做轻重量弯举（限制借力），或改用坐姿交替弯举",
    "lunge": "改为手扶椅背的静态分腿半蹲，减小下蹲深度与重心波动",
    "lateral_raise": "减轻哑铃重量或改用坐姿小幅度侧平举（抬至 60°~70° 即可）",
    "overhead_press": "改为坐姿靠背轻重量推举，若肩部不适可先做弹力带前平举替代",
    "rdl": "改为徒手扶墙臀屈伸练习（找到折髋感），或减轻重量缩小下放幅度至膝盖上方",
    "pullup": "改为弹力带辅助引体向上、澳式斜拉（低单杠划船）或离心慢放练习",
}


def rule_based_diagnosis(
    exercise_cfg: dict[str, Any],
    profile: dict[str, Any],
    view: str,
    rep_summary: dict[str, Any],
    set_summary: dict[str, Any],
) -> Diagnosis:
    ex_id = exercise_cfg["id"]
    issues: list[str] = list(rep_summary.get("issues", []))
    metrics: dict[str, Any] = rep_summary.get("metrics", {})
    mapping = RUBRIC_MAPS.get(ex_id, {})

    age_id = profile.get("id")
    mode = profile.get("mode", "standard")
    protect_joints = set(profile.get("protect_joints") or [])
    senior = age_id == "senior"
    gentle = senior or mode == "gentle"
    relax_rom = gentle or ("knee" in protect_joints and ex_id in ("squat", "lunge"))

    invisible_issues: set[str] = set()
    checklist: list[ChecklistItem] = []
    for item in exercise_cfg.get("rubric", []):
        rid = item["id"]
        visible = view in item.get("visible_in", []) or (
            view == "oblique" and "side" in item.get("visible_in", [])
        )
        if not visible:
            if rid in mapping:
                invisible_issues.add(mapping[rid][0])
            checklist.append(ChecklistItem(id=rid, name=item["name"], status="not_visible",
                                           evidence="当前机位无法观察"))
            continue

        # 特殊复合核对项
        if ex_id in ("plank", "pushup") and rid == "body_line":
            bad = any(i in issues for i in ("hip_sag", "hip_pike"))
            checklist.append(ChecklistItem(
                id=rid, name=item["name"], status="error" if bad else "pass",
                evidence=f"髋部偏离肩踝连线均值 {metrics.get('hip_offset_mean')}"))
            continue
        if ex_id == "plank" and rid == "shoulder_stack":
            stack = metrics.get("shoulder_stack_mean")
            bad = stack is not None and abs(stack) > 0.35
            checklist.append(ChecklistItem(
                id=rid, name=item["name"], status="warning" if bad else "pass",
                evidence=f"肩相对肘的前后偏移 {stack}（上臂长度倍数）"))
            continue
        if ex_id == "lateral_raise" and rid == "range_of_motion":
            short = "height_short" in issues
            over = "over_raise" in issues
            status = "error" if over else ("warning" if (short and relax_rom) else ("error" if short else "pass"))
            checklist.append(ChecklistItem(
                id=rid, name=item["name"], status=status,
                evidence=(
                    f"最大外展角 {metrics.get('max_arm_abduction_deg')}°"
                    f"（达标 ≥{metrics.get('pass_abduction_threshold_deg')}°，"
                    f"上限 ≤{metrics.get('max_abduction_limit_deg')}°）"
                )))
            continue

        if rid not in mapping:
            checklist.append(ChecklistItem(id=rid, name=item["name"], status="unchecked",
                                           evidence="需要结合图像判断，离线模式未检查"))
            continue

        local_id, bad_status = mapping[rid]
        if local_id == "heel_lift" and metrics.get("heel_lift_ratio") is None:
            checklist.append(ChecklistItem(id=rid, name=item["name"], status="unchecked",
                                           evidence="当前姿态后端（COCO-17）无足跟关键点，需看图确认"))
            continue
        hit = local_id in issues
        if relax_rom and local_id in ("depth", "height_short", "peak_flexion", "lockout", "hinge_depth", "chin_over_bar"):
            bad_status = "warning"
        checklist.append(ChecklistItem(
            id=rid,
            name=item["name"],
            status=bad_status if hit else "pass",
            evidence=_evidence(ex_id, local_id, metrics),
        ))

    top: list[Issue] = []
    for i in issues:
        if i in invisible_issues:
            continue
        if relax_rom and i in ("depth", "height_short", "peak_flexion", "lockout", "hinge_depth", "chin_over_bar"):
            continue
        if i in CUES:
            name, cue, why = CUES[i]
            top.append(Issue(issue=name, cue=cue, why=why))
    score = int(rep_summary.get("score", 80))
    if invisible_issues & set(issues):
        # 剔除当前视角不可见误触发的扣分，保证评分与核对表一致
        score = max(0, 100 - sum(18 if c.status == "error" else (8 if c.status == "warning" else 0) for c in checklist))

    if not top:
        voice = "动作很标准，继续保持！" if not gentle else "做得很好，保持这个节奏就很棒。"
        summary = "本地测量的各项指标均在当前人群标准范围内。"
    else:
        prefix = "慢慢来，" if gentle else ""
        voice = (prefix + top[0].cue)[:30]
        summary = "主要问题：" + "、".join(t.issue for t in top[:2])

    regressions = profile.get("regressions") or DEFAULT_REGRESSIONS
    need_reg = (len(issues) >= 2 and (gentle or score < 65)) or ("lumbar_risk" in issues) or (
        "shoulder" in protect_joints and ex_id in ("lateral_raise", "overhead_press") and any(
            i in issues for i in ("shrug", "over_raise")
        )
    ) or (
        "knee" in protect_joints and ex_id in ("squat", "lunge") and any(
            i in issues for i in ("heel_lift", "knee_forward")
        )
    )
    regression = regressions.get(ex_id) if need_reg else None

    safety_parts = []
    if "lumbar_risk" in issues or metrics.get("high_risk_lumbar"):
        safety_parts.append("【高风险警示】检测到硬拉前倾/腰部承压过高，请立即减轻重量并停止强撑，若腰部酸痛请终止本组！")
    if metrics.get("upward_perspective_hint"):
        safety_parts.append("提示：检测到仰拍视角，关节绝对角度可能存在透视偏差，已优先结合过杠高度评估。")
    if senior:
        safety_parts.append("出现关节疼痛、头晕时请立即停止。")
    if "wrist" in protect_joints and ex_id in ("plank", "pushup", "pullup"):
        safety_parts.append("手腕/前臂不适时可减负或改用更温和支撑/握法。")
    if "lumbar" in protect_joints and any(i in issues for i in ("hip_sag", "early_hip_rise", "torso_sway", "excessive_lean", "lumbar_risk")):
        safety_parts.append("已触发腰椎保护预警：请立即减轻负荷并收紧核心。")
    safety = " ".join(safety_parts) or None

    return Diagnosis(
        checklist=checklist,
        score=score,
        summary=summary,
        top_issues=top[:2],
        voice_feedback=voice,
        regression_suggestion=regression,
        safety_note=safety,
    )


def _evidence(ex_id: str, local_id: str, m: dict[str, Any]) -> str:
    if local_id == "depth":
        if ex_id == "squat":
            return f"最低点膝角 {m.get('min_knee_angle_deg')}°（达标线 ≤{m.get('depth_pass_threshold_deg')}°）"
        if ex_id == "pushup":
            return f"最低点肘角 {m.get('min_elbow_angle_deg')}°（达标线 ≤{m.get('depth_pass_threshold_deg')}°）"
        if ex_id == "lunge":
            return f"前腿最低膝角 {m.get('min_front_knee_angle_deg')}°（达标线 ≤{m.get('depth_pass_threshold_deg')}°）"
    return {
        "heel_lift": f"脚跟抬起比例 {m.get('heel_lift_ratio')}",
        "early_hip_rise": f"起立前半程躯干前倾增加 {m.get('early_ascent_lean_increase_deg')}°",
        "tempo_fast": f"离心用时 {m.get('eccentric_sec')}s，向心用时 {m.get('concentric_sec')}s",
        "excessive_lean": f"最大躯干前倾 {m.get('max_torso_lean_deg')}°（圆背需看图确认）",
        "hip_sag": f"塌腰时间占比 {m.get('sag_time_ratio')}",
        "hip_pike": f"撅臀时间占比 {m.get('pike_time_ratio')}",
        "neck": f"耳-肩-髋平均夹角 {m.get('neck_angle_mean')}°",
        "unstable": f"前/后半程髋部波动 {m.get('hip_offset_std_first_half')} / {m.get('hip_offset_std_second_half')}",
        "peak_flexion": f"弯举最小肘角 {m.get('min_elbow_angle_deg')}°（达标 ≤{m.get('pass_elbow_threshold_deg')}°）",
        "bottom_extension": f"起止肘角 {m.get('start_elbow_angle_deg')}° / {m.get('end_elbow_angle_deg')}°",
        "elbow_drift": f"大臂前摆幅度 {m.get('max_upper_arm_swing_deg')}°（增量 {m.get('upper_arm_swing_delta_deg')}°）",
        "torso_sway": f"躯干晃动幅度 {m.get('torso_lean_range_deg') or m.get('torso_sway_range_deg')}°",
        "torso_lean": f"最大躯干前倾 {m.get('max_torso_lean_deg')}°",
        "knee_forward": f"前膝超脚踝比例 {m.get('max_knee_over_toe_ratio')}",
        "shrug": f"肩耳距缩小比例 {m.get('shrug_drop_ratio')}",
        "asymmetry": f"左右手臂最大差值 {m.get('max_asymmetry_deg')}°",
        "lockout": f"顶峰最大肘角 {m.get('max_elbow_angle_deg')}°（达标 ≥{m.get('pass_elbow_threshold_deg')}°）",
        "hinge_depth": f"最低点髋角 {m.get('min_hip_angle_deg')}°（达标 ≤{m.get('pass_hip_threshold_deg')}°）",
        "squat_like": f"下放最低膝角 {m.get('min_knee_angle_deg')}°（低于 132° 易变成深蹲）",
        "bar_drift": f"手腕偏离膝前缘比例 {m.get('max_wrist_leg_ratio')}",
        "lumbar_risk": f"最大躯干前倾 {m.get('max_torso_lean_deg')}°（高风险警示）",
        "chin_over_bar": f"最高点下巴相对手腕比例 {m.get('peak_chin_above_wrist_ratio')}，最小肘角 {m.get('min_elbow_angle_deg')}°",
        "bottom_extension": f"底部起止肘角 {m.get('start_elbow_angle_deg')}° / {m.get('end_elbow_angle_deg')}°",
        "kipping_swing": f"躯干前后摆动幅度 {m.get('torso_swing_range_deg')}°",
    }.get(local_id, "")
