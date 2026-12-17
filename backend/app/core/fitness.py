"""传统健身 App 核心领域逻辑：动作百科、内置课程计划、热量/容量估算、BMI 健康评估、打卡热力图、PR 与成就徽章。"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

# ------------------------------------------------------------------ 9 动作百科与 MET 表
MUSCLE_GROUPS: dict[str, str] = {
    "all": "全部肌群",
    "legs": "腿臀下肢",
    "chest_back": "胸背躯干",
    "shoulders_arms": "肩臂上肢",
    "core": "核心稳定",
}

EXERCISE_LIBRARY: dict[str, dict[str, Any]] = {
    "squat": {
        "id": "squat",
        "muscle_group": "legs",
        "muscle_label": "腿臀下肢",
        "target_muscles": ["股四头肌", "臀大肌", "腘绳肌", "核心"],
        "difficulty": "入门",
        "equipment": "徒手 / 哑铃 / 杠铃",
        "met": 5.5,
        "sec_per_rep": 3.2,
        "supports_weight": True,
        "breathing": "下蹲吸气收紧核心，起身发力呼气",
        "tips": [
            "双脚与肩同宽或略宽，脚尖自然外展 15°~30°",
            "屈髋向后坐同时屈膝，膝盖沿脚尖方向运动",
            "全脚掌紧贴地面，重心落于足中，避免脚跟翘起",
        ],
        "common_mistakes": ["膝内扣", "脚跟离地", "起身过早抬臀导致弯腰", "下蹲深度不足"],
    },
    "plank": {
        "id": "plank",
        "muscle_group": "core",
        "muscle_label": "核心稳定",
        "target_muscles": ["腹横肌", "腹直肌", "竖脊肌", "肩胛稳定肌"],
        "difficulty": "入门",
        "equipment": "徒手 / 瑜伽垫",
        "met": 3.8,
        "sec_per_rep": 1.0,
        "supports_weight": False,
        "breathing": "保持均匀深呼吸，切勿长时间憋气",
        "tips": [
            "手肘位于肩膀正下方，前臂发力撑地避免耸肩",
            "收紧腹部与臀部，耳—肩—髋—踝保持一条直线",
            "目视双手前方地面，颈椎保持自然中立位",
        ],
        "common_mistakes": ["塌腰压迫下背", "臀部撅起过高", "低头或过度抬头"],
    },
    "pushup": {
        "id": "pushup",
        "muscle_group": "chest_back",
        "muscle_label": "胸背躯干",
        "target_muscles": ["胸大肌", "肱三头肌", "三角肌前束", "核心"],
        "difficulty": "入门",
        "equipment": "徒手（可降阶为扶墙/跪姿）",
        "met": 6.0,
        "sec_per_rep": 2.6,
        "supports_weight": True,
        "breathing": "屈肘下放吸气，推起伸直呼气",
        "tips": [
            "双手略宽于肩，大臂与躯干呈约 45° 夹角",
            "全程夹紧臀部与核心，身体如一块平板同步升降",
            "胸部下放接近地面后稳步推起，避免半程晃动",
        ],
        "common_mistakes": ["核心松懈塌腰", "手肘外展 90° 伤肩", "下放深度不足"],
    },
    "bicep_curl": {
        "id": "bicep_curl",
        "muscle_group": "shoulders_arms",
        "muscle_label": "肩臂上肢",
        "target_muscles": ["肱二头肌", "肱肌", "前臂屈肌"],
        "difficulty": "入门",
        "equipment": "哑铃 / 弹力带 / 水瓶",
        "met": 4.0,
        "sec_per_rep": 2.8,
        "supports_weight": True,
        "breathing": "弯举发力呼气，慢速下放吸气",
        "tips": [
            "大臂紧贴躯干两侧，肘关节作为固定支点不前后乱摆",
            "顶峰略停顿 0.5 秒感受二头挤压，下放控制 2 秒",
            "挺胸收腹，避免后仰借力甩起哑铃",
        ],
        "common_mistakes": ["躯干后仰借力", "肘部大幅前移", "下放过快未完全伸展"],
    },
    "lunge": {
        "id": "lunge",
        "muscle_group": "legs",
        "muscle_label": "腿臀下肢",
        "target_muscles": ["股四头肌", "臀大肌", "臀中肌", "核心平衡"],
        "difficulty": "进阶",
        "equipment": "徒手 / 哑铃",
        "met": 5.8,
        "sec_per_rep": 3.4,
        "supports_weight": True,
        "breathing": "垂直下蹲吸气，前脚蹬地起身呼气",
        "tips": [
            "前后脚跨距适中，双脚保持髋宽（非走钢丝）以稳住平衡",
            "重心垂直下沉，前后膝均趋近 90° 夹角",
            "上身挺直不过度前倾，前脚全脚掌发力蹬起",
        ],
        "common_mistakes": ["上身大幅前趴", "前膝严重内扣或过度前冲", "步距过窄失去平衡"],
    },
    "lateral_raise": {
        "id": "lateral_raise",
        "muscle_group": "shoulders_arms",
        "muscle_label": "肩臂上肢",
        "target_muscles": ["三角肌中束", "冈上肌", "斜方肌辅助"],
        "difficulty": "入门",
        "equipment": "轻哑铃 / 水瓶",
        "met": 3.8,
        "sec_per_rep": 2.6,
        "supports_weight": True,
        "breathing": "侧举至肩高呼气，控制回落吸气",
        "tips": [
            "手肘微屈，沿肩胛骨平面（略向前 15°~20°）抬起",
            "沉肩不耸肩，抬至与肩同高即可，无需高过头顶",
            "双臂保持对称节奏，避免靠腰部甩动借力",
        ],
        "common_mistakes": ["斜方肌代偿耸肩", "双臂高低不对称", "重量过大导致甩腰"],
    },
    "overhead_press": {
        "id": "overhead_press",
        "muscle_group": "shoulders_arms",
        "muscle_label": "肩臂上肢",
        "target_muscles": ["三角肌前/中束", "肱三头肌", "上胸", "核心"],
        "difficulty": "进阶",
        "equipment": "哑铃 / 杠铃",
        "met": 4.8,
        "sec_per_rep": 3.0,
        "supports_weight": True,
        "breathing": "向上推举呼气，控制下放至耳侧吸气",
        "tips": [
            "收紧核心与臀部，肋骨下沉避免顶腰过度反弓",
            "双臂对称向上推至头顶上方，不耸肩夹颈",
            "下放控制至大臂略低于水平即可，保护肩峰",
        ],
        "common_mistakes": ["肋骨外翻过度反弓腰", "左右臂推举不同步", "顶峰未伸展或耸肩"],
    },
    "rdl": {
        "id": "rdl",
        "muscle_group": "legs",
        "muscle_label": "腿臀下肢",
        "target_muscles": ["腘绳肌", "臀大肌", "竖脊肌", "核心"],
        "difficulty": "进阶",
        "equipment": "哑铃 / 杠铃 / 壶铃",
        "met": 5.5,
        "sec_per_rep": 3.5,
        "supports_weight": True,
        "breathing": "屈髋俯身吸气，臀部发力前推站直呼气",
        "tips": [
            "膝盖保持 15°~25° 微屈并固定角度，动作核心是“向后推髋”",
            "重物贴近大腿与小腿前侧垂直下放，感受大腿后侧拉伸",
            "全程挺胸锁背，一旦下背出现圆背即停止下探",
        ],
        "common_mistakes": ["屈膝过多做成深蹲", "下背弓起增加腰椎剪切力", "重物远离身体"],
    },
    "pullup": {
        "id": "pullup",
        "muscle_group": "chest_back",
        "muscle_label": "胸背躯干",
        "target_muscles": ["背阔肌", "大圆肌", "菱形肌", "肱二头肌"],
        "difficulty": "挑战",
        "equipment": "单杠 / 弹力带辅助",
        "met": 7.5,
        "sec_per_rep": 3.6,
        "supports_weight": True,
        "breathing": "上拉过杠呼气，慢速下放吸气",
        "tips": [
            "启动前先做肩胛骨下沉与后收，避免圆肩硬拉",
            "用背部发力带动手肘向下拉向肋骨，下巴稳过单杠",
            "下放至手臂充分伸直控制，减少腿部大幅甩动借力",
        ],
        "common_mistakes": ["蹬腿甩腰借力", "底部未充分下放（半程）", "肩胛未下沉耸肩"],
    },
}

# ------------------------------------------------------------------ 热身与拉伸引导
WARMUP_ROUTINES: list[dict[str, Any]] = [
    {"id": "w_neck_shoulder", "title": "颈肩绕环与扩胸", "duration_sec": 30, "target": "上肢/通用",
     "cue": "双肩向后大绕环，同步打开胸腔，激活肩袖肌群"},
    {"id": "w_hip_circles", "title": "髋关节画圈激活", "duration_sec": 30, "target": "下肢/核心",
     "cue": "双手叉腰，顺逆时针缓慢大幅度转动骨盆，润滑髋关节"},
    {"id": "w_world_greatest", "title": "动态弓步转体伸展", "duration_sec": 45, "target": "全身",
     "cue": "迈出弓步，同侧手肘下沉再向天花板旋转打开胸椎，左右交替"},
    {"id": "w_half_squat", "title": "徒手半蹲 + 高抬腿踏步", "duration_sec": 45, "target": "下肢/心肺",
     "cue": "轻快完成 10 次半程深蹲与原地高抬腿，温和拉高心率与体温"},
    {"id": "w_wrist_ankle", "title": "腕踝关节绕环", "duration_sec": 30, "target": "关节保护",
     "cue": "活动手腕与脚踝，特别适合俯卧撑、深蹲与平板支撑前准备"},
]

COOLDOWN_ROUTINES: list[dict[str, Any]] = [
    {"id": "c_quad", "title": "站姿股四头肌拉伸", "duration_sec": 40, "target": "大腿前侧",
     "cue": "单手扶墙保持平衡，另一手轻拉同侧脚背贴近臀部，左右各 20 秒"},
    {"id": "c_hamstring", "title": "站姿/坐姿腘绳肌拉伸", "duration_sec": 40, "target": "大腿后侧与臀部",
     "cue": "前腿微直脚尖回勾，挺直腰背微俯身，感受大腿后侧温和牵拉"},
    {"id": "c_chest_door", "title": "胸大肌与肩前束伸展", "duration_sec": 30, "target": "胸肩",
     "cue": "双手背后交叉轻抬或扶门框前倾，打开含胸紧绷感"},
    {"id": "c_cat_cow", "title": "猫牛式脊柱放松", "duration_sec": 40, "target": "腰背核心",
     "cue": "吸气抬头塌背，呼气含胸弓背，温和缓解硬拉/深蹲后的腰背紧张"},
    {"id": "c_child_pose", "title": "婴儿式深呼吸恢复", "duration_sec": 40, "target": "全身放松",
     "cue": "臀部坐向脚跟、双臂前伸，深吸气 4 秒、慢呼气 6 秒平稳心率"},
]

# ------------------------------------------------------------------ 5 套内置分龄/分目标课程计划
BUILTIN_PLANS: list[dict[str, Any]] = [
    {
        "id": "plan_fullbody_burn",
        "name": "全身高效燃脂循环",
        "tag": "全身燃脂",
        "est_minutes": 18,
        "target_age_groups": ["youth", "adult", "middle_aged"],
        "description": "经典上肢+下肢+核心全身循环，兼顾心肺消耗与大肌群力量激活，适合居家 20 分钟高效打卡。",
        "items": [
            {"exercise_id": "squat", "sets": 3, "target_reps": 12, "rest_sec": 45, "weight_kg": 0},
            {"exercise_id": "pushup", "sets": 3, "target_reps": 10, "rest_sec": 45, "weight_kg": 0},
            {"exercise_id": "lunge", "sets": 2, "target_reps": 10, "rest_sec": 45, "weight_kg": 0},
            {"exercise_id": "overhead_press", "sets": 2, "target_reps": 10, "rest_sec": 45, "weight_kg": 5},
            {"exercise_id": "plank", "sets": 2, "target_reps": 40, "rest_sec": 40, "weight_kg": 0},
        ],
    },
    {
        "id": "plan_lower_strength",
        "name": "下肢与臀腿力量强化",
        "tag": "臀腿强化",
        "est_minutes": 18,
        "target_age_groups": ["adult", "middle_aged"],
        "description": "围绕深蹲、罗马尼亚硬拉与弓步蹲构建完整下肢推拉链条，全面强化臀腿线条与下肢稳定性。",
        "items": [
            {"exercise_id": "squat", "sets": 3, "target_reps": 12, "rest_sec": 60, "weight_kg": 10},
            {"exercise_id": "rdl", "sets": 3, "target_reps": 10, "rest_sec": 60, "weight_kg": 10},
            {"exercise_id": "lunge", "sets": 2, "target_reps": 10, "rest_sec": 50, "weight_kg": 5},
            {"exercise_id": "plank", "sets": 2, "target_reps": 45, "rest_sec": 40, "weight_kg": 0},
        ],
    },
    {
        "id": "plan_upper_sculpt",
        "name": "上肢力量与肩背塑形",
        "tag": "胸背肩臂",
        "est_minutes": 20,
        "target_age_groups": ["youth", "adult"],
        "description": "推、拉、肩臂孤立动作合理搭配，改善圆肩驼背并提升上肢线条与推拉表现。",
        "items": [
            {"exercise_id": "pushup", "sets": 3, "target_reps": 12, "rest_sec": 50, "weight_kg": 0},
            {"exercise_id": "pullup", "sets": 2, "target_reps": 6, "rest_sec": 75, "weight_kg": 0},
            {"exercise_id": "overhead_press", "sets": 3, "target_reps": 10, "rest_sec": 50, "weight_kg": 6},
            {"exercise_id": "lateral_raise", "sets": 3, "target_reps": 12, "rest_sec": 40, "weight_kg": 3},
            {"exercise_id": "bicep_curl", "sets": 3, "target_reps": 12, "rest_sec": 40, "weight_kg": 5},
        ],
    },
    {
        "id": "plan_senior_gentle",
        "name": "银发护膝轻柔活力操",
        "tag": "银发友好",
        "est_minutes": 14,
        "target_age_groups": ["middle_aged", "senior"],
        "description": "专为中老年与护膝需求设计的低冲击抗阻课程：节奏舒缓、组间休息充足，维持日常肌力与平衡。",
        "items": [
            {"exercise_id": "squat", "sets": 2, "target_reps": 8, "rest_sec": 75, "weight_kg": 0},
            {"exercise_id": "bicep_curl", "sets": 2, "target_reps": 10, "rest_sec": 60, "weight_kg": 2},
            {"exercise_id": "lateral_raise", "sets": 2, "target_reps": 10, "rest_sec": 60, "weight_kg": 1.5},
            {"exercise_id": "plank", "sets": 2, "target_reps": 20, "rest_sec": 60, "weight_kg": 0},
        ],
    },
    {
        "id": "plan_core_posture",
        "name": "办公族体态与核心入门",
        "tag": "零器械入门",
        "est_minutes": 12,
        "target_age_groups": ["youth", "adult", "middle_aged"],
        "description": "针对久坐人群设计的 12 分钟体态唤醒方案，激活臀部、肩中束与深层核心，零器械随时开练。",
        "items": [
            {"exercise_id": "squat", "sets": 2, "target_reps": 10, "rest_sec": 40, "weight_kg": 0},
            {"exercise_id": "pushup", "sets": 2, "target_reps": 8, "rest_sec": 40, "weight_kg": 0},
            {"exercise_id": "lateral_raise", "sets": 2, "target_reps": 12, "rest_sec": 35, "weight_kg": 0},
            {"exercise_id": "plank", "sets": 3, "target_reps": 35, "rest_sec": 35, "weight_kg": 0},
        ],
    },
]


# ------------------------------------------------------------------ 热量与训练容量估算
def estimate_set_fitness_metrics(
    exercise_id: str,
    rep_count: int,
    reps_data: list[dict[str, Any]] | None = None,
    weight_kg: float = 0.0,
    body_weight_kg: float = 65.0,
) -> dict[str, float]:
    """根据 MET 值、单组有效时长、体重与外加负重估算单组热量 (kcal) 与训练容量 (kg)。"""
    info = EXERCISE_LIBRARY.get(exercise_id, {})
    met = float(info.get("met", 4.5))
    sec_per_rep = float(info.get("sec_per_rep", 3.0))
    w_kg = max(0.0, float(weight_kg or 0.0))
    bw = max(30.0, min(200.0, float(body_weight_kg or 65.0)))

    duration_sec = 0.0
    if reps_data:
        for r in reps_data:
            m = r.get("metrics") or {}
            if exercise_id == "plank":
                duration_sec += float(m.get("hold_sec") or r.get("duration_sec") or 0.0)
            else:
                duration_sec += float(r.get("duration_sec") or 0.0)

    if exercise_id == "plank":
        duration_sec = max(duration_sec, float(rep_count) * 5.0 if duration_sec <= 0 else duration_sec)
        volume_kg = 0.0
    else:
        min_dur = max(1, rep_count) * sec_per_rep
        duration_sec = max(duration_sec, min_dur)
        volume_kg = round(rep_count * w_kg, 1)

    # ACSM MET 公式: kcal = MET * 3.5 * effective_weight_kg / 200 * minutes
    effective_weight = bw + w_kg * 0.65
    # 加入组间发力微调系数（力量训练 EPOC 附加约 1.15x）
    kcal = met * 3.5 * effective_weight / 200.0 * (duration_sec / 60.0) * 1.15
    return {
        "duration_sec": round(duration_sec, 1),
        "weight_kg": round(w_kg, 1),
        "volume_kg": volume_kg,
        "calories": round(max(0.5, kcal), 1) if (rep_count > 0 or duration_sec > 0) else 0.0,
    }


# ------------------------------------------------------------------ BMI / BMR / 饮水建议
def compute_body_health(
    weight_kg: float | None,
    height_cm: float | None,
    age_group: str = "adult",
) -> dict[str, Any]:
    bmi: float | None = None
    bmi_category = "未填写身高体重"
    bmi_level = "muted"
    water_rec_ml = 2000
    bmr_est: int | None = None
    ideal_weight_range: list[float] | None = None

    if weight_kg and weight_kg > 0:
        water_rec_ml = int(max(1500, min(3500, round(weight_kg * 33.0 / 50.0) * 50)))

    if weight_kg and height_cm and weight_kg > 0 and height_cm > 50:
        h_m = height_cm / 100.0
        bmi = round(weight_kg / (h_m * h_m), 1)
        ideal_weight_range = [round(18.5 * h_m * h_m, 1), round(23.9 * h_m * h_m, 1)]
        # 中国成人 BMI 参考标准
        if bmi < 18.5:
            bmi_category, bmi_level = "偏瘦", "warn"
        elif bmi < 24.0:
            bmi_category, bmi_level = "正常健康", "ok"
        elif bmi < 28.0:
            bmi_category, bmi_level = "超重", "warn"
        else:
            bmi_category, bmi_level = "肥胖", "danger"

        age_mid = {"youth": 16, "adult": 28, "middle_aged": 50, "senior": 68}.get(age_group, 30)
        # Mifflin-St Jeor 中性估算（未区分性别，取男女系数均值 -78）
        bmr_est = int(round(10 * weight_kg + 6.25 * height_cm - 5 * age_mid - 78))

    return {
        "bmi": bmi,
        "bmi_category": bmi_category,
        "bmi_level": bmi_level,
        "recommended_water_ml": water_rec_ml,
        "bmr_est_kcal": bmr_est,
        "ideal_weight_range": ideal_weight_range,
    }


# ------------------------------------------------------------------ 打卡日历、Streak、PR、成就徽章
def _parse_date_str(ts: str | None) -> str | None:
    if not ts or len(ts) < 10:
        return None
    return ts[:10]


def compute_streaks(active_dates: set[str], today: date | None = None) -> dict[str, int]:
    today = today or date.today()
    if not active_dates:
        return {"current_streak": 0, "longest_streak": 0, "active_days_total": 0, "week_active_days": 0}

    parsed = sorted({datetime.strptime(d, "%Y-%m-%d").date() for d in active_dates if len(d) == 10})
    if not parsed:
        return {"current_streak": 0, "longest_streak": 0, "active_days_total": 0, "week_active_days": 0}

    # 最长连续天数
    longest = 1
    run = 1
    for i in range(1, len(parsed)):
        if (parsed[i] - parsed[i - 1]).days == 1:
            run += 1
            longest = max(longest, run)
        else:
            run = 1

    # 当前连续天数（今天或昨天有训练即算延续中）
    parsed_set = set(parsed)
    cur = 0
    cursor = today if today in parsed_set else (today - timedelta(days=1))
    while cursor in parsed_set:
        cur += 1
        cursor -= timedelta(days=1)

    # 本周（周一至今）活跃天数
    week_start = today - timedelta(days=today.weekday())
    week_days = sum(1 for d in parsed if week_start <= d <= today)

    return {
        "current_streak": cur,
        "longest_streak": longest,
        "active_days_total": len(parsed),
        "week_active_days": week_days,
    }


def build_month_calendar(
    daily_stats: dict[str, dict[str, Any]],
    year: int | None = None,
    month: int | None = None,
) -> dict[str, Any]:
    today = date.today()
    y = year or today.year
    m = month or today.month
    first_day = date(y, m, 1)
    next_month = date(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1)
    days_in_month = (next_month - first_day).days
    # Monday = 0 ... Sunday = 6
    leading_blanks = first_day.weekday()

    days: list[dict[str, Any]] = []
    for day_num in range(1, days_in_month + 1):
        d = date(y, m, day_num)
        key = d.isoformat()
        st = daily_stats.get(key) or {}
        sets = int(st.get("sets", 0))
        kcal = round(float(st.get("calories", 0.0)), 1)
        reps = int(st.get("reps", 0))
        if sets == 0:
            level = 0
        elif sets == 1:
            level = 1
        elif sets <= 3:
            level = 2
        elif sets <= 6:
            level = 3
        else:
            level = 4
        days.append({
            "date": key,
            "day": day_num,
            "is_today": d == today,
            "sets": sets,
            "reps": reps,
            "calories": kcal,
            "level": level,
        })

    return {
        "year": y,
        "month": m,
        "leading_blanks": leading_blanks,
        "days": days,
    }


def compute_personal_records(set_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_ex: dict[str, dict[str, Any]] = {}
    for row in set_rows:
        ex = row["exercise_id"]
        pr = by_ex.setdefault(
            ex,
            {
                "exercise_id": ex,
                "exercise_name": row.get("exercise_name", ex),
                "total_sets": 0,
                "total_reps": 0,
                "best_score": 0,
                "max_reps": 0,
                "max_hold_sec": 0.0,
                "max_weight_kg": 0.0,
                "max_volume_kg": 0.0,
                "last_trained": row.get("created_at", ""),
            },
        )
        pr["total_sets"] += 1
        pr["total_reps"] += int(row.get("rep_count", 0))
        pr["best_score"] = max(pr["best_score"], int(row.get("final_score", 0)))
        if ex == "plank":
            pr["max_hold_sec"] = max(pr["max_hold_sec"], round(float(row.get("duration_sec", 0.0)), 1))
        else:
            pr["max_reps"] = max(pr["max_reps"], int(row.get("rep_count", 0)))
        pr["max_weight_kg"] = max(pr["max_weight_kg"], round(float(row.get("weight_kg", 0.0)), 1))
        pr["max_volume_kg"] = max(pr["max_volume_kg"], round(float(row.get("volume_kg", 0.0)), 1))
        if (row.get("created_at") or "") > pr["last_trained"]:
            pr["last_trained"] = row.get("created_at", "")

    return sorted(by_ex.values(), key=lambda x: (-x["total_sets"], -x["best_score"]))


def compute_badges(
    set_rows: list[dict[str, Any]],
    streaks: dict[str, int],
    plan_completions_count: int,
    water_goal_days: int,
) -> list[dict[str, Any]]:
    total_sets = len(set_rows)
    total_kcal = round(sum(float(r.get("calories", 0.0)) for r in set_rows), 1)
    squat_reps = sum(int(r.get("rep_count", 0)) for r in set_rows if r.get("exercise_id") == "squat")
    plank_sec = round(sum(float(r.get("duration_sec", 0.0)) for r in set_rows if r.get("exercise_id") == "plank"), 1)
    distinct_ex = len({r.get("exercise_id") for r in set_rows if r.get("exercise_id")})
    perfect_sets = sum(1 for r in set_rows if int(r.get("final_score", 0)) >= 95)
    longest_streak = int(streaks.get("longest_streak", 0))
    total_volume = round(sum(float(r.get("volume_kg", 0.0)) for r in set_rows), 1)

    defs = [
        ("first_set", "初出茅庐", "🌱", "完成第 1 组 AI 动作检测", total_sets, 1, "入门"),
        ("streak_3", "三日成习", "🔥", "累计连续打卡达到 3 天", longest_streak, 3, "坚持"),
        ("streak_7", "自律一周", "🏆", "累计连续打卡达到 7 天", longest_streak, 7, "坚持"),
        ("perfect_form", "教科书级姿态", "🎯", "单组姿态评分达到 95 分及以上", perfect_sets, 1, "质量"),
        ("squat_100", "百次深蹲", "🦵", "累计完成 100 次深蹲", squat_reps, 100, "力量"),
        ("plank_120", "铁人核心", "🛡️", "平板支撑累计坚持 120 秒", int(plank_sec), 120, "核心"),
        ("all_rounder", "全能健将", "⭐", "解锁并训练过至少 5 种不同动作", distinct_ex, 5, "全面"),
        ("kcal_500", "燃脂先锋", "⚡", "累计训练消耗达到 500 千卡", int(total_kcal), 500, "燃脂"),
        ("plan_master", "计划达人", "📋", "完整跟练并完成 1 次训练课程", plan_completions_count, 1, "课程"),
        ("iron_volume", "负重进阶", "🏋️", "累计负重训练容量突破 1000 kg（或饮水达标 3 天）",
         max(int(total_volume), water_goal_days * 334), 1000, "进阶"),
    ]
    out: list[dict[str, Any]] = []
    for bid, name, icon, desc, prog, target, cat in defs:
        out.append({
            "id": bid,
            "name": name,
            "icon": icon,
            "desc": desc,
            "category": cat,
            "progress": min(prog, target),
            "raw_progress": prog,
            "target": target,
            "pct": min(100, int(round(prog / max(target, 1) * 100))),
            "unlocked": prog >= target,
        })
    return out
