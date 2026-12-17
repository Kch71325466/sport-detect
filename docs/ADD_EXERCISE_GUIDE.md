# 如何 10 分钟新增一个健身动作

得益于本系统的 **配置驱动状态机 (`ConfigDynamicAnalyzer`)** 与 **YAML 规则库**，新增一个动态健身动作只需 4 步：

---

## 第 1 步：确定周期方向与机位
判断该动作属于哪一种周期：
- **`down_up`（先降后升 / 先屈后伸）**：例如深蹲、俯卧撑、哑铃弯举、硬拉、引体向上。主要指标（膝角/肘角/髋角）从高位下降到最低点，再回到高位。
- **`up_down`（先升后降 / 先展后收）**：例如侧平举、过头推举、前平举。主要指标从低位抬升到最高点，再回到低位。

## 第 2 步：新增 YAML 配置文件
在 `backend/configs/exercises/` 新建 `<exercise_id>.yaml`（可复制 `bicep_curl.yaml` 或 `lateral_raise.yaml` 修改）：
```yaml
id: front_raise
name: "哑铃前平举"
type: dynamic
camera_view: side                  # 推荐机位：side 或 front
setup_hint: "请侧身站立面对镜头一侧，确保肩部、手臂与髋部入镜"
required_landmarks: [shoulder, elbow, wrist, hip]

state_machine:
  direction: up_down
  primary_metric: arm_elevation_deg
  start_threshold: 30
  hysteresis: 6
  pass_threshold_key: lateral_pass_abduction_deg
  count_threshold_key: lateral_count_abduction_deg
  min_rep_sec: 0.6
  max_rep_sec: 10.0

keyframes:
  - {key: start,       label: "1 起始垂臂"}
  - {key: mid_lift,    label: "2 上抬中段"}
  - {key: peak,        label: "3 最高点"}
  - {key: early_lower, label: "4 下放初段"}
  - {key: mid_lower,   label: "5 下放中段"}
  - {key: end,         label: "6 还原体侧"}

rubric:
  - id: range_of_motion
    name: "抬举高度"
    desc: "是否抬至接近肩高且未明显高于肩膀"
    visible_in: [side, front]
  - id: torso_stability
    name: "不甩腰借力"
    desc: "上举时躯干是否保持直立"
    visible_in: [side]
```
> 注意：`visible_in` 决定哪些机位下才能评估该维度，其他机位会自动要求大模型输出 `not_visible`，防止幻觉。

## 第 3 步：编写轻量指标提取与评估类
在 `backend/app/core/exercises/dynamic.py`（或新建模块）中继承 `ConfigDynamicAnalyzer`，只需实现两个方法：
1. `extract_metrics(self, pose) -> (side, raw_metrics, live_display)`：计算每帧核心角度与辅助指标。
2. `evaluate_rep(self, buf, vals, turn_i, side, baseline) -> (metrics, issues, score)`：结合 `self.th`（分龄生效阈值）判断错误并打分。

随后在 `backend/app/core/exercises/__init__.py` 的 `ANALYZERS` 和 `ISSUE_TEXTS` 字典注册即可。

## 第 4 步：补充参考线、兜底规则与测试
1. （可选）在 `backend/app/core/keyframe_grid.py` 的 `draw_reference_lines` 添加该动作的细虚线参考线。
2. 在 `backend/app/llm/rule_based.py` 的 `RUBRIC_MAPS`、`CUES`、`DEFAULT_REGRESSIONS`（及 `age_profiles.yaml`）补充对应文案与降阶替代动作。
3. 在 `backend/eval/scenarios.py` 增加正向/负向评测用例后运行：
   ```powershell
   .venv\Scripts\python.exe backend/eval/run_eval.py
   ```
   确认计数准确率 ≥ 95%、错误检出率 ≥ 85%、幻觉率 ≤ 5%。
