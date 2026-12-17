# 系统架构与工程设计说明

## 1. 整体架构：快慢双闭环

系统采用 **“本地快系统（毫秒级实时感知） + 慢系统（组后深度复盘）”** 架构，兼顾流畅度、准确度、成本与隐私：

```text
[采集源: 摄像头独立抓帧线程 / 视频文件]
        │
        ▼
[姿态估计抽象层 (PoseEstimator)]
  ├── mediapipe_full  (默认均衡，33点含足部)
  ├── mediapipe_lite  (极速轻量，33点)
  └── yolo_pose       (YOLO11-Pose ONNX，弱光/遮挡更稳)
        │  (+ One-Euro Filter 抗抖动平滑)
        ▼
[机位与入镜引导 (FramingChecker)]  ──► 可选：准备期正面人脸年龄粗估 (AgeGroupEstimator)
        │
        ▼
[动作周期状态机 (ConfigDynamicAnalyzer / PlankAnalyzer / SquatAnalyzer)]
  ├── 实时计数 + 半程过滤 + 实时纠错事件 (Event) + 优先级 TTS 播报
  └── 缓存关键帧 Snapshot (480px 压缩内存缓冲)
        │  (组结束 / 停顿超时)
        ▼
[智能抽样器 (select_representatives)]  ──► 10~15 次动作仅抽 1~2 次代表动作（省 80%+ 成本）
        │
        ▼
[2×3 时序拼图器 (build_keyframe_grid)] ──► 原图细节 + 极细辅助线（不画粗骨骼遮挡腰背）
        │
        ▼
[多模型 VLM 路由 (resolve_llm_tier)]
  ├── cloud_flagship  (云端旗舰)
  ├── cloud_fast      (云端轻量)
  ├── local_ollama    (本地开源 VLM，纯离线零上传)
  └── offline_rule    (离线规则兜底，零网络延迟)
        │
        ▼
[SQLite 持久化 (Database)] ──► 历史复盘 & 个人成长洞察看板 (Insights)
```

## 2. 目录结构

- `backend/app/core/pose_estimator.py`：统一输出 `PoseResult`（33 点拓扑）的多后端姿态估计算法。
- `backend/app/core/state_machine.py`：YAML 配置驱动的通用动态动作状态机（`down_up` 与 `up_down`）与 6 阶段关键帧定位。
- `backend/app/core/exercises/`：动作实现层（`squat.py`、`plank.py`、`dynamic.py`、`advanced.py`）。
- `backend/app/core/profile.py`：三维度画像（年龄段 × 训练模式 × 重点保护关节）双层策略解析器。
- `backend/app/core/age_estimator.py`：MediaPipe FaceDetector + `age_googlenet.onnx` 准备期三档粗估。
- `backend/app/llm/`：OpenAI 兼容多模态客户端、多档路由、Few-shot 防幻觉 Prompt 拼装与离线规则兜底。
- `backend/app/db/database.py`：SQLite 数据库访问与洞察聚合查询。
- `backend/eval/`：90 用例综合基准 + 真实视频端到端回归评测。
- `desktop/`：Windows 原生桌面外壳（`main.py` 内嵌 FastAPI + Edge WebView2 独立窗口 + `DesktopBridge` 原生文件选择/本地目录/配置保存；`tts_win.py` 基于 Windows SAPI 离线中文语音播报；`app.ico` 桌面图标）。
- `frontend/`：零构建原生 HTML/CSS/JS 单页应用（实时训练 / 历史复盘 / 成长洞察 / 档案管理），桌面模式下自动接入 `window.pywebview.api` 原生能力与内置图片放大器。
- `deploy/`：PyInstaller 桌面应用打包配置（`build_desktop.spec`、`build_desktop.bat`）、Windows 启动脚本以及 Docker / Docker Compose 配置。

## 3. 安全与隐私设计

1. **年龄预估脱敏**：内部仅映射为 `youth` / `adult` / `senior` 三档粗略分组，API 与界面不返回也不保存具体岁数。
2. **隐私控制开关**：支持开启“不保存本地图片（仅内存编码发送或规则分析）”、关闭人脸年龄预估、以及一键清空历史记录与本地媒体文件。
3. **本地私有化模型**：支持通过 `local_ollama` 档位对接本机或内网部署的 `Qwen2.5-VL` 等开源模型，实现训练影像 100% 不出局域网。
