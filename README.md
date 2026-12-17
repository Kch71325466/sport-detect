# 智能运动姿态检测与分龄指导系统（完整发布版）

基于 [开发方案.md](开发方案.md) 完成 **前期（MVP）+ 中期（7 动作与分龄交互闭环）+ 后期（评测调优、进阶动作、洞察看板、隐私合规与打包发布）** 全部三个阶段的开发与验收。

---

## 核心功能一览

1. **9 个配置化健身动作库**
   - **第一梯队（7 个）**：徒手深蹲（`squat`）、平板支撑（`plank`）、俯卧撑（`pushup`）、站姿哑铃二头弯举（`bicep_curl`）、箭步蹲（`lunge`）、哑铃侧平举（`lateral_raise`）、站姿过头推举（`overhead_press`）。
   - **第二梯队进阶动作（2 个）**：哑铃罗马尼亚硬拉（`rdl`，含弯腰高危警示）、引体向上（`pullup`，含低机位仰拍畸变提示与单臂短时遮挡容错）。
2. **多姿态估计后端（可实时切换）**
   - `mediapipe_full`（默认均衡，含足部关键点）
   - `mediapipe_lite`（极速轻量）
   - `yolo_pose`（YOLO11-Pose ONNX，弱光与局部遮挡下更稳健）
3. **三维度双层分龄策略 + 准备期年龄粗估**
   - **年龄段（4 档）× 训练模式（温和康复/日常标准/严格进阶）× 保护关节（膝盖/腰椎/肩膀/手腕）**，同时驱动本地 CV 判定阈值与大模型教练策略/安全降阶库。
   - **准备期年龄粗估**：正面近景自动识别三档（青少年/青壮年/银发），界面不显示具体岁数。
4. **多模型 VLM 路由与 Few-shot 防幻觉优化**
   - 支持 **云端旗舰 (`cloud_flagship`)** / **云端轻量 (`cloud_fast`)** / **本地开源 VLM (`local_ollama`, 纯离线零上传)** / **纯离线规则 (`offline_rule`)** 一键切换与连通测试。
   - 一组 10~15 次动作通过智能筛选器压缩至 1~2 张 `2×3` 拼图，节省 **80%+** API 调用成本。
5. **个人成长洞察看板、安全合规与隐私开关**
   - **成长洞察 Tab**：纯本地 SVG 交互绘制评分变化趋势、关节活动度改善曲线、高频易错点 TOP 3。
   - **安全与隐私**：运动安全与非医疗诊断免责声明、高风险代偿醒目警示、“不保存本地图片”“关闭人脸年龄预估”“一键清空记录”隐私控制。
6. **传统健身 App 日常功能闭环**
   - **训练计划与课程跟练**：内置 5 套分龄/分目标课程（含银发护膝课程）+ 自定义计划编排，一键进入实时跟练与完赛总结。
   - **组间休息 & HIIT/Tabata 间歇计时器**：支持组后自动休息倒数、蜂鸣与 Windows 离线中文语音倒计时。
   - **标准动作百科库 & 热身/拉伸引导**：9 动作肌群筛选、机位示意、要点/降阶参考 + 练前动态热身与练后静态拉伸语音跟练。
   - **打卡日历、身体管理与激励体系**：每日三环目标、月度热力日历、连续打卡（Streak）、饮水与心情日记、体重/BMI/BMR 曲线、负重与 MET 热量估算、PR 个人最佳纪录、10 枚成就徽章以及历史记录 CSV 导出。
7. **自动化离线评测基准 (`backend/eval/`)**
   - 涵盖 90 个标定用例（9 动作 × 10 场景）与真实示例视频验证。最新评测结果：计数准确率 **100%**、错误检出率 **100%**、误报率 **0%**、不可见维度幻觉率 **0%**（详见 [latest_eval.md](backend/eval/reports/latest_eval.md)）。

---

## 快速使用

### 源码克隆后首次初始化（环境与模型下载）
```powershell
# 1. 创建 Python 3.12 虚拟环境并安装依赖
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. 下载姿态估计与年龄段粗估模型（约 49 MB）
.venv\Scripts\python.exe backend/tools/download_models.py

# 3. 启动桌面窗口（无黑框、无浏览器）或打包独立 .exe
.\start.bat
# 或打包为 dist\AI运动姿态教练\AI运动姿态教练.exe：
.\deploy\build_desktop.bat
```

### 方式 A：独立 Windows 桌面程序（推荐，无需浏览器）
- **直接双击运行已打包程序**：`dist\AI运动姿态教练\AI运动姿态教练.exe`（无控制台黑框，不打开浏览器，自带独立桌面窗口、Windows 原生文件选择器、Windows 离线语音 SAPI 与内置拼图大图预览）。
- **或双击根目录 `start.bat`**：若已打包自动启动 `.exe`，否则自动以无黑框桌面窗口（`pythonw desktop/main.py`）启动。
- **重新打包 `.exe`**：运行 `deploy\build_desktop.bat`（基于 `deploy/build_desktop.spec`）。
- 如需接入云端或本地 Ollama 多模态大模型，可直接在软件右上角 **「模型与隐私」→「保存到 .env」**，系统会自动写入 `.env` 并立即生效。

### 方式 B：Docker Compose 服务模式（可选）
```bash
cd deploy
docker compose up -d --build
# 若需同时启动纯离线本地 Ollama VLM 服务：
# docker compose --profile local-vlm up -d --build
```

### 方式 C：命令行分析 & 离线评测
```powershell
# 分析单条视频（支持切换 --backend yolo_pose）
.venv\Scripts\python.exe backend/tools/analyze_video.py --video samples/squat_1.webm --exercise squat --backend yolo_pose --no-llm

# 运行 90 用例 + 真实视频离线评测
.venv\Scripts\python.exe backend/eval/run_eval.py --backend mediapipe_full

# 运行全量自动化测试
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## 更多文档
- [系统架构说明](docs/ARCHITECTURE.md)
- [如何 10 分钟新增一个健身动作](docs/ADD_EXERCISE_GUIDE.md)
- [三阶段开发方案](开发方案.md)
