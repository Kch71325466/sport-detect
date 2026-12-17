/* 传统健身 App 扩展交互模块：
 * 1. 训练计划与课程跟练（内置 5 套 + 自定义计划创建 + 完赛总结）
 * 2. 组间休息倒计时 & HIIT/Tabata 间歇计时器（含蜂鸣与原生中文语音提示）
 * 3. 标准动作百科库（按肌群筛选 + PR 联动 + 一键开练）& 练前热身/练后拉伸语音跟练
 * 4. 每日目标环、月度打卡热力图日历、连续打卡、饮水与心情日记、身体数据/BMI/体重曲线、PR 榜与 10 枚成就徽章
 */

const fitState = {
  plans: [],
  library: null,
  muscleFilter: "all",
  dashboard: null,
  calYear: new Date().getFullYear(),
  calMonth: new Date().getMonth() + 1,

  // 课程跟练状态
  activePlan: null, // { plan, stepIdx, setNum, startedAt, completedSets, totalReps, totalCalories, scores }

  // 组间休息 / HIIT 计时器状态
  timer: {
    mode: "rest", // "rest" | "hiit_work" | "hiit_rest"
    running: false,
    defaultSec: 45,
    remaining: 45,
    hiitWork: 30,
    hiitRest: 15,
    hiitRounds: 6,
    hiitCurRound: 1,
    intervalId: null,
  },

  // 热身/拉伸跟练计时器
  warmupRunner: {
    list: [],
    idx: 0,
    remaining: 0,
    intervalId: null,
  },
};

function localTodayIso() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function fmtMMSS(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function playBeep(freq = 880, durMs = 110) {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const ctx = new Ctx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    setTimeout(() => {
      osc.stop();
      ctx.close().catch(() => {});
    }, durMs);
  } catch {
    // 忽略音频上下文限制
  }
}

function exerciseNameById(id) {
  const found = (state.config?.exercises || []).find((e) => e.id === id);
  return found ? found.name : id;
}

// ==================== 1. 组间休息 & HIIT 间歇计时器 ====================
function updateTimerUI() {
  const t = fitState.timer;
  $("timerClock").textContent = fmtMMSS(t.remaining);
  $("timerStartPauseBtn").textContent = t.running ? "暂停" : "开始";
  const badge = $("timerModeBadge");
  if (t.mode === "rest") {
    badge.textContent = "组间休息";
    badge.className = "timer-mode-badge";
    $("timerSubText").textContent = t.running ? "倒计时中 · 调整呼吸准备下一组" : "就绪 · 组后可自动倒数";
  } else if (t.mode === "hiit_work") {
    badge.textContent = `HIIT 运动 ${t.hiitCurRound}/${t.hiitRounds}`;
    badge.className = "timer-mode-badge work";
    $("timerSubText").textContent = `全力输出 ${t.hiitWork} 秒`;
  } else {
    badge.textContent = `HIIT 休息 ${t.hiitCurRound}/${t.hiitRounds}`;
    badge.className = "timer-mode-badge rest";
    $("timerSubText").textContent = `恢复呼吸 ${t.hiitRest} 秒`;
  }
}

function stopTimerInterval() {
  if (fitState.timer.intervalId) {
    clearInterval(fitState.timer.intervalId);
    fitState.timer.intervalId = null;
  }
  fitState.timer.running = false;
}

function startRestTimer(seconds = null, announce = false) {
  stopTimerInterval();
  const t = fitState.timer;
  t.mode = "rest";
  if (seconds != null) {
    t.defaultSec = Math.max(5, Math.round(seconds));
    t.remaining = t.defaultSec;
  } else if (t.remaining <= 0) {
    t.remaining = t.defaultSec;
  }
  t.running = true;
  if (announce) enqueueSpeech(`开始组间休息 ${t.remaining} 秒`, "normal");
  updateTimerUI();
  t.intervalId = setInterval(tickTimer, 1000);
}

function startHiitTimer() {
  stopTimerInterval();
  const t = fitState.timer;
  t.hiitWork = Math.max(5, Number($("hiitWorkSec").value || 30));
  t.hiitRest = Math.max(5, Number($("hiitRestSec").value || 15));
  t.hiitRounds = Math.max(1, Number($("hiitRounds").value || 6));
  t.hiitCurRound = 1;
  t.mode = "hiit_work";
  t.remaining = t.hiitWork;
  t.running = true;
  playBeep(1040, 160);
  enqueueSpeech(`HIIT 间歇训练开始，第 1 轮，运动 ${t.hiitWork} 秒`, "high");
  updateTimerUI();
  t.intervalId = setInterval(tickTimer, 1000);
}

function tickTimer() {
  const t = fitState.timer;
  if (!t.running) return;
  t.remaining -= 1;
  if (t.remaining > 0 && t.remaining <= 3) {
    playBeep(740, 90);
    enqueueSpeech(String(t.remaining), "high");
  }
  if (t.remaining <= 0) {
    playBeep(1180, 220);
    if (t.mode === "rest") {
      stopTimerInterval();
      t.remaining = 0;
      const nextEx = fitState.activePlan
        ? exerciseNameById(fitState.activePlan.plan.items[fitState.activePlan.stepIdx]?.exercise_id)
        : exerciseNameById($("exerciseSelect").value);
      showToast(`休息结束！准备开始下一组：${nextEx}`);
      enqueueSpeech(`休息结束，准备开始下一组${nextEx}`, "high");
    } else if (t.mode === "hiit_work") {
      if (t.hiitCurRound >= t.hiitRounds) {
        stopTimerInterval();
        t.remaining = 0;
        showToast("🎉 HIIT 间歇训练全部完成！");
        enqueueSpeech("恭喜完成全部间歇训练，记得做好拉伸放松", "high");
      } else {
        t.mode = "hiit_rest";
        t.remaining = t.hiitRest;
        enqueueSpeech(`第 ${t.hiitCurRound} 轮完成，休息 ${t.hiitRest} 秒`, "high");
      }
    } else if (t.mode === "hiit_rest") {
      t.hiitCurRound += 1;
      t.mode = "hiit_work";
      t.remaining = t.hiitWork;
      enqueueSpeech(`第 ${t.hiitCurRound} 轮开始，坚持 ${t.hiitWork} 秒`, "high");
    }
  }
  updateTimerUI();
}

// ==================== 2. 课程跟练引擎 ====================
function renderPlanRunner() {
  const card = $("planRunnerCard");
  const ap = fitState.activePlan;
  if (!ap) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  const items = ap.plan.items || [];
  const totalSets = items.reduce((acc, it) => acc + Number(it.sets || 1), 0);
  const pct = Math.min(100, Math.round((ap.completedSets / Math.max(totalSets, 1)) * 100));
  const cur = items[ap.stepIdx];
  const curName = cur ? exerciseNameById(cur.exercise_id) : "--";
  const targetText = cur ? (cur.exercise_id === "plank" ? `${cur.target_reps}秒` : `${cur.target_reps}次`) : "";
  const weightText = cur && Number(cur.weight_kg) > 0 ? ` · 推荐负重 ${cur.weight_kg}kg` : "";

  $("prPlanTag").textContent = ap.plan.tag || "课程跟练";
  $("prPlanName").textContent = ap.plan.name;
  $("prStepMeta").textContent =
    `当前：${curName} 第 ${ap.setNum}/${cur?.sets || 1} 组（目标 ${targetText}${weightText}） · 总进度 ${ap.completedSets}/${totalSets} 组`;
  $("prProgressFill").style.width = `${pct}%`;

  $("prStepsStrip").innerHTML = items
    .map((it, i) => {
      const cls = i < ap.stepIdx ? "done" : i === ap.stepIdx ? "active" : "";
      const unit = it.exercise_id === "plank" ? "秒" : "次";
      return `<span class="pr-step-chip ${cls}">${i + 1}. ${exerciseNameById(it.exercise_id)} ${it.sets}×${it.target_reps}${unit}</span>`;
    })
    .join("");
}

function syncControlsToActivePlanStep() {
  const ap = fitState.activePlan;
  if (!ap) return;
  const cur = ap.plan.items[ap.stepIdx];
  if (!cur) return;
  $("exerciseSelect").value = cur.exercise_id;
  if ($("weightKgInput")) $("weightKgInput").value = String(cur.weight_kg ?? 0);
  updateSetupHint();
}

function startGuidedPlan(planId) {
  const plan = fitState.plans.find((p) => p.id === planId);
  if (!plan || !plan.items?.length) return;
  fitState.activePlan = {
    plan,
    stepIdx: 0,
    setNum: 1,
    startedAt: Date.now(),
    completedSets: 0,
    totalReps: 0,
    totalCalories: 0,
    scores: [],
  };
  syncControlsToActivePlanStep();
  renderPlanRunner();
  switchTab("train");
  const first = plan.items[0];
  showToast(`已进入课程跟练：${plan.name}，首个动作「${exerciseNameById(first.exercise_id)}」`);
  enqueueSpeech(`开始课程${plan.name}，第一个动作是${exerciseNameById(first.exercise_id)}`, "high");
}

async function advancePlanStep(report = null, skipped = false) {
  const ap = fitState.activePlan;
  if (!ap) return;
  const items = ap.plan.items || [];
  const cur = items[ap.stepIdx];
  if (!cur) return;

  if (!skipped) {
    ap.completedSets += 1;
    if (report) {
      ap.totalReps += Number(report.set_summary?.units ?? report.reps?.length ?? 0);
      ap.totalCalories = Number((ap.totalCalories + Number(report.fitness?.calories || 0)).toFixed(1));
      if (report.diagnosis?.score != null) ap.scores.push(Number(report.diagnosis.score));
    } else {
      ap.totalReps += Number(cur.target_reps || 10);
      ap.totalCalories = Number((ap.totalCalories + 6.5).toFixed(1));
    }
  }

  const restSec = Number(cur.rest_sec || 45);
  const switchedExercise = ap.setNum >= Number(cur.sets || 1);
  if (switchedExercise) {
    ap.stepIdx += 1;
    ap.setNum = 1;
  } else {
    ap.setNum += 1;
  }

  // 全部完成！
  if (ap.stepIdx >= items.length) {
    const durSec = Math.max(10, Math.round((Date.now() - ap.startedAt) / 1000));
    const avgScore = ap.scores.length
      ? Number((ap.scores.reduce((a, b) => a + b, 0) / ap.scores.length).toFixed(1))
      : null;
    const payload = {
      plan_id: ap.plan.id,
      plan_name: ap.plan.name,
      profile_id: $("profileSelect")?.value || "default",
      completed_sets: ap.completedSets,
      total_reps: ap.totalReps,
      total_calories: ap.totalCalories,
      duration_sec: durSec,
      avg_score: avgScore,
    };
    await fetch("/api/plans/complete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).catch(() => {});

    fitState.activePlan = null;
    renderPlanRunner();
    showPlanCompleteModal(payload);
    enqueueSpeech(`恭喜完成${payload.plan_name}，共完成${payload.completed_sets}组训练！`, "high");
    loadFitnessDashboard();
    return;
  }

  // 若切换了动作且当前会话还在跑，自动停止旧动作会话以便切换新动作
  if (switchedExercise && !$("stopBtn").disabled) {
    await stopSession();
  }
  syncControlsToActivePlanStep();
  renderPlanRunner();
  if ($("autoRestChk")?.checked && !skipped) {
    startRestTimer(restSec, true);
  }
}

function showPlanCompleteModal(data) {
  const mins = Math.max(1, Math.round(data.duration_sec / 60));
  $("planCompleteBody").innerHTML = `
    <div style="text-align:center;margin-bottom:14px;">
      <div style="font-size:38px;">🏆</div>
      <h2 style="margin:6px 0 4px;">${data.plan_name}</h2>
      <div class="hist-sub">训练记录已自动计入打卡日历与成就进度</div>
    </div>
    <div class="kpi-grid" style="grid-template-columns:repeat(2,1fr);">
      <div class="kpi-card"><span>完成组数</span><strong>${data.completed_sets} 组</strong></div>
      <div class="kpi-card"><span>累计次数/秒</span><strong>${data.total_reps}</strong></div>
      <div class="kpi-card"><span>估算消耗</span><strong>${data.total_calories} kcal</strong></div>
      <div class="kpi-card"><span>总用时 / 平均分</span><strong>${mins}分 / ${data.avg_score ?? "--"}分</strong></div>
    </div>
    <div class="btn-group" style="justify-content:center;margin-top:16px;">
      <button class="btn btn-primary" type="button" onclick="document.getElementById('planCompleteModal').classList.add('hidden');switchTab('fitness');">查看打卡与徽章</button>
      <button class="btn btn-ghost" type="button" onclick="document.getElementById('planCompleteModal').classList.add('hidden');switchTab('plans');activateSubtab('plans-warmup');">去做练后拉伸</button>
    </div>
  `;
  $("planCompleteModal").classList.remove("hidden");
}

// 供 app.js 在每组诊断完成时回调
window.getActivePlanId = () => fitState.activePlan?.plan?.id || null;
window.onSetDiagnosedForFitness = (report) => {
  if (fitState.activePlan) {
    const cur = fitState.activePlan.plan.items[fitState.activePlan.stepIdx];
    if (cur && cur.exercise_id === report.exercise) {
      advancePlanStep(report, false);
      return;
    }
  }
  // 非跟练模式下若勾选了“组后自动休息计时”，自动启动组间休息
  if ($("autoRestChk")?.checked) {
    startRestTimer(fitState.timer.defaultSec, false);
  }
};

// ==================== 3. 训练计划 / 动作百科 / 热身拉伸 Tab ====================
function activateSubtab(id) {
  document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.toggle("active", b.dataset.subtab === id));
  document.querySelectorAll(".subtab-pane").forEach((p) => p.classList.toggle("active", p.id === id));
  $("toggleCreatePlanBtn").classList.toggle("hidden", id !== "plans-courses");
}

async function loadPlans() {
  const res = await fetch("/api/plans");
  fitState.plans = await res.json();
  renderPlansGrid();
}

function renderPlansGrid() {
  const curAge = $("ageSelect")?.value || "adult";
  const ageMap = { youth: "青少年", adult: "青壮年", middle_aged: "中老年", senior: "银发族" };
  $("plansGrid").innerHTML = fitState.plans
    .map((p) => {
      const rec = (p.target_age_groups || []).includes(curAge);
      const totalSets = (p.items || []).reduce((a, b) => a + Number(b.sets || 1), 0);
      const ageTags = (p.target_age_groups || []).map((g) => ageMap[g] || g).join(" / ");
      const itemsHtml = (p.items || [])
        .map((it) => {
          const u = it.exercise_id === "plank" ? "秒" : "次";
          const w = Number(it.weight_kg) > 0 ? ` · ${it.weight_kg}kg` : "";
          return `<div class="plan-item-row">
            <span>${exerciseNameById(it.exercise_id)}${w}</span>
            <span>${it.sets} 组 × ${it.target_reps}${u} · 休 ${it.rest_sec}s</span>
          </div>`;
        })
        .join("");
      return `
      <article class="card plan-card ${rec ? "recommended" : ""}">
        <div>
          <div class="plan-card-head">
            <div>
              <span class="tag tag-accent">${p.tag}</span>
              ${rec ? `<span class="tag" style="color:#22c55e;border-color:rgba(34,197,94,.45)">适配当前年龄段</span>` : ""}
              ${p.is_builtin ? "" : `<span class="tag">自定义</span>`}
              <h3>${p.name}</h3>
            </div>
            <span class="badge">约 ${p.est_minutes} 分钟 · ${totalSets} 组</span>
          </div>
          <p class="plan-desc" style="margin-top:6px;">${p.description || "均衡编排动作组合，支持 AI 实时姿态纠错。"}</p>
          <div class="plan-items-preview" style="margin-top:10px;">${itemsHtml}</div>
        </div>
        <div class="plan-card-footer">
          <span class="hist-sub">推荐人群：${ageTags || "通用"}</span>
          <div class="btn-group">
            ${p.is_builtin ? "" : `<button class="btn btn-xs btn-danger js-del-plan" data-id="${p.id}" type="button">删除</button>`}
            <button class="btn btn-xs btn-primary js-start-plan" data-id="${p.id}" type="button">开始课程跟练</button>
          </div>
        </div>
      </article>`;
    })
    .join("");

  document.querySelectorAll(".js-start-plan").forEach((b) => {
    b.onclick = () => startGuidedPlan(b.dataset.id);
  });
  document.querySelectorAll(".js-del-plan").forEach((b) => {
    b.onclick = async () => {
      if (!confirm("确认删除该自定义训练计划？")) return;
      await fetch(`/api/plans/${b.dataset.id}`, { method: "DELETE" });
      loadPlans();
    };
  });
}

function addCreatePlanItemRow(defaultEx = "squat") {
  const opts = (state.config?.exercises || [])
    .map((e) => `<option value="${e.id}" ${e.id === defaultEx ? "selected" : ""}>${e.name}</option>`)
    .join("");
  const row = document.createElement("div");
  row.className = "cp-item-row";
  row.innerHTML = `
    <select class="cp-ex">${opts}</select>
    <input class="cp-sets" type="number" min="1" max="15" value="3" title="组数" placeholder="组数" />
    <input class="cp-reps" type="number" min="1" max="300" value="12" title="次数或秒数" placeholder="次/秒" />
    <input class="cp-rest" type="number" min="10" max="240" value="45" title="组间休息(秒)" placeholder="休息s" />
    <input class="cp-weight" type="number" min="0" max="300" step="0.5" value="0" title="负重(kg)" placeholder="kg" />
    <button class="btn btn-xs btn-danger js-rm-cp-row" type="button">删</button>
  `;
  row.querySelector(".js-rm-cp-row").onclick = () => row.remove();
  $("cpItemsList").appendChild(row);
}

async function submitCreatePlanForm(ev) {
  ev.preventDefault();
  const rows = [...$("cpItemsList").querySelectorAll(".cp-item-row")];
  if (!rows.length) {
    alert("请至少添加一个训练动作");
    return;
  }
  const items = rows.map((r) => ({
    exercise_id: r.querySelector(".cp-ex").value,
    sets: Number(r.querySelector(".cp-sets").value || 3),
    target_reps: Number(r.querySelector(".cp-reps").value || 12),
    rest_sec: Number(r.querySelector(".cp-rest").value || 45),
    weight_kg: Number(r.querySelector(".cp-weight").value || 0),
  }));
  const payload = {
    name: $("cpName").value.trim(),
    tag: $("cpTag").value.trim() || "自定义",
    est_minutes: Number($("cpMinutes").value || 15),
    description: $("cpDesc").value.trim(),
    target_age_groups: [$("ageSelect")?.value || "adult"],
    items,
  };
  const res = await fetch("/api/plans", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "创建失败" }));
    alert(err.detail || "创建失败");
    return;
  }
  $("createPlanForm").reset();
  $("cpItemsList").innerHTML = "";
  addCreatePlanItemRow("squat");
  $("createPlanCard").classList.add("hidden");
  showToast("自定义训练计划已保存！");
  await loadPlans();
}

// 动作百科库与热身拉伸
async function loadFitnessLibrary() {
  if (!fitState.library) {
    const res = await fetch("/api/fitness/library");
    fitState.library = await res.json();
  }
  renderLibraryFilters();
  renderLibraryGrid();
  renderWarmupCooldown();
}

function renderLibraryFilters() {
  const groups = fitState.library?.muscle_groups || [];
  $("libraryMuscleFilters").innerHTML = groups
    .map(
      (g) =>
        `<button class="filter-chip ${fitState.muscleFilter === g.id ? "active" : ""}" data-mg="${g.id}" type="button">${g.label}</button>`
    )
    .join("");
  document.querySelectorAll(".filter-chip").forEach((b) => {
    b.onclick = () => {
      fitState.muscleFilter = b.dataset.mg;
      renderLibraryFilters();
      renderLibraryGrid();
    };
  });
}

function renderLibraryGrid() {
  const prsByEx = {};
  for (const pr of fitState.dashboard?.prs || []) prsByEx[pr.exercise_id] = pr;

  const list = (fitState.library?.exercises || []).filter(
    (e) => fitState.muscleFilter === "all" || e.muscle_group === fitState.muscleFilter
  );
  $("libraryGrid").innerHTML = list
    .map((e) => {
      const pr = prsByEx[e.id];
      const prHtml = pr
        ? `<span class="tag tag-pr">PR: 最高 ${pr.best_score}分 · ${e.id === "plank" ? pr.max_hold_sec + "秒" : pr.max_reps + "次"}</span>`
        : `<span class="tag">暂未训练</span>`;
      const regText = e.regressions?.senior || e.regressions?.knee || e.regressions?.shoulder || "";
      return `
      <article class="card lib-card">
        <div class="lib-head">
          <div>
            <h3>${e.name}</h3>
            <div class="meta-tags" style="margin-top:4px;">
              <span class="tag tag-accent">${e.muscle_label}</span>
              <span class="tag">${e.difficulty}</span>
              <span class="tag">MET ${e.met}</span>
              ${prHtml}
            </div>
          </div>
          <button class="btn btn-xs btn-primary js-lib-train" data-ex="${e.id}" type="button">去练这个</button>
        </div>
        <div class="lib-svg-wrap">${setupSvg(e.id)}</div>
        <div class="lib-meta-line"><strong>目标肌群：</strong>${(e.target_muscles || []).join("、")} · <strong>器械：</strong>${e.equipment}</div>
        <div class="lib-meta-line"><strong>呼吸节奏：</strong>${e.breathing}</div>
        <ul class="lib-tips">${(e.tips || []).map((t) => `<li>${t}</li>`).join("")}</ul>
        <div class="lib-meta-line"><strong>常见错误：</strong>${(e.common_mistakes || []).join(" / ")}</div>
        ${regText ? `<div class="alert alert-warn" style="margin-top:2px;">护关节/银发降阶：${regText}</div>` : ""}
      </article>`;
    })
    .join("");

  document.querySelectorAll(".js-lib-train").forEach((b) => {
    b.onclick = () => {
      $("exerciseSelect").value = b.dataset.ex;
      updateSetupHint();
      switchTab("train");
      showToast(`已切换动作：${exerciseNameById(b.dataset.ex)}`);
    };
  });
}

function renderWarmupCooldown() {
  const draw = (items, prefix) =>
    items
      .map(
        (it, i) => `
      <div class="routine-item" id="${prefix}-${i}">
        <div>
          <strong>${i + 1}. ${it.title}</strong> <span class="tag">${it.target}</span>
          <div class="hist-sub">${it.cue}</div>
        </div>
        <span class="badge">${it.duration_sec}s</span>
      </div>`
      )
      .join("");
  $("warmupList").innerHTML = draw(fitState.library?.warmup || [], "wu");
  $("cooldownList").innerHTML = draw(fitState.library?.cooldown || [], "cd");
}

function stopWarmupRunner() {
  const wr = fitState.warmupRunner;
  if (wr.intervalId) clearInterval(wr.intervalId);
  wr.intervalId = null;
  wr.list = [];
  $("warmupRunnerBar").classList.add("hidden");
  document.querySelectorAll(".routine-item.active").forEach((n) => n.classList.remove("active"));
}

function startWarmupSequence(items, prefix) {
  stopWarmupRunner();
  if (!items.length) return;
  const wr = fitState.warmupRunner;
  wr.list = items;
  wr.prefix = prefix;
  wr.idx = 0;
  wr.loadStep = () => {
    document.querySelectorAll(".routine-item.active").forEach((n) => n.classList.remove("active"));
    const cur = wr.list[wr.idx];
    if (!cur) {
      stopWarmupRunner();
      showToast("热身/拉伸跟练已全部完成！");
      enqueueSpeech("引导完成，祝你训练愉快", "high");
      return;
    }
    wr.remaining = Number(cur.duration_sec || 30);
    $("warmupRunnerBar").classList.remove("hidden");
    $("wrTitle").textContent = `${wr.idx + 1}/${wr.list.length} · ${cur.title}`;
    $("wrCue").textContent = cur.cue;
    $("wrClock").textContent = fmtMMSS(wr.remaining);
    const el = document.getElementById(`${wr.prefix}-${wr.idx}`);
    if (el) el.classList.add("active");
    playBeep(920, 130);
    enqueueSpeech(`${cur.title}，${cur.duration_sec}秒，${cur.cue}`, "high");
  };
  wr.loadStep();
  wr.intervalId = setInterval(() => {
    wr.remaining -= 1;
    $("wrClock").textContent = fmtMMSS(wr.remaining);
    if (wr.remaining > 0 && wr.remaining <= 3) playBeep(740, 80);
    if (wr.remaining <= 0) {
      wr.idx += 1;
      wr.loadStep();
    }
  }, 1000);
}

// ==================== 4. 打卡与身体管理 Tab ====================
function renderRingSvg(pct, color, valueLabel, title, subLabel) {
  const r = 34;
  const c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = c * (1 - clamped / 100);
  return `
  <div class="ring-box">
    <svg width="84" height="84" viewBox="0 0 84 84">
      <circle cx="42" cy="42" r="${r}" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="8"/>
      <circle cx="42" cy="42" r="${r}" fill="none" stroke="${color}" stroke-width="8" stroke-linecap="round"
        stroke-dasharray="${c.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}" transform="rotate(-90 42 42)"/>
      <text x="42" y="46" text-anchor="middle" fill="currentColor" font-size="14" font-weight="700">${Math.round(clamped)}%</text>
    </svg>
    <strong>${valueLabel}</strong>
    <span>${title} · ${subLabel}</span>
  </div>`;
}

async function loadFitnessDashboard() {
  const pid = $("profileSelect")?.value || "default";
  const params = new URLSearchParams({
    profile_id: pid,
    year: String(fitState.calYear),
    month: String(fitState.calMonth),
  });
  const res = await fetch(`/api/fitness/dashboard?${params.toString()}`);
  const d = await res.json();
  fitState.dashboard = d;
  renderFitnessDashboard(d);
}

function renderFitnessDashboard(d) {
  const today = d.today || {};
  const goals = d.goals || {};
  const setPct = (Number(today.sets || 0) / Math.max(1, Number(goals.daily_sets || 4))) * 100;
  const kcalPct = (Number(today.calories || 0) / Math.max(1, Number(goals.daily_calories || 150))) * 100;
  const waterPct = (Number(today.water_ml || 0) / Math.max(1, Number(goals.daily_water_ml || 2000))) * 100;

  $("dailyRingsRow").innerHTML =
    renderRingSvg(setPct, "#22c55e", `${today.sets || 0} / ${goals.daily_sets} 组`, "今日训练", `${today.reps || 0} 次`) +
    renderRingSvg(kcalPct, "#f97316", `${today.calories || 0} kcal`, "今日燃脂", `目标 ${goals.daily_calories}`) +
    renderRingSvg(waterPct, "#3b82f6", `${today.water_ml || 0} ml`, "今日饮水", `目标 ${goals.daily_water_ml}`);

  $("waterValText").textContent = `${today.water_ml || 0} / ${goals.daily_water_ml || 2000} ml`;
  $("todayMoodSelect").value = today.mood || "";
  $("todayNoteInput").value = today.note || "";

  // 同步目标编辑表单
  $("goalSetsIn").value = goals.daily_sets ?? 4;
  $("goalKcalIn").value = goals.daily_calories ?? 150;
  $("goalWaterIn").value = goals.daily_water_ml ?? 2000;
  $("goalWeekDaysIn").value = goals.weekly_days ?? 4;
  $("goalWeightIn").value = goals.target_weight_kg ?? "";

  // 连续打卡 + 日历热力图
  const st = d.streaks || {};
  $("streakStrip").innerHTML = `
    <div class="streak-pill"><span>🔥 当前连打</span><strong>${st.current_streak || 0} 天</strong></div>
    <div class="streak-pill"><span>🏆 历史最长</span><strong>${st.longest_streak || 0} 天</strong></div>
    <div class="streak-pill"><span>📅 本周打卡</span><strong>${st.week_active_days || 0}/${goals.weekly_days || 4} 天</strong></div>
    <div class="streak-pill"><span>⚡ 累计消耗</span><strong>${d.totals?.calories || 0}</strong></div>
  `;
  const cal = d.calendar || { year: fitState.calYear, month: fitState.calMonth, leading_blanks: 0, days: [] };
  $("calMonthLabel").textContent = `${cal.year} 年 ${cal.month} 月`;
  const blanks = Array.from({ length: cal.leading_blanks || 0 }, () => `<div class="cal-cell blank"></div>`).join("");
  const cells = (cal.days || [])
    .map(
      (day) => `
      <div class="cal-cell lvl-${day.level} ${day.is_today ? "today" : ""}" data-date="${day.date}"
           data-sets="${day.sets}" data-reps="${day.reps}" data-kcal="${day.calories}">
        <span>${day.day}</span>
        ${day.sets > 0 ? `<small>${day.sets}组</small>` : ""}
      </div>`
    )
    .join("");
  $("calendarGrid").innerHTML = blanks + cells;
  document.querySelectorAll(".cal-cell:not(.blank)").forEach((c) => {
    c.onclick = () => {
      const sets = Number(c.dataset.sets);
      $("calDayDetail").textContent =
        sets > 0
          ? `${c.dataset.date}：完成 ${sets} 组训练，共 ${c.dataset.reps} 次/组，估算消耗 ${c.dataset.kcal} kcal`
          : `${c.dataset.date}：当日未记录训练，保持张弛有度也是好习惯`;
    };
  });

  // 身体数据与 BMI 健康评估
  const latest = d.body?.latest;
  const h = d.body?.health || {};
  const bmiColor = h.bmi_level === "ok" ? "#22c55e" : h.bmi_level === "danger" ? "#ef4444" : h.bmi_level === "warn" ? "#f59e0b" : "var(--muted)";
  $("bodyHealthSummary").innerHTML = `
    <div class="health-stat">
      <span>最新体重</span>
      <strong>${latest?.weight_kg != null ? latest.weight_kg + " kg" : "--"}</strong>
      <small>${goals.target_weight_kg ? "目标 " + goals.target_weight_kg + " kg" : latest?.recorded_date || "尚未记录"}</small>
    </div>
    <div class="health-stat">
      <span>BMI 指数</span>
      <strong style="color:${bmiColor}">${h.bmi ?? "--"}</strong>
      <small>${h.bmi_category || "--"}</small>
    </div>
    <div class="health-stat">
      <span>健康体重参考</span>
      <strong>${h.ideal_weight_range ? h.ideal_weight_range[0] + "~" + h.ideal_weight_range[1] : "--"}</strong>
      <small>单位 kg（中国标准）</small>
    </div>
    <div class="health-stat">
      <span>基础代谢 / 建议饮水</span>
      <strong>${h.bmr_est_kcal ? h.bmr_est_kcal + " kcal" : "--"}</strong>
      <small>建议每日 ${h.recommended_water_ml || 2000} ml</small>
    </div>
  `;
  if (latest?.height_cm && !$("bmHeight").value) $("bmHeight").value = latest.height_cm;
  renderWeightTrendSvg(d.body?.history || []);
  renderBodyHistoryTable(d.body?.history || []);

  // PR 个人最佳纪录榜
  const prs = d.prs || [];
  $("prList").innerHTML = prs.length
    ? prs
        .map(
          (pr) => `
      <div class="pr-row">
        <div>
          <strong>${pr.exercise_name}</strong>
          <div class="hist-sub">累计 ${pr.total_sets} 组 · ${pr.total_reps} 次/组 · 最近 ${(pr.last_trained || "").slice(0, 10)}</div>
        </div>
        <div class="pr-badges">
          <span class="tag tag-pr">最高 ${pr.best_score} 分</span>
          <span class="tag">${pr.exercise_id === "plank" ? "最长 " + pr.max_hold_sec + "s" : "单组最多 " + pr.max_reps + "次"}</span>
          ${pr.max_weight_kg > 0 ? `<span class="tag tag-accent">最大负重 ${pr.max_weight_kg}kg</span>` : ""}
          ${pr.max_volume_kg > 0 ? `<span class="tag">最大容量 ${pr.max_volume_kg}kg</span>` : ""}
        </div>
      </div>`
        )
        .join("")
    : `<div class="empty-report">完成任意动作检测后，此处将自动记录你的各项个人最佳纪录（PR）。</div>`;

  // 10 枚成就徽章
  const badges = d.badges || [];
  const unlockedCnt = badges.filter((b) => b.unlocked).length;
  $("badgesCountBadge").textContent = `${unlockedCnt} / ${badges.length} 已解锁`;
  $("badgesGrid").innerHTML = badges
    .map(
      (b) => `
    <div class="badge-card ${b.unlocked ? "unlocked" : ""}">
      <div class="badge-top">
        <span class="badge-icon">${b.icon}</span>
        <div>
          <div class="badge-name">${b.name}</div>
          <div class="badge-desc">${b.unlocked ? "已解锁 ✓" : `${b.progress}/${b.target} (${b.pct}%)`}</div>
        </div>
      </div>
      <div class="badge-desc">${b.desc}</div>
      <div class="badge-bar"><div class="badge-bar-fill" style="width:${b.pct}%"></div></div>
    </div>`
    )
    .join("");
}

function renderWeightTrendSvg(history) {
  const pts = history.filter((x) => x.weight_kg != null);
  const el = $("weightTrendChart");
  if (!pts.length) {
    el.innerHTML = `<div class="empty-report">在左侧记录 1 条以上体重数据后，这里将绘制你的体重变化曲线。</div>`;
    return;
  }
  const w = 520;
  const h = 165;
  const pad = { l: 42, r: 16, t: 16, b: 26 };
  const vals = pts.map((p) => Number(p.weight_kg));
  const minV = Math.floor(Math.min(...vals) - 1.5);
  const maxV = Math.ceil(Math.max(...vals) + 1.5);
  const span = Math.max(2, maxV - minV);
  const sx = (i) => pad.l + (pts.length === 1 ? (w - pad.l - pad.r) / 2 : (i / (pts.length - 1)) * (w - pad.l - pad.r));
  const sy = (v) => pad.t + (1 - (v - minV) / span) * (h - pad.t - pad.b);

  const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(Number(p.weight_kg)).toFixed(1)}`).join(" ");
  const dots = pts
    .map((p, i) => {
      const cx = sx(i).toFixed(1);
      const cy = sy(Number(p.weight_kg)).toFixed(1);
      return `<circle cx="${cx}" cy="${cy}" r="4" fill="#3b82f6"><title>${p.recorded_date}: ${p.weight_kg}kg (BMI ${p.bmi ?? "--"})</title></circle>
        <text x="${cx}" y="${(Number(cy) - 8).toFixed(1)}" font-size="10" fill="currentColor" text-anchor="middle">${p.weight_kg}</text>`;
    })
    .join("");
  const grid = [minV, (minV + maxV) / 2, maxV]
    .map((v) => {
      const y = sy(v).toFixed(1);
      return `<line x1="${pad.l}" y1="${y}" x2="${w - pad.r}" y2="${y}" stroke="rgba(148,163,184,0.2)" stroke-dasharray="3 3"/>
        <text x="${pad.l - 6}" y="${(Number(y) + 3).toFixed(1)}" font-size="10" fill="#94a3b8" text-anchor="end">${v.toFixed(1)}</text>`;
    })
    .join("");
  el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${grid}
    <path d="${path}" fill="none" stroke="#3b82f6" stroke-width="2.5" stroke-linejoin="round"/>
    ${dots}
    <text x="${pad.l}" y="${h - 6}" font-size="10" fill="#94a3b8">${pts[0].recorded_date}</text>
    <text x="${w - pad.r}" y="${h - 6}" font-size="10" fill="#94a3b8" text-anchor="end">${pts[pts.length - 1].recorded_date}</text>
  </svg>`;
}

function renderBodyHistoryTable(history) {
  const rows = [...history].reverse().slice(0, 12);
  $("bodyHistoryTable").innerHTML = rows.length
    ? `<thead><tr><th>日期</th><th>体重</th><th>BMI</th><th>体脂</th><th>腰围</th><th>心率</th><th></th></tr></thead><tbody>` +
      rows
        .map(
          (r) => `<tr>
        <td>${r.recorded_date}</td>
        <td>${r.weight_kg ?? "--"}</td>
        <td>${r.bmi ?? "--"}</td>
        <td>${r.body_fat_pct != null ? r.body_fat_pct + "%" : "--"}</td>
        <td>${r.waist_cm ?? "--"}</td>
        <td>${r.resting_hr ?? "--"}</td>
        <td><button class="btn btn-xs btn-ghost js-del-bm" data-id="${r.id}" type="button">删</button></td>
      </tr>`
        )
        .join("") +
      `</tbody>`
    : `<tbody><tr><td style="color:var(--muted)">暂无身体指标记录</td></tr></tbody>`;
  document.querySelectorAll(".js-del-bm").forEach((b) => {
    b.onclick = async () => {
      await fetch(`/api/body-metrics/${b.dataset.id}`, { method: "DELETE" });
      loadFitnessDashboard();
    };
  });
}

window.onSwitchFitnessTab = (name) => {
  if (name === "plans") {
    loadPlans();
    loadFitnessLibrary();
    loadFitnessDashboard();
  } else if (name === "fitness") {
    loadFitnessDashboard();
  }
};

// ==================== 初始化事件绑定 ====================
window.addEventListener("DOMContentLoaded", () => {
  const todayIso = localTodayIso();
  if ($("bmDate")) $("bmDate").value = todayIso;

  // 计时器按钮
  updateTimerUI();
  document.querySelectorAll(".js-rest-preset").forEach((b) => {
    b.onclick = () => startRestTimer(Number(b.dataset.sec), false);
  });
  $("timerPlus15Btn").onclick = () => {
    fitState.timer.remaining += 15;
    updateTimerUI();
  };
  $("timerStartPauseBtn").onclick = () => {
    if (fitState.timer.running) {
      stopTimerInterval();
      updateTimerUI();
    } else if (fitState.timer.mode === "rest") {
      startRestTimer(null, false);
    } else {
      fitState.timer.running = true;
      fitState.timer.intervalId = setInterval(tickTimer, 1000);
      updateTimerUI();
    }
  };
  $("timerResetBtn").onclick = () => {
    stopTimerInterval();
    fitState.timer.mode = "rest";
    fitState.timer.remaining = fitState.timer.defaultSec;
    updateTimerUI();
  };
  $("toggleHiitBtn").onclick = () => $("hiitPanel").classList.toggle("hidden");
  $("hiitStartBtn").onclick = startHiitTimer;

  // 课程跟练控制按钮
  $("prMarkSetDoneBtn").onclick = () => advancePlanStep(null, false);
  $("prNextStepBtn").onclick = () => advancePlanStep(null, true);
  $("prExitBtn").onclick = () => {
    fitState.activePlan = null;
    renderPlanRunner();
    showToast("已退出当前课程跟练");
  };
  $("closePlanCompleteBtn").onclick = () => $("planCompleteModal").classList.add("hidden");

  // 训练计划子页切换与自定义计划
  document.querySelectorAll(".subtab-btn").forEach((b) => {
    b.onclick = () => activateSubtab(b.dataset.subtab);
  });
  $("toggleCreatePlanBtn").onclick = () => {
    const card = $("createPlanCard");
    card.classList.toggle("hidden");
    if (!card.classList.contains("hidden") && !$("cpItemsList").children.length) {
      addCreatePlanItemRow("squat");
      addCreatePlanItemRow("pushup");
    }
  };
  $("cpAddItemBtn").onclick = () => addCreatePlanItemRow("squat");
  $("cpCancelBtn").onclick = () => $("createPlanCard").classList.add("hidden");
  $("createPlanForm").onsubmit = submitCreatePlanForm;

  // 热身/拉伸跟练按钮
  $("startWarmupBtn").onclick = () => startWarmupSequence(fitState.library?.warmup || [], "wu");
  $("startCooldownBtn").onclick = () => startWarmupSequence(fitState.library?.cooldown || [], "cd");
  $("wrNextBtn").onclick = () => {
    if (fitState.warmupRunner.list.length && fitState.warmupRunner.loadStep) {
      fitState.warmupRunner.idx += 1;
      fitState.warmupRunner.loadStep();
    }
  };
  $("wrStopBtn").onclick = stopWarmupRunner;

  // 打卡与身体数据按钮
  $("refreshFitnessBtn").onclick = loadFitnessDashboard;
  $("toggleGoalsBtn").onclick = () => $("goalsEditBox").classList.toggle("hidden");
  $("saveGoalsBtn").onclick = async () => {
    const wVal = $("goalWeightIn").value.trim();
    await fetch("/api/fitness/goals", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profile_id: $("profileSelect")?.value || "default",
        daily_sets: Number($("goalSetsIn").value || 4),
        daily_calories: Number($("goalKcalIn").value || 150),
        daily_water_ml: Number($("goalWaterIn").value || 2000),
        weekly_days: Number($("goalWeekDaysIn").value || 4),
        target_weight_kg: wVal ? Number(wVal) : null,
      }),
    });
    $("goalsEditBox").classList.add("hidden");
    showToast("每日训练目标已保存");
    loadFitnessDashboard();
  };

  document.querySelectorAll(".js-water-btn").forEach((b) => {
    b.onclick = async () => {
      const delta = Number(b.dataset.delta);
      await fetch("/api/fitness/water", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile_id: $("profileSelect")?.value || "default", delta_ml: delta }),
      });
      loadFitnessDashboard();
    };
  });

  $("saveCheckinNoteBtn").onclick = async () => {
    await fetch("/api/fitness/checkin", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profile_id: $("profileSelect")?.value || "default",
        mood: $("todayMoodSelect").value,
        note: $("todayNoteInput").value.trim(),
      }),
    });
    showToast("今日状态与日记已保存");
    loadFitnessDashboard();
  };

  $("calPrevBtn").onclick = () => {
    fitState.calMonth -= 1;
    if (fitState.calMonth < 1) { fitState.calMonth = 12; fitState.calYear -= 1; }
    loadFitnessDashboard();
  };
  $("calNextBtn").onclick = () => {
    fitState.calMonth += 1;
    if (fitState.calMonth > 12) { fitState.calMonth = 1; fitState.calYear += 1; }
    loadFitnessDashboard();
  };

  $("bodyMetricForm").onsubmit = async (ev) => {
    ev.preventDefault();
    const num = (id) => {
      const v = $(id).value.trim();
      return v === "" ? null : Number(v);
    };
    const payload = {
      profile_id: $("profileSelect")?.value || "default",
      recorded_date: $("bmDate").value || todayIso,
      weight_kg: num("bmWeight"),
      height_cm: num("bmHeight"),
      body_fat_pct: num("bmFat"),
      waist_cm: num("bmWaist"),
      resting_hr: num("bmHr") != null ? Math.round(num("bmHr")) : null,
    };
    const res = await fetch("/api/body-metrics", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "保存失败" }));
      alert(err.detail || "请至少填写一项身体数据");
      return;
    }
    $("bmWeight").value = "";
    $("bmFat").value = "";
    $("bmWaist").value = "";
    $("bmHr").value = "";
    showToast("身体数据已记录并更新 BMI");
    loadFitnessDashboard();
  };
});
