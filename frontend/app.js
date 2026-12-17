const $ = (id) => document.getElementById(id);

const state = {
  config: null,
  ws: null,
  reports: [],
  historyList: [],
  selectedHistoryId: null,
  profiles: [],
  insights: null,
  toastTimer: null,
  speechQueue: [],
  speaking: false,
  suggestedAge: null,
  desktop: null,
  lightboxFile: null,
};

const PHASE_CN = {
  idle: "空闲",
  ready: "准备就绪",
  standing: "站立准备",
  descending: "下放/下蹲中",
  ascending: "发力推起/拉起中",
  going: "动作进行中",
  returning: "还原控制中",
  holding: "支撑中",
};

const STATUS_CN = {
  pass: "达标",
  warning: "注意",
  error: "需改进",
  not_visible: "视角不可见",
  unchecked: "未看图检查",
};

// -------------------- 机位摆拍示意图（Inline SVG） --------------------
function setupSvg(exId) {
  const cam = `<g transform="translate(22,72)"><rect x="0" y="0" width="28" height="20" rx="4" fill="#3b82f6"/><polygon points="28,6 38,1 38,19 28,14" fill="#60a5fa"/><line x1="42" y1="10" x2="72" y2="10" stroke="#60a5fa" stroke-width="2" stroke-dasharray="4 3"/><polygon points="72,10 66,6 66,14" fill="#60a5fa"/></g>`;
  if (exId === "plank" || exId === "pushup") {
    return `<svg width="240" height="120" viewBox="0 0 240 120">${cam}
      <line x1="85" y1="96" x2="215" y2="96" stroke="#475569" stroke-width="2"/>
      <circle cx="105" cy="64" r="9" fill="#22c55e"/>
      <line x1="114" y1="68" x2="195" y2="90" stroke="#22c55e" stroke-width="6" stroke-linecap="round"/>
      <line x1="112" y1="68" x2="108" y2="94" stroke="#94a3b8" stroke-width="4" stroke-linecap="round"/>
      <text x="150" y="24" fill="#93c5fd" font-size="11" text-anchor="middle">侧面 90° 拍摄 · 全身入镜</text>
    </svg>`;
  }
  if (exId === "lateral_raise" || exId === "overhead_press" || exId === "pullup") {
    const bar = exId === "pullup"
      ? `<line x1="95" y1="22" x2="185" y2="22" stroke="#94a3b8" stroke-width="4"/><line x1="118" y1="22" x2="122" y2="48" stroke="#22c55e" stroke-width="4"/><line x1="162" y1="22" x2="158" y2="48" stroke="#22c55e" stroke-width="4"/>`
      : `<line x1="126" y1="52" x2="96" y2="52" stroke="#22c55e" stroke-width="4" stroke-linecap="round"/><line x1="154" y1="52" x2="184" y2="52" stroke="#22c55e" stroke-width="4" stroke-linecap="round"/>`;
    const note = exId === "pullup" ? "正/背面拍摄 · 仰拍自动校准" : "正面拍摄 · 双臂对称展开入镜";
    return `<svg width="240" height="120" viewBox="0 0 240 120">${cam}
      <circle cx="140" cy="38" r="9" fill="#22c55e"/>
      <rect x="128" y="48" width="24" height="34" rx="6" fill="#22c55e"/>
      ${bar}
      <line x1="133" y1="82" x2="131" y2="108" stroke="#22c55e" stroke-width="5" stroke-linecap="round"/>
      <line x1="147" y1="82" x2="149" y2="108" stroke="#22c55e" stroke-width="5" stroke-linecap="round"/>
      <text x="145" y="14" fill="#93c5fd" font-size="11" text-anchor="middle">${note}</text>
    </svg>`;
  }
  // 侧面站姿类：squat, lunge, bicep_curl, rdl
  return `<svg width="240" height="120" viewBox="0 0 240 120">${cam}
    <line x1="90" y1="108" x2="210" y2="108" stroke="#475569" stroke-width="2"/>
    <circle cx="148" cy="30" r="9" fill="#22c55e"/>
    <line x1="148" y1="40" x2="155" y2="70" stroke="#22c55e" stroke-width="6" stroke-linecap="round"/>
    <line x1="155" y1="70" x2="140" y2="88" stroke="#22c55e" stroke-width="5" stroke-linecap="round"/>
    <line x1="140" y1="88" x2="148" y2="106" stroke="#22c55e" stroke-width="5" stroke-linecap="round"/>
    <text x="150" y="15" fill="#93c5fd" font-size="11" text-anchor="middle">侧面 90° 拍摄 · 留出头脚边距</text>
  </svg>`;
}

// -------------------- 优先级语音教练队列（桌面优先原生 Windows SAPI） --------------------
function enqueueSpeech(text, priority = "normal") {
  if (!$("ttsChk").checked || !text) return;
  if (state.desktop?.native_tts && window.pywebview?.api?.speak) {
    const slow = $("ageSelect").value === "senior" || $("modeSelect").value === "gentle";
    window.pywebview.api.speak(text, slow ? -1 : 1, priority === "high");
    return;
  }
  if (!("speechSynthesis" in window)) return;
  if (priority === "high") {
    state.speechQueue = state.speechQueue.filter((item) => item.priority === "high");
  } else if (state.speechQueue.length >= 2) {
    return;
  }
  state.speechQueue.push({ text, priority });
  pumpSpeechQueue();
}

function pumpSpeechQueue() {
  if (state.speaking || !state.speechQueue.length) return;
  const item = state.speechQueue.shift();
  state.speaking = true;
  const u = new SpeechSynthesisUtterance(item.text);
  u.lang = "zh-CN";
  const age = $("ageSelect").value;
  const mode = $("modeSelect").value;
  u.rate = age === "senior" || mode === "gentle" ? 0.9 : 1.08;
  u.onend = () => { state.speaking = false; pumpSpeechQueue(); };
  u.onerror = () => { state.speaking = false; pumpSpeechQueue(); };
  window.speechSynthesis.speak(u);
}

function speakNow(text) {
  if (!text) return;
  if (state.desktop?.native_tts && window.pywebview?.api?.speak) {
    const slow = $("ageSelect").value === "senior" || $("modeSelect").value === "gentle";
    window.pywebview.api.speak(text, slow ? -1 : 1, true);
    return;
  }
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  state.speechQueue = [];
  state.speaking = false;
  enqueueSpeech(text, "high");
}

function openLightbox(url, caption, fname) {
  state.lightboxFile = fname || null;
  $("lightboxImg").src = url;
  $("lightboxCaption").textContent = caption || "关键帧拼图预览";
  $("lightboxOpenSysBtn").classList.toggle("hidden", !(state.desktop?.is_desktop && fname));
  $("lightboxModal").classList.remove("hidden");
}

function closeLightbox() {
  $("lightboxModal").classList.add("hidden");
  $("lightboxImg").src = "";
}

async function initDesktopBridge() {
  if (!window.pywebview?.api?.get_desktop_info) return;
  try {
    state.desktop = await window.pywebview.api.get_desktop_info();
  } catch {
    return;
  }
  if (!state.desktop?.is_desktop) return;
  $("openOutputsBtn").classList.remove("hidden");
  $("saveEnvBtn").classList.remove("hidden");
  $("videoPickerLabel").textContent = "或选择本机视频";
  $("videoUpload").classList.add("hidden");
  $("nativePickVideoBtn").classList.remove("hidden");
}

function showToast(text) {
  const el = $("liveToast");
  el.textContent = text;
  el.classList.remove("hidden");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.add("hidden"), 3500);
}

function setRunningUI(running) {
  $("statusDot").classList.toggle("live", running);
  $("startBtn").disabled = running;
  $("finishSetBtn").disabled = !running;
  $("stopBtn").disabled = !running;
  const ageDisabled = $("privDisableAgeChk").checked || !state.config?.age_estimator_available;
  $("snapAgeBtn").disabled = !running || ageDisabled;
  if (!running) $("fpsBadge").textContent = "FPS: --";
}

function selectedJoints(boxId) {
  return [...document.querySelectorAll(`#${boxId} input[type="checkbox"]:checked`)].map((c) => c.value);
}

function setJointCheckboxes(boxId, joints) {
  const set = new Set(joints || []);
  document.querySelectorAll(`#${boxId} input[type="checkbox"]`).forEach((cb) => {
    cb.checked = set.has(cb.value);
    cb.closest(".joint-chip")?.classList.toggle("active", cb.checked);
  });
}

function renderJointChips(boxId, joints) {
  const box = $(boxId);
  box.innerHTML = (joints || [])
    .map((j) => `<label class="joint-chip"><input type="checkbox" value="${j.id}" /> ${j.label}</label>`)
    .join("");
  box.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
    cb.onchange = () => {
      cb.closest(".joint-chip")?.classList.toggle("active", cb.checked);
      if (boxId === "protectJointsBox") refreshEffectiveProfilePreview();
    };
  });
}

async function refreshEffectiveProfilePreview() {
  const ageGroup = $("ageSelect").value;
  const mode = $("modeSelect").value;
  const protectJoints = selectedJoints("protectJointsBox");
  const res = await fetch("/api/profile/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ age_group: ageGroup, mode, protect_joints: protectJoints }),
  });
  if (!res.ok) return;
  const prof = await res.json();
  const th = prof.thresholds || {};
  const rules = (prof.safety_rules || []).slice(0, 4).join("；");
  const jTxt = (prof.protect_joint_labels || []).join("、") || "无";
  $("ageRuleBox").innerHTML =
    `<strong>${prof.label} · ${prof.mode_label}</strong>（保护关节：${jTxt}）· 语气：${prof.tone}<br/>` +
    `生效阈值：深蹲≤${th.squat_pass_knee_angle}° | 俯卧撑≤${th.pushup_pass_elbow_angle}° | RDL折髋≤${th.rdl_pass_hip_angle}° | 引体≤${th.pullup_pass_elbow_angle}° | 侧平举 ${th.lateral_pass_abduction_deg}°~${th.lateral_max_abduction_deg}°` +
    (rules ? `<br/>安全边界：${rules}` : "");
}

function updateSetupHint() {
  if (!state.config) return;
  const ex = state.config.exercises.find((e) => e.id === $("exerciseSelect").value);
  if (!ex) return;
  $("setupHintTitle").textContent = `${ex.name}（推荐机位：${ex.camera_view === "side" ? "侧面" : "正面"}）`;
  $("setupHintText").textContent = ex.setup_hint || "";
  const svg = setupSvg(ex.id);
  $("setupDiagram").innerHTML = svg;
  $("sideSetupDiagram").innerHTML = svg;
  $("sideSetupCaption").textContent = ex.setup_hint || "";
}

function updateLlmBadge() {
  const tierId = $("llmTierSelect").value;
  const tier = (state.config?.llm_tiers || []).find((t) => t.id === tierId);
  const badge = $("llmBadge");
  if (!tier) return;
  if (tierId === "offline_rule") {
    badge.textContent = "纯离线规则模式";
    badge.classList.remove("ok");
  } else if (tier.configured || $("llmApiKey").value.trim()) {
    badge.textContent = `${tier.label.split("（")[0]} (${$("llmModel").value.trim() || tier.model})`;
    badge.classList.add("ok");
  } else {
    badge.textContent = `${tier.label.split("（")[0]} · 未填Key自动回退离线`;
    badge.classList.remove("ok");
  }
}

function syncProfileSelectors() {
  const pfSel = $("profileSelect");
  pfSel.innerHTML = state.profiles.map((p) => `<option value="${p.id}">${p.name}</option>`).join("");
  const current = state.profiles.find((p) => p.id === pfSel.value) || state.profiles[0];
  if (current) applyProfileToControls(current);
}

function applyProfileToControls(p) {
  $("profileSelect").value = p.id;
  $("ageSelect").value = p.age_group;
  $("modeSelect").value = p.mode;
  setJointCheckboxes("protectJointsBox", p.protect_joints);
  refreshEffectiveProfilePreview();
}

async function loadConfig() {
  const res = await fetch("/api/config");
  const cfg = await res.json();
  state.config = cfg;
  state.profiles = cfg.profiles || [];

  $("exerciseSelect").innerHTML = cfg.exercises
    .map((e) => `<option value="${e.id}">${e.name}（${e.camera_view === "side" ? "侧面" : "正面"}）</option>`)
    .join("");
  $("poseBackendSelect").innerHTML = (cfg.pose_backends || [])
    .map((b) => `<option value="${b.id}" ${b.available ? "" : "disabled"}>${b.label}${b.available ? "" : " [未下载]"}</option>`)
    .join("");
  $("llmTierSelect").innerHTML = (cfg.llm_tiers || [])
    .map((t) => `<option value="${t.id}" ${t.id === "cloud_fast" ? "selected" : ""}>${t.label}</option>`)
    .join("");

  const ageOpts = cfg.age_groups
    .map((a) => `<option value="${a.id}" ${a.id === "adult" ? "selected" : ""}>${a.label}</option>`)
    .join("");
  $("ageSelect").innerHTML = ageOpts;
  $("pfAgeGroup").innerHTML = ageOpts;

  const modeOpts = (cfg.modes || [])
    .map((m) => `<option value="${m.id}">${m.label}（${m.desc}）</option>`)
    .join("");
  $("modeSelect").innerHTML = modeOpts;
  $("pfMode").innerHTML = modeOpts;

  renderJointChips("protectJointsBox", cfg.joint_protections);
  renderJointChips("pfJointsBox", cfg.joint_protections);

  const exAllOpts = `<option value="">全部动作</option>` +
    cfg.exercises.map((e) => `<option value="${e.id}">${e.name}</option>`).join("");
  $("histExerciseFilter").innerHTML = exAllOpts;
  $("insExerciseFilter").innerHTML = exAllOpts;
  $("histAgeFilter").innerHTML =
    `<option value="">全部年龄段</option>` +
    cfg.age_groups.map((a) => `<option value="${a.id}">${a.label}</option>`).join("");

  const sources = [`<option value="camera:0">本地摄像头 (camera:0)</option>`];
  for (const s of cfg.samples || []) {
    sources.push(`<option value="${s.source}">示例视频：${s.name}</option>`);
  }
  $("sourceSelect").innerHTML = sources.join("");

  const defTier = (cfg.llm_tiers || []).find((t) => t.id === "cloud_fast");
  if (defTier) {
    $("llmBaseUrl").value = defTier.base_url || "";
    $("llmModel").value = defTier.model || "";
  }
  updateLlmBadge();

  if (!cfg.age_estimator_available) {
    $("autoAgeChk").disabled = true;
    $("autoAgeChk").title = "年龄预估模型未就绪";
  }

  syncProfileSelectors();
  renderProfilesTab();
  updateSetupHint();
}

function renderGridsHtml(report) {
  const reps = report.representatives || [];
  const files = report.grid_files || (report.grid_file ? [report.grid_file] : []);
  if (!files.length) {
    return `<div class="drawer-note">已开启“不保存本地图片”隐私模式，未在磁盘生成拼图文件。</div>`;
  }
  return files
    .map((fname, idx) => {
      const url = `/outputs/${encodeURIComponent(fname)}`;
      const rep = reps[idx];
      const cap = rep
        ? `拼图 ${idx + 1}（第 ${rep.index} 次 · ${rep.selection_reason || "代表动作"}）`
        : `拼图 ${idx + 1}`;
      return `<div><div class="grid-caption">${cap}</div><img class="grid-img js-zoom-grid" src="${url}" data-url="${url}" data-cap="${cap.replace(/"/g, "&quot;")}" data-file="${fname.replace(/"/g, "&quot;")}" alt="${cap}" /></div>`;
    })
    .join("");
}

function renderChecklistHtml(list) {
  return (list || [])
    .map(
      (c) => `
      <div class="chk-row">
        <span class="st st-${c.status}">${STATUS_CN[c.status] || c.status}</span>
        <strong>${c.name || c.id}</strong>
        <span>${c.evidence || ""}</span>
      </div>`
    )
    .join("");
}

function renderIssuesHtml(issues) {
  return issues?.length
    ? issues
        .map(
          (it) => `
        <div class="issue-item">
          <strong>${it.issue}</strong>
          <div class="issue-cue">改进口令：${it.cue}</div>
          ${it.why ? `<div class="issue-why">原因：${it.why}</div>` : ""}
        </div>`
        )
        .join("")
    : `<div class="issue-item" style="border-left-color:#22c55e"><strong>未发现明显问题</strong><div class="issue-why">继续保持当前动作质量。</div></div>`;
}

function renderReport(report) {
  if (!report || !report.diagnosis) return;
  $("reportEmpty").classList.add("hidden");
  $("reportBody").classList.remove("hidden");

  const d = report.diagnosis;
  const scEl = $("rScore");
  scEl.textContent = d.score;
  scEl.className = "score-circle" + (d.score < 60 ? " low" : d.score < 85 ? " mid" : "");

  $("rSourceTag").textContent =
    report.source === "llm" ? `VLM: ${report.model} (${report.latency_ms}ms)` : "离线规则诊断";
  $("rBackendTag").textContent = report.pose_backend || "mediapipe_full";
  $("rAgeTag").textContent = report.age_label || report.age_group;
  $("rModeTag").textContent = report.mode_label || report.mode || "日常标准";
  $("rViewTag").textContent = `机位: ${report.view}`;

  const fit = report.fitness || {};
  if (fit.calories > 0 || fit.weight_kg > 0) {
    const parts = [];
    if (fit.calories > 0) parts.push(`🔥 ${fit.calories} kcal`);
    if (fit.weight_kg > 0) parts.push(`🏋️ ${fit.weight_kg}kg (容量 ${fit.volume_kg}kg)`);
    $("rKcalTag").textContent = parts.join(" · ");
    $("rKcalTag").classList.remove("hidden");
  } else {
    $("rKcalTag").classList.add("hidden");
  }
  if (Array.isArray(fit.new_prs) && fit.new_prs.length) {
    $("rPrTag").textContent = `🎉 新纪录 PR：${fit.new_prs.join(" / ")}`;
    $("rPrTag").classList.remove("hidden");
  } else {
    $("rPrTag").classList.add("hidden");
  }

  const cc = report.cost_compression;
  if (cc && cc.total_reps > 1) {
    $("rCostTag").textContent = `智能抽样 ${cc.analyzed_reps}/${cc.total_reps} 次（省 ${Math.round(cc.saved_ratio * 100)}%）`;
    $("rCostTag").classList.remove("hidden");
  } else {
    $("rCostTag").classList.add("hidden");
  }

  $("rSummary").textContent = d.summary || "";
  $("rVoiceText").textContent = d.voice_feedback ? `“${d.voice_feedback}”` : "";

  if (report.error) {
    $("rSafetyBox").textContent = `大模型调用失败已自动回退离线规则：${report.error}`;
    $("rSafetyBox").classList.remove("hidden");
  } else if (d.safety_note) {
    $("rSafetyBox").textContent = `安全提醒：${d.safety_note}`;
    $("rSafetyBox").classList.remove("hidden");
  } else {
    $("rSafetyBox").classList.add("hidden");
  }

  if (d.regression_suggestion) {
    $("rRegressionBox").textContent = `降阶替代建议：${d.regression_suggestion}`;
    $("rRegressionBox").classList.remove("hidden");
  } else {
    $("rRegressionBox").classList.add("hidden");
  }

  $("rGridsContainer").innerHTML = renderGridsHtml(report);
  $("rIssuesList").innerHTML = renderIssuesHtml(d.top_issues);
  $("rChecklist").innerHTML = renderChecklistHtml(d.checklist);
  $("rMetricsJson").textContent = JSON.stringify(
    {
      protect_joints: report.protect_joint_labels,
      representatives: report.representatives,
      set_summary: report.set_summary,
    },
    null,
    2
  );
}

function refreshReportSelect() {
  $("reportHistorySelect").innerHTML = state.reports
    .map((r, i) => `<option value="${i}">第${r.set_index}组 · ${r.exercise_name} (${r.diagnosis?.score ?? "--"}分)</option>`)
    .join("");
}

function handleFrame(msg) {
  setRunningUI(true);
  if (msg.image) {
    $("liveImg").src = "data:image/jpeg;base64," + msg.image;
    $("liveImg").classList.remove("hidden");
    $("stagePlaceholder").classList.add("hidden");
  }
  $("fpsBadge").textContent = `FPS: ${msg.fps ?? "--"} · ${msg.infer_ms ?? "--"}ms`;

  const fr = msg.framing || {};
  const fEl = $("framingPill");
  if (fr.ready) {
    fEl.textContent = (fr.hints && fr.hints[0]) || `机位就绪（${fr.view_name || fr.view}）`;
    fEl.className = "framing-pill ok";
  } else {
    fEl.textContent = (fr.hints && fr.hints[0]) || "请调整站位";
    fEl.className = "framing-pill warn";
  }

  const az = msg.analyzer || {};
  const m = az.metrics || {};
  $("phasePill").textContent = `动作阶段：${PHASE_CN[az.phase] || az.phase || "--"}`;
  $("mSetCount").textContent = az.set_count ?? 0;

  if (msg.exercise === "plank") {
    $("mTotalCount").textContent = `${az.best_hold_sec ?? 0}s`;
    $("mLabel3").textContent = "当前支撑";
    $("mPrimaryLabel").textContent = `${az.hold_sec ?? 0}s`;
    $("mLabel4").textContent = "身体直线角";
    $("mPrimaryAngle").textContent = m.body_angle != null ? `${m.body_angle}°` : "--";
    $("mLabel5").textContent = "髋偏移";
    $("mSecondaryMetric").textContent = m.hip_offset != null ? `${m.hip_offset}` : "--";
  } else if (msg.exercise === "lateral_raise") {
    $("mTotalCount").textContent = az.total_count ?? 0;
    $("mLabel3").textContent = "半程未计";
    $("mPrimaryLabel").textContent = `${az.partial_count ?? 0}`;
    $("mLabel4").textContent = "手臂外展";
    $("mPrimaryAngle").textContent = m.arm_abduction != null ? `${m.arm_abduction}°` : "--";
    $("mLabel5").textContent = "左右差";
    $("mSecondaryMetric").textContent = m.asymmetry != null ? `${m.asymmetry}°` : "--";
  } else if (["overhead_press", "bicep_curl", "pushup", "pullup"].includes(msg.exercise)) {
    $("mTotalCount").textContent = az.total_count ?? 0;
    $("mLabel3").textContent = "半程未计";
    $("mPrimaryLabel").textContent = `${az.partial_count ?? 0}`;
    $("mLabel4").textContent = "肘关节角";
    $("mPrimaryAngle").textContent = m.elbow_angle != null ? `${m.elbow_angle}°` : "--";
    $("mLabel5").textContent =
      msg.exercise === "pushup" ? "髋偏移" : msg.exercise === "bicep_curl" ? "大臂前摆" : msg.exercise === "pullup" ? "过杠高度" : "左右差";
    const aux =
      msg.exercise === "pushup" ? m.hip_offset :
      msg.exercise === "bicep_curl" ? m.upper_arm_swing :
      msg.exercise === "pullup" ? m.chin_ratio : m.asymmetry;
    $("mSecondaryMetric").textContent = aux != null ? `${aux}${msg.exercise === "pushup" || msg.exercise === "pullup" ? "" : "°"}` : "--";
  } else if (msg.exercise === "rdl") {
    $("mTotalCount").textContent = az.total_count ?? 0;
    $("mLabel3").textContent = "半程未计";
    $("mPrimaryLabel").textContent = `${az.partial_count ?? 0}`;
    $("mLabel4").textContent = "折髋角";
    $("mPrimaryAngle").textContent = m.hip_angle != null ? `${m.hip_angle}°` : "--";
    $("mLabel5").textContent = "膝关节角";
    $("mSecondaryMetric").textContent = m.knee_angle != null ? `${m.knee_angle}°` : "--";
  } else if (msg.exercise === "lunge") {
    $("mTotalCount").textContent = az.total_count ?? 0;
    $("mLabel3").textContent = "半程未计";
    $("mPrimaryLabel").textContent = `${az.partial_count ?? 0}`;
    $("mLabel4").textContent = "前腿膝角";
    $("mPrimaryAngle").textContent = m.front_knee_angle != null ? `${m.front_knee_angle}°` : "--";
    $("mLabel5").textContent = "躯干前倾";
    $("mSecondaryMetric").textContent = m.torso_lean != null ? `${m.torso_lean}°` : "--";
  } else {
    $("mTotalCount").textContent = az.total_count ?? 0;
    $("mLabel3").textContent = "半程未计";
    $("mPrimaryLabel").textContent = `${az.partial_count ?? 0}`;
    $("mLabel4").textContent = "膝关节角";
    $("mPrimaryAngle").textContent = m.knee_angle != null ? `${m.knee_angle}°` : "--";
    $("mLabel5").textContent = "躯干前倾";
    $("mSecondaryMetric").textContent = m.torso_lean != null ? `${m.torso_lean}°` : "--";
  }

  for (const ev of msg.events || []) {
    if (ev.type === "rep") {
      showToast(`第 ${ev.data.set_count} 次 · 局部评分 ${ev.data.score}`);
      enqueueSpeech(String(ev.data.set_count), "normal");
    } else if (ev.type === "hint") {
      showToast(ev.data.text);
      enqueueSpeech(ev.data.text, "high");
    } else if (ev.type === "high_risk_alert") {
      $("highRiskText").textContent = ev.data.text;
      $("highRiskBanner").classList.remove("hidden");
      enqueueSpeech(ev.data.text, "high");
    } else if (ev.type === "hold_start") {
      showToast("开始计时支撑！");
      enqueueSpeech("开始计时", "high");
    } else if (ev.type === "hold_end") {
      showToast(`完成支撑 ${ev.data.metrics?.hold_sec ?? ""} 秒`);
    }
  }
}

function showAgeSuggestion(data) {
  if (!data?.ok || !data.age_group || $("privDisableAgeChk").checked) return;
  state.suggestedAge = data.age_group;
  $("ageSuggestionText").textContent =
    `准备期视觉粗判建议档位：【${data.label}】（绝不记录具体岁数，可随时手动更改）`;
  $("ageSuggestionBanner").classList.remove("hidden");
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/session`);
  state.ws = ws;
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "frame") {
      handleFrame(msg);
    } else if (msg.type === "age_suggestion") {
      showAgeSuggestion(msg);
    } else if (msg.type === "analyzing") {
      $("analyzingBanner").classList.remove("hidden");
    } else if (msg.type === "diagnosis") {
      $("analyzingBanner").classList.add("hidden");
      state.reports.unshift(msg.report);
      refreshReportSelect();
      $("reportHistorySelect").value = "0";
      renderReport(msg.report);
      if (msg.report.high_risk_alert && msg.report.diagnosis?.safety_note) {
        $("highRiskText").textContent = msg.report.diagnosis.safety_note;
        $("highRiskBanner").classList.remove("hidden");
      }
      if (msg.report?.diagnosis?.voice_feedback) {
        enqueueSpeech("本组结束，" + msg.report.diagnosis.voice_feedback, "high");
      }
      loadHistoryList();
      window.onSetDiagnosedForFitness?.(msg.report);
    } else if (msg.type === "session_ended") {
      setRunningUI(false);
      $("phasePill").textContent = msg.reason === "eof" ? "视频播放结束" : "已停止";
    } else if (msg.type === "error") {
      $("analyzingBanner").classList.add("hidden");
      showToast(`提示：${msg.message}`);
    } else if (msg.type === "hello") {
      setRunningUI(!!msg.running);
      if (Array.isArray(msg.reports) && msg.reports.length && !state.reports.length) {
        state.reports = msg.reports;
        refreshReportSelect();
        renderReport(msg.reports[0]);
      }
    }
  };
  ws.onclose = () => setTimeout(connectWS, 2000);
}

async function startSession() {
  const source = $("sourceSelect").value;
  const isFile = source.startsWith("file:");
  const tier = $("llmTierSelect").value;
  const key = $("llmApiKey").value.trim();
  const baseUrl = $("llmBaseUrl").value.trim();
  const model = $("llmModel").value.trim();

  const payload = {
    source,
    exercise: $("exerciseSelect").value,
    age_group: $("ageSelect").value,
    mode: $("modeSelect").value,
    protect_joints: selectedJoints("protectJointsBox"),
    profile_id: $("profileSelect").value || null,
    pose_backend: $("poseBackendSelect").value || "mediapipe_full",
    llm_tier: tier,
    save_images: !$("privNoSaveImgChk").checked,
    auto_age_estimate: !$("privDisableAgeChk").checked && $("autoAgeChk").checked,
    use_llm: tier !== "offline_rule",
    realtime: true,
    loop: isFile && $("loopChk").checked,
    weight_kg: Math.max(0, Number($("weightKgInput")?.value || 0)),
    plan_id: window.getActivePlanId?.() || null,
    llm_override: key || baseUrl || model
      ? { base_url: baseUrl || null, api_key: key || null, model: model || null }
      : null,
  };
  const res = await fetch("/api/session/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "启动失败" }));
    alert(err.detail || "启动失败");
    return;
  }
  $("ageSuggestionBanner").classList.add("hidden");
  $("highRiskBanner").classList.add("hidden");
  setRunningUI(true);
}

async function stopSession() {
  await fetch("/api/session/stop", { method: "POST" });
  setRunningUI(false);
}

async function finishSet() {
  const res = await fetch("/api/session/finish_set", { method: "POST" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "无法结算" }));
    showToast(err.detail || "当前无可分析动作");
  }
}

async function triggerLiveAgeEstimate() {
  const res = await fetch("/api/age/estimate_live", { method: "POST" });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    showToast(data.reason || data.detail || "未检测到清晰的正面近景人脸");
    return;
  }
  showAgeSuggestion(data);
}

async function testLlmConnectivity() {
  const tier = $("llmTierSelect").value;
  const key = $("llmApiKey").value.trim();
  const baseUrl = $("llmBaseUrl").value.trim();
  const model = $("llmModel").value.trim();
  $("testLlmMsg").textContent = "测试中...";
  const res = await fetch("/api/llm/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tier,
      override: key || baseUrl || model ? { base_url: baseUrl || null, api_key: key || null, model: model || null } : null,
    }),
  });
  const data = await res.json();
  $("testLlmMsg").textContent = data.message || (data.ok ? "连通正常" : "失败");
  $("testLlmMsg").style.color = data.ok ? "#22c55e" : "#ef4444";
}

async function clearAllHistoryData() {
  if (!confirm("确定要清空所有训练记录、场次及本地保存的拼图与上传视频吗？此操作不可恢复。")) return;
  const res = await fetch("/api/privacy/clear", { method: "POST" });
  const data = await res.json();
  state.reports = [];
  state.historyList = [];
  state.selectedHistoryId = null;
  $("reportBody").classList.add("hidden");
  $("reportEmpty").classList.remove("hidden");
  $("historyDetailBody").classList.add("hidden");
  $("historyDetailEmpty").classList.remove("hidden");
  loadHistoryList();
  loadInsights();
  showToast(`已清空 ${data.deleted_reports ?? 0} 条记录与 ${data.removed_files ?? 0} 个本地文件`);
}

async function uploadVideo(ev) {
  const file = ev.target.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  showToast("正在上传视频...");
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "上传失败" }));
    alert(err.detail || "上传失败");
    return;
  }
  const data = await res.json();
  const opt = document.createElement("option");
  opt.value = data.source;
  opt.textContent = `已上传：${data.name}`;
  $("sourceSelect").appendChild(opt);
  $("sourceSelect").value = data.source;
  showToast("视频上传成功，点击“开始检测”即可分析");
}

// -------------------- 历史复盘 Tab --------------------
async function loadHistoryList() {
  const params = new URLSearchParams({ limit: "50" });
  const ex = $("histExerciseFilter").value;
  const age = $("histAgeFilter").value;
  if (ex) params.set("exercise", ex);
  if (age) params.set("age_group", age);

  const res = await fetch(`/api/reports?${params.toString()}`);
  const list = await res.json();
  state.historyList = Array.isArray(list) ? list : [];

  const el = $("historyList");
  if (!state.historyList.length) {
    el.innerHTML = `<div class="empty-report">暂无匹配的训练记录，先去完成一组训练吧。</div>`;
    return;
  }
  el.innerHTML = state.historyList
    .map((r) => {
      const sc = r.diagnosis?.score ?? "--";
      const cls = sc < 60 ? "low" : sc < 85 ? "mid" : "";
      const active = r.id === state.selectedHistoryId ? "active" : "";
      const units = r.set_summary?.units ?? r.reps?.length ?? 0;
      const fit = r.fitness || {};
      const fitStr = [
        fit.calories > 0 ? `🔥${fit.calories}kcal` : "",
        fit.weight_kg > 0 ? `${fit.weight_kg}kg` : "",
      ].filter(Boolean).join(" · ");
      return `
      <div class="hist-item ${active}" data-id="${r.id}">
        <div>
          <div class="hist-title">${r.exercise_name} · 第${r.set_index}组（${units}次/组）</div>
          <div class="hist-sub">${r.created_at || ""} · ${r.age_label || r.age_group} · ${r.mode_label || r.mode}${fitStr ? " · " + fitStr : ""}</div>
        </div>
        <div class="hist-score ${cls}">${sc}</div>
      </div>`;
    })
    .join("");

  el.querySelectorAll(".hist-item").forEach((node) => {
    node.onclick = () => openHistoryDetail(Number(node.dataset.id));
  });
}

async function openHistoryDetail(id) {
  if (!id) return;
  const res = await fetch(`/api/reports/${id}`);
  if (!res.ok) return;
  const r = await res.json();
  state.selectedHistoryId = id;
  loadHistoryList();

  $("historyDetailEmpty").classList.add("hidden");
  $("historyDetailBody").classList.remove("hidden");

  const d = r.diagnosis || {};
  $("hdTitle").textContent = `${r.exercise_name} · 第${r.set_index}组（${r.created_at || ""}）`;
  const tags = [
    `<span class="tag">${r.source === "llm" ? "VLM: " + r.model : "离线规则"}</span>`,
    `<span class="tag">${r.pose_backend || "mediapipe_full"}</span>`,
    `<span class="tag">${r.age_label || r.age_group}</span>`,
    ...(r.fitness?.calories > 0 ? [`<span class="tag tag-kcal">🔥 ${r.fitness.calories} kcal</span>`] : []),
    ...(r.fitness?.weight_kg > 0 ? [`<span class="tag">🏋️ ${r.fitness.weight_kg}kg · 容量 ${r.fitness.volume_kg}kg</span>`] : []),
    `<span class="tag">${r.mode_label || r.mode}</span>`,
  ];
  for (const j of r.protect_joint_labels || []) tags.push(`<span class="tag">${j}</span>`);
  $("hdTags").innerHTML = tags.join("");

  const sc = $("hdScore");
  sc.textContent = d.score ?? "--";
  sc.className = "score-circle" + (d.score < 60 ? " low" : d.score < 85 ? " mid" : "");
  $("hdSummary").textContent = d.summary || "";
  $("hdVoice").textContent = d.voice_feedback ? `“${d.voice_feedback}”` : "";

  if (d.safety_note) {
    $("hdSafetyBox").textContent = `安全提醒：${d.safety_note}`;
    $("hdSafetyBox").classList.remove("hidden");
  } else {
    $("hdSafetyBox").classList.add("hidden");
  }
  if (d.regression_suggestion) {
    $("hdRegressionBox").textContent = `降阶建议：${d.regression_suggestion}`;
    $("hdRegressionBox").classList.remove("hidden");
  } else {
    $("hdRegressionBox").classList.add("hidden");
  }

  $("hdGrids").innerHTML = renderGridsHtml(r);
  $("hdIssues").innerHTML = renderIssuesHtml(d.top_issues);
  $("hdChecklist").innerHTML = renderChecklistHtml(d.checklist);

  const reps = r.reps || [];
  $("hdRepTable").innerHTML =
    `<thead><tr><th>次数</th><th>时长</th><th>局部评分</th><th>关键指标</th><th>检测问题</th></tr></thead><tbody>` +
    reps.map((rep) => {
      const mStr = Object.entries(rep.metrics || {}).slice(0, 4).map(([k, v]) => `${k}: ${v}`).join(" | ");
      return `<tr><td>#${rep.index}${rep.counted ? "" : "(半程)"}</td><td>${rep.duration_sec}s</td><td>${rep.score}</td><td>${mStr}</td><td>${(rep.issues || []).join(", ") || "无"}</td></tr>`;
    }).join("") +
    `</tbody>`;

  $("hdSpeakBtn").onclick = () => speakNow(d.voice_feedback || d.summary);
  $("hdDeleteBtn").onclick = async () => {
    if (!confirm("确认删除这条训练记录吗？")) return;
    const dr = await fetch(`/api/reports/${id}`, { method: "DELETE" });
    if (dr.ok) {
      state.selectedHistoryId = null;
      $("historyDetailBody").classList.add("hidden");
      $("historyDetailEmpty").classList.remove("hidden");
      loadHistoryList();
    }
  };
}

// -------------------- 成长洞察看板（纯 SVG 离线图表） --------------------
function renderLineChartSvg(points, valueKey, color, yMin, yMax, unit = "") {
  if (!points || !points.length) {
    return `<div class="empty-report">暂无足够训练数据，完成几组动作后这里将自动绘制曲线。</div>`;
  }
  const w = 520, h = 190, padL = 42, padR = 16, padT = 18, padB = 28;
  const vals = points.map((p) => Number(p[valueKey]));
  const lo = yMin != null ? yMin : Math.floor(Math.min(...vals) * 0.9);
  const hi = yMax != null ? yMax : Math.ceil(Math.max(...vals) * 1.1 || lo + 10);
  const span = Math.max(hi - lo, 1);

  const coords = points.map((p, i) => {
    const x = points.length === 1 ? (padL + w - padR) / 2 : padL + (i / (points.length - 1)) * (w - padL - padR);
    const y = padT + (1 - (Number(p[valueKey]) - lo) / span) * (h - padT - padB);
    return { x, y, val: p[valueKey], label: p.exercise_name || p.date || "" };
  });

  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const grid = [0, 0.5, 1].map((f) => {
    const gy = padT + f * (h - padT - padB);
    const gv = (hi - f * span).toFixed(0);
    return `<line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="#334155" stroke-dasharray="3 3" stroke-width="1"/>
            <text x="${padL - 6}" y="${gy + 4}" fill="#94a3b8" font-size="10" text-anchor="end">${gv}${unit}</text>`;
  }).join("");

  const dots = coords.map((c, idx) =>
    `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4" fill="${color}"><title>${c.label}: ${c.val}${unit}</title></circle>` +
    (points.length <= 10 || idx === 0 || idx === points.length - 1
      ? `<text x="${c.x.toFixed(1)}" y="${(c.y - 8).toFixed(1)}" fill="${color}" font-size="10" text-anchor="middle">${c.val}</text>`
      : "")
  ).join("");

  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto">${grid}
    <polyline fill="none" stroke="${color}" stroke-width="2.5" points="${polyline}" />
    ${dots}
  </svg>`;
}

async function loadInsights() {
  const ex = $("insExerciseFilter").value;
  const qs = ex ? `?exercise=${encodeURIComponent(ex)}` : "";
  const res = await fetch(`/api/insights${qs}`);
  const data = await res.json();
  state.insights = data;

  $("kpiSets").textContent = data.total_sets ?? 0;
  $("kpiReps").textContent = data.total_reps ?? 0;
  $("kpiAvgScore").textContent = data.avg_score != null ? `${data.avg_score}分` : "--";
  const d = data.score_delta;
  $("kpiDelta").textContent = d == null ? "--" : (d >= 0 ? `+${d}分` : `${d}分`);
  $("kpiDelta").style.color = d == null ? "" : (d >= 0 ? "#22c55e" : "#ef4444");

  $("scoreTrendChart").innerHTML = renderLineChartSvg(data.score_trend, "score", "#22c55e", 0, 100, "");

  const roms = data.rom_trends || [];
  const romSel = $("romExerciseSelect");
  if (!roms.length) {
    romSel.innerHTML = `<option value="">暂无数据</option>`;
    $("romTrendChart").innerHTML = `<div class="empty-report">暂无关节活动度历史数据。</div>`;
  } else {
    const prev = romSel.value;
    romSel.innerHTML = roms.map((r) => `<option value="${r.exercise}">${r.exercise_name} · ${r.metric_label}</option>`).join("");
    if (roms.some((r) => r.exercise === prev)) romSel.value = prev;
    renderSelectedRomChart();
  }

  const top = data.top_issues || [];
  if (!top.length) {
    $("topIssuesChart").innerHTML = `<div class="empty-report">暂未统计到高频易错点。</div>`;
  } else {
    const maxCnt = Math.max(...top.map((t) => t.count), 1);
    $("topIssuesChart").innerHTML = top.map((t) => `
      <div class="bar-row">
        <strong>${t.issue}</strong>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round((t.count / maxCnt) * 100)}%"></div></div>
        <span>${t.count} 次</span>
      </div>`).join("");
  }
}

function renderSelectedRomChart() {
  const roms = state.insights?.rom_trends || [];
  const picked = roms.find((r) => r.exercise === $("romExerciseSelect").value) || roms[0];
  if (!picked) return;
  $("romTrendChart").innerHTML = renderLineChartSvg(picked.points, "value", "#3b82f6", null, null, "");
}

// -------------------- 档案管理 Tab --------------------
async function reloadProfiles() {
  const res = await fetch("/api/profiles");
  state.profiles = await res.json();
  syncProfileSelectors();
  renderProfilesTab();
}

function renderProfilesTab() {
  const el = $("profilesList");
  const ageMap = Object.fromEntries((state.config?.age_groups || []).map((a) => [a.id, a.label]));
  const modeMap = Object.fromEntries((state.config?.modes || []).map((m) => [m.id, m.label]));
  const jointMap = Object.fromEntries((state.config?.joint_protections || []).map((j) => [j.id, j.label]));

  el.innerHTML = state.profiles
    .map((p) => {
      const jText = (p.protect_joints || []).map((j) => jointMap[j] || j).join("、") || "无";
      return `
      <div class="pf-card">
        <div>
          <div class="pf-name">${p.name}</div>
          <div class="pf-meta">${ageMap[p.age_group] || p.age_group} · ${modeMap[p.mode] || p.mode} · 保护关节：${jText}</div>
        </div>
        <div class="btn-group">
          <button class="btn btn-xs btn-accent pf-use" data-id="${p.id}" type="button">用于训练</button>
          <button class="btn btn-xs btn-ghost pf-edit" data-id="${p.id}" type="button">编辑</button>
          ${p.id === "default" ? "" : `<button class="btn btn-xs btn-danger pf-del" data-id="${p.id}" type="button">删除</button>`}
        </div>
      </div>`;
    })
    .join("");

  el.querySelectorAll(".pf-use").forEach((btn) => {
    btn.onclick = () => {
      const p = state.profiles.find((x) => x.id === btn.dataset.id);
      if (p) { applyProfileToControls(p); switchTab("train"); }
    };
  });
  el.querySelectorAll(".pf-edit").forEach((btn) => {
    btn.onclick = () => {
      const p = state.profiles.find((x) => x.id === btn.dataset.id);
      if (!p) return;
      $("pfId").value = p.id;
      $("pfName").value = p.name;
      $("pfAgeGroup").value = p.age_group;
      $("pfMode").value = p.mode;
      setJointCheckboxes("pfJointsBox", p.protect_joints);
    };
  });
  el.querySelectorAll(".pf-del").forEach((btn) => {
    btn.onclick = async () => {
      if (!confirm("确认删除该训练档案吗？")) return;
      await fetch(`/api/profiles/${btn.dataset.id}`, { method: "DELETE" });
      reloadProfiles();
    };
  });
}

function resetProfileForm() {
  $("pfId").value = "";
  $("pfName").value = "";
  $("pfAgeGroup").value = "adult";
  $("pfMode").value = "standard";
  setJointCheckboxes("pfJointsBox", []);
}

async function saveProfileForm(ev) {
  ev.preventDefault();
  const id = $("pfId").value.trim();
  const body = {
    name: $("pfName").value.trim(),
    age_group: $("pfAgeGroup").value,
    mode: $("pfMode").value,
    protect_joints: selectedJoints("pfJointsBox"),
  };
  const res = await fetch(id ? `/api/profiles/${id}` : "/api/profiles", {
    method: id ? "PUT" : "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "保存失败" }));
    alert(err.detail || "保存失败");
    return;
  }
  resetProfileForm();
  await reloadProfiles();
}

function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "history") loadHistoryList();
  if (name === "insights") loadInsights();
  window.onSwitchFitnessTab?.(name);
}

function applySavedTheme() {
  const light = localStorage.getItem("theme") === "light";
  document.body.classList.toggle("light", light);
  $("themeToggleBtn").textContent = light ? "深色模式" : "浅色模式";
}

window.addEventListener("DOMContentLoaded", async () => {
  applySavedTheme();
  if (localStorage.getItem("hideOnboarding") === "1") {
    $("onboardingBar").classList.add("hidden");
  }
  await loadConfig();
  await loadHistoryList();
  await initDesktopBridge();
  window.addEventListener("pywebviewready", initDesktopBridge);
  connectWS();

  // 应用内拼图大图预览（事件委托）
  document.addEventListener("click", (e) => {
    const img = e.target.closest?.(".js-zoom-grid");
    if (img) openLightbox(img.dataset.url, img.dataset.cap, img.dataset.file);
  });
  $("lightboxCloseBtn").onclick = closeLightbox;
  $("lightboxModal").onclick = (e) => { if (e.target === $("lightboxModal")) closeLightbox(); };
  $("lightboxOpenSysBtn").onclick = () => {
    if (state.lightboxFile && window.pywebview?.api?.open_output_file) {
      window.pywebview.api.open_output_file(state.lightboxFile);
    }
  };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });

  $("openOutputsBtn").onclick = () => window.pywebview?.api?.open_outputs_folder?.();
  $("nativePickVideoBtn").onclick = async () => {
    if (!window.pywebview?.api?.pick_video_file) return;
    const data = await window.pywebview.api.pick_video_file();
    if (!data?.ok) return;
    const opt = document.createElement("option");
    opt.value = data.source;
    opt.textContent = `本机视频：${data.name}`;
    $("sourceSelect").appendChild(opt);
    $("sourceSelect").value = data.source;
    showToast(`已选择本地视频：${data.name}`);
  };
  $("saveEnvBtn").onclick = async () => {
    if (!window.pywebview?.api?.save_llm_env) return;
    const res = await window.pywebview.api.save_llm_env(
      $("llmTierSelect").value,
      $("llmBaseUrl").value,
      $("llmApiKey").value,
      $("llmModel").value
    );
    $("testLlmMsg").textContent = res.message || (res.ok ? "已保存" : "保存失败");
    $("testLlmMsg").style.color = res.ok ? "#22c55e" : "#ef4444";
    if (res.ok) await loadConfig();
  };

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => switchTab(btn.dataset.tab);
  });

  $("themeToggleBtn").onclick = () => {
    const next = !document.body.classList.contains("light");
    localStorage.setItem("theme", next ? "light" : "dark");
    applySavedTheme();
  };
  $("closeOnboardingBtn").onclick = () => {
    $("onboardingBar").classList.add("hidden");
    localStorage.setItem("hideOnboarding", "1");
  };
  $("toggleLlmBtn").onclick = () => $("llmDrawer").classList.toggle("hidden");

  $("llmTierSelect").onchange = () => {
    const t = (state.config?.llm_tiers || []).find((x) => x.id === $("llmTierSelect").value);
    if (t) {
      $("llmBaseUrl").value = t.base_url || "";
      $("llmModel").value = t.id === "offline_rule" ? "" : t.model || "";
    }
    updateLlmBadge();
  };
  $("llmApiKey").oninput = updateLlmBadge;
  $("llmModel").oninput = updateLlmBadge;
  $("testLlmBtn").onclick = testLlmConnectivity;

  $("privDisableAgeChk").onchange = () => {
    const off = $("privDisableAgeChk").checked;
    $("autoAgeChk").disabled = off || !state.config?.age_estimator_available;
    if (off) {
      $("autoAgeChk").checked = false;
      $("ageSuggestionBanner").classList.add("hidden");
    }
    $("snapAgeBtn").disabled = off || $("stopBtn").disabled || !state.config?.age_estimator_available;
  };
  $("clearAllDataBtn").onclick = clearAllHistoryData;

  $("profileSelect").onchange = () => {
    const p = state.profiles.find((x) => x.id === $("profileSelect").value);
    if (p) applyProfileToControls(p);
  };
  $("ageSelect").onchange = () => {
    const ag = state.config?.age_groups?.find((a) => a.id === $("ageSelect").value);
    if (ag?.default_mode) $("modeSelect").value = ag.default_mode;
    refreshEffectiveProfilePreview();
  };
  $("modeSelect").onchange = refreshEffectiveProfilePreview;
  $("exerciseSelect").onchange = updateSetupHint;

  $("startBtn").onclick = startSession;
  $("stopBtn").onclick = stopSession;
  $("finishSetBtn").onclick = finishSet;
  $("snapAgeBtn").onclick = triggerLiveAgeEstimate;
  $("videoUpload").onchange = uploadVideo;

  $("applyAgeSugBtn").onclick = () => {
    if (state.suggestedAge) {
      $("ageSelect").value = state.suggestedAge;
      const ag = state.config?.age_groups?.find((a) => a.id === state.suggestedAge);
      if (ag?.default_mode) $("modeSelect").value = ag.default_mode;
      refreshEffectiveProfilePreview();
    }
    $("ageSuggestionBanner").classList.add("hidden");
  };
  $("dismissAgeSugBtn").onclick = () => $("ageSuggestionBanner").classList.add("hidden");

  $("reportHistorySelect").onchange = (e) => renderReport(state.reports[Number(e.target.value)]);
  $("speakBtn").onclick = () => {
    const t = $("rVoiceText").textContent.replace(/^“|”$/g, "");
    if (t) speakNow(t);
  };

  $("histExerciseFilter").onchange = loadHistoryList;
  $("histAgeFilter").onchange = loadHistoryList;
  $("refreshHistoryBtn").onclick = loadHistoryList;
  $("exportCsvBtn").onclick = async () => {
    const ex = $("histExerciseFilter").value || "";
    if (window.pywebview?.api?.export_csv_file) {
      const res = await window.pywebview.api.export_csv_file(ex);
      if (res?.ok) showToast(res.message || "CSV 导出成功");
      return;
    }
    const q = ex ? `?exercise=${encodeURIComponent(ex)}` : "";
    const a = document.createElement("a");
    a.href = `/api/reports/export/csv${q}`;
    a.download = "workout_log.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  $("insExerciseFilter").onchange = loadInsights;
  $("refreshInsightsBtn").onclick = loadInsights;
  $("romExerciseSelect").onchange = renderSelectedRomChart;

  $("profileForm").onsubmit = saveProfileForm;
  $("pfResetBtn").onclick = resetProfileForm;
});
