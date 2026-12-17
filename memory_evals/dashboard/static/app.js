async function openSession(n, j = 0, stage = "grade") {
  const seq = ++pending,
    runId = selected;
  const row = await api("session?id=" + encodeURIComponent(selected) + "&n=" + n);
  if (pending !== seq || runId !== selected || route() !== "overview") return;
  detail = { row, n, j, stage };
  showTrace();
}
function artifact(x, i, key) {
  const title =
    x.title ||
    x.role ||
    x.candidate_type ||
    x.action ||
    x.emotion ||
    x.layer ||
    x.role_hint ||
    stageNames[key];
  const content = x.content || x.assertion || x.summary || x.text || x.note || "";
  const refs = x.raw_event_ids || [];
  return `<article class="record"><div class="record-head"><b>${i + 1}. ${esc(
    title,
  )}</b><small>${esc(x.status || x.confidence || x.timestamp || x.occurred_at || "")}</small></div>
 ${content ? `<p>${esc(content)}</p>` : ""}${
   x.verbatim_quote ? `<blockquote>${esc(x.verbatim_quote)}</blockquote>` : ""
 }
 ${
   refs.length
     ? `<div class="refs">来源 ${refs
         .map((id) => btn("source", esc(id), "link", `data-id="${esc(id)}"`))
         .join(" ")}</div>`
     : ""
 }
 ${jsonBlock(x)}</article>`;
}
function evidenceDetails(ev) {
  if (!ev.length) return "";
  const rating = (name, r) =>
    `<div class="evidence"><b>${name}　${r?.score == null ? "无效" : num(r.score) + " / 2"}</b>${
      r?.reasoning || r?.error ? `<p>${esc(r.reasoning || r.error)}</p>` : ""
    }</div>`;
  return `<h4>逐条证据得分</h4>${ev
    .map(
      (e) =>
        `<article class="record"><p>${esc(e.gold)}</p>${rating("召回", e.recall)}${rating(
          "可见上下文",
          e.context,
        )}</article>`,
    )
    .join("")}`;
}
function qaDetail(q, score) {
  const { n, j } = detail;
  const key = current.questions.find((x) => x.n === n && x.j === j)?.status || "unrated";
  const g = q.grade || score?.sufficiency;
  const ev = score?.evidence || [];
  const choice = score?.mcq;
  const evidenceGrade = choice && g
    ? (g.supported == null ? "invalid" : g.supported ? "supported" : "unsupported")
    : key;
  return `<div class="prompt"><span>评测问题</span><h3>${esc(q.question)}</h3></div>
 ${q.prediction != null ? `<h4>模型回答</h4><p>${esc(q.prediction)}</p>` : ""}
 <h4>参考答案</h4><p>${esc(q.answer ?? "无参考答案")}</p>
 ${choice ? `<h4>四选一作答 · 主指标</h4><div class="decision">${grade(key)}<b>${esc(current.run.reader)}</b>
 <p>模型选择 ${esc(choice.predicted_answer || "未解析，计错")}　标准选项 ${esc(choice.correct_answer)}</p>
 ${choice.error ? `<p>${esc(choice.error)}</p>` : ""}
 <details><summary>查看模型原始回复</summary><p>${esc(choice.model_response)}</p></details></div>
 ${jsonBlock(choice.basic_profile || {}, "回答模型可见的基础资料")}` : ""}
 ${choice && g ? "<h4>上下文充分性 · 辅助指标</h4>" : ""}
 ${choice && !g ? "" : `<div class="decision">${grade(evidenceGrade)}<b>${esc(
   g?.model || current.run.judge || (ev.length ? "来源匹配" : ""),
 )}</b>
 <p>${esc(
   g?.reasoning ||
     g?.reason ||
     g?.error ||
     (ev.length
       ? `已召回 ${ev.filter((e) => e.recall?.score === 2).length} / ${ev.length} 条完整标注证据。`
       : "这道题尚无有效裁判记录。"),
 )}</p>
 ${g?.quote ? `<blockquote>${esc(g.quote)}</blockquote>` : ""}</div>`}
 ${q.options ? jsonBlock(q.options, "全部候选答案") : ""}${
   q.evidence?.length ? jsonBlock(q.evidence, "参考证据") : ""
 }
 ${evidenceDetails(ev)}${jsonBlock({ question: q, score }, "题目及判分 JSON")}`;
}
function showTrace() {
  const { row, n, j, stage } = detail,
    t = row.trace,
    qs = row.questions,
    q = qs[j],
    score = row.score?.questions?.[j];
  const records = {
    raw: t.raw?.events,
    candidates: t.candidates,
    decisions: t.decisions,
    atoms: t.atoms,
    episodes: t.episodes,
    recall: q?.snippets,
  };
  const list = records[stage] || [];
  const selector = qs.length
    ? `<select id="questionPick" aria-label="切换问题">${opts(
        qs.map((x, i) => [i, `${i + 1}. ${x.question}`]),
        j,
      )}</select>`
    : "";
  const events = stage === "grade" || stage === "recall";
  let body = "";
  if (events && !q) body = '<p class="empty">本场没有评测问题，请切换会话。</p>';
  else if (stage === "grade") body = qaDetail(q, score);
  else {
    if (stage === "recall") {
      body =
        `<h3>${esc(q.question)}</h3><h4>模型可见上下文</h4><pre>${esc(
          q.rendered || q.context || "召回上下文为空",
        )}</pre><h4>召回片段 · ${list.length}</h4>` +
        (score?.ranked ? jsonBlock(score.ranked, "排名、来源与可见性") : "");
    }
    if (stage === "candidates" && t.candidates_pending?.length)
      body += jsonBlock(t.candidates_pending, "晋升前的候选快照");
    if (stage === "atoms")
      body += `<p class="note">本场新增或更新 ${list.length} 条。会话结束时共有 ${num(
        t.active_atom_count,
      )} 条有效 Atom。</p>`;
    if (stage === "decisions") body += jsonBlock(t.extraction || {}, "提炼、晋升统计与警告");
    body += list.length
      ? list.map((x, i) => artifact(x, i, stage)).join("")
      : '<p class="empty">本场没有该阶段的记录</p>';
    if (!events && row.points?.length) body += jsonBlock(row.points, "本场参考记忆点");
    if (row.score?.storage?.length && !events)
      body += jsonBlock(row.score.storage, "存储阶段的标注与评分");
  }
  const ext = t.extraction;
  if (ext?.failure_reason) {
    const label = { length: "输出截断", parse: "输出解析失败" }[ext.failure_reason] || "模型调用异常";
    body = `<p class="note red">本场候选提炼失败 · ${label}。已保留捕获的原始事件。</p>` + body;
  }
  if (ext?.requests?.length && (stage === "candidates" || stage === "decisions")) {
    body = jsonBlock(ext.requests, `提炼模型请求 · ${ext.requests.length} 次（含晋升、页面与情节）`) + body;
  }
  show(
    "会话 S" + String(n + 1).padStart(2, "0") + " · " + runName(current.run),
    `<div class="trace-tools">
 <div class="session-tools">${ib(
   "prevSession",
   "back",
   "上一场",
   n ? "" : "disabled",
 )}<select id="sessionPick" aria-label="切换会话">${opts(
   current.sessions.map((s) => [s.n, `S${s.n + 1} · ${s.id}${s.extraction_failed ? " · 提炼失败" : ""}`]),
   n,
 )}</select>${ib(
   "nextSession",
   "arrow",
   "下一场",
   n < current.sessions.length - 1 ? "" : "disabled",
 )}${resumeButton(n)}</div>
 <div class="stages">${Object.entries(stageNames)
   .map(([id, label]) =>
     btn(
       "stage",
       (id === "grade" && current.run.mcq_accuracy ? "作答与判分" : label) + ` <small>${id === "grade" ? qs.length : records[id]?.length || 0}</small>`,
       stage === id ? "on" : "",
       `data-key="${id}"`,
     ),
   )
   .join("")}</div>${events ? selector : ""}</div><div class="trace-body">${body}</div>`,
    true,
  );
  $(".stages .on").scrollIntoView({ block: "nearest", inline: "nearest" });
  $(".trace-body").scrollTop = 0;
}
function runReasoningField(mode, engine) {
  const modes = engine.reasoning_modes;
  if (!modes.length) return "";
  const choices = modes
    .filter((value) => value !== "auto" || mode === "auto")
    .map((value) => [value, reasoningLabel(value, modes)]);
  return `<div id="run-reasoning">${field(
    "记忆提炼推理模式",
    `<select id="reasoning" name="reasoning" aria-describedby="reasoning-help">${opts(choices, mode)}</select>`,
  )}<small id="reasoning-help"></small></div>`;
}
function updateReasoning(octop, engine) {
  const select = $("#reasoning");
  if (!select) return;
  $("#run-reasoning").hidden = !octop;
  select.disabled = !octop;
  const policy = engine.native_defaults.reasoning;
  const inherited = select.value === "inherit" || select.value === "auto";
  const modes = engine.reasoning_modes;
  const hint = inherited && policy
    ? policy.candidate === policy.episode
      ? `候选和情节提炼默认请求${reasoningLabel(policy.candidate)}。只对本次评测生效。`
      : `候选提炼请求${reasoningLabel(policy.candidate)}，情节提炼请求${reasoningLabel(policy.episode)}。`
    : select.value === "provider_default"
    ? "请求中省略推理参数，由模型服务决定。"
    : "只影响本次记忆提炼，裁判设置保持不变。";
  $("#reasoning-help").textContent = inherited && policy && !modes.includes(policy.candidate)
    ? "当前模型未匹配候选提炼的推理控制参数，将沿用服务商默认值。"
    : hint;
}
function openNew(key, mode = "inherit", version = defaultVersion()) {
  const engine = installedEngine(version);
  if (!engine) return toast("请先在版本管理中安装选定版本", true);
  const allowed = state.datasets.filter((d) => canRun(d) && !busyDataset(d.key));
  if ((key && busyDataset(key)) || (!allowed.length && jobs().some(activeJob)))
    return toast("数据集正在执行任务，可在「数据集」中查看进度。");
  if (key && !allowed.some((d) => d.key === key)) return toast("该数据集尚未就绪，请检查本地数据。", true);
  const choice = key || allowed.find((d) => d.key === "personamem")?.key || allowed[0]?.key;
  if (!allowed.length)
    return show(
      "新建评测",
      `<div class="modal-in"><p>还没有可回放的数据。可先在仓库根目录执行以下命令。</p><pre>make setup-personamem</pre><a href="#datasets" data-do="to-data">查看数据集</a></div>`,
    );
  show(
    "新建评测",
    `<form id="start-form"><div class="modal-in">
 ${field(
   "数据集",
   `<select id="datasetPick" name="dataset">${opts(
     allowed.map((d) => [d.key, d.name + " · " + d.subset]),
     choice,
   )}</select>`,
 )}
 <p id="dshelp"></p>
 <div class="pair">${field(
   "记忆系统",
   `<select name="system" id="system">${opts(
     [
       ["octop", "Octop Memory"],
       ["no-memory", "无记忆基线"],
       ["full-context", "完整上下文基线"],
     ],
     "octop",
   )}</select>`,
 )}
 ${field("运行方式", '<select name="action" id="phase"></select>')}</div>
 <label class="field engine-field" id="engine-field"><span>Octop Memory 版本
   <a href="#versions" data-do="to-versions">管理版本</a></span>
   <select id="enginePick" name="version">${opts(
     state.engines.installed.map((e) => [e.version, "v" + e.version +
       (e.version === defaultVersion() ? " · 默认" : "") +
       (e.source === "builtin" ? " · 面板内置" : " · 独立环境")]), version,
   )}</select>
 </label>
 <div id="engine-reasoning">${runReasoningField(mode, engine)}</div>
 <section class="scope-box">
 <div class="scope-heading"><strong id="scope-total"></strong><div id="scope-presets" class="seg"></div></div>
 <div class="scope-fields">${field(
   "先跑前几个单元",
   input("limit", 1, 'type="number" id="limit" min="1" required'),
 )}
 ${field(state.jobs ? "评测并发数" : "回放并发数", '<select id="workers" name="workers" aria-describedby="worker-help"></select>')}
 ${field("Top K", input("k", "", 'type="number" min="1" max="100"'))}</div>
 <small id="worker-help" aria-live="polite"></small>
 <button type="button" data-do="workerPreset" id="worker-preset" class="link" hidden></button>
 <div id="scope" aria-live="polite"></div>
 </section>
 <label class="check" id="ckbox"><input name="checkpoints" type="checkbox" checked>${state.session_resume ? "保存会话恢复点和提问前快照（占用额外磁盘）" : "保留提问前的 SQLite 快照"}</label>
 <div id="budget" class="note"></div>
 </div><div class="modal-foot">${btn("to-models", "模型配置", "link")}${btn(
   "close",
   "取消",
 )}<button class="primary" type="submit">${icon("play", 16)}确认启动</button></div></form>`,
  );
  updateNew(true);
}
function updateNew(change) {
  const d = dataset($("#datasetPick").value),
    octop = $("#system").value === "octop";
  if (change) {
    $("#dshelp").textContent =
      d.boundary +
      " · 全集 " +
      num(d.units) +
      " 个单元 · " +
      num(d.counts.sessions) +
      " 场会话 · " +
      num(d.counts.queries) +
      " 道题";
    $("#limit").max = d.units;
    $("#limit").value = 1;
    $("#workers").innerHTML = workerOptions(Math.min(state.max_workers || 1, d.units));
    $("#scope-total").textContent = `共 ${num(d.units)} 个单元`;
    $("#scope-presets").innerHTML = [1, 5, 10, 16].filter((n) => n < d.units).concat(d.units)
      .map((n) => btn("scopePreset", n === d.units ? "全部" : "前 " + n, "", `data-n="${n}"`)).join("");
    $("#phase").innerHTML = opts(
      [
        ["replay", "仅回放与召回"],
        ...(d.key === "personamem"
          ? [["run", "四选一作答 + 充分性诊断"], ["mcq", "仅四选一作答"]]
          : d.mode !== "trace" ? [["run", "回放并判分"]] : []),
        ...(["turn", "session"].includes(d.mode) ? [["offline", "离线证据判分"]] : []),
      ],
      "replay",
    );
  }
  $("#ckbox").hidden = !octop;
  $("#engine-field").hidden = !octop;
  $("#enginePick").disabled = !octop;
  const engine = installedEngine($("#enginePick").value);
  const defaults = engine.native_defaults;
  $("#start-form [name=k]").placeholder = octop ? `跟随库默认（${defaults.recall_limit}）` : "不限制";
  updateReasoning(octop, engine);
  const limit = Number($("#limit").value);
  for (const button of document.querySelectorAll("#scope-presets button")) {
    const active = Number(button.dataset.n) === limit;
    button.classList.toggle("on", active);
    button.setAttribute("aria-pressed", String(active));
  }
  updateWorkerHelp();
  previewScope(d);
  const parts = [
    ...(octop ? ["提炼 · " + state.models.extractor.model] : []),
    ...(d.key === "personamem" && ["run", "mcq"].includes($("#phase").value)
      ? ["回答 · " + state.models.reader.model + "（主指标为四选一准确率）"] : []),
    ...($("#phase").value === "run" ? ["裁判 · " + state.models.judge.model] : []),
  ];
  $("#budget").textContent =
    (limit === d.units ? "全量运行。" : "") +
    (octop
      ? `使用 octop-memory ${engine.version}，候选和情节输出预算${budgetLabel(defaults.extraction_budget)}${$("#reasoning") ? `，提炼推理采用「${$("#reasoning").selectedOptions[0].textContent}」` : ""}，页面生成${defaults.extraction.regen_pages ? "开启" : "关闭"}。`
      : "") +
    (parts.length
      ? parts.join("　") + "。将调用以上模型，远程接口可能产生费用。"
      : "不会调用模型。") +
    ($("#phase").value === "replay"
      ? d.mode === "trace"
        ? " 仅生成回放轨迹。"
        : " 本次不判分，结束后可追加判分。"
      : " 回放结束后统一判分并生成报告。");
}
function workerOptions(cap, choice = 1) {
  return opts(Array.from({ length: cap }, (_, i) => [i + 1, i ? `${i + 1} 个进程` : "1 · 串行"]), choice);
}
function updateWorkerHelp() {
  const workers = Number($("#workers").value);
  const d = dataset($("#datasetPick").value);
  const max = Math.min(state.max_workers || 1, d.units);
  const limit = Number($("#limit").value);
  const preset = $("#worker-preset");
  if (!$("#limit").checkValidity()) {
    preset.hidden = true;
    $("#worker-help").textContent = `请选择 1 到 ${num(d.units)} 个单元。`;
    return;
  }
  // Selecting a process limit must never expand a potentially billable run.
  const target = workers > limit ? workers : max;
  preset.hidden = Math.min(workers, limit) === max;
  preset.dataset.n = target;
  preset.textContent = limit < target
    ? `选前 ${target} 个单元，用 ${target} 个进程`
    : `使用 ${target} 个进程`;
  const grading = $("#phase").value !== "replay";
  const help = limit < workers
    ? `只选了 ${limit} 个独立单元，本次最多使用 ${limit} 个进程。`
    : `本次使用 ${workers} 个进程，数据集上限为 ${max}。单元内按会话顺序执行。`;
  $("#worker-help").textContent = help + (grading
    ? d.mode === "fact" || !state.jobs ? "判分阶段串行执行。" : "回放和判分阶段使用相同并发数。"
    : "") + (Math.min(workers, limit) > 1 ? "高并发可能触发模型限流。" : "");
}
let pollVersion = 0;
function jobBanner() {
  clearTimeout(jobTimer);
  ++pollVersion;
  const list = jobs();
  $("#progress").innerHTML = list.filter((j) => j.id !== dismissed).map((j) => progressView(j)).join("");
  for (const node of document.querySelectorAll(".recent-lines")) {
    const job = list.find((j) => j.id === node.dataset.job);
    if (job) node.textContent = job.recent.join("\n");
  }
  jobTimer = setTimeout(poll, list.some(activeJob) ? 1800 : 5000);
}
async function poll() {
  clearTimeout(jobTimer);
  const version = ++pollVersion;
  try {
    const live = state.jobs ? await api("jobs") : { jobs: [await api("job")].filter(Boolean) };
    if (version !== pollVersion) return;
    const previous = jobs();
    const changed = previous.length !== live.jobs.length || previous.some((j, i) =>
      j.id !== live.jobs[i]?.id || j.status !== live.jobs[i]?.status);
    const datasetChanged = live.datasets && JSON.stringify(live.datasets) !== JSON.stringify(state.datasets);
    const refreshRuns = route() === "runs" && live.jobs.some(activeJob);
    if (changed || refreshRuns) {
      const fresh = await api("state");
      if (version !== pollVersion) return;
      state = fresh;
    } else {
      if (state.jobs) state.jobs = live.jobs;
      state.job = live.jobs[0] || null;
      if (datasetChanged) state.datasets = live.datasets;
    }
    jobBanner();
    setHealth(true);
    if (changed) {
      if (!selected && state.job && !activeJob(state.job) && state.runs.some((r) => r.id === state.job.run)) {
        selected = state.job.run;
        reset();
        tab = "questions";
      }
      if (route() !== "models" && (!modal.open || $("#logText") || !selected)) await render();
    } else if (datasetChanged && route() === "datasets") dataPage();
    else if (refreshRuns && route() === "runs" && $("#rows")) runRows();
  } catch {
    if (version !== pollVersion) return;
    setHealth(false);
    jobTimer = setTimeout(poll, 5000);
  }
}
async function start(data) {
  const submit = modal.querySelector("button.primary");
  if (submit) submit.disabled = true;
  try {
    const job = await api("start", data);
    if (state.jobs) state.jobs = [job, ...state.jobs.filter((j) => activeJob(j) && j.id !== job.id)];
    state.job = job;
    modal.close();
    dismissed = "";
    jobBanner();
    selected = "";
    if (route() !== "overview") location.hash = "overview";
    else await render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  } finally {
    if (submit) submit.disabled = false;
  }
}
function inspect(id) {
  modal.close();
  selected = id;
  reset();
  tab = "questions";
  if (route() !== "overview") location.hash = "overview";
  else render();
  window.scrollTo(0, 0);
}
function updateTable() {
  if (route() === "datasets") datasetRows();
  else if (route() === "runs") runRows();
  else if (current) renderRows();
}
document.addEventListener("click", async (e) => {
  const target = e.target.closest("[data-do]");
  if (!target) return;
  const { do: a, key, id, n, j } = target.dataset;
  try {
    if (a.startsWith("bench") || a === "watchRun") return await onBenchmarkClick(a, target.dataset);
    if (a.startsWith("version")) return await versionAction(a, key);
    switch (a) {
      case "workerPreset":
        $("#limit").value = Math.max(Number($("#limit").value), Number(n));
        $("#workers").value = n;
        updateNew(false);
        break;
      case "scopePreset":
        $("#limit").value = n;
        updateNew(false);
        break;
      case "refresh":
        await sync();
        break;
      case "dismiss":
        dismissed = id;
        jobBanner();
        break;
      case "logs":
        await openLogs(id);
        break;
      case "close":
        modal.close();
        break;
      case "to-versions":
        modal.close();
        break;
      case "to-data":
      case "to-models":
        modal.close();
        location.hash = a === "to-data" ? "datasets" : "models";
        break;
      case "new":
        state = await api("state");
        jobBanner();
        openNew(key);
        break;
      case "save":
        await saveModels();
        break;
      case "probe":
        await probeModel(key);
        break;
      case "resetModels":
        modelPage();
        break;
      case "cancel": {
        const job = jobs().find((j) => j.id === id);
        if (job && confirm(`停止 ${dataset(job.dataset).name} 的任务？已完成的文件将保留。`)) {
          const stopped = await api("cancel", { id });
          if (state.jobs) state.jobs = state.jobs.map((j) => j.id === id ? stopped : j);
          if (state.job?.id === id) state.job = stopped;
          jobBanner();
        }
        break;
      }
      case "resume": {
        const i = Number(n);
        const prefix = i ? `复用前 ${num(i)} 场的记录。` : "从第一场开始。";
        show(
          `从 ${sid(i)} 续跑`,
          `<div class="modal-in"><p>${prefix}沿用 octop-memory ${esc(current.run.version)}，使用提炼模型 <b>${esc(state.models.extractor.model)}</b>，重新提炼本单元从 ${sid(i)} 起的会话，并重新召回。</p>
          ${runReasoning(current.run) ? `<p>沿用源运行的提炼推理模式 · ${esc(runReasoning(current.run))}</p>` : ""}
          <p>其他单元已保存的记录会复用，未完成的部分会继续执行。将另存为新运行，保留原记录和分数。</p>
          <p class="note">本次仅回放与召回，可能产生提炼费用。${current.run.mode === "trace" ? "" : "结束后可单独追加判分。"}</p></div>
          <div class="modal-foot">${btn("close", "取消")}${btn("startResume", "确认续跑", "primary", `data-n="${i}" data-id="${esc(current.run.id)}"`)}</div>`,
        );
        break;
      }
      case "startResume":
        await start({ action: "resume", source: id, from_session: Number(n) + 1 });
        break;
      case "score": {
        const mcq = current.run.dataset === "personamem";
        const upgrade = mcq && current.run.status === "complete";
        const cap = Math.min(state.max_workers, current.run.units || state.max_workers);
        const concurrency = state.jobs && current.run.mode !== "fact"
          ? field("判分并发数", `<select id="scoreWorkers">${workerOptions(cap)}</select>`, "按独立单元并行，结果按回放顺序写入。高并发可能触发模型限流。")
          : "";
        const models = upgrade
          ? `回答模型 ${state.models.reader.model}，复用已有充分性判分，另存一份运行记录`
          : mcq ? `回答模型 ${state.models.reader.model} 和辅助裁判 ${state.models.judge.model}` : state.models.judge.model;
        show(
          upgrade ? "补算四选一准确率" : mcq ? "追加四选一作答与诊断" : "追加语义判分",
          `<div class="modal-in"><p>复用 ${esc(current.run.name)} 的召回结果。使用${esc(models)}。不会重新提炼，可能产生模型费用。</p>
          ${concurrency}${mcq && !upgrade ? '<label class="check"><input id="mcqOnly" type="checkbox">仅四选一作答，跳过辅助裁判</label>' : ""}</div><div class="modal-foot">${btn(
            "close",
            "取消",
          )}${btn("startScore", "确认判分", "primary")}</div>`,
        );
        break;
      }
      case "startScore":
        await start({ action: "score", source: current.run.id, workers: Number($("#scoreWorkers")?.value || 1), mcq_only: !!$("#mcqOnly")?.checked });
        break;
      case "dataset":
        showDataset(dataset(key));
        break;
      case "inspect":
        if (jobs().some((j) => j.run === id)) {
          state = await api("state");
          jobBanner();
        }
        inspect(id);
        break;
      case "cumulative":
      case "single":
        bySession = a === "single";
        drawChart();
        break;
      case "series":
        if (visible.has(key)) {
          if (visible.size === 1) return;
          visible.delete(key);
        } else visible.add(key);
        drawChart();
        break;
      case "slice":
        tab = "questions";
        reset();
        filter = key;
        overview();
        $(".details").scrollIntoView({ behavior: "smooth" });
        break;
      case "metrics":
        metrics();
        break;
      case "questions":
      case "sessions":
        tab = a;
        reset();
        overview();
        break;
      case "next":
      case "prev":
        page += a === "next" ? 1 : -1;
        renderRows();
        break;
      case "detail":
        await openSession(+n, +j, tab === "questions" ? "grade" : "raw");
        break;
      case "prevSession":
      case "nextSession":
        await openSession(detail.n + (a === "prevSession" ? -1 : 1), 0, detail.stage);
        break;
      case "stage":
        detail.stage = key;
        showTrace();
        break;
      case "source": {
        const i = detail.row.trace.raw.events.findIndex((x) => x.id === id);
        if (i < 0) {
          toast("该来源不在本场原始消息中");
          break;
        }
        detail.stage = "raw";
        showTrace();
        const record = modal.querySelectorAll(".record")[i];
        record.classList.add("highlight");
        record.scrollIntoView({ block: "center" });
        break;
      }
    }
  } catch (err) {
    toast(err.message, true);
  }
});
document.addEventListener("change", async (e) => {
  const t = e.target;
  try {
    if (t.id === "runPick") inspect(t.value);
    if (t.id === "sessionPick") await openSession(+t.value, 0, detail.stage);
    if (t.id === "questionPick") {
      detail.j = +t.value;
      showTrace();
    }
    if (t.id === "filter") {
      filter = t.value;
      page = 0;
      updateTable();
    }
    if (t.dataset.role) {
      clearProbe(t.closest(".model"));
      modelFields(t.dataset.role);
    }
    if (t.id === "workers") updateWorkerHelp();
    if (t.id === "enginePick") {
      const engine = installedEngine(t.value);
      const mode = $("#reasoning")?.value || "inherit";
      const keep = engine.reasoning_modes.includes(mode);
      $("#engine-reasoning").innerHTML = runReasoningField(keep ? mode : "inherit", engine);
      if (!keep && mode !== "inherit") toast("所选版本不支持原推理模式，已恢复为继承记忆库。");
      updateNew(false);
    }
    if (["datasetPick", "phase", "system", "reasoning"].includes(t.id)) updateNew(t.id === "datasetPick");
  } catch (err) {
    toast(err.message, true);
  }
});
document.addEventListener("input", (e) => {
  const card = e.target.closest("#models .model");
  if (card) clearProbe(card);
  if (e.target.id === "search") {
    term = e.target.value;
    page = 0;
    updateTable();
  }
  if (e.target.id === "limit") updateNew(false);
});
document.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (e.target.id === "start-form") {
    const data = Object.fromEntries(new FormData(e.target));
    if (data.action === "mcq") Object.assign(data, { action: "run", mcq_only: true });
    try {
      await start(data);
    } catch (err) {
      toast(err.message, true);
    }
  } else if (e.target.id === "models")
    try {
      await saveModels();
    } catch (err) {
      toast(err.message, true);
    }
});
modal.addEventListener("close", () => {
  pending++;
  if (!modal.open) modal.innerHTML = "";
});
modal.addEventListener("click", (e) => {
  if (e.target === modal && e.clientX < modal.getBoundingClientRect().left) modal.close();
});
window.addEventListener("hashchange", () => {
  modal.close();
  reset();
  window.scrollTo(0, 0);
  if (state) render();
});
window.addEventListener("resize", () => {
  if ($("#chart")) drawChart();
});
sync().then(() => {
  if (state && route() !== "versions") checkReleases();
  const id = new URLSearchParams(location.search).get("log");
  if (id && state?.runs.some((run) => run.id === id && run.has_log)) openLogs(id);
});
