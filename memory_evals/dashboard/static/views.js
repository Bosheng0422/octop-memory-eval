const budgetLabel = (budget) =>
  budget?.mode === "auto"
    ? "自动调整（短输入起始 " + num(budget.seed_tokens) + " tokens）"
    : num(budget?.max_tokens) + " tokens";
const canRun = (d) => d.ready && d.mode !== "task";
const field = (label, child, tip = "") =>
  `<label class="field"><span>${esc(label)}</span>${child}${
    tip ? `<small>${esc(tip)}</small>` : ""
  }</label>`;
const input = (name, value, extra = "") => `<input name="${name}" value="${esc(value)}" ${extra}>`;
const match = (...items) => items.join(" ").toLowerCase().includes(term.trim().toLowerCase());
const dsStatus = (d) =>
  !d.ready
    ? badge("待准备")
    : d.mode === "task"
    ? badge("仅任务", "orange")
    : badge("已就绪", "green");
function dataPage() {
  const ds = state.datasets;
  el.innerHTML =
    head(`数据集 <small>${ds.length}</small>`, refresh() + createBtn()) +
    `<div class="panel details"><div class="table-tools"><h2>已就绪 ${
      ds.filter((d) => d.ready).length
    } 套 <small>可回放 ${
      ds.filter(canRun).length
    } 套</small></h2><div class="actions">${inputSearch(
      "搜索数据集或版本",
    )}<select id="filter" aria-label="筛选评测方式">${opts(
      [["", "全部方式"], ...Object.entries(modes)],
      filter,
    )}</select></div></div><div id="rows"></div></div>`;
  datasetRows();
}
function datasetRows() {
  const ds = state.datasets.filter(
    (d) => (!filter || d.mode === filter) && match(d.name, d.key, d.subset),
  );
  const body = ds
    .map(
      (d) =>
        `<tr data-do="dataset" data-key="${esc(d.key)}"><td><b>${esc(d.name)}</b><small>${esc(
          d.subset,
        )}</small></td><td>${dsStatus(d)}</td><td>${esc(modes[d.mode])}</td><td>${num(
          d.units,
        )}</td><td>${num(d.counts.sessions)}</td><td>${num(
          d.counts.queries ?? d.counts.tasks,
        )}</td><td>${btn("dataset", "详情", "link", `data-key="${esc(d.key)}"`)}${
          canRun(d) ? datasetAction(d) : ""
        }</td></tr>`,
    )
    .join("");
  $("#rows").innerHTML = body
    ? table(
        ["数据集 / 子集", "本地状态", "评测方式", "单元数", "会话数", "题目 / 任务", "操作"],
        body,
      )
    : '<p class="empty">未找到匹配的数据集</p>';
}
function datasetAction(d) {
  const job = jobs().find((j) => activeJob(j) && j.dataset === d.key);
  return job
    ? btn("logs", "实时日志", "light small", `data-id="${esc(job.run)}"`)
    : btn("new", "新建评测", "light small", `data-key="${esc(d.key)}"`);
}
function prepareInstructions(d) {
  if (d.key === "personamem") return "make setup-personamem";
  // Only publish a dataset if preparation succeeded. Failed imports may leave empty files.
  return [
    "mkdir -p datasets/prepared",
    `test ! -e datasets/prepared/${d.key}`,
    'stage=$(mktemp -d datasets/import-XXXXXX)',
    `.venv/bin/python -m memory_evals prepare ${d.key} --full --out "$stage/data"`,
    `mv "$stage/data/${d.key}" datasets/prepared/`,
  ].join(" &&\\\n  ");
}
function showDataset(d) {
  const rs = state.runs.filter((r) => r.dataset === d.key);
  show(
    d.name + " · " + d.subset,
    `<div class="modal-in">${dsStatus(d)}<p>${esc(d.note)}</p>
 ${facts([
   ["评测方式", modes[d.mode]],
   ["评测单元", d.boundary],
   ["本地目录", "datasets/prepared/" + d.key + "/"],
   ["单元数", num(d.units)],
   ["会话数", num(d.counts.sessions)],
   ["对话轮次", num(d.counts.turns)],
   ["题目 / 任务", num(d.counts.queries ?? d.counts.tasks)],
 ])}
 ${
   d.mode === "task"
     ? '<p class="note">只提供任务输入。需要对应的外部执行环境，无法在这里直接回放。</p>'
     : d.mode === "trace"
     ? '<p class="note">仅记录回放轨迹，不支持语义判分。</p>'
     : ""
 }
 ${
   !d.ready
     ? `<p>先将原始数据放到 datasets/raw/ 下对应的目录，再从仓库根目录执行以下命令。准备完成后面板会自动刷新。</p>
       ${d.key === "longmemeval-s" ? '<p>需要 <a href="https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main" target="_blank" rel="noopener noreferrer">LongMemEval-S 原始文件</a>，路径为 datasets/raw/data/longmemeval-cleaned/longmemeval_s_cleaned.json。</p>' : ""}
       <pre>${esc(prepareInstructions(d))}</pre>`
     : ""
 }
 ${
   rs.length
     ? "<h4>相关运行</h4>" +
       rs
         .map((r) =>
           btn(
             "inspect",
             esc(r.name) + icon("arrow", 14),
             "link related",
             `data-id="${esc(r.id)}"`,
           ),
         )
         .join("")
     : ""
 }${d.ready ? jsonBlock({ counts: d.counts, sha256: d.sha256 }, "数据统计与校验值") : ""}</div>
 <div class="modal-foot">${btn("close", "关闭")}${
   canRun(d) ? datasetAction(d) : ""
 }</div>`,
  );
}
function runPage() {
  el.innerHTML =
    head(`运行记录 <small>${state.runs.length}</small>`, refresh() + createBtn()) +
    `<div class="panel details"><div class="table-tools"><h2>本地运行</h2><div class="actions">${inputSearch(
      "搜索运行、版本、模型或数据集",
    )}<select id="filter" aria-label="筛选运行状态">${opts(
      [
        ["", "全部状态"],
        ...[...new Set(state.runs.map((r) => r.status))].map((s) => [s, statusMap[s]?.[0] || s]),
      ],
      filter,
    )}</select></div></div><div id="rows"></div></div>`;
  runRows();
}
function runRows() {
  const rs = state.runs.filter(
    (r) =>
      (!filter || filter === r.status) && match(r.name, runName(r), r.extractor, r.reader, r.judge, r.system, r.version),
  );
  const body = rs
    .map((r) => {
      const [label, items] = distribution(r),
        total = items.filter(([k]) => k !== "invalid").reduce((s, x) => s + x[1], 0);
      return `<tr data-do="inspect" data-id="${esc(r.id)}"><td><b>${esc(
        runName(r),
      )}</b><small>${esc(r.name)}</small></td><td>${status(r.status)}</td><td>${runType(
        r,
      )}<small>${esc(r.system)}${r.version ? " · v" + esc(r.version) : ""}</small></td><td>${esc(r.extractor || "—")}<small>${esc(
        [r.reader, r.judge].filter(Boolean).join(" / ") || "—",
      )}</small></td><td>${pct(items[0]?.[1], total)}<small>${esc(label)}</small></td><td>${esc(
        date(r),
      )}</td><td>${r.has_log ? btn("logs", "日志", "link", `data-id="${esc(r.id)}"`) : ""}${btn(
        "inspect",
        "查看" + icon("arrow", 14),
        "link",
        `data-id="${esc(r.id)}"`,
      )}</td></tr>`;
    })
    .join("");
  $("#rows").innerHTML = body
    ? table(
        ["数据集 / 运行", "状态", "评测方式", "提炼 / 回答 / 裁判", "主指标", "更新时间", "操作"],
        body,
      )
    : '<p class="empty">未找到运行记录</p>';
}
const reasoningLabels = {
  inherit: "继承记忆库",
  auto: "按阶段自动选择",
  off: "关闭推理",
  low: "低强度推理",
  medium: "中等强度推理",
  high: "开启推理（高）",
  provider_default: "服务商默认",
};
function reasoningLabel(mode, modes = []) {
  if (mode === "high" && modes.includes("off") && !modes.includes("low")) return "开启推理";
  return reasoningLabels[mode] || mode;
}
function runReasoning(r) {
  const mode = r.overrides?.reasoning || r.reasoning;
  const defaults = r.native_defaults?.reasoning;
  if (mode && mode !== "inherit") return reasoningLabel(mode);
  if (defaults) return `继承记忆库（候选 ${reasoningLabel(defaults.candidate)}，情节 ${reasoningLabel(defaults.episode)}）`;
  return mode ? reasoningLabel(mode) : null;
}
function reasoningDetails(usage) {
  const stages = { candidate: "候选", episode: "情节", promotion: "晋升", page: "页面", digest: "摘要", manual_review: "人工复核" };
  const status = { sent: "已发送", unsupported: "不支持，未发送", provider_default: "服务商默认" };
  return Object.entries(usage?.by_reasoning || {}).map(([key, group]) => {
    const [stage, mode, delivery] = key.split("/");
    const thinking = group.reasoning_reported_calls ? `${num(group.reasoning_tokens)}（${group.reasoning_reported_calls}/${group.calls} 次上报）` : "未上报";
    return [
      `${stages[stage] || stage} · ${mode}（${status[delivery] || delivery}）`,
      `${num(group.calls)} 次 · 累计 ${(group.total_latency_ms / 1000).toFixed(1)} 秒 · 输出 ${group.usage_missing_calls ? "用量不全" : num(group.completion_tokens)} · 推理 ${thinking}`,
    ];
  });
}
function metrics() {
  const { run: r, metrics: m } = current;
  const common = [
    ["运行目录", r.id],
    ["记忆系统", r.system],
    ["Octop Memory", r.version],
    ["提炼模型", r.extractor],
    ["回答模型", r.reader],
    ["裁判模型", r.judge],
    ["回答模型调用", m?.reader_usage?.calls],
    ["回答总 tokens", m?.reader_usage?.total_tokens],
    ["复用历史充分性判分", m?.reused_sufficiency ? "是" : null],
    ["Top K", r.k == null ? null : `${r.k}${r.k_source === "octop-memory" ? "（库默认）" : r.k_source === "explicit" ? "（指定）" : ""}`],
    ["候选与情节输出预算", r.native_defaults ? budgetLabel(r.native_defaults.extraction_budget) : null],
    [r.resumed_from ? "本次新增提炼调用" : "提炼模型调用", r.extractor_usage?.calls],
    ["记忆提炼推理模式", runReasoning(r)],
    ...reasoningDetails(r.extractor_usage),
    ["提炼总请求耗时", r.extractor_usage?.total_latency_ms != null ? `${(r.extractor_usage.total_latency_ms / 1000).toFixed(1)} 秒` : null],
    ["其中推理 tokens", r.extractor_usage?.reasoning_reported_calls ? `${num(r.extractor_usage.reasoning_tokens)}（${num(r.extractor_usage.reasoning_reported_calls)} / ${num(r.extractor_usage.calls)} 次请求已报告）` : null],
    ["提炼请求 P50 / P95", r.extractor_usage?.p50_latency_ms != null ? `${num(r.extractor_usage.p50_latency_ms)} / ${num(r.extractor_usage.p95_latency_ms)} ms` : null],
    ["输入 / 输出 tokens", r.extractor_usage ? `${num(r.extractor_usage.prompt_tokens)} / ${num(r.extractor_usage.completion_tokens)}（${num(r.extractor_usage.usage_missing_calls)} 次用量缺失）` : null],
    ["会话记录", num(current.sessions.length)],
    ["会话恢复点", r.can_resume ? "已启用" : null],
    ["提问前快照", r.checkpoints ? "已启用" : null],
    ["已载入题目", num(current.questions.length)],
  ];
  const fraction = (obj) =>
    obj?.total ? `${pct(obj.hits, obj.total)}　${num(obj.hits)} / ${num(obj.total)}` : "—";
  const [label, items] = distribution(r);
  const total = items.reduce((sum, x) => sum + x[1], 0);
  let body = "";
  if (r.qa) {
    body =
      facts([
        ["计划题目", num(r.queries)],
        ["已判分", num(total)],
        [label, fraction({ hits: r.grades.Correct, total })],
        ...items.map(([k, count]) => [grades[k][0], num(count)]),
      ]) + '<p class="note">正确率按已判分的回答计算，未完成的题目不进入分母。</p>';
  } else if (m) {
    body =
      facts([
        ...(r.mcq_accuracy ? [
          ["四选一准确率（主指标）", fraction(r.mcq_accuracy)],
          ["未解析（计错）", r.mcq_accuracy.unparsed],
          ["含基础资料的题目", r.mcq_accuracy.with_profile],
          ...Object.entries(m.mcq_by_kind || {}).map(([kind, value]) => [kind, fraction(value)]),
        ] : []),
        ["原始消息捕获率", fraction(m.storage?.capture)],
        ["候选证据覆盖率", fraction(m.storage?.candidate_coverage)],
        ["原子证据覆盖率", fraction(m.storage?.atom_coverage)],
        ["最终有效 Atom", m.storage?.active_atoms],
        ["召回命中率", fraction(r.hit)],
        ["召回证据覆盖率", fraction(m.recall?.coverage)],
        ["上下文证据覆盖率", fraction(m.context?.coverage)],
        [r.mcq_accuracy ? "上下文充分率（辅助）" : "上下文充分率", fraction(r.support)],
        ["充分性判分无效", r.support?.invalid],
      ]) +
      '<p class="note">充分率衡量可见上下文能否支撑参考答案，只计算有效判分。召回命中率按至少命中一条完整证据的题目计算。无适用样本时显示 —。</p>' +
      jsonBlock(m, "完整组件指标");
  } else body = '<p class="note">此处为已写入的回放与召回结果，暂无判分。</p>';
  if (r.environment) body = jsonBlock(r.environment, "回放环境与依赖版本") + body;
  const ex = r.extraction;
  if (r.native_defaults) {
    body = jsonBlock({ defaults: r.native_defaults, overrides: r.overrides || {} }, "库默认设置与本次显式覆盖") + body;
  }
  if (ex) {
    const ratio = (x) => `${pct(x, ex.attempted)}　${num(x)} / ${num(ex.attempted)}`;
    body = "<h3>提炼质量</h3>" + facts([
      ["候选提炼成功率", ratio(ex.succeeded)],
      ["候选提炼失败率", ratio(ex.failed)],
      ["发生输出截断", ratio(ex.truncated)],
      ["其中推理耗尽预算", ex.reasoning_exhausted == null ? null : `${num(ex.reasoning_exhausted)} 场`],
      ["其中提高预算后提炼成功", ex.budget_recovered == null ? null : `${num(ex.budget_recovered)} 场`],
      ["其中拆分后提炼成功", ex.split_recovered == null ? null : `${num(ex.split_recovered)} 场`],
      ["发生解析异常", ratio(ex.parse_errors)],
      ["情节提炼失败", ex.episode_failures],
      ["页面生成失败", ex.page_failures],
      ["候选晋升率", `${pct(ex.promoted, ex.candidates)}　${num(ex.promoted)} / ${num(ex.candidates)}`],
    ]) + `<p class="note">按有新增事件的会话统计，跳过 ${num(ex.skipped)} 场。截断与解析异常可重叠，包含重试后恢复的异常。失败场次仍参与后续评测。</p>` + body;
  }
  show(
    "指标详情",
    `<div class="modal-in">${status(r.status)}${facts(common)}<h3>${runType(r)}</h3>${body}</div>`,
  );
}
const providers = [
  ["ollama", "Ollama"],
  ["openai-compat", "OpenAI 兼容接口"],
  ["tencent-tokenhub", "腾讯云 TokenHub"],
];
function modelPage() {
  el.innerHTML =
    head(
      "模型配置",
      btn("resetModels", "还原已保存配置") + btn("save", icon("save") + "保存配置", "primary"),
    ) +
    `<form id="models" autocomplete="off">
 ${Object.entries(roleTitle)
   .map(
     ([
       role,
       title,
     ]) => `<section class="panel model" id="${role}Card"><div class="model-title"><span class="mark">${icon(
       role === "judge" ? "judge" : "wand",
       22,
     )}</span><div><h2>${title}</h2><small>${
       role === "judge" ? "评估证据覆盖和上下文充分性" : role === "reader" ? "在 PersonaMem V1 中从四个候选回复里选择一项" : "从对话中提炼候选、原子和情节记忆"
     }</small></div>${btn(
       "probe",
       icon("pulse", 16) + "测试连接",
       "light probe-btn",
       `data-key="${role}" aria-label="测试${title}连接"`,
     )}</div>
 <div class="probe-results" role="status" aria-live="polite"></div>
 ${field(
   "服务提供方",
   `<select name="${role}_provider" data-role="${role}">${opts(
     providers,
     state.models[role].provider,
   )}</select>`,
 )}
 <div id="${role}Fields"></div></section>`,
   )
   .join("")}</form>
 <div class="note model-note">${icon(
   "info",
   18,
 )}<div>测试连接会用当前填写的配置发送固定样例，不会保存配置或发送评测数据。提炼探测使用记忆库默认策略。单独配置重模型时会依次测试两个模型，远程调用可能产生少量费用。<br>保存配置不会调用模型，只影响新任务。${state.models.extractor.key_storage === "file" ? "保存后，手动填写的 API Key 以明文保存在运行面板的机器上（.eval-secrets/dashboard.json），仅当前系统用户可读写。重启后自动读取。环境变量和测试连接中的密钥不会写入文件。" : "当前服务仅暂存 API Key，请在重启前保存密钥。"}</div></div>`;
  for (const role of Object.keys(roleTitle)) modelFields(role);
}
function modelFields(role) {
  const provider = $(`[data-role="${role}"]`).value,
    saved = state.models[role],
    cfg = saved.provider === provider ? saved : {};
  const local = provider === "ollama",
    compat = provider === "openai-compat",
    ex = role === "extractor";
  const env =
    provider === "tencent-tokenhub" ? "TOKENHUB_API_KEY" : `EVAL_${role.toUpperCase()}_API_KEY`;
  const tip =
    cfg.key_status === "env"
      ? "已读取 " + env
      : cfg.key_status === "file"
      ? "已保存到本机文件，留空继续使用。更换服务地址需要重新填写"
      : cfg.key_status === "session"
      ? "仅当前进程可用，留空继续使用"
      : "也可通过 " +
        env +
        " 提供" +
        (compat ? "，同时设置与上方相同的 EVAL_" + role.toUpperCase() + "_BASE_URL" : "");
  $(`#${role}Fields`).innerHTML =
    field(
      "模型名称",
      input(
        role + "_model",
        cfg.model || (local ? "qwen3:4b" : ""),
        'required maxlength="180" placeholder="填写服务支持的模型 ID"',
      ),
    ) +
    (compat
      ? field(
          "API 地址",
          input(
            role + "_base_url",
            cfg.base_url,
            'type="url" required placeholder="https://example.com/v1"',
          ),
          "支持 HTTPS 或本机 HTTP 地址",
        )
      : "") +
    (compat
      ? field(
          "评测请求超时（秒）",
          input(
            role + "_timeout_seconds",
            cfg.timeout_seconds ?? "",
            'type="number" min="0" step="any" placeholder="使用默认值"',
          ),
          "按单次请求设置。测试连接仍限时 30 秒。",
        )
      : "") +
    (compat && ex
      ? field(
          "重模型（可选）",
          input(
            role + "_model_heavy",
            cfg.model_heavy,
            'maxlength="180" placeholder="默认与提炼模型一致"',
          ),
        )
      : "") +
    (local
      ? `<p class="note">请确保运行面板的机器已启动 Ollama，并安装所选模型。</p>${
          ex
            ? `<label class="check"><input type="checkbox" name="extractor_constrain_ids" ${
                cfg.constrain_ids ? "checked" : ""
              }>额外约束来源 ID（实验选项，改变原生输出格式）</label>`
            : ""
        }`
      : field(
          "API Key",
          input(
            role + "_api_key",
            "",
            'type="password" autocomplete="new-password" placeholder="输入新密钥"',
          ),
          tip,
        ) +
        (["session", "file"].includes(cfg.key_status)
          ? `<label class="check"><input type="checkbox" name="${role}_clear_key">${cfg.key_status === "file" ? "清除本机保存的密钥" : "清除暂存密钥"}</label>`
          : ""));
}
function modelDraft(role) {
  const values = {};
  for (const field of $(`#${role}Card`).querySelectorAll("[name]")) {
    const key = field.name.slice(role.length + 1);
    values[key] = field.type === "checkbox" ? field.checked : field.value;
  }
  return values;
}

function clearProbe(card) {
  // Responses belong to one exact draft. Never show a late success after edits.
  card.querySelector(".probe-results").replaceChildren();
}

async function probeModel(role) {
  const card = $(`#${role}Card`);
  const button = card.querySelector(".probe-btn");
  if (button.disabled) return;
  for (const field of card.querySelectorAll("[name]")) {
    if (!field.reportValidity()) return;
  }
  const output = card.querySelector(".probe-results");
  const request = document.createElement("div");
  output.replaceChildren(request);
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  button.innerHTML = '<i class="spinner"></i>测试中';
  const draft = modelDraft(role);
  try {
    const result = await api("probe", { role, ...draft });
    if (!request.isConnected) return;
    request.innerHTML = result.checks
      .map((check) => {
        const label = check.tier === "heavy" ? "重模型" : roleTitle[role];
        return `<div class="probe-line ${check.ok ? "green" : "red"}">${icon(
          check.ok ? "check" : "info",
          17,
        )}
      <div><b>${label}${check.ok ? "可用" : "测试失败"}</b><span>${esc(check.message)}</span></div>
      <small>${num(check.elapsed_ms)} ms</small></div>`;
      })
      .join("");
  } catch (error) {
    if (!request.isConnected) return;
    const message =
      error instanceof TypeError ? "无法连接本地面板服务，请检查服务状态。" : error.message;
    request.innerHTML = `<div class="probe-line red">${icon(
      "info",
      17,
    )}<div><b>未能完成测试</b><span>${esc(message)}</span></div></div>`;
  } finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
    button.innerHTML = icon("pulse", 16) + "测试连接";
  }
}

async function saveModels() {
  const form = $("#models");
  if (!form.reportValidity()) return;
  const payload = Object.fromEntries(Object.keys(roleTitle).map((role) => [role, modelDraft(role)]));
  const models = await api("models", payload);
  state.models = models;
  state.engines = (await api("state")).engines;
  if (route() === "models") modelPage();
  toast(Object.values(models).some((cfg) => cfg.key_status === "file")
    ? "模型配置与密钥已保存到本机"
    : "模型配置已保存");
}

let previewTimer,
  previewVersion = 0;
function previewScope(d) {
  const slot = $("#scope"),
    field = $("#limit"),
    version = ++previewVersion;
  clearTimeout(previewTimer);
  if (!state.progress || !field.checkValidity()) {
    slot.textContent = "";
    return;
  }
  const limit = Number(field.value);
  const display = (x) => {
    if (version !== previewVersion) return;
    const ids = x.unit_ids || [];
    slot.innerHTML = `<div>本次选中 ${num(x.units)} / ${num(d.units)} 个单元 · ${num(x.sessions)} 场会话 · ${num(
      x.turns,
    )} 条消息 · ${num(x.queries)} 道题</div>` + (ids.length
      ? `<details><summary>查看单元 ID${ids.length < x.units ? "（预览前 " + ids.length + " 个）" : ""}</summary>
        <ol class="unit-ids">${ids.map((id) => `<li>${esc(id)}</li>`).join("")}</ol></details>` : "");
  };
  slot.textContent = "正在统计所选单元的会话数…";
  previewTimer = setTimeout(async () => {
    try {
      display(await api("plan?dataset=" + encodeURIComponent(d.key) + "&limit=" + limit + "&details=1"));
    } catch {
      if (version === previewVersion) slot.textContent = "未能预读范围，请检查本地数据。";
    }
  }, 260);
}

const duration = (seconds) => {
  const n = Math.max(0, Math.floor(seconds)),
    h = Math.floor(n / 3600),
    m = Math.floor((n % 3600) / 60);
  return (h ? h + " 小时 " : "") + (m || h ? m + " 分 " : "") + (n % 60) + " 秒";
};
const activeJob = (job) => ["running", "stopping"].includes(job.status);
const jobActions = {
  replay: "仅回放与召回",
  score: "追加判分",
  run: "回放并判分",
  offline: "离线证据判分",
};
const stageLabel = (j) =>
  ({
    prepare: "数据准备",
    extract: j.system === "octop" ? "记忆提炼" : "会话回放",
    recall: "上下文召回",
    grade: j.action === "offline" ? "证据判分" : j.dataset === "personamem" ? "作答与判分" : "裁判判分",
    summary: "报告汇总",
  })[j.phase] || "评测";
function progressView(j, controls = true) {
  const total = j.total || {},
    live = activeJob(j),
    success = j.status === "done",
    replay = j.action === "replay",
    reuse = j.action === "score";
  const order = ["prepare", "extract", "recall", "grade", "summary"];
  const currentPhase = order.indexOf(j.phase);
  const done = (phase) => success || currentPhase > order.indexOf(phase);
  const ratio = (count, total) => (total ? Math.min(100, (100 * count) / total) : 0);
  const steps = order
    .map((key, i) => {
      const skipped = replay && i >= 3,
        reused = reuse && (i === 1 || i === 2);
      const count = [0, j.extracted || 0, j.recalled || 0, j.evaluated || 0, 0][i];
      const size = [null, total.sessions, total.queries, total.queries, null][i];
      const complete =
        !skipped &&
        (success ||
          (reused && currentPhase >= 3) ||
          (i === 0 && done(key)) ||
          (i === 1 && size > 0 && count >= size) ||
          (i === 2 && currentPhase >= 3) ||
          (i === 3 && done(key)));
      const current = !skipped && !complete && currentPhase === i;
      let value = skipped
        ? "不执行"
        : reused && complete
        ? "复用"
        : complete
        ? "已完成"
        : current
        ? live
          ? "执行中"
          : "已中断"
        : "等待中";
      if (!skipped && size != null && !reused)
        value = `${num(count)} / ${num(size)} ${i === 1 ? "场" : "题"}`;
      const width = complete ? 100 : skipped ? 0 : ratio(count, size);
      const tone = skipped
        ? "skip"
        : complete
        ? "finished"
        : current
        ? live
          ? "now"
          : "halted"
        : "";
      return `<div class="job-step ${tone}"><div><span>${
        complete ? icon("check", 14) : i + 1
      }</span>${stageLabel({
        ...j,
        phase: key,
      })}</div><strong>${value}</strong><div class="rail"><i style="width:${width}%"></i></div></div>`;
    })
    .join("");
  const elapsed = j.recovered ? "" : duration((j.ended || Date.now() / 1000) - j.started);
  const n = total.sessions;
  const action = controls
    ? `<div class="actions">
 ${btn("logs", icon("code", 15) + "运行日志", "small", `data-id="${esc(j.run)}"`)}
 ${
   j.sessions || success
     ? btn(
         "inspect",
         live ? "查看已回放产物" : "查看运行",
         "light small",
         `data-id="${esc(j.run)}"`,
       )
     : ""
 }
 ${
   live
     ? btn("cancel", "停止任务", "small", `data-id="${esc(j.id)}" ${j.status === "stopping" ? "disabled" : ""}`)
     : ib("dismiss", "close", "关闭通知", `data-id="${esc(j.id)}"`)
 }</div>`
    : "";
  const extra = [
    j.reasoning ? `提炼推理 · ${esc(reasoningLabel(j.reasoning))}` : "",
    n ? `已完成单元 ${num(j.units_done ?? (reuse || success ? total.units : 0))} / ${num(total.units)}` : "",
    j.workers ? `回放并发 ${num(j.workers)}` : "",
    j.score_workers ? `判分并发 ${num(j.score_workers)}` : "",
    live && j.active_units?.length ? `正在回放单元 ${j.active_units.join("、")}` : "",
    j.workers > 1 && n ? `按序写入 ${num(j.sessions)} / ${num(n)} 场` : "",
    total.turns ? `消息 ${num(j.turns || 0)} / ${num(total.turns)}` : "",
    j.session_messages && !(j.workers > 1) && j.phase === "extract" ? `本场 ${num(j.session_messages)} 条消息` : "",
    j.reused ? `已复用 ${num(j.reused)} 场` : "",
    j.calls ? `模型调用 ${num(j.calls)} 次` : "",
    j.extraction_failed ? `候选提炼失败 ${num(j.extraction_failed)} 场` : "",
    j.truncated ? `截断 ${num(j.truncated)} 场` : "",
    j.reasoning_exhausted ? `推理耗尽预算 ${num(j.reasoning_exhausted)} 场` : "",
    j.budget_recovered ? `提高预算后提炼成功 ${num(j.budget_recovered)} 场` : "",
    j.split_recovered ? `拆分后提炼成功 ${num(j.split_recovered)} 场` : "",
    j.parse_errors ? `解析异常 ${num(j.parse_errors)} 场` : "",
    j.episode_failures ? `情节失败 ${num(j.episode_failures)} 场` : "",
    j.page_failures ? `页面失败 ${num(j.page_failures)} 次` : "",
    j.evaluated
      ? `有效 ${num(j.valid)} · 无效 ${num(j.invalid)} · 不适用 ${num(
          j.evaluated - j.valid - j.invalid,
        )}`
      : "",
    j.phase === "grade" && n ? `已核对 ${num(j.scored)} / ${num(n)} 场` : "",
    elapsed ? "用时 " + elapsed : "",
  ].filter(Boolean);
  const waiting = j.waiting && live && !(j.workers > 1) ? ` · 已等待 ${duration(Date.now() / 1000 - j.updated)}` : "";
  return `<section class="panel job-panel">
 <div class="job-title"><div><h2>${esc(dataset(j.dataset)?.name || j.dataset)} <small>${esc(
   j.resume_session ? `从 ${sid(j.resume_session - 1)} 续跑` : jobActions[j.action],
 )}</small></h2>${status(success ? "complete" : j.status)}</div>${action}</div>
 <div class="job-steps">${steps}</div>
 <div class="job-message ${j.status === "failed" ? "problem" : ""}">${
   live ? '<i class="spinner"></i>' : icon(success ? "check" : "info", 16)
 }
 <div>${success ? "" : `<b>${stageLabel(j)}</b> · `}${esc(j.message)}${waiting}${
   j.log_error ? " · 无法写入日志，请检查目录权限和磁盘空间" : ""
 }</div></div>
 <div class="job-foot">${extra.map((x) => `<span>${x}</span>`).join("")}</div></section>`;
}
let logTimer,
  logSequence = 0;
async function openLogs(id) {
  const seq = ++logSequence;
  show(
    "运行日志",
    `<div class="log-body"><div id="logSummary"></div>
 <div class="log-heading"><h3>最近 160 条记录</h3><span id="logTime"></span></div>
 <div class="log-path">${esc(id)}/progress.log</div>
 <pre id="logText" tabindex="0" aria-label="运行日志">加载中…</pre></div>`,
    true,
  );
  const box = $("#logText");
  async function refreshLogs() {
    if (!box.isConnected || seq !== logSequence) return;
    try {
      const { job, lines } = await api("progress?id=" + encodeURIComponent(id));
      if (!box.isConnected || seq !== logSequence) return;
      const follow = box.scrollHeight - box.clientHeight - box.scrollTop < 38;
      $("#logSummary").innerHTML = job ? progressView(job, false) : "";
      $("#logTime").textContent = job?.recovered
        ? "根据已有产物恢复"
        : job && activeJob(job)
        ? "自动更新中"
        : "已结束";
      box.textContent = lines.join("\n") || "日志尚未写入";
      if (follow) box.scrollTop = box.scrollHeight;
      if (job && activeJob(job)) logTimer = setTimeout(refreshLogs, 1800);
    } catch (error) {
      if (box.isConnected) box.textContent = error.message;
    }
  }
  await refreshLogs();
}
modal.addEventListener("close", () => {
  clearTimeout(logTimer);
  logSequence++;
});
