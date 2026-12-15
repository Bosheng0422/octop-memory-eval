// 面板交互。读取运行与会话 JSON，展示消息、候选、正式记忆、问题和判分。
"use strict";

const el = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (ch) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        ch
      ],
  );
const list = (value) => (Array.isArray(value) ? value : []);
const format = new Intl.NumberFormat("zh-CN");
const count = (n) => (Number.isFinite(n) ? format.format(n) : "—");
const oneBased = (value) => String(Number(value) + 1).padStart(2, "0");
const labels = {
  pending: "待处理",
  running: "运行中",
  writing: "写入中",
  answering: "答题中",
  grading: "评分中",
  awaiting_credentials: "等待云端凭据",
  awaiting_grade: "待云端评分",
  graded_existing: "已有回答已评分",
  complete: "已完成",
  interrupted: "已中断",
  error: "失败",
  failed: "失败",
  Correct: "正确",
  Hallucination: "幻觉",
  Omission: "遗漏",
  invalid: "无效",
  promoted: "已晋升",
  accepted: "已接受",
  rejected: "已拒绝",
  superseded: "已替代",
  promote: "晋升",
  deprecate: "废弃",
  create: "创建",
};
const tones = {
  Correct: "good",
  complete: "good",
  promoted: "good",
  accepted: "good",
  Hallucination: "bad",
  error: "bad",
  failed: "bad",
  invalid: "bad",
  rejected: "bad",
  Omission: "warn",
  interrupted: "warn",
  running: "active",
  writing: "active",
  answering: "active",
  grading: "active",
  awaiting_credentials: "warn",
  awaiting_grade: "warn",
  superseded: "warn",
};
const qTypes = {
  "Basic Fact Recall": "事实回忆",
  "Memory Boundary": "记忆边界",
  "Memory Conflict": "错误前提",
  "Multi-hop Inference": "多跳推理",
  "Dynamic Update": "动态更新",
  "Generalization & Application": "泛化应用",
};
const tabNames = {
  memory: "记忆变化",
  qa: "问答评测",
  messages: "对话原文",
  annotations: "语料标注",
};
const layerNames = {
  atoms: "事实",
  episodes: "情节",
  candidates: "候选",
  decisions: "操作记录",
};
// 页面状态。完整运行进度与当前会话详情分别从服务端读取。
const state = {
  run: null,
  detail: null,
  user: null,
  session: null,
  tab: "memory",
  layer: "atoms",
  filter: "",
  source: "",
  seq: 0,
  busy: false,
  listKey: "",
  detailKey: "",
};

function pill(value) {
  return value
    ? '<span class="pill ' +
        (tones[value] || "") +
        '">' +
        esc(labels[value] || value) +
        "</span>"
    : "";
}
function empty(message) {
  return '<div class="empty">' + esc(message) + "</div>";
}
function showError(message) {
  el("network").hidden = !message;
  el("network").textContent = message || "";
}
function stamp(value, short = false) {
  if (!value) return "";
  // The upstream date strings carry no timezone. Preserve their published wall time.
  const iso = /^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})/.exec(value);
  if (iso) return short ? iso[1] : iso[1] + " " + iso[2];
  const months = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
  ];
  const original = /^(\w{3}) (\d{1,2}), (\d{4}), (\d{2}:\d{2})/.exec(value);
  if (!original || !months.includes(original[1])) return String(value);
  const date =
    original[3] +
    "-" +
    String(months.indexOf(original[1]) + 1).padStart(2, "0") +
    "-" +
    original[2].padStart(2, "0");
  return short ? date : date + " " + original[4];
}
function selectedUser() {
  return list(state.run?.users).find((u) => u.index === state.user);
}
function summary() {
  return list(selectedUser()?.sessions).find((s) => s.index === state.session);
}
function metric(label, value, suffix) {
  return (
    '<div class="metric"><div class="metric-label">' +
    esc(label) +
    '</div><div class="metric-value"><span>' +
    esc(value) +
    "</span>" +
    (suffix ? "<small>" + esc(suffix) + "</small>" : "") +
    "</div></div>"
  );
}
function modelLabel(provider, model) {
  const names = {
    "tencent-tokenhub": "腾讯云 TokenHub",
    "ollama-local": "本地 Ollama",
  };
  return [names[provider] || provider, model].filter(Boolean).join(" / ");
}
function configuredModel(role, config = state.run?.config || {}) {
  return modelLabel(
    config[role + "_provider"] || config.provider,
    config[role],
  );
}
function recordedModel(role, provenance) {
  if (provenance?.provider || provenance?.model) {
    return modelLabel(provenance.provider, provenance.model);
  }
  // A migrated report can contain records created by different models.
  if (state.run?.migration) return "来源未记录";
  return configuredModel(role) || "来源未记录";
}

function metrics() {
  const run = state.run;
  const config = run.config || {};
  const m = run.metrics || {};
  const g = m.grades || {};
  const judged = ["Correct", "Omission", "Hallucination"].reduce(
    (a, k) => a + (g[k] || 0),
    0,
  );
  el("dataset").textContent = run.dataset || "HaluMem";
  const metadata = [
    ["评分", configuredModel("judge", config)],
    ["提炼", configuredModel("extractor", config)],
    ["回答", configuredModel("reader", config)],
  ];
  el("description").innerHTML =
    metadata
      .filter(([, value]) => value)
      .map(
        ([role, value]) =>
          '<span class="stage-model"><span>' +
          role +
          "</span> " +
          esc(value) +
          "</span>",
      )
      .join("") || "按会话查看记忆写入、变化与答题证据";
  el("run-status").innerHTML = pill(run.status);
  el("metrics").innerHTML = [
    metric(
      "已完成会话",
      count(m.completed_sessions),
      "/ " + count(m.session_count),
    ),
    metric("已回答问题", count(m.answered), "/ " + count(m.question_count)),
    metric(
      "遗漏 / 幻觉",
      count(g.Omission || 0) + " / " + count(g.Hallucination || 0),
    ),
    metric(
      "已评分正确率",
      judged
        ? ((100 * (g.Correct || 0)) / judged).toLocaleString("zh-CN", {
            maximumFractionDigits: 1,
          }) + "%"
        : "—",
      judged ? count(g.Correct || 0) + " / " + count(judged) : "",
    ),
  ].join("");
}
function renderList(force = false) {
  const users = list(state.run?.users);
  const user = selectedUser();
  const sessions = list(user?.sessions);
  const signature = JSON.stringify([
    users.map((u) => [u.index, u.uuid]),
    state.user,
    state.session,
    state.filter,
    sessions.map((s) => [
      s.index,
      s.status,
      s.start_time,
      s.question_count,
      s.answered,
    ]),
  ]);
  if (!force && signature === state.listKey) return;
  state.listKey = signature;
  const select = el("user-select");
  if (select) {
    el("user-field").hidden = !users.length;
    select.innerHTML = users
      .map(
        (u) =>
          '<option value="' +
          esc(u.index) +
          '">' +
          esc(
            "用户 " +
              oneBased(u.index) +
              " · " +
              (u.name || u.uuid?.slice(0, 8) || ""),
          ) +
          "</option>",
      )
      .join("");
    if (user) select.value = String(user.index);
  }
  const filter = state.filter.trim().toLowerCase();
  const visible = sessions.filter((s) =>
    [
      s.session_id,
      "会话 " + oneBased(s.index),
      s.start_time,
      stamp(s.start_time),
      user?.uuid,
    ]
      .join(" ")
      .toLowerCase()
      .includes(filter),
  );
  el("session-count").textContent = filter
    ? visible.length + "/" + sessions.length
    : count(sessions.length);
  const nav = el("session-list");
  const oldScroll = nav.scrollTop;
  const focusID = document.activeElement?.dataset?.session;
  nav.innerHTML =
    visible
      .map((s) => {
        const picked = s.index === state.session;
        const name = labels[s.status] || s.status || "";
        return (
          '<button type="button" class="session-link' +
          (picked ? " chosen" : "") +
          '" data-session="' +
          esc(s.index) +
          '" ' +
          (picked ? 'aria-current="true"' : "") +
          '><span class="session-line"><strong>会话 ' +
          esc(oneBased(s.index)) +
          '</strong><span class="status-text"><i class="tiny-dot ' +
          (tones[s.status] || "") +
          '"></i>' +
          esc(name) +
          '</span></span><span class="session-sub"><span>' +
          esc(stamp(s.start_time, true)) +
          "</span><span>" +
          count(s.question_count) +
          " 题</span></span></button>"
        );
      })
      .join("") || empty(filter ? "没有匹配的会话" : "暂无会话");
  nav.scrollTop = oldScroll;
  if (focusID)
    Array.from(nav.querySelectorAll("button"))
      .find((b) => b.dataset.session === focusID)
      ?.focus({ preventScroll: true });
}
// 通过原始事件 ID，把候选和正式记忆的证据跳转到对应发言。
function sourceLinks(ids) {
  const unique = [...new Set(list(ids).filter(Boolean))];
  return unique.length
    ? '<div class="source-actions"><span class="dim">原文</span>' +
        unique
          .map(
            (id) =>
              '<button type="button" class="source-btn" data-source="' +
              esc(id) +
              '" title="' +
              esc(id) +
              '">' +
              esc(String(id).split("/").at(-1)) +
              "</button>",
          )
          .join("") +
        "</div>"
    : "";
}
function sourceInfo(record) {
  const ids = [...list(record.raw_event_ids), record.quote_event_id].filter(
    Boolean,
  );
  return (
    (record.verbatim_quote
      ? '<div class="evidence"><span class="dim">证据原文</span><p>' +
        esc(record.verbatim_quote) +
        "</p></div>"
      : "") + sourceLinks(ids)
  );
}
function details(title, html, key) {
  return (
    '<details data-fold="' +
    esc(key) +
    '"><summary>' +
    esc(title) +
    "</summary>" +
    html +
    "</details>"
  );
}
function sourceRecord(record, layer, changes) {
  const id = record.id || "";
  const isCreated = list(changes?.created).includes(id),
    isUpdated = list(changes?.updated).includes(id);
  let status = "";
  if (layer === "atoms") {
    status = isCreated ? "新增" : isUpdated ? "已变更" : "";
    if (record.deprecated || record.deprecated_at)
      status += (status ? " · " : "") + "已废弃";
  }
  const title = record.assertion || record.summary || record.content || "";
  const meta = [record.subject_name || record.subject, record.emotion]
    .filter((s) => typeof s === "string")
    .map(esc)
    .join(" · ");
  return (
    '<article class="card"><div class="card-head"><div class="meta-row">' +
    (status
      ? '<span class="pill ' +
        (isCreated ? "good" : "warn") +
        '">' +
        esc(status) +
        "</span>"
      : "") +
    pill(record.status) +
    (meta ? "<span>" + meta + "</span>" : "") +
    '</div></div><p class="record-text">' +
    esc(title) +
    "</p>" +
    details(
      "来源与标识",
      '<p class="meta">记录 ID <code>' +
        esc(id) +
        "</code></p>" +
        (record.superseded_by
          ? '<p class="meta">替代记录 <code>' +
            esc(record.superseded_by) +
            "</code></p>"
          : "") +
        (record.candidate_id
          ? '<p class="meta">来源候选 <code>' +
            esc(record.candidate_id) +
            "</code></p>"
          : "") +
        sourceInfo(record),
      layer + "-" + id,
    ) +
    "</article>"
  );
}
// 记忆页签展示这一场写入后的候选、事实、情节和处理日志。
function memoryView(s) {
  const m = s.memory;
  if (!m)
    return empty(
      s.status === "pending"
        ? "本场会话尚未写入。可以先查看对话原文。"
        : s.status === "complete"
        ? "此场会话没有记忆写入记录。"
        : "当前还没有可查看的记忆写入结果。",
    );
  const changes = m.atom_changes || {};
  const chips = Object.keys(layerNames)
    .map(
      (k) =>
        '<button type="button" data-layer="' +
        k +
        '" class="' +
        (state.layer === k ? "chosen" : "") +
        '" aria-pressed="' +
        (state.layer === k) +
        '">' +
        layerNames[k] +
        " " +
        count(list(m[k]).length) +
        "</button>",
    )
    .join("");
  const delta = [
    Array.isArray(changes.created) && "新增 " + changes.created.length,
    Array.isArray(changes.updated) && "变更 " + changes.updated.length,
    Number.isFinite(m.active_atom_count) &&
      "累计有效事实 " + m.active_atom_count,
  ].filter(Boolean);
  const k = state.layer;
  const records = list(m[k]);
  const cards = records
    .map((r) => {
      if (k !== "decisions") return sourceRecord(r, k, changes);
      return (
        '<article class="change-item"><div class="card-head"><strong>' +
        esc(labels[r.action] || r.action || "操作") +
        '</strong><span class="dim">' +
        esc(stamp(r.timestamp || r.created_at)) +
        "</span></div>" +
        (r.reason || r.reasoning
          ? "<p>" + esc(r.reason || r.reasoning) + "</p>"
          : "") +
        details(
          "操作详情",
          "<pre>" + esc(JSON.stringify(r, null, 2)) + "</pre>",
          "op-" + (r.id || records.indexOf(r)),
        ) +
        "</article>"
      );
    })
    .join("");
  const ext = m.extraction || {};
  const warnings = [
    ...list(ext.warnings),
    ext.cap_warning,
    ext.failure_reason && "候选提炼失败 · " + ext.failure_reason,
    ...list(ext.episodes?.warnings),
    ext.episodes?.failure_reason,
  ].filter(Boolean);
  const extra = [
    m.raw &&
      "原始消息已捕获 " + count(m.raw.count) + " / " + count(m.raw.submitted),
    m.raw?.capture?.skipped_too_short > 0 &&
      "过滤过短消息 " + count(m.raw.capture.skipped_too_short),
  ].filter(Boolean);
  const diagnostic =
    extra.length || warnings.length
      ? details(
          "写入诊断" + (warnings.length ? " · 有提示" : ""),
          '<p class="dim">' +
            esc(extra.join("　·　")) +
            "</p>" +
            warnings
              .map(
                (w) =>
                  '<p class="notice">' +
                  esc(typeof w === "string" ? w : JSON.stringify(w)) +
                  "</p>",
              )
              .join(""),
          "stage",
        )
      : "";
  return (
    '<div class="section-heading"><h3>本场写入</h3><span class="subdued">' +
    esc(delta.join("　·　")) +
    '</span></div><p class="dim">本场提炼 · ' +
    esc(recordedModel("extractor", s.memory_provenance)) +
    '</p><div class="control-row"><div class="segmented" aria-label="记忆记录类型">' +
    chips +
    "</div></div>" +
    (cards || empty("本场没有" + layerNames[k] + "记录。")) +
    diagnostic
  );
}
// 问答页签依次显示题目、真实召回、回答、参考答案和裁判结果。
function questionView(s) {
  const qs = list(s.questions);
  if (!qs.length) return empty("这场会话没有评测题。");
  return qs
    .map((q) => {
      const idx = q.index ?? qs.indexOf(q);
      const grade =
        q.grade?.label ||
        q.grade?.evaluation_result ||
        (typeof q.grade === "string" ? q.grade : "");
      const snippets = list(q.snippets);
      const recall = snippets
        .map(
          (r, i) =>
            '<div class="evidence"><span class="dim">召回 ' +
            (i + 1) +
            (r.layer ? " · " + esc(r.layer) : "") +
            "</span><p>" +
            esc(r.text || r.content || r.assertion) +
            "</p>" +
            sourceLinks([...list(r.raw_event_ids), r.quote_event_id]) +
            "</div>",
        )
        .join("");
      const gold = list(q.evidence)
        .map(
          (e) =>
            '<p class="evidence">' +
            esc(typeof e === "string" ? e : e.memory_content) +
            "</p>",
        )
        .join("");
      const showResult = q.prediction != null || q.grade != null;
      const reader =
        q.prediction == null
          ? ""
          : recordedModel("reader", q.prediction_provenance);
      const judge = grade
        ? recordedModel("judge", q.grade)
        : configuredModel("judge");
      const ctx =
        q.context != null && q.context !== ""
          ? details(
              "查看回答模型收到的上下文",
              "<pre>" + esc(q.context) + "</pre>",
              "ctx-" + idx,
            )
          : "";
      return (
        '<article class="q-card"><div class="card-head"><div class="meta-row"><span>题目 ' +
        (idx + 1) +
        "</span><span>" +
        esc(qTypes[q.question_type] || q.question_type) +
        "</span></div>" +
        (grade
          ? pill(grade)
          : '<span class="pill">' +
            (q.prediction != null ? "待评分" : "待作答") +
            "</span>") +
        "</div><h3>" +
        esc(q.question) +
        '</h3><div class="response-grid"><div class="answer-box"><h4>模型回答' +
        (reader ? " · " + esc(reader) : "") +
        "</h4><p>" +
        esc(q.prediction ?? "尚未生成") +
        '</p></div><div class="answer-box"><h4>参考答案</h4><p>' +
        esc(q.answer) +
        "</p></div></div>" +
        '<div class="judgment"><h4>' +
        (grade ? "评分模型" : "预设评分模型") +
        (judge ? " · " + esc(judge) : "") +
        "</h4>" +
        (q.grade?.reasoning ? "<p>" + esc(q.grade.reasoning) + "</p>" : "") +
        "</div>" +
        details(
          "标注证据 · " + list(q.evidence).length,
          gold || '<p class="dim">这道题没有标注证据。</p>',
          "gold-" + idx,
        ) +
        (showResult
          ? details(
              "实际召回 · " + snippets.length,
              recall || '<p class="dim">未召回条目。</p>',
              "recall-" + idx,
            ) + ctx
          : "") +
        "</article>"
      );
    })
    .join("");
}
function annotationsView(s) {
  const points = list(s.memory_points);
  return (
    '<div class="section-heading"><h3>参考记忆点</h3><span class="subdued">HaluMem 标注</span></div>' +
    (points
      .map((point, i) => {
        const kind =
          {
            "Persona Memory": "人物",
            "Relationship Memory": "关系",
            "Event Memory": "事件",
          }[point.memory_type] || point.memory_type;
        const distractor = point.memory_source === "interference";
        const isUpdate = point.is_update === true || point.is_update === "True";
        const original = list(point.original_memories);
        return (
          '<article class="card"><div class="meta-row"><span>标注 ' +
          esc(point.index ?? i + 1) +
          "</span><span>" +
          esc(kind) +
          "</span>" +
          (distractor ? '<span class="pill warn">干扰项</span>' : "") +
          (isUpdate ? '<span class="pill active">更新</span>' : "") +
          '</div><p class="record-text">' +
          esc(point.memory_content) +
          "</p>" +
          (original.length
            ? details(
                "此前的参考记忆",
                original
                  .map((v) => '<p class="evidence">' + esc(v) + "</p>")
                  .join(""),
                "prior-" + i,
              )
            : "") +
          "</article>"
        );
      })
      .join("") || empty("本场没有参考记忆点。"))
  );
}
function messageView(s) {
  const raw = list(s.memory?.raw?.events);
  const messages = list(s.dialogue).length ? s.dialogue : raw;
  if (!messages.length) return empty("此会话没有原始消息。");
  return messages
    .map((turn, i) => {
      const generated = s.session_id + "-m" + String(i).padStart(2, "0");
      const native =
        raw.find((event) => event.id === generated) ||
        (raw[i]?.role === turn.role && raw[i]?.content === turn.content
          ? raw[i]
          : null);
      const id = turn.id || native?.id || generated;
      const role =
        turn.role === "assistant"
          ? "助手"
          : turn.role === "user"
          ? "用户"
          : turn.role;
      return (
        '<article class="message ' +
        (turn.role === "user" ? "user" : "") +
        (id && id === state.source ? " highlight" : "") +
        '" data-event="' +
        esc(id) +
        '"><div class="card-head"><div class="meta-row"><strong>' +
        esc(role) +
        "</strong><span>" +
        esc(stamp(turn.timestamp)) +
        '</span></div><code class="mono">' +
        esc(id) +
        "</code></div><p>" +
        esc(turn.content) +
        "</p></article>"
      );
    })
    .join("");
}
function renderDetail(force = false) {
  const s = state.detail;
  const detail = el("session");
  detail.setAttribute("aria-busy", "false");
  if (!s) {
    detail.innerHTML = empty(
      state.session == null ? "暂无可查看的会话。" : "正在读取会话…",
    );
    return;
  }
  const signature = JSON.stringify([
    s,
    state.tab,
    state.layer,
    state.source,
    state.run?.config,
    Boolean(state.run?.migration),
  ]);
  if (!force && signature === state.detailKey) return;
  state.detailKey = signature;
  const openKeys = new Set(
    [...detail.querySelectorAll("details[open]")].map((d) => d.dataset.fold),
  );
  const focused = document.activeElement;
  const focusKey = focused?.dataset?.tab || focused?.dataset?.layer;
  const user = selectedUser();
  const msgs =
    list(s.dialogue).length || list(s.memory?.raw?.events).length || 0;
  const tabCounts = { qa: list(s.questions).length, messages: msgs };
  const tabs = Object.entries(tabNames)
    .map(
      ([k, name]) =>
        '<button type="button" class="tab ' +
        (state.tab === k ? "current" : "") +
        '" data-tab="' +
        k +
        '" aria-pressed="' +
        (state.tab === k) +
        '">' +
        name +
        (tabCounts[k] != null
          ? '<span class="tabcount">' + count(tabCounts[k]) + "</span>"
          : "") +
        "</button>",
    )
    .join("");
  const error = s.error
    ? '<div class="notice state-note">' + esc(s.error) + "</div>"
    : "";
  detail.innerHTML =
    '<div class="detail-top"><div><div class="kicker">用户 ' +
    esc(oneBased(user?.index ?? 0)) +
    " <code>" +
    esc(user?.uuid) +
    "</code></div><h2>会话 " +
    esc(oneBased(s.index)) +
    '</h2><div class="meta">' +
    esc(stamp(s.start_time)) +
    "　·　" +
    msgs +
    " 条消息　·　" +
    list(s.questions).length +
    " 道题</div></div>" +
    pill(s.status) +
    "</div>" +
    error +
    '<div class="tabs" aria-label="会话内容">' +
    tabs +
    '</div><div id="panel">' +
    {
      memory: memoryView,
      qa: questionView,
      messages: messageView,
      annotations: annotationsView,
    }[state.tab](s) +
    "</div>";
  detail.querySelectorAll("details").forEach((d) => {
    if (openKeys.has(d.dataset.fold)) d.open = true;
  });
  if (focusKey)
    [...detail.querySelectorAll("button[data-tab],button[data-layer]")]
      .find((b) => (b.dataset.tab || b.dataset.layer) === focusKey)
      ?.focus({ preventScroll: true });
}
function applyLocation() {
  const params = new URLSearchParams(location.hash.slice(1));
  const users = list(state.run?.users);
  const user =
    users.find(
      (u) => params.has("user") && u.index === Number(params.get("user")),
    ) || users[0];
  const sessions = list(user?.sessions);
  const s =
    sessions.find(
      (s) => params.has("session") && s.index === Number(params.get("session")),
    ) ||
    sessions.find((s) => s.status === "running") ||
    sessions[0];
  const selectionChanged =
    state.user !== (user?.index ?? null) ||
    state.session !== (s?.index ?? null);
  if (selectionChanged) {
    state.detail = null;
    state.detailKey = "";
    state.layer = "atoms";
  }
  state.user = user?.index ?? null;
  state.session = s?.index ?? null;
  state.tab = Object.hasOwn(tabNames, params.get("tab"))
    ? params.get("tab")
    : "memory";
  state.source = params.get("source") || "";
  return selectionChanged;
}
function navigate(user, session, tab, source = "") {
  const params = new URLSearchParams({
    user: String(user),
    session: String(session),
    tab,
  });
  if (source) params.set("source", source);
  const hash = "#" + params;
  if (hash !== location.hash) location.hash = hash;
}
async function json(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error("HTTP " + response.status);
  return await response.json();
}
// 快速切换会话时，只使用最新一次详情请求的响应。
async function loadDetail() {
  const seq = ++state.seq,
    user = state.user,
    session = state.session,
    jumpToSource = !state.detail && !!state.source;
  if (user == null || session == null) {
    renderDetail();
    return;
  }
  if (!state.detail) {
    renderDetail();
    el("session").setAttribute("aria-busy", "true");
  }
  try {
    const data = await json(
      "/api/users/" +
        encodeURIComponent(user) +
        "/sessions/" +
        encodeURIComponent(session),
    );
    if (seq !== state.seq) return;
    state.detail = data;
    renderDetail();
    if (jumpToSource)
      el("session")
        .querySelector(".highlight")
        ?.scrollIntoView({ block: "center", behavior: "auto" });
  } catch (err) {
    if (seq !== state.seq) return;
    el("session").setAttribute("aria-busy", "false");
    showError("会话读取失败（" + err.message + "），可点击刷新重试。");
    if (!state.detail)
      el("session").innerHTML = empty("会话详情暂时无法读取。");
  }
}
// 先更新整体进度，再刷新当前会话。busy 用来避免刷新请求叠加。
async function refresh() {
  if (state.busy) return;
  state.busy = true;
  el("refresh").disabled = true;
  try {
    const data = await json("/api/run");
    const previous = state.run;
    state.run = data;
    if (!previous || state.user == null || !summary()) applyLocation();
    const statusText = data.error ? "运行异常：" + data.error : "";
    showError(statusText);
    metrics();
    renderList();
    await loadDetail();
  } catch (err) {
    showError("运行记录读取失败（" + err.message + "），可点击刷新重试。");
    if (!state.run) {
      el("description").textContent = "等待本地评测服务";
      el("session").setAttribute("aria-busy", "false");
      el("session").innerHTML = empty("尚未取得运行记录。");
    }
  } finally {
    el("refresh").disabled = false;
    state.busy = false;
  }
}
window.addEventListener("hashchange", async () => {
  if (!state.run) return;
  const changed = applyLocation();
  renderList();
  if (changed || !state.detail) await loadDetail();
  else {
    renderDetail();
    if (state.source)
      el("session")
        .querySelector(".highlight")
        ?.scrollIntoView({ block: "center" });
  }
});
function closeTimeline() {
  el("timeline-content").classList.remove("expanded");
  el("timeline-toggle").setAttribute("aria-expanded", "false");
  el("timeline-toggle").textContent = "展开";
}
el("timeline-toggle").addEventListener("click", () => {
  const open = el("timeline-content").classList.toggle("expanded");
  el("timeline-toggle").setAttribute("aria-expanded", String(open));
  el("timeline-toggle").textContent = open ? "收起" : "展开";
});
el("refresh").addEventListener("click", refresh);
el("filter").addEventListener("input", (e) => {
  state.filter = e.target.value;
  renderList();
});
el("user-select").addEventListener("change", (e) => {
  const u = list(state.run?.users).find(
    (u) => u.index === Number(e.target.value),
  );
  state.filter = "";
  el("filter").value = "";
  if (u) navigate(u.index, u.sessions?.[0]?.index ?? 0, "memory");
});
el("session-list").addEventListener("click", (e) => {
  const b = e.target.closest("[data-session]");
  if (b) {
    navigate(state.user, Number(b.dataset.session), state.tab);
    closeTimeline();
  }
});
el("session").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.tab) navigate(state.user, state.session, b.dataset.tab);
  if (b.dataset.layer) {
    state.layer = b.dataset.layer;
    renderDetail();
  }
  if (b.dataset.source) {
    const id = b.dataset.source;
    const current = [
      ...list(state.detail?.dialogue),
      ...list(state.detail?.memory?.raw?.events),
    ].some((m) => m.id === id);
    const n = /(?:^|[/:_-])s(\d+)-m\d+$/i.exec(id);
    const target = !current && n ? Number(n[1]) : state.session;
    if (!list(selectedUser()?.sessions).some((s) => s.index === target)) return;
    navigate(state.user, target, "messages", id);
  }
});
refresh();
setInterval(() => {
  if (!document.hidden && state.run?.status !== "complete") refresh();
}, 5000);
