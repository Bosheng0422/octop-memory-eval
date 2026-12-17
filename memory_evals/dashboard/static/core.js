"use strict";
const $ = (s) => document.querySelector(s);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const num = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
const pct = (n, d) => (d ? ((100 * n) / d).toFixed(1).replace(/\.0$/, "") + "%" : "—");
const icons = {
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  db: "M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0",
  clock: "M3 12a9 9 0 1 0 3-6.7L3 8m0-5v5h5m4-1v5l3 2",
  tune: "M3 6h4m4 0h10M3 12h10m4 0h4M3 18h5m4 0h9M7 4h4v4H7zM13 10h4v4h-4zM8 16h4v4H8z",
  plus: "M5 12h14M12 5v14",
  arrow: "M9 6l6 6-6 6",
  back: "M15 6l-6 6 6 6",
  down: "M6 9l6 6 6-6",
  search: "M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5",
  refresh: "M20 6v5h-5M4 18v-5h5M20 11a8 8 0 0 0-14-5M4 13a8 8 0 0 0 14 5",
  close: "M6 6l12 12M18 6L6 18",
  check: "M5 12l5 5L20 6",
  layers: "M12 3l10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  chip: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  judge: "M3 7h18M12 3v17M6 20h12M6 7l-4 8a5 5 0 0 0 8 0L6 7m12 0-4 8a5 5 0 0 0 8 0l-4-8",
  calendar: "M4 5h16v16H4zM8 3v4m8-4v4M4 10h16",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v5m0-9v.5",
  play: "M6 4l13 8-13 8z",
  save: "M4 3h12l5 5v13H4zM8 3v6h8V3M8 21v-7h9v7",
  code: "M7 7l-5 5 5 5M17 7l5 5-5 5M14 3l-4 18",
  wand: "M4 18l12-12 3 3L7 21l-3-3Zm8-8 3 3M6 3v6M3 6h6m10 8v6m-3-3h6",
  line: "M3 3v18h18M6 15l5-6 4 3 6-8",
  pulse: "M2 12h5l3-8 4 16 3-8h5",
  ring: "M10 3a9 9 0 1 0 11 11h-11zM14 3v7h7a9 9 0 0 0-7-7Z",
};
const icon = (name, size = 17) =>
  `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round"><path d="${icons[name]}"/></svg>`;
const btn = (action, text, cls = "", extra = "") =>
  `<button type="button" data-do="${action}" class="${cls}" ${extra}>${text}</button>`;
const ib = (a, ic, label, extra = "") =>
  btn(a, icon(ic), "icon-btn", `aria-label="${label}" title="${label}" ${extra}`);
const opts = (rows, value) =>
  rows
    .map(
      ([id, name]) =>
        `<option value="${esc(id)}" ${id === value ? "selected" : ""}>${esc(name)}</option>`,
    )
    .join("");
const badge = (label, color = "muted") =>
  `<span class="badge ${color}"><i></i>${esc(label)}</span>`;
const statusMap = {
  complete: ["已完成", "green"],
  replayed: ["待判分", "blue"],
  interrupted: ["已中断", "orange"],
  awaiting_credentials: ["待授权", "orange"],
  running: ["运行中", "blue"],
  stopping: ["正在停止", "orange"],
  failed: ["失败", "red"],
  cancelled: ["已停止", "muted"],
};
const status = (s) => badge(...(statusMap[s] || [s || "未知"]));
const grades = {
  Correct: ["正确", "green", "#17b794"],
  Incorrect: ["选错", "red", "#fb7281"],
  unparsed: ["未解析", "orange", "#ffb449"],
  Omission: ["遗漏", "orange", "#ffb449"],
  Hallucination: ["幻觉", "red", "#fb7281"],
  supported: ["充分", "green", "#17b794"],
  unsupported: ["不充分", "red", "#fb7281"],
  invalid: ["无效", "orange", "#ffb449"],
  hit: ["命中", "green", "#17b794"],
  miss: ["未命中", "red", "#fb7281"],
  unrated: ["未判分", "muted", "#bec8d8"],
};
const grade = (k) => badge(...(Object.hasOwn(grades, k) ? grades[k] : [k]));
const nav = {
  overview: ["评测总览", "grid"],
  benchmarks: ["版本观测", "line"],
  versions: ["版本管理", "layers"],
  datasets: ["数据集", "db"],
  runs: ["运行记录", "clock"],
  models: ["模型配置", "tune"],
};
const route = () =>
  Object.hasOwn(nav, location.hash.slice(1)) ? location.hash.slice(1) : "overview";
const roleTitle = { extractor: "提炼模型", reader: "回答模型", judge: "裁判模型" };
const modes = {
  turn: "轮次证据",
  session: "会话证据",
  fact: "记忆事实",
  context: "上下文充分性",
  mcq: "四选一准确率",
  trace: "仅回放",
  task: "仅任务",
};
const stageNames = {
  raw: "原始消息",
  candidates: "候选记忆",
  decisions: "晋升决策",
  atoms: "原子记忆",
  episodes: "情节记忆",
  recall: "召回上下文",
  grade: "裁判详情",
};
const chartFields = [
  ["raw", "原始消息", "#3567f7"],
  ["candidates", "候选记忆", "#9067ec"],
  ["atoms", "原子记忆", "#13b39a"],
  ["episodes", "情节记忆", "#f5a234"],
];
const el = $("#page"),
  modal = $("#modal");
let questionJump = null;
let state,
  selected = "",
  current,
  tab = "questions",
  term = "",
  filter = "",
  page = 0,
  bySession = false;
let visible = new Set(["raw", "atoms", "episodes"]),
  detail,
  pending = 0,
  loading = 0,
  timer,
  jobTimer,
  dismissed = "";
const dataset = (key) => state.datasets.find((d) => d.key === key);
const jobs = () => state.jobs ?? (state.job ? [state.job] : []);
const busyDataset = (key) => jobs().some((j) => activeJob(j) && (!state.jobs || j.dataset === key));
const runName = (r) => (r.qa ? "HaluMem · Medium" : dataset(r.dataset)?.name || r.dataset);
const runType = (r) => (r.mcq_accuracy ? "四选一问答" : r.qa ? "专项问答" : r.mode === "trace" ? "轨迹回放" : "组件诊断");
const date = (r) =>
  new Date(r.timestamp || r.mtime * 1000).toLocaleString("sv-SE", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
function toast(text, fail = false) {
  const node = $("#notice");
  if (modal.open) modal.append(node);
  else document.body.append(node);
  node.textContent = text;
  node.hidden = false;
  node.className = fail ? "error" : "";
  clearTimeout(timer);
  timer = setTimeout(() => (node.hidden = true), 4000);
}
modal.addEventListener("close", () => {
  const note = $("#notice");
  if (note) {
    note.hidden = true;
    document.body.append(note);
  }
});
async function api(path, payload) {
  const res = await fetch(
    "/api/" + path,
    payload === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Eval-UI": "1" },
          body: JSON.stringify(payload),
        },
  );
  const data = await res.json();
  if (!res.ok) throw Error(data.error || "请求失败");
  return data;
}
const head = (title, actions) =>
  `<section class="page-heading"><h1>${title}</h1><div class="actions">${actions}</div></section>`;
const createBtn = () => btn("new", icon("plus", 18) + "新建评测", "primary");
const refresh = () => ib("refresh", "refresh", "刷新");
const inputSearch = (placeholder = "搜索评测问题") =>
  `<label class="search">${icon(
    "search",
  )}<input id="search" type="search" autocomplete="off" value="${esc(
    term,
  )}" placeholder="${placeholder}" aria-label="${placeholder}"></label>`;
function reset() {
  page = 0;
  term = "";
  filter = "";
}
function setHealth(ok) {
  $("#health").textContent = ok ? "本地服务正常" : "连接失败";
  $(".connection").classList.toggle("offline", !ok);
}
async function sync() {
  try {
    state = await api("state");
    setHealth(true);
    jobBanner();
    if (
      !state.runs.some((r) => r.id === selected) &&
      !(state.job?.phase && activeJob(state.job) && !selected)
    )
      selected =
        (state.runs.find((r) => r.qa && r.status === "complete") || state.runs[0])?.id || "";
    await render();
  } catch (e) {
    setHealth(false);
    toast(e.message, true);
    if (!state) el.innerHTML = `<p class="empty">无法连接本地服务 ${refresh()}</p>`;
  }
}
async function render() {
  const key = route(),
    seq = ++loading;
  pending++;
  $("#hint").hidden = true;
  $("#nav").innerHTML = Object.entries(nav)
    .map(
      ([id, [label, ic]]) =>
        `<a href="#${id}" class="${key === id ? "active" : ""}">${icon(ic)}${label}</a>`,
    )
    .join("");
  document.title = nav[key][0] + " · Octop Eval";
  updateVersionHint();
  if (key === "benchmarks") return benchmarkPage(seq);
  if (key === "versions") return versionPage(seq);
  if (key === "datasets") return dataPage();
  if (key === "models") return modelPage();
  if (key === "runs") return runPage();
  if (!selected && state.job?.phase && activeJob(state.job)) {
    el.innerHTML = head("评测总览", refresh() + createBtn()) +
      jobs().filter(activeJob).map((job) =>
        `<section class="panel recent-panel"><div class="panel-head"><h2>${esc(dataset(job.dataset)?.name)} · 实时日志</h2><a href="#runs">全部运行记录</a></div><small>${esc(
          job.run,
        )}/progress.log</small><pre class="recent-lines" data-job="${esc(job.id)}">${esc(job.recent.join("\n"))}</pre></section>`
      ).join("");
    return;
  }
  if (!selected) {
    el.innerHTML =
      head("评测总览", refresh() + createBtn()) +
      `<div class="panel welcome">${icon("line", 36)}<h2>开始第一次记忆评测</h2><p>已登记 ${
        state.datasets.length
      } 套数据集，${
        state.datasets.filter((d) => d.ready).length
      } 套已就绪。完成回放后，可在这里逐场查看记忆和判分。</p><div class="actions">${btn(
        "to-data",
        "浏览数据集",
      )}${btn("to-models", "配置模型", "primary")}</div></div>`;
    return;
  }
  const id = selected;
  if (current?.run.id !== id)
    el.innerHTML =
      head("评测总览", createBtn()) + '<div class="panel empty">正在读取运行记录…</div>';
  try {
    const data = await api("run?id=" + encodeURIComponent(id));
    if (seq !== loading) return;
    current = data;
    if (!data.questions.length) tab = "sessions";
    overview();
    if (questionJump?.id === id) {
      const { n, j } = questionJump;
      questionJump = null;
      await openSession(n, j);
    }
  } catch (e) {
    if (seq === loading)
      el.innerHTML =
        head("评测总览", refresh() + createBtn()) +
        `<p class="panel empty">${esc(e.message)}　<a href="#runs">切换运行</a></p>`;
  }
}
function show(title, body, wide = false) {
  const notice = $("#notice");
  if (notice) document.body.append(notice);
  modal.className = wide ? "wide" : "";
  modal.innerHTML = `<div class="modal-head"><h2 id="modal-title">${esc(title)}</h2>${ib(
    "close",
    "close",
    "关闭",
  )}</div>${body}`;
  if (!modal.open) modal.showModal();
  modal.scrollTop = 0;
}
const facts = (pairs) =>
  `<dl>${pairs
    .filter(([, v]) => v != null)
    .map(([label, v]) => `<dt>${esc(label)}</dt><dd>${esc(v)}</dd>`)
    .join("")}</dl>`;
const jsonBlock = (obj, title = "原始记录") =>
  `<details><summary>${icon("code", 14)}${esc(title)}</summary><pre>${esc(
    JSON.stringify(obj, null, 2),
  )}</pre></details>`;
const table = (headers, body) =>
  `<div class="scroll"><table><thead><tr>${headers
    .map((h) => `<th>${h}</th>`)
    .join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
