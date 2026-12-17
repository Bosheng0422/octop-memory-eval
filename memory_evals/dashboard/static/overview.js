const sid = (n) => "S" + String(n + 1).padStart(2, "0");
const dot = (color) => `<i class="dot" style="background:${color}"></i>`;
const canScore = (r) =>
  (r.status === "replayed" || (r.dataset === "personamem" && r.status === "complete" && !r.mcq_accuracy)) &&
  !r.qa &&
  r.mode !== "trace" &&
  !((state.job?.score_source || state.job?.run) === r.id && ["running", "stopping"].includes(state.job.status));
function resumeButton(n, style = "light small") {
  if (!current.run.can_resume || (state.job && activeJob(state.job))) return "";
  return btn("resume", `从 ${sid(n)} 续跑`, style, `data-n="${n}"`);
}
function resumeNotice(r) {
  if (!state.session_resume || r.qa || r.system !== "octop" || activeJob(r)) return "";
  const failures = current.sessions.filter((s) => s.extraction_failed);
  const failed = failures[0];
  const failureText = failed
    ? `${num(failures.length)} / ${num(current.sessions.length)} 场候选提炼失败，首次发生在 ${sid(failed.n)}`
    : "";
  const next = r.partial && (!r.planned_sessions || r.sessions < r.planned_sessions);
  const start = failed?.n ?? (next ? r.sessions : null);
  if (start != null && !r.can_resume)
    return `<div class="note">${failureText ? failureText + "。" : ""}这次运行未保存会话恢复点。请新建评测并勾选「保存会话恢复点」，下次中断后即可按场续跑。</div>`;
  const origin = r.resumed_from;
  const note = origin
    ? `从 ${sid(origin.from_session - 1)} 续跑 · 复用 ${num(origin.reused_sessions)} 场 · 重新回放 ${num(origin.replayed_sessions)} 场 · 来源 ${esc(origin.run)}`
    : "";
  const retry = start == null ? "" : resumeButton(start);
  if (!note && !retry && !failed) return "";
  return `<div class="note resume-note"><div>${note ? `<div>${note}</div>` : ""}${
    failed ? `<span class="red">${failureText}</span>` : retry ? `已保存 ${num(r.sessions)} 场，下一场是 ${sid(start)}` : ""
  }</div>${retry}</div>`;
}
function overview() {
  const r = current.run,
    qs = tab === "questions",
    rows = current.questions;
  const meta = (ic, label, value) =>
    `<span>${icon(ic, 16)}${label} <b>${esc(value || "—")}</b></span>`;
  const results = [...new Set(rows.map((q) => q.status))];
  el.innerHTML =
    head("评测总览", refresh() + createBtn()) +
    `
 <section class="panel runbar">
  <div class="select-run"><span class="mark">${icon("layers", 21)}</span>
  <div><strong>${esc(runName(r))} ${icon("down", 16)}</strong><small>${esc(r.name)}</small></div>
  <select id="runPick" aria-label="切换评测运行">${opts(
    state.runs.map((x) => [x.id, runName(x) + " / " + x.name]),
    selected,
  )}</select></div>
  <div class="tags">${status(r.status)}<span class="type">${runType(r)}</span>${
    r.system === "octop" ? btn("watchRun", r.version ? "v" + esc(r.version) : "版本观测", "link", `data-id="${esc(r.id)}"`) : ""
  }</div>
  <div class="meta">${meta("chip", "提炼", r.extractor)}${r.reader ? meta("wand", "回答", r.reader) : ""}${meta("judge", "裁判", r.judge)}${meta(
    "calendar",
    "",
    date(r),
  )}</div>
  ${r.has_log ? btn("logs", icon("code", 15) + "运行日志", "small", `data-id="${esc(r.id)}"`) : ""}
  ${canScore(r) ? btn("score", r.status === "complete" ? "补算四选一" : "追加判分", "light") : ""}
 </section>
 ${resumeNotice(r)}
 <div class="charts"><section class="panel chart" id="chart"></section><section class="panel outcome" id="outcome"></section></div>
 <section class="panel details"><div class="table-tools">
 <div class="tabs">${btn(
   "questions",
   `逐题判分 <small>${num(rows.length)}</small>`,
   qs ? "chosen" : "",
 )}${btn(
   "sessions",
   `会话产物 <small>${num(current.sessions.length)}</small>`,
   qs ? "" : "chosen",
 )}</div>
 <div class="actions">${inputSearch(qs ? "搜索评测问题" : "搜索会话或用户")}
 ${
   qs
     ? `<select id="filter" aria-label="筛选判分结果">${opts(
         [["", "全部结果"], ...results.map((k) => [k, grades[k]?.[0] || k])],
         filter,
       )}</select>`
     : ""
 }</div></div>
 <div id="rows"></div></section>`;
  drawChart();
  outcome();
  renderRows();
}
function drawChart() {
  const box = $("#chart"),
    rows = current.sessions;
  const totals = {},
    series = {};
  for (const [key] of chartFields) {
    let sum = 0;
    series[key] = rows.map((s) => {
      sum += s[key];
      return bySession ? s[key] : sum;
    });
    totals[key] = sum;
  }
  box.innerHTML = `<div class="panel-head"><h2>记忆提炼趋势</h2><div class="seg">${btn(
    "cumulative",
    "累计",
    bySession ? "" : "on",
  )}${btn("single", "分会话", bySession ? "on" : "")}</div></div>
 <div class="stats">${chartFields
   .map(([key, title, color]) =>
     btn(
       "series",
       `<span>${dot(color)}${title}</span><b>${num(totals[key])}</b>`,
       "stat" + (visible.has(key) ? "" : " off"),
       `style="--series:${color}" data-key="${key}" title="切换${title}曲线，数值为全程总量" aria-pressed="${visible.has(
         key,
       )}"`,
     ),
   )
   .join("")}</div><div id="plot"></div>`;
  const plot = $("#plot"),
    w = Math.max(plot.clientWidth, 245),
    h = plot.clientHeight || 200,
    n = rows.length;
  if (!n) {
    plot.innerHTML = '<div class="empty">暂无会话</div>';
    return;
  }
  const L = 45,
    R = w - 16,
    T = 10,
    B = h - 28;
  const fields = chartFields.filter(([key]) => visible.has(key));
  const max = fields.reduce((m, [k]) => series[k].reduce((v, a) => Math.max(v, a), m), 1);
  const base = Math.pow(10, Math.floor(Math.log10(max / 4)));
  const step = Math.max(
    1,
    [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5, 8, 10].find((s) => s * base >= max / 4) * base,
  );
  const ceiling = Math.ceil(max / step) * step;
  const x = (i) => (n === 1 ? (L + R) / 2 : L + (i / (n - 1)) * (R - L)),
    y = (v) => B - (v / ceiling) * (B - T);
  let axes = "",
    lines = "";
  for (let v = 0; v <= ceiling; v += step) {
    axes += `<path d="M${L} ${y(v)}H${R}" stroke="#e4e9f2" stroke-dasharray="4 4"/><text x="${
      L - 10
    }" y="${y(v) + 4}" text-anchor="end">${num(v)}</text>`;
  }
  const ticks = Math.min(n, Math.max(2, Math.min(9, Math.floor(w / 67))));
  for (let i = 0; i < ticks; i++) {
    const index = n === 1 ? 0 : Math.round((i * (n - 1)) / (ticks - 1));
    axes += `<text x="${x(index)}" y="${h - 4}" text-anchor="middle">S${index + 1}</text>`;
  }
  for (const [key, , color] of fields) {
    const indices = [],
      stride = Math.max(1, Math.ceil(n / 500));
    for (let i = 0; i < n - 1; i += stride) indices.push(i);
    indices.push(n - 1);
    const points = indices
      .map((i) => `${x(i).toFixed(1)},${y(series[key][i]).toFixed(1)}`)
      .join(" ");
    lines += `<defs><linearGradient id="fade-${key}" x1="0" x2="0" y1="0" y2="1"><stop stop-color="${color}" stop-opacity=".13"/><stop offset="100%" stop-color="${color}" stop-opacity=".015"/></linearGradient></defs>
  <polygon points="${x(0)},${B} ${points} ${x(n - 1)},${B}" fill="url(#fade-${key})"/>
  <polyline points="${points}" fill="none" stroke="${color}" stroke-linejoin="round" stroke-linecap="round" stroke-width="2.5"/>
  <circle cx="${x(n - 1)}" cy="${y(
    series[key][n - 1],
  )}" r="4" fill="${color}" stroke="white" stroke-width="1.5"/>`;
  }
  plot.innerHTML = `<svg width="100%" height="100%" viewBox="0 0 ${w} ${h}" role="img" aria-label="按会话展示各阶段产物数量，点击查看会话">${axes}${lines}<g id="cursor"></g></svg>`;
  const indexAt = (e) =>
    Math.max(
      0,
      Math.min(
        n - 1,
        Math.round(((e.clientX - plot.getBoundingClientRect().left - L) / (R - L)) * (n - 1)),
      ),
    );
  const hint = $("#hint");
  plot.onmousemove = (e) => {
    const i = indexAt(e);
    $("#cursor").innerHTML =
      `<path d="M${x(i)} ${T}V${B}" stroke="#a0aabc" stroke-dasharray="3 3"/>` +
      fields
        .map(
          ([k, , c]) =>
            `<circle cx="${x(i)}" cy="${y(
              series[k][i],
            )}" r="4" fill="${c}" stroke="white" stroke-width="1.5"/>`,
        )
        .join("");
    hint.innerHTML =
      `<b>${sid(i)} · ${bySession ? "本场" : "累计"}</b>` +
      fields.map(([k, l, c]) => `<div>${dot(c)}${l} <b>${num(series[k][i])}</b></div>`).join("");
    hint.style.left = Math.min(innerWidth - 200, e.clientX + 14) + "px";
    hint.style.top = Math.max(10, e.clientY - 135) + "px";
    hint.hidden = false;
  };
  plot.onmouseleave = () => {
    hint.hidden = true;
    if ($("#cursor")) $("#cursor").innerHTML = "";
  };
  plot.onclick = (e) => {
    plot.onmouseleave();
    openSession(indexAt(e), 0, "raw").catch((err) => toast(err.message, true));
  };
}
function distribution(r) {
  if (r.qa)
    return [
      "回答正确率",
      ["Correct", "Omission", "Hallucination"].map((k) => [k, r.grades[k] || 0]),
    ];
  if (r.mcq_accuracy) {
    const { hits, total, unparsed = 0 } = r.mcq_accuracy;
    return ["四选一准确率", [["Correct", hits], ["Incorrect", total - hits - unparsed], ["unparsed", unparsed]]];
  }
  const s = r.support,
    h = r.hit;
  if (s?.total || s?.invalid)
    return [
      "上下文充分率",
      [
        ["supported", s.hits],
        ["unsupported", s.total - s.hits],
        ["invalid", s.invalid || 0],
      ],
    ];
  if (h?.total)
    return [
      `召回命中率 @ ${r.k}`,
      [
        ["hit", h.hits],
        ["miss", h.total - h.hits],
      ],
    ];
  return ["暂无判分", []];
}
function outcome() {
  const r = current.run,
    [title, items] = distribution(r),
    total = items.reduce((s, x) => s + x[1], 0);
  const valid = total - (items.find((x) => x[0] === "invalid")?.[1] || 0);
  let offset = 0;
  const arcs = items
    .map(([key, count]) => {
      if (!count) return "";
      const size = (count / total) * 100,
        gap = size === 100 ? 0 : Math.min(0.55, size / 3);
      const arc = `<circle cx="94" cy="94" r="79" pathLength="100" stroke="${
        grades[key][2]
      }" stroke-dasharray="${size - gap} 100" stroke-dashoffset="${-offset - gap / 2}"/>`;
      offset += size;
      return arc;
    })
    .join("");
  $("#outcome").innerHTML = `<div class="panel-head"><h2>${
    r.mcq_accuracy ? "选择题结果" : r.qa
      ? "裁判结果"
      : r.hit?.total && !r.support?.total && !r.support?.invalid
      ? "召回结果"
      : "上下文判分"
  }</h2>${btn("metrics", "指标详情" + icon("arrow", 14), "link")}</div>
 <div class="donut"><svg viewBox="0 0 188 188" fill="none" stroke-width="19" aria-hidden="true">${
   arcs || '<circle cx="94" cy="94" r="79" stroke="#e9edf5"/>'
 }</svg><div><b>${pct(items[0]?.[1], valid)}</b><span>${
   total ? esc(title) : "暂无判分"
 }</span></div></div>
 <div class="legend">${
   total
     ? items
         .map(([key, count]) =>
           btn(
             "slice",
             `${dot(grades[key][2])}<span>${grades[key][0]}</span><b>${num(count)}</b><span>${pct(
               count,
               total,
             )}</span>`,
             "",
             `data-key="${key}"`,
           ),
         )
         .join("")
     : `<p>${
         r.partial
           ? "仅显示已写入的会话，刷新可更新进度"
           : r.mode === "trace"
           ? "本数据集仅支持轨迹回放"
           : canScore(r)
           ? "已保留召回上下文，可追加判分"
           : "本次运行没有可计算的评分"
       }</p>`
 }</div>`;
}
function renderRows() {
  const qs = tab === "questions",
    source = current[tab];
  const matching = source
    .map((x, i) => ({ x, i }))
    .filter(
      ({ x }) =>
        (!qs || !filter || x.status === filter) &&
        [x.id, x.user, x.question, x.kind, sid(x.n)]
          .join(" ")
          .toLowerCase()
          .includes(term.trim().toLowerCase()),
    );
  const size = 10,
    pages = Math.max(1, Math.ceil(matching.length / size));
  page = Math.max(0, Math.min(pages - 1, page));
  const headers = qs
    ? ["序号", "评测问题", "会话", "题型", "判分结果", "操作"]
    : [
        "会话",
        "会话 ID",
        "原始消息",
        "候选记忆",
        "晋升决策",
        "原子记忆",
        "情节记忆",
        "题数",
        "操作",
      ];
  const body = matching
    .slice(page * size, (page + 1) * size)
    .map(({ x, i }) => {
      const attrs = `data-n="${x.n}" data-j="${x.j || 0}"`;
      const cells = qs
        ? `<td>${String(i + 1).padStart(2, "0")}</td><td><div class="question" title="${esc(
            x.question,
          )}">${esc(x.question)}</div></td><td>${sid(x.n)}</td><td><span class="kind">${esc(
            x.kind || "—",
          )}</span></td><td>${grade(x.status)}</td>`
        : `<td>${sid(x.n)}</td><td><div class="question">${esc(x.id)}${x.extraction_failed ? '<small class="red">候选提炼失败</small>' : ""}</div></td>${[
            "raw",
            "candidates",
            "decisions",
            "atoms",
            "episodes",
            "queries",
          ]
            .map((k) => `<td>${num(x[k])}</td>`)
            .join("")}`;
      return `<tr data-do="detail" ${attrs}>${cells}<td>${btn(
        "detail",
        "详情" + icon("arrow", 14),
        "link",
        attrs,
      )}${qs ? "" : resumeButton(x.n, "link")}</td></tr>`;
    })
    .join("");
  $("#rows").innerHTML =
    (body ? table(headers, body) : '<p class="empty">没有符合条件的记录</p>') +
    `<footer>共 ${num(matching.length)} 条<div class="actions">${ib(
      "prev",
      "back",
      "上一页",
      page ? "" : "disabled",
    )} ${page + 1} / ${pages} ${ib(
      "next",
      "arrow",
      "下一页",
      page + 1 < pages ? "" : "disabled",
    )}</div></footer>`;
}
