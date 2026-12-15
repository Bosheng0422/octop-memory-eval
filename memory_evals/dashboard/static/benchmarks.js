// A version column is an index of real runs. Never average unlike experiments.
const bench = {
  rows: [],
  groups: [],
  stale: [],
  group: "",
  target: "",
  base: "",
  all: false,
  metric: "primary",
  version: "*",
  result: null,
  change: "loss",
  page: 0,
  request: 0,
};
const benchName = (g) => dataset(g.split("/")[0])?.name || g;
const benchType = (g) => (g.endsWith("/qa") ? "专项问答" : modes[dataset(g.split("/")[0])?.mode]);
const benchVersion = (r) => (r.version ? "v" + r.version : "版本未知");
const benchRows = () => bench.rows.filter((r) => r.group === bench.group);
const benchPick = (id) => bench.rows.find((r) => r.id === id);
const benchStatus = (r) => statusMap[r.status]?.[0] || r.status;
const benchScore = (r) => (r.score == null ? "—" : pct(r.hits, r.total));
const choiceText = (r) =>
  [benchVersion(r), r.pinned ? "基准" : "", r.name, benchScore(r)].filter(Boolean).join(" · ");
const benchLink = (action, text, r, cls = "link") => btn(action, text, cls, `data-id="${esc(r.id)}"`);
const benchMetrics = [
  ["accuracy", "回答正确率", "%", 1],
  ["support", "上下文充分率", "%", 1],
  ["hit", "召回命中率", "%", 1],
  ["coverage", "召回证据覆盖率", "%", 1],
  ["success", "提炼成功率", "%", 1],
  ["truncated", "输出截断率", "%", -1],
  ["promotion", "候选晋升率", "%"],
  ["conflict", "候选冲突率", "%"],
  ["candidates", "候选记忆"],
  ["promoted", "晋升 Atom"],
  ["conflicts", "冲突候选"],
  ["atoms", "最终有效 Atom"],
  ["episodes", "情节记忆"],
  ["invalid", "无效判分", "", -1],
  ["omissions", "遗漏", "", -1],
  ["hallucinations", "幻觉", "", -1],
  ["calls", "提炼模型调用"],
  ["tokens", "提炼总 tokens"],
  ["p95", "提炼耗时 P95", "ms", -1],
];
const benchValue = (x, unit) =>
  x == null ? "—" : unit === "%" ? pct(x, 1) : num(x) + (unit === "ms" ? " ms" : "");
function benchDelta(a, b, unit, direction) {
  if (a == null || b == null) return "—";
  const n = Number(((b - a) * (unit === "%" ? 100 : 1)).toFixed(unit === "%" ? 2 : 3));
  if (!n) return '<span class="bm-flat">持平</span>';
  const tone = direction ? (n * direction > 0 ? "bm-up" : "bm-down") : "";
  return `<b class="${tone}">${n > 0 ? "+" : "−"}${num(Math.abs(n))}${
    unit === "%" ? " 个百分点" : unit === "ms" ? " ms" : ""
  }</b>`;
}

async function benchmarkPage(seq) {
  el.innerHTML = head("版本观测", refresh()) + '<p class="panel empty">正在读取本地评测记录…</p>';
  try {
    const data = await api("benchmarks");
    if (seq !== loading || route() !== "benchmarks") return;
    bench.rows = data.records;
    bench.stale = data.stale;
    const groups = state.datasets.filter((d) => d.mode !== "task").map((d) => d.key + "/component");
    groups.push("halumem/qa");
    bench.groups = [...new Set([...bench.rows.map((r) => r.group), ...groups])];
    const initial =
      bench.rows.find((r) => r.pinned) ||
      bench.rows.filter((r) => r.eligible).sort((a, b) => b.total - a.total)[0] ||
      bench.rows[0];
    if (!bench.groups.includes(bench.group)) bench.group = initial?.group || "personamem/component";
    if (!bench.rows.length) bench.all = true;
    selectBenchmark(bench.group, bench.target, true);
  } catch (e) {
    if (seq === loading)
      el.innerHTML = head("版本观测", refresh()) + `<p class="panel empty">${esc(e.message)}</p>`;
  }
}

function selectBenchmark(group, target = "", keepBase = false) {
  bench.group = group;
  const rows = benchRows();
  const pinned = rows.find((r) => r.pinned);
  const good = rows.filter((r) => r.eligible);
  const explicit = rows.find((r) => r.id === target);
  let base = (keepBase && good.find((r) => r.id === bench.base)) || pinned;
  const focus =
    explicit ||
    (base && good.find((r) => r.id !== base.id && r.protocol === base.protocol)) ||
    good.find((r) => r.id !== base?.id) ||
    good[0] ||
    rows[0];
  if (!base && focus)
    base = good.find(
      (r) => r.id !== focus.id && r.protocol === focus.protocol && r.version !== focus.version,
    );
  bench.target = focus?.id || "";
  bench.base = base && base.id !== focus?.id ? base.id : "";
  bench.version = "*";
  drawBenchmarks();
}

function matrixHTML() {
  const versions = [...new Set([state.version, ...bench.rows.map((r) => r.version).filter(Boolean)])].sort(
    (a, b) => b.localeCompare(a, "en", { numeric: true }),
  );
  if (bench.rows.some((r) => !r.version)) versions.push(null);
  const groups = bench.groups.filter(
    (g) => bench.all || bench.rows.some((r) => r.group === g) || g === bench.group,
  );
  const body = groups
    .map((g) => {
      const records = bench.rows.filter((r) => r.group === g);
      const pinned = records.find((r) => r.pinned);
      const here = g === bench.group;
      const cells = versions
        .map((v) => {
          const rs = records.filter((r) => r.version === v);
          const r =
            rs.find((r) => r.pinned) ||
            rs.find((r) => r.eligible && r.protocol === pinned?.protocol) ||
            rs.find((r) => r.eligible) ||
            rs.find((r) => r.score != null) ||
            rs[0];
          if (!r) return `<td class="bm-missing">${v === state.version ? "待评测" : "—"}</td>`;
          const entry = benchMetrics.find((m) => m[0] === bench.metric);
          const value = entry ? r.stats[bench.metric] : r.score;
          const shade = value == null ? "bm-neutral" : "bm-scored";
          const desc = entry ? benchValue(value, entry[2]) : r.score == null ? benchStatus(r) : benchScore(r);
          const scope = num(r.sessions) + (r.planned_sessions ? " / " + num(r.planned_sessions) : "") + " 场";
          const sample =
            pinned && r.score != null && pinned.protocol !== r.protocol
              ? "配置不同"
              : r.score == null || entry
              ? scope
              : num(r.hits) + " / " + num(r.total);
          return `<td><button class="bm-cell ${shade}" data-do="benchCell" data-id="${esc(
            r.id,
          )}" title="${esc(r.name)}">
        <span>${esc(desc)}</span><small>${sample}${rs.length > 1 ? " · " + rs.length + " 次" : ""}</small>
        ${
          value == null || (entry && entry[2] !== "%")
            ? ""
            : `<i><em style="width:${Math.min(100, 100 * value)}%"></em></i>`
        }</button></td>`;
        })
        .join("");
      return `<tr class="${here ? "bm-active" : ""}">
      <td>${btn("benchGroup", esc(benchName(g)), "link", `data-key="${esc(g)}"`)}
      <small>${esc(benchType(g))} · ${records.length} 次</small></td>
      <td>${
        pinned
          ? benchLink("benchTarget", esc(benchVersion(pinned)), pinned)
          : bench.stale.includes(g)
          ? badge("需重选", "orange")
          : '<span class="bm-flat">未固定</span>'
      }</td>
      ${cells}</tr>`;
    })
    .join("");
  return `<section class="panel bm-matrix"><div class="panel-head"><h2>版本覆盖 <small>${
    groups.length
  } 项评测</small></h2>
   <div class="actions"><select id="benchMetric" aria-label="版本矩阵指标">${opts(
     [
       ["primary", "主指标"],
       ...benchMetrics
         .filter((m) =>
           ["success", "truncated", "conflict", "promotion", "hit", "coverage", "tokens", "p95"].includes(
             m[0],
           ),
         )
         .map((m) => m.slice(0, 2)),
     ],
     bench.metric,
   )}</select>
   <div class="seg">${btn("benchObserved", "已有记录", bench.all ? "" : "on")}${btn(
     "benchAll",
     "全部评测",
     bench.all ? "on" : "",
   )}</div></div></div>
   ${table(
     [
       "数据集 / 评测方式",
       "固定基准",
       ...versions.map((v) =>
         v
           ? "v" + esc(v) + (v === state.version ? ' <span class="bm-installed">当前</span>' : "")
           : "版本未知",
       ),
     ],
     body,
   )}
   <div class="bm-foot">优先显示固定基准或同配置的最近一次完整评测。点击单元格查看各次运行，跨版本升降以逐题核对为准。</div></section>`;
}

function drawBenchmarks() {
  const rows = benchRows(),
    target = benchPick(bench.target),
    base = benchPick(bench.base);
  const pinned = rows.find((r) => r.pinned);
  const key = bench.group.split("/")[0];
  const canLaunch = !bench.group.endsWith("/qa") && canRun(dataset(key));
  const buttons =
    refresh() +
    (canLaunch
      ? btn("new", icon("plus", 16) + "新建评测", "primary", `data-key="${esc(key)}"`)
      : createBtn());
  const n = new Set(bench.rows.filter((r) => r.version === state.version && r.eligible).map((r) => r.group))
    .size;
  const pins = bench.rows.filter((r) => r.pinned);
  const covered = pins.filter((p) =>
    bench.rows.some((r) => r.eligible && r.version === state.version && r.protocol === p.protocol),
  ).length;
  el.innerHTML =
    head("版本观测", buttons) +
    `<div class="bm-intro"><span>${icon("chip", 16)}octop-memory <b>v${esc(state.version)}</b></span>
      <span>当前版本已完成 <b>${n}</b> 项</span><span>共 <b>${bench.rows.length}</b> 次运行</span>
      <span>${pins.length ? `同配置覆盖 <b>${covered} / ${pins.length}</b>` : "尚未固定基准"}</span></div>
      ${matrixHTML()}
      <section id="bm-focus" class="panel bm-focus">
        <div class="panel-head"><div><h2>${esc(benchName(bench.group))} <small>${esc(
          benchType(bench.group),
        )}</small></h2></div>
        <div class="actions">${
          pinned?.can_repeat && canLaunch ? benchLink("benchRepeat", "按基准新建", pinned, "light small") : ""
        }
        ${pinned ? benchLink("benchUnpin", "取消固定", pinned, "small") : ""}
        ${
          target?.eligible && !target.pinned
            ? benchLink("benchPin", pinned ? "替换基准" : "设为基准", target, "primary small")
            : ""
        }</div></div>
        ${
          bench.stale.includes(bench.group)
            ? '<div class="note">基准文件已变更或移除，请重新选择并固定。</div>'
            : ""
        }
        ${
          rows.length
            ? `<div class="bm-picks">
          ${field(
            "对照起点",
            `<select id="benchBase">${opts(
              [
                ["", "仅看单次运行"],
                ...rows.filter((r) => r.eligible && r.id !== target.id).map((r) => [r.id, choiceText(r)]),
              ],
              bench.base,
            )}</select>`,
          )}
          ${field(
            "观察运行",
            `<select id="benchTarget">${opts(
              rows.map((r) => [r.id, choiceText(r)]),
              bench.target,
            )}</select>`,
          )}</div>
          <div id="benchResult"><p class="empty">正在核对运行范围和逐题结果…</p></div>`
            : `<div class="bm-empty">${icon("line", 28)}<h3>尚无该项评测记录</h3><p>${
                canLaunch
                  ? "新建评测并完成回放和判分后，即可设为基准。"
                  : bench.group.endsWith("/qa")
                  ? "运行 HaluMem 专项问答后，这里将显示版本成绩。"
                  : "请先在数据集页面查看准备方式。"
              }</p>
          ${
            canLaunch
              ? btn("new", "新建 " + esc(benchName(bench.group)) + " 评测", "light", `data-key="${esc(key)}"`)
              : '<a href="#datasets">查看数据集</a>'
          }</div>`
        }
      </section>${rows.length ? '<section class="panel bm-history" id="benchHistory"></section>' : ""}`;
  const request = ++bench.request;
  if (!rows.length) return;
  historyTable();
  const q = new URLSearchParams({ target: target.id });
  if (base) q.set("base", base.id);
  api("comparison?" + q)
    .then((data) => {
      if (request !== bench.request || !$("#benchResult")) return;
      bench.result = data;
      for (const item of [data.base, data.target]) {
        if (!item) continue;
        const row = benchPick(item.id);
        if (row && row.stamp === item.stamp) {
          item.pinned = row.pinned && item.eligible;
          row.stats = item.stats;
        }
      }
      if (bench.metric !== "primary") $(".bm-matrix").outerHTML = matrixHTML();
      drawComparison();
    })
    .catch((e) => {
      if (request === bench.request && $("#benchResult"))
        $("#benchResult").innerHTML = `<p class="note red">${esc(e.message)}</p>`;
    });
}

function historyTable() {
  const rows = benchRows(),
    options = [...new Set(rows.map((r) => r.version || "?"))];
  const body = rows
    .filter((r) => bench.version === "*" || (r.version || "?") === bench.version)
    .map(
      (r) =>
        `<tr><td><b>${esc(benchVersion(r))}</b> ${r.pinned ? badge("基准", "blue") : ""}<small>${esc(
          date(r),
        )}</small></td>
    <td><div class="bm-id" title="${esc(r.name)}">${esc(r.name)}</div><small>${num(r.sessions)} 场 · ${num(
      r.queries,
    )} 题 ${r.k ? " · K " + num(r.k) : ""}</small></td>
    <td>${esc(r.extractor || "—")}<small>${esc(r.judge || "—")}</small></td><td>${status(r.status)}${
      r.derived ? `<small>${esc(r.derived)}</small>` : ""
    }</td>
    <td><b>${benchScore(r)}</b><small>${esc(r.label)}</small></td><td>${benchLink(
      "benchTarget",
      "观察",
      r,
    )}${benchLink("inspect", "查看", r)}
    ${r.eligible && !r.pinned ? benchLink("benchPin", "设为基准", r) : ""}</td></tr>`,
    )
    .join("");
  $("#benchHistory").innerHTML =
    `<div class="panel-head"><h2>全部运行 <small>${
      rows.length
    }</small></h2><select id="benchVersion" aria-label="筛选历史版本">${opts(
      [["*", "全部版本"], ...options.map((v) => [v, v === "?" ? "版本未知" : "v" + v])],
      bench.version,
    )}</select></div>` + table(["版本 / 时间", "运行 / 规模", "提炼 / 裁判", "状态", "主指标", "操作"], body);
}

function drawComparison() {
  const { base, target, reasons, policy_changed, counts } = bench.result;
  const paired = base && !reasons.length;
  const metric = benchMetrics.find((m) => m[0] === target.metric);
  const delta = paired ? benchDelta(base.score, target.score, "%", 1) : "";
  const runHint = (r) =>
    `${num(r.sessions)}${r.planned_sessions ? " / " + num(r.planned_sessions) : ""} 场 · ${num(
      r.queries,
    )} 题 · 提炼 ${esc(r.extractor || "未记录")}${r.reader ? " · 回答 " + esc(r.reader) : ""}${
      r.judge ? " · 裁判 " + esc(r.judge) : ""
    }${r.k ? " · K " + num(r.k) : ""}`;
  const cards = [base, target]
    .filter(Boolean)
    .map(
      (r) => `<article>
    <div class="bm-row"><span>${esc(r.label)} · ${esc(benchVersion(r))}</span>${
      r.pinned ? badge("固定基准", "blue") : status(r.status)
    }</div>
    <div class="bm-score">${benchScore(r)} <small>${
      r.score == null ? "暂无有效成绩" : num(r.hits) + " / " + num(r.total) + " 有效样本"
    }</small></div>
    <div class="bm-row"><small>${runHint(r)}</small>${benchLink(
      "inspect",
      "查看运行 " + icon("arrow", 13),
      r,
    )}</div></article>`,
    )
    .join("");
  const details = benchMetrics.filter(([key]) => target.stats[key] != null || base?.stats[key] != null);
  const metrics = details
    .map(([k, label, u, d]) => {
      const x = base?.stats[k],
        y = target.stats[k];
      return `<tr><td>${label}</td>${base ? `<td>${benchValue(x, u)}</td>` : ""}<td><b>${benchValue(
        y,
        u,
      )}</b></td>${paired ? `<td>${benchDelta(x, y, u, d)}</td>` : ""}</tr>`;
    })
    .join("");
  const hint = !base
    ? target.eligible
      ? target.pinned
        ? "基准已固定。下次升级后选择同配置运行，即可查看分差。"
        : "可将本次成绩固定为基准，或选择另一条完整运行作对照。"
      : target.integrity_error
      ? esc(target.integrity_error) + "，无法设为基准。"
      : "仅展示已保存的结果。未完成、重查、续跑或缺少有效成绩的记录无法设为基准。"
    : !paired
    ? "仅并排查看，未计算升降。" + reasons.map(esc).join("、") + "。"
    : (base.version === target.version ? "同版本复测" : "已核对相同数据、模型配置和评测范围") +
      "。" +
      (policy_changed ? "库原生默认参数有变化，可在运行的指标详情中核对。" : "");
  $("#benchResult").innerHTML = `<div class="bm-cards ${base ? "" : "bm-single"}">${cards}
    ${
      paired
        ? `<article class="bm-shift"><span>${metric[1]}变化</span><div class="bm-score">${delta}</div>
      <small>${
        target.mode === "trace"
          ? "按提炼场次统计"
          : `改善 ${num(counts.gain || 0)} 题 · 退步 ${num(counts.loss || 0)} 题 · 持平 ${num(
              counts.same || 0,
            )} 题`
      }</small></article>`
        : ""
    }
    </div>
    <div class="bm-message ${reasons.length ? "bm-warn" : ""}">${icon("info", 16)}<span>${hint}</span></div>
    ${paired && target.mode !== "trace" ? '<div id="benchChanges"></div>' : ""}
    ${
      metrics
        ? `<h3 class="bm-sub">阶段指标</h3>${table(
            [
              "指标",
              ...(base ? [esc(benchVersion(base)) + " · 起点"] : []),
              esc(benchVersion(target)) + " · 观察",
              ...(paired ? ["变化"] : []),
            ],
            metrics,
          )}`
        : ""
    }
    <div class="bm-foot">晋升率和冲突率以候选记忆为分母。未记录的指标显示为 —，不按零计算。</div>`;
  if ($("#benchChanges")) {
    bench.change = counts.loss ? "loss" : counts.gain ? "gain" : "all";
    bench.page = 0;
    changesTable();
  }
}

function changesTable() {
  const { changes, counts, base, target } = bench.result;
  const shown = changes.filter((r) => bench.change === "all" || bench.change === r.kind);
  const size = 8,
    start = bench.page * size;
  const buttons = [
    ["loss", "退步", counts.loss || 0],
    ["gain", "改善", counts.gain || 0],
    ["all", "判定变化", changes.length],
  ]
    .map(([k, label, n]) =>
      btn("benchChanges", label + " " + n, bench.change === k ? "on" : "", `data-key="${k}"`),
    )
    .join("");
  const jump = (r, q) =>
    btn(
      "benchQuestion",
      grade(q.status) + icon("arrow", 13),
      "link",
      `data-id="${esc(r.id)}" data-n="${q.n}" data-j="${q.j}"`,
    );
  const body = shown
    .slice(start, start + size)
    .map(
      (item) => `<tr>
      <td>${sid(item.after.n)}</td><td><div class="question" title="${esc(item.question)}">${esc(
        item.question,
      )}</div></td>
      <td>${jump(base, item.before)}</td><td>${jump(target, item.after)}</td></tr>`,
    )
    .join("");
  $("#benchChanges").innerHTML =
    `<div class="panel-head"><h3>逐题变化 <small>${num(
      counts.excluded || 0,
    )} 题不计分</small></h3><div class="seg">${buttons}</div></div>` +
    (body
      ? table(["会话", "评测问题", "对照判定", "观察判定"], body)
      : '<p class="bm-foot">没有符合条件的题目。</p>') +
    (shown.length > size
      ? `<footer>共 ${shown.length} 题<div class="actions">${ib(
          "benchPrev",
          "back",
          "上一页",
          start ? "" : "disabled",
        )}
      ${bench.page + 1} / ${Math.ceil(shown.length / size)} ${ib(
        "benchNext",
        "arrow",
        "下一页",
        start + size < shown.length ? "" : "disabled",
      )}</div></footer>`
      : "");
}

function repeatBenchmark(r) {
  const d = dataset(r.dataset);
  if (!r.can_repeat || !canRun(d) || r.source !== d.sha256 || r.units > d.units)
    return toast("本地数据与原运行不一致，请先核对数据集。", true);
  openNew(r.dataset);
  $("#limit").value = r.units;
  $("#start-form [name=k]").value = r.k_source === "explicit" ? r.k : "";
  $("#phase").value = r.mode === "trace" || r.status === "replayed" ? "replay" : r.judge ? "run" : "offline";
  updateNew(false);
  $("#scope").insertAdjacentHTML(
    "beforebegin",
    `<div class="note">已沿用基准的范围、运行方式和 Top K 策略。基准提炼模型为 ${esc(r.extractor)}${
      r.judge ? "，裁判为 " + esc(r.judge) : ""
    }。本次使用当前模型配置，请在启动前核对。</div>`,
  );
}

async function onBenchmarkClick(action, { id, key, n, j }) {
  const r = benchPick(id);
  if (action === "watchRun") {
    bench.group = current.run.dataset + (current.run.qa ? "/qa" : "/component");
    bench.target = id;
    bench.base = "";
    location.hash = "benchmarks";
    return;
  }
  if (action === "benchQuestion") {
    questionJump = { id, n: Number(n), j: Number(j) };
    return inspect(id);
  }
  if (action === "benchChanges" || action === "benchNext" || action === "benchPrev") {
    if (key) {
      bench.change = key;
      bench.page = 0;
    } else bench.page += action === "benchNext" ? 1 : -1;
    return changesTable();
  }
  if (action === "benchAll" || action === "benchObserved") {
    bench.all = action === "benchAll";
    if (!bench.all && !benchRows().length && bench.rows.length) selectBenchmark(bench.rows[0].group);
    else drawBenchmarks();
    return;
  }
  if (action === "benchRepeat") return repeatBenchmark(r);
  if (action === "benchPin" || action === "benchUnpin") {
    const removing = action === "benchUnpin";
    const pinned = benchRows().find((x) => x.pinned);
    if (
      (removing || pinned) &&
      !confirm(
        removing
          ? "取消固定此项基准？原始运行会保留。"
          : `将基准由 ${pinned.name} 替换为 ${r.name}？原始运行会保留。`,
      )
    )
      return;
    await api("baseline", { group: r.group, id: removing ? null : r.id, stamp: r.stamp });
    bench.base = removing ? "" : r.id;
    if (bench.target === r.id) bench.target = "";
    await benchmarkPage(++loading);
    toast(removing ? "已取消固定" : "已固定基准");
    return;
  }
  if (action === "benchGroup") selectBenchmark(key);
  if (action === "benchCell" || action === "benchTarget") {
    selectBenchmark(r.group, r.id, r.group === bench.group);
    if (action === "benchCell") {
      bench.version = r.version || "?";
      historyTable();
    }
  }
  $("#bm-focus")?.scrollIntoView({ block: "start" });
}

document.addEventListener("change", (e) => {
  const t = e.target;
  if (t.id === "benchMetric") {
    bench.metric = t.value;
    $(".bm-matrix").outerHTML = matrixHTML();
  }
  if (t.id === "benchBase") {
    bench.base = t.value;
    drawBenchmarks();
  }
  if (t.id === "benchTarget") selectBenchmark(bench.group, t.value, true);
  if (t.id === "benchVersion") {
    bench.version = t.value;
    historyTable();
  }
});
