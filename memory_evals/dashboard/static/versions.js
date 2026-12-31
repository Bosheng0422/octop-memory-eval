// The dashboard's Python stays running. Each new replay selects its own Python.
const defaultVersion = () => state.engines.default;
const installedEngine = (version = defaultVersion()) =>
  state.engines.installed.find((engine) => engine.version === version);
const versionOrder = (a, b) => b.localeCompare(a, "en", { numeric: true });
let releaseCatalog, releaseRequest = 0, installingVersion = "", releaseError = "";

function updateVersionHint() {
  const link = $('nav a[href="#versions"]');
  if (!link) return;
  const latest = releaseCatalog?.releases[0]?.version;
  const available = latest && !installedEngine(latest) && versionOrder(latest, defaultVersion()) < 0;
  link.classList.toggle("has-update", !!available);
  link.title = available ? "PyPI 有新版本 v" + latest : "版本管理";
}

async function checkReleases(force = false) {
  const request = ++releaseRequest;
  try {
    const result = await (force ? api("versions/check", {}) : api("versions"));
    if (request !== releaseRequest) return;
    releaseCatalog = result;
  } catch (error) {
    if (request !== releaseRequest) return;
    releaseCatalog = { ...releaseCatalog, releases: releaseCatalog?.releases || [], warning: error.message };
  }
  updateVersionHint();
}

async function versionPage(seq, force = false) {
  drawVersions(true);
  await checkReleases(force);
  if (seq !== loading || route() !== "versions") return;
  if (releaseCatalog?.installing && !installingVersion) {
    setTimeout(() => {
      if (seq === loading && route() === "versions") sync();
    }, 2500);
  }
  drawVersions(false);
}

function drawVersions(checking) {
  const { installed, unavailable } = state.engines;
  const { releases = [], checked, warning, installing } = releaseCatalog || {};
  const latest = releases[0]?.version;
  const active = installingVersion || installing;
  const versions = [...new Set([...installed.map((e) => e.version), ...releases.map((r) => r.version), ...unavailable])]
    .sort(versionOrder);
  const lastCheck = checked ? new Date(checked * 1000).toLocaleString("zh-CN", { hour12: false }) : "";
  const rows = versions.map((v) => {
    const engine = installedEngine(v), release = releases.find((r) => r.version === v);
    const attrs = `data-key="${esc(v)}"`;
    const preferred = v === defaultVersion();
    const broken = unavailable.includes(v);
    const label = engine ? (engine.source === "builtin" ? "面板内置" : "独立环境") :
      broken ? "环境不可用" : active === v ? "安装中" : "未安装";
    const actions = engine ?
      (preferred ? "" : btn("versionDefault", "设为默认", "link", attrs)) +
        btn("versionRun", "新建评测", "small light", attrs)
      : broken ? "<small>请检查独立环境</small>" :
        btn("versionInstall", active === v ? "正在安装…" : "安装", "small",
          attrs + (active || checking || warning ? " disabled" : ""));
    return `<tr>
      <td><b>v${esc(v)}</b> ${latest === v ? badge("最新", "green") : ""} ${preferred ? badge("默认", "blue") : ""}</td>
      <td>${esc(release?.date || "—")}</td><td>${esc(release?.python || "—")}</td>
      <td>${badge(label, engine ? "green" : broken ? "red" : "muted")}</td>
      <td>${engine ? esc(budgetLabel(engine.native_defaults.extraction_budget)) : '<span class="no-budget">—</span>' }</td>
      <td><div class="actions">${actions}</div></td></tr>`;
  }).join("");
  const hint = releaseError || warning || (active ? `正在通过 pip 安装 v${active}，完成后即可选择。当前评测不受影响。` : "");
  el.innerHTML =
    head("版本管理", btn("versionRefresh", icon("refresh") + (checking ? "正在检查…" : "检查更新"), "", checking || active ? "disabled" : "") + createBtn()) +
    `<section class="panel engine-summary"><div>${icon("chip", 23)}<h2>octop-memory</h2></div>
      <div>默认版本 <b>v${esc(defaultVersion())}</b></div><div>PyPI 最新 <b>${latest ? "v" + esc(latest) : "—"}</b></div>
      <div>已安装 <b>${num(installed.length)} 个版本</b></div><a href="#benchmarks">对比评测结果 ${icon("arrow", 15)}</a></section>
      <p class="engine-explain">安装会创建独立的 Python 环境。设为默认只影响新建评测，续跑沿用原版本。</p>
      ${hint ? `<p class="note ${active ? "" : "red"}" role="status">${esc(hint)}</p>` : ""}
      <section class="panel engine-table"><div class="panel-head"><h2>可用版本 <small>${versions.length}</small></h2>
        <small>${checking ? "正在读取 PyPI…" : lastCheck ? "上次检查 " + esc(lastCheck) : "显示本机版本"}</small></div>
        ${table(["版本", "发布日期", "Python 要求", "安装状态", "提炼预算", "操作"], rows)}
      </section>`;
}

async function versionAction(action, number) {
  if (action === "versionRun") return openNew(undefined, "inherit", number);
  releaseError = "";
  if (action === "versionRefresh") return versionPage(loading, true);
  const install = action === "versionInstall";
  if (install) {
    if (installingVersion) return;
    installingVersion = number;
    drawVersions(false);
  }
  try {
    const engines = await api(install ? "versions/install" : "versions/default", { version: number });
    state.engines = engines;
    toast(install ? `v${number} 已安装，默认版本保持不变` : `新建评测默认使用 v${number}`);
  } catch (error) {
    releaseError = error.message;
    toast(releaseError, true);
  } finally {
    if (install) {
      installingVersion = "";
      if (releaseCatalog) releaseCatalog.installing = null;
    }
    updateVersionHint();
    if (route() === "versions") drawVersions(false);
  }
}
