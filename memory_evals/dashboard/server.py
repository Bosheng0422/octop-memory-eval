"""Loopback-only dashboard. Never serve arbitrary files from the workspace."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from memory_evals.core.paths import ROOT
from memory_evals.core.progress import MAX_WORKERS, workload
from memory_evals.dashboard import artifacts, benchmarks
from memory_evals.dashboard.jobs import Dashboard
from memory_evals.dashboard.tracking import tail
from memory_evals.systems.octop.defaults import native_defaults

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": "index.html",
    "/ui.css": "ui.css",
    "/core.js": "core.js",
    "/benchmarks.js": "benchmarks.js",
    "/versions.js": "versions.js",
    "/benchmarks.css": "benchmarks.css",
    "/overview.js": "overview.js",
    "/views.js": "views.js",
    "/app.js": "app.js",
    "/logo.svg": "logo.svg",
}
TYPES = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".svg": "image/svg+xml",
}


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, value, code=200, mime="application/json"):
            body = (
                value
                if isinstance(value, bytes)
                else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            )
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; img-src 'self' data:; "
                "style-src 'self' 'unsafe-inline'; object-src 'none'; "
                "base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def dispatch(self):
            host = self.headers.get("Host", "")
            try:
                parsed = urlsplit("//" + host)
                local = (
                    parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                    and parsed.username is None
                )
            except ValueError:
                local = False
            origin = self.headers.get("Origin")
            if (
                not local
                or (origin and origin != "http://" + host)
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                return self.send({"error": "只允许本机同源访问"}, 403)
            url = urlsplit(self.path)
            if self.command == "POST" and (
                origin != "http://" + host
                or self.headers.get("X-Eval-UI") != "1"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send({"error": "需要同源面板请求"}, 403)
            try:
                if self.command == "POST":
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 32768:
                        raise ValueError("请求体大小不合法")
                    data = json.loads(self.rfile.read(length))
                    if not isinstance(data, dict):
                        raise ValueError("无效的参数")
                    if url.path == "/api/baseline":
                        return self.send(benchmarks.pin(app, data))
                    if url.path == "/api/versions/check":
                        return self.send(app.engines.catalog(refresh=True))
                    if url.path in ("/api/versions/install", "/api/versions/default"):
                        cfg = app.models["extractor"]
                        if url.path == "/api/versions/install":
                            app.engines.install(data["version"], cfg)
                        else:
                            app.engines.set_default(data["version"], cfg)
                        return self.send(app.engines.installed(cfg))
                    if url.path == "/api/models":
                        return self.send(app.save(data))
                    if url.path == "/api/probe":
                        return self.send(app.probe(data))
                    if url.path == "/api/start":
                        return self.send(app.start(data), 202)
                    if url.path == "/api/cancel":
                        return self.send(app.cancel(data["id"]))
                elif url.path in ASSETS:
                    file = STATIC / ASSETS[url.path]
                    return self.send(file.read_bytes(), mime=TYPES[file.suffix])
                elif url.path == "/api/versions":
                    return self.send(app.engines.catalog())
                elif url.path == "/api/state":
                    jobs = app.jobs()
                    return self.send(
                        dict(
                            datasets=artifacts.datasets(app.root),
                            runs=artifacts.runs(app.root, jobs=jobs),
                            models=app.config(),
                            job=jobs[0] if jobs else None,
                            jobs=jobs,
                            version=version("octop-memory"),
                            engines=app.engines.installed(app.models["extractor"]),
                            native_defaults=native_defaults(),
                            progress=True,
                            max_workers=MAX_WORKERS,
                            session_resume=True,
                        )
                    )
                elif url.path == "/api/benchmarks":
                    return self.send(benchmarks.catalog(app))
                elif url.path == "/api/comparison":
                    q = parse_qs(url.query)
                    return self.send(
                        benchmarks.compare(
                            app, q["target"][0], q.get("base", [None])[0]
                        )
                    )
                elif url.path == "/api/job":
                    return self.send(app.status())
                elif url.path == "/api/jobs":
                    return self.send(
                        dict(jobs=app.jobs(), datasets=artifacts.datasets(app.root))
                    )
                elif url.path == "/api/plan":
                    q = parse_qs(url.query)
                    key = q["dataset"][0]
                    selected = next(
                        (d for d in artifacts.datasets(app.root) if d["key"] == key),
                        None,
                    )
                    if (
                        not selected
                        or not selected["ready"]
                        or selected["mode"] == "task"
                    ):
                        raise ValueError("数据集不可回放")
                    folder = app.root / "datasets/prepared" / key
                    plan = workload(folder, int(q["limit"][0]))
                    if q.get("details") == ["1"]:
                        plan = dict(
                            plan,
                            dataset_units=selected["units"],
                            unit_ids=artifacts.unit_ids(
                                folder / "cases.jsonl", min(10, plan["units"])
                            ),
                        )
                    return self.send(plan)
                elif url.path == "/api/progress":
                    run_id = parse_qs(url.query)["id"][0]
                    job = app.status(run_id)
                    if job:
                        path = app.root / run_id
                        if not path.exists():
                            return self.send(dict(job=job, lines=job["recent"]))
                    else:
                        job = artifacts.saved_job(app.root, run_id)
                    folder = artifacts.run_folder(app.root, run_id)
                    return self.send(dict(job=job, lines=tail(folder / "progress.log")))
                elif url.path in ("/api/run", "/api/session"):
                    q = parse_qs(url.query)
                    n = int(q["n"][0]) if url.path == "/api/session" else None
                    return self.send(
                        artifacts.inspect_run(
                            app.root, q["id"][0], n, app.status(q["id"][0])
                        )
                    )
                raise FileNotFoundError
            except FileNotFoundError:
                self.send({"error": "找不到对应的评测记录"}, 404)
            except (KeyError, TypeError, IndexError, AttributeError, OverflowError):
                self.send({"error": "请求参数或评测记录格式不完整"}, 400)
            except ValueError as exc:
                self.send({"error": str(exc)}, 400)
            except OSError:
                self.send({"error": "无法读写评测文件，请检查目录权限和磁盘空间"}, 500)

        do_GET = do_POST = dispatch

    return Handler


def serve(port=8771, root=ROOT):
    app = Dashboard(root)
    with ThreadingHTTPServer(("127.0.0.1", port), handler_for(app)) as server:
        print(f"Octop Eval · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.terminate()
