# 本机只读面板服务，向网页提供运行进度和会话详情。

"""Read-only loopback HTTP viewer for one HaluMem run."""

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from memory_evals.core.paths import ROOT
from memory_evals.halumem.store import (
    DEFAULT_DATA,
    base_session,
    load_users,
    session_path,
)


def handler_for(folder, users):
    static = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/index.html": ("index.html", "text/html; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
        "/octop-mark.svg": ("octop-mark.svg", "image/svg+xml"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            media = "application/json; charset=utf-8"
            try:
                if path in static:
                    filename, media = static[path]
                    data = (Path(__file__).with_name("viewer") / filename).read_bytes()
                elif path == "/api/run":
                    # 面板通过总览取得进度，再为选中的用户和会话请求详情。
                    data = (folder / "manifest.json").read_bytes()
                elif match := re.fullmatch(
                    r"/api/users/([0-9]{1,4})/sessions/([0-9]{1,5})", path
                ):
                    ui, si = map(int, match.groups())
                    manifest = json.loads((folder / "manifest.json").read_bytes())
                    user = next(
                        (u for u in manifest["users"] if u["index"] == ui), None
                    )
                    if user is None or si >= user["session_count"]:
                        raise FileNotFoundError
                    cached = session_path(folder, ui, si)
                    if cached.exists():
                        data = cached.read_bytes()
                    else:
                        # 尚未运行的会话仍能查看语料，先在内存中生成待处理快照。
                        original = users[ui]
                        pending = base_session(
                            original["uuid"], si, original["sessions"][si]
                        )
                        data = json.dumps(pending, ensure_ascii=False).encode()
                else:
                    raise FileNotFoundError
            except FileNotFoundError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "reports/medium-user0")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    if not (args.run_dir / "manifest.json").is_file():
        parser.error("Start the eval first so the run has a manifest.json.")
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler_for(args.run_dir, load_users(args.data))
    )
    print(f"http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
