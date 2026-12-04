"""Development-only server for the desktop interface (not shipped in the installer).

Serves the built interface (``torusplot/desktop/web/index.html``) and the same command
envelope the desktop window uses, at ``POST /rpc``, so the UI can be previewed and tested in
an ordinary browser while it is being designed.

Safety: binds to 127.0.0.1 only, rejects requests whose Host header is not loopback (DNS
rebinding), and requires a per-run token in the ``X-TorusPlot-Token`` header. Native file
dialogs are replaced by a sandbox folder: "Save" and "Export" write inside it and "Open"
offers the most recent project saved there.

    python tools/desktop_dev_server.py [--port 8766] [--home DIR]
    # then open http://127.0.0.1:8766/?token=<printed token>
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from torusplot.desktop.api import DesktopAPI  # noqa: E402
from torusplot.desktop.app import setup_logging, web_root  # noqa: E402
from torusplot.desktop.paths import AppPaths  # noqa: E402

MAX_BODY = 32 * 1024 * 1024


class SandboxDialogs:
    """Stand-in for native dialogs: everything stays inside one sandbox folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def open_file(self, title: str, filetypes: tuple[str, ...], directory: str | None) -> str | None:
        wanted = os.environ.get("TORUSPLOT_DEV_OPEN")
        if wanted and Path(wanted).is_file():
            return wanted
        if any("tplot" in f for f in filetypes):
            projects = sorted(self.root.glob("*.tplot"), key=lambda p: p.stat().st_mtime, reverse=True)
            return str(projects[0]) if projects else None
        return None

    def save_file(self, title: str, default_name: str, filetypes: tuple[str, ...], directory: str | None) -> str | None:
        return str(self.root / default_name)

    def choose_folder(self, title: str, directory: str | None) -> str | None:
        folder = self.root / "exports"
        folder.mkdir(parents=True, exist_ok=True)
        return str(folder)


def make_handler(api: DesktopAPI, token: str, index: Path, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "TorusPlotDev"

        def log_message(self, fmt: str, *args: object) -> None:  # quiet
            pass

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in allowed_hosts

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return self._send(403, b"forbidden", "text/plain")
            if self.path.split("?")[0] in ("/", "/index.html"):
                return self._send(200, index.read_bytes(), "text/html; charset=utf-8")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY:
                self.close_connection = True
                return self._send(413, b"too large", "text/plain")
            # Read the body before any refusal: closing a socket with unread data makes Windows
            # reset the connection, and the client sees an error instead of the 403.
            raw = self.rfile.read(length)
            if not self._host_ok() or self.path != "/rpc":
                return self._send(403, b"forbidden", "text/plain")
            if not secrets.compare_digest(self.headers.get("X-TorusPlot-Token", ""), token):
                return self._send(403, b"bad token", "text/plain")
            try:
                payload = json.loads(raw)
                env = api.dispatch(payload.get("method"), payload.get("params"))
            except ValueError:
                env = {"ok": False, "error": {"message": "Malformed request.", "kind": "user"}}
            self._send(200, json.dumps(env, default=str).encode("utf-8"), "application/json")

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--token", default=os.environ.get("TORUSPLOT_DEV_TOKEN"), help="fixed token (default: random)")
    ap.add_argument("--home", default=os.environ.get("TORUSPLOT_DEV_HOME") or str(Path(tempfile.gettempdir()) / "torusplot-dev"))
    args = ap.parse_args(argv)

    home = Path(args.home)
    paths = AppPaths.under(home)
    setup_logging(paths)
    os.environ.setdefault("MPLCONFIGDIR", str(paths.local / "mpl"))
    api = DesktopAPI(paths, SandboxDialogs(home / "sandbox"))
    index = web_root() / "index.html"
    if not index.is_file():
        print("Build the interface first: cd desktop/ui && npm run build", file=sys.stderr)
        return 1
    token = args.token or secrets.token_urlsafe(16)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(api, token, index, args.port))
    print(f"TorusPlot dev server: http://127.0.0.1:{args.port}/?token={token}", flush=True)
    print(f"Sandbox: {home}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        api.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
