"""Headless self-test of an installed or frozen build: ``TorusPlot.exe --self-test out.json``.

Exercises the real packaged engine without opening a window: imports, a statistics run, a
figure render to sanitised SVG, design variants, preflight, file export (SVG/PDF/TIFF), a
project save/load round trip, plus checks that the interface file and the WebView2 bridge
pieces are present. Writes a JSON report and returns exit code 0 only if every step passed.
A windowed EXE has no console, hence the report file.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any


def webview2_version() -> str | None:
    """Installed WebView2 Evergreen runtime version, from the documented registry keys."""
    if os.name != "nt":
        return None
    import winreg

    guid = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    keys = [
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{guid}"),
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{guid}"),
        (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{guid}"),
    ]
    for hive, path in keys:
        try:
            with winreg.OpenKey(hive, path) as k:
                value, _ = winreg.QueryValueEx(k, "pv")
                if value and value != "0.0.0.0":
                    return str(value)
        except OSError:
            continue
    return None


def run(report_path: str | None) -> int:
    steps: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    logged: list[str] = []

    class _Collect(logging.Handler):
        """Internal errors are logged, not shown; keep them for the report."""

        def emit(self, record: logging.LogRecord) -> None:
            logged.append(self.format(record))

    collector = _Collect(level=logging.ERROR)
    collector.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logging.getLogger("torusplot").addHandler(collector)

    def step(name: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        try:
            out = fn()
            steps.append({"step": name, "ok": True, "seconds": round(time.perf_counter() - t0, 3),
                          "detail": out if isinstance(out, str | int | float | dict | list) else None})
            return out
        except Exception as exc:  # noqa: BLE001
            steps.append({"step": name, "ok": False, "seconds": round(time.perf_counter() - t0, 3),
                          "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]})
            return None

    home = Path(tempfile.mkdtemp(prefix="torusplot-selftest-"))
    os.environ.setdefault("MPLCONFIGDIR", str(home / "mpl"))

    def imports() -> str:
        import matplotlib

        matplotlib.use("Agg")
        import numpy
        import pandas
        import scipy
        import statsmodels

        return f"numpy {numpy.__version__}, scipy {scipy.__version__}, pandas {pandas.__version__}, " \
               f"statsmodels {statsmodels.__version__}, matplotlib {matplotlib.__version__}"

    step("import scientific stack", imports)

    from .api import DesktopAPI, rpc_methods
    from .app import web_root
    from .paths import AppPaths

    api = DesktopAPI(AppPaths.under(home), None, autosave=False)

    def call(method: str, **params: Any) -> Any:
        env = api.dispatch(method, params)
        if not env["ok"]:
            raise RuntimeError(f"{method}: {env['error']['message']}")
        return env["result"]

    step("interface file present", lambda: f"{(web_root() / 'index.html').stat().st_size} bytes")
    step("command registry", lambda: f"{len(rpc_methods())} commands")
    step("bootstrap", lambda: f"{len(call('app.bootstrap')['recipes'])} recipes")
    table = step("load synthetic sample", lambda: call("data.load_sample", sample="nanoparticle_size")["table"]["name"])
    rec = step("recommend test", lambda: call("stats.recommend", table=table)["analysis"])
    rid = step("run analysis", lambda: call("stats.run", table=table, analysis=rec or "anova_oneway", params={})["result"]["id"])
    step("check P value", lambda: f"P = {call('stats.result', result_id=rid)['p_value']:.3g}")
    step("create figure", lambda: f"{len(call('figure.create', name='Figure 1', table=table, plot_type='bar', annotate_result_id=rid)['figure']['svg'])} bytes of SVG")
    step("design variants", lambda: f"{len(call('figure.variants', name='Figure 1', count=4)['variants'])} variants")
    step("preflight", lambda: call("figure.preflight", name="Figure 1")["summary"])

    def export() -> dict[str, Any]:
        api.session.output_dir = home / "export"
        out = api.session.export_figure(name="Figure 1", formats=["svg", "pdf", "tiff", "png"], dpi=300)
        return {"files": [Path(f["path"]).name for f in out["files"]], "svg_ok": out.get("svg_check", {}).get("ok")}

    step("export SVG/PDF/TIFF/PNG", export)
    step("compose figure panels",
         lambda: f"{len(call('compose.create', name='Fig. 1', figures=['Figure 1'])['composition']['svg'])} bytes of SVG")

    def excel() -> str:
        import pandas as pd

        path = home / "import test.xlsx"
        pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 3.5, 4.0]}).to_excel(path, index=False)
        return api.session.load_table(name="Excel import", path=str(path), kind="column")["kind"]

    step("import Excel file", excel)

    def offline_ai() -> str:
        call("ai.configure", changes={"enabled": True, "provider": "mock"})
        out = call("ai.describe", text="bar chart with SD error bars and points", table=table)
        if not out.get("ok"):
            raise RuntimeError(f"offline demo answer rejected: {out.get('errors')}")
        return "recorded answer validated and previewed"

    step("offline AI demo (recorded answers)", offline_ai)

    def reference_style() -> str:
        from ..ai.match import extract_style

        png = next(Path(f["path"]) for f in api.session.export_figure(
            name="Figure 1", formats=["png"], dpi=150)["files"])
        return f"palette {extract_style(png.read_bytes()).palette}"

    step("reference style matching", reference_style)

    def roundtrip() -> str:
        path = home / "projects" / "Self test.tplot"
        api._write_project(path)
        state = api._open_path(path)
        return f"{path.stat().st_size} bytes, {len(state['figures'])} figure(s) reloaded"

    step("save and reopen project", roundtrip)

    def bridge() -> str:
        import webview  # noqa: F401  (pywebview)

        if os.name == "nt":
            import clr  # noqa: F401  (pythonnet: the .NET bridge used by the WinForms/WebView2 backend)

            # Loads the WinForms host and the WebView2 SDK assemblies exactly as the window does
            # (no window is opened).
            from webview.platforms import winforms  # noqa: F401
        try:
            from importlib.metadata import version

            return f"pywebview {version('pywebview')}"
        except Exception:  # noqa: BLE001 - no dist-info inside a frozen build
            return f"pywebview {getattr(webview, '__version__', 'loaded')}"

    step("desktop bridge modules", bridge)
    from .app import DOTNET_462, dotnet_release

    net = dotnet_release()
    steps.append({"step": ".NET Framework 4.6.2+", "ok": os.name != "nt" or (net or 0) >= DOTNET_462,
                  "detail": f"release {net}" if net else "not found"})
    wv2 = webview2_version()
    steps.append({"step": "WebView2 runtime", "ok": wv2 is not None or os.name != "nt", "detail": wv2 or "not found"})

    report = {
        "app": "TorusPlot Studio", "frozen": bool(getattr(sys, "frozen", False)), "python": sys.version.split()[0],
        "platform": platform.platform(), "executable": sys.executable, "total_seconds": round(time.perf_counter() - t_all, 2),
        "passed": all(s["ok"] for s in steps), "steps": steps, "logged_errors": logged[-20:],
    }
    text = json.dumps(report, indent=1, default=str)
    if report_path:
        Path(report_path).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0 if report["passed"] else 1
