"""App folders (normal, portable, override), research recipes, and the development preview server."""

from __future__ import annotations

import http.client
import importlib.util
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from torusplot.data.samples import SAMPLES
from torusplot.desktop import paths as P
from torusplot.desktop.api import DesktopAPI
from torusplot.desktop.recipes import RECIPES
from torusplot.desktop.variants import RECIPES as VARIANT_RECIPES
from torusplot.spec.figure import PLOT_TYPES

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- paths
def test_override_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(P.HOME_ENV, str(tmp_path / "home dir ü"))
    paths = P.AppPaths.default().ensure()
    assert paths.config == (tmp_path / "home dir ü" / "config").resolve()
    assert paths.autosave_dir.is_dir() and paths.log_dir.is_dir()
    assert paths.portable is False


def test_portable_mode_when_frozen_with_marker(monkeypatch, tmp_path):
    monkeypatch.delenv(P.HOME_ENV, raising=False)
    exe_dir = tmp_path / "TorusPlot Studio"
    exe_dir.mkdir()
    (exe_dir / "portable.txt").write_text("portable", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "TorusPlot.exe"))
    paths = P.AppPaths.default()
    assert paths.portable is True
    assert paths.config.is_relative_to(exe_dir.resolve() / "data")
    (exe_dir / "portable.txt").unlink()
    assert P.AppPaths.default().portable is False


def test_installed_mode_uses_profile_folders(monkeypatch, tmp_path):
    monkeypatch.delenv(P.HOME_ENV, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    paths = P.AppPaths.default()
    assert paths.config.parent == tmp_path / "Roaming"
    assert paths.local.parent == tmp_path / "Local"
    assert paths.exports_dir.parent == paths.documents


# --------------------------------------------------------------------------- recipes
@pytest.mark.parametrize("recipe", RECIPES, ids=[r["id"] for r in RECIPES])
def test_recipes_point_at_real_samples_and_plot_types(recipe):
    from torusplot.stats.registry import get_analysis, load_all

    load_all()

    assert recipe["sample"] in SAMPLES
    assert recipe["plot_type"] in PLOT_TYPES
    assert recipe["title"] and recipe["design"] and recipe["steps"]
    if "analysis" in recipe:
        assert get_analysis(recipe["analysis"]["key"]) is not None


# --------------------------------------------------------------------------- dev server
@pytest.fixture
def dev_server(tmp_path):
    spec = importlib.util.spec_from_file_location("desktop_dev_server", ROOT / "tools" / "desktop_dev_server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    index = tmp_path / "index.html"
    index.write_text("<!doctype html><title>t</title>", encoding="utf-8")
    api = DesktopAPI(P.AppPaths.under(tmp_path / "home"), mod.SandboxDialogs(tmp_path / "sandbox"), autosave=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)  # handler set once the port is known
    port = server.server_address[1]
    server.RequestHandlerClass = mod.make_handler(api, "tok123", index, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()
    server.server_close()


def _request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def test_dev_server_requires_token_and_loopback_host(dev_server):
    port = dev_server
    body = json.dumps({"method": "app.bootstrap", "params": {}})
    good_host = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
    status, data = _request(port, "POST", "/rpc", body, {**good_host, "X-TorusPlot-Token": "tok123"})
    assert status == 200 and json.loads(data)["ok"] is True
    assert _request(port, "POST", "/rpc", body, good_host)[0] == 403  # no token
    assert _request(port, "POST", "/rpc", body, {**good_host, "X-TorusPlot-Token": "wrong"})[0] == 403
    rebind = {"Host": f"evil.example:{port}", "X-TorusPlot-Token": "tok123"}
    assert _request(port, "POST", "/rpc", body, rebind)[0] == 403  # DNS rebinding
    assert _request(port, "GET", "/", headers={"Host": "evil.example"})[0] == 403
    assert _request(port, "GET", "/", headers={"Host": f"localhost:{port}"})[0] == 200
    assert _request(port, "GET", "/../pyproject.toml", headers={"Host": f"localhost:{port}"})[0] == 404


def test_dev_server_rejects_malformed_bodies(dev_server):
    port = dev_server
    headers = {"Host": f"127.0.0.1:{port}", "X-TorusPlot-Token": "tok123"}
    status, data = _request(port, "POST", "/rpc", "{not json", headers)
    assert status == 200 and json.loads(data)["error"]["message"] == "Malformed request."
    status, data = _request(port, "POST", "/rpc", json.dumps({"method": "os.system", "params": {}}), headers)
    assert json.loads(data)["ok"] is False


# --------------------------------------------------------------------------- product wording
def test_desktop_interface_and_docs_name_no_competitor_or_journal_trademark():
    """Product text never names the market-leading package; design recipes never name a journal."""
    files = [*(ROOT / "desktop" / "ui" / "src").rglob("*.ts*"), *(ROOT / "docs" / "desktop").glob("*.md"),
             ROOT / "torusplot" / "desktop" / "recipes.py", ROOT / "torusplot" / "desktop" / "variants.py",
             ROOT / "OUTSTANDING.md", ROOT / "torusplot" / "desktop" / "web" / "index.html"]
    assert len(files) > 20
    for f in files:
        text = f.read_text(encoding="utf-8").lower()
        for banned in ("graphpad", "prism"):
            assert banned not in text, f"{f.name} mentions {banned!r}"
    variant_names = " ".join(str(r.get(k, "")) for r in VARIANT_RECIPES for k in ("title", "palette", "preset")).lower()
    for journal in ("nature", "cell", "lancet", "elsevier", "acs"):
        assert not re.search(rf"\b{journal}\b", variant_names), journal
