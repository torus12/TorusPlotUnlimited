"""The desktop command surface (DesktopAPI.dispatch): allowlist, envelope, history, files, AI boundaries.

These drive the same entry point the WebView2 window calls, with a scripted stand-in for the
native file dialogs.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

from torusplot.desktop import api as A
from torusplot.desktop.api import DesktopAPI, rpc_methods
from torusplot.desktop.paths import AppPaths
from torusplot.desktop.recipes import RECIPES


class ScriptedDialogs:
    """Answers native-dialog requests with paths set by the test (None = user cancelled)."""

    def __init__(self) -> None:
        self.open: str | None = None
        self.save: str | None = None
        self.folder: str | None = None

    def open_file(self, title, filetypes, directory):
        return self.open

    def save_file(self, title, default_name, filetypes, directory):
        return self.save

    def choose_folder(self, title, directory):
        return self.folder


@pytest.fixture
def dialogs() -> ScriptedDialogs:
    return ScriptedDialogs()


@pytest.fixture
def api(tmp_path: Path, dialogs: ScriptedDialogs) -> DesktopAPI:
    return DesktopAPI(AppPaths.under(tmp_path / "home"), dialogs, autosave=False)


def ok(api: DesktopAPI, method: str, **params: Any) -> Any:
    env = api.dispatch(method, params)
    assert env["ok"], env
    return env["result"]


def err(api: DesktopAPI, method: str, params: Any = None) -> dict[str, Any]:
    env = api.dispatch(method, params if params is not None else {})
    assert not env["ok"], env
    return env["error"]


def with_figure(api: DesktopAPI) -> tuple[str, str]:
    table = ok(api, "data.load_sample", sample="nanoparticle_size")["table"]["name"]
    rid = ok(api, "stats.run", table=table, analysis="anova_oneway", params={})["result"]["id"]
    ok(api, "figure.create", name="Figure 1", table=table, plot_type="bar", annotate_result_id=rid)
    return table, rid


# --------------------------------------------------------------------------- allowlist / envelope
def test_registry_is_an_explicit_allowlist():
    methods = rpc_methods()
    assert len(methods) >= 45
    assert all(A._METHOD.match(m) for m in methods)
    assert not any(m.split(".")[1].startswith("_") for m in methods)


@pytest.mark.parametrize("method", ["app._redact", "app.shutdown", "project._write_project", "os.system",
                                    "APP.BOOTSTRAP", "app.bootstrap()", "", None, 42, ["app.bootstrap"]])
def test_unregistered_or_malformed_methods_are_refused(api, method):
    e = err(api, method)
    assert e["kind"] == "user" and "Unknown command" in e["message"]


@pytest.mark.parametrize("params", [[], "x", 3, {"__class__": 1}, {"Name": "x"}, {"a-b": 1}, {"x" * 50: 1}])
def test_malformed_params_are_refused(api, params):
    assert err(api, "project.rename", params)["message"] == "Invalid command parameters."


def test_wrong_arguments_are_a_user_error(api):
    e = err(api, "project.rename", {"name": "x", "unexpected": 1})
    assert e["kind"] == "user"


def test_internal_errors_hide_the_traceback(api, monkeypatch, caplog):
    def boom(*a, **k):
        raise RuntimeError("internal detail C:\\Users\\someone\\secret.txt")

    monkeypatch.setattr(api.session, "list_analyses", boom)
    with caplog.at_level(logging.ERROR, logger="torusplot.desktop"):
        e = err(api, "stats.analyses", {"table": "x"})
    assert e["kind"] == "internal" and "RuntimeError" in e["message"] and "Reference" in e["message"]
    assert "secret.txt" not in e["message"] and "Traceback" not in e["message"]
    assert "secret.txt" in caplog.text  # the detail goes to the log file only


def test_bootstrap_lists_exactly_the_registry(api):
    boot = ok(api, "app.bootstrap")
    assert boot["methods"] == rpc_methods()
    assert {r["id"] for r in boot["recipes"]} == {r["id"] for r in RECIPES}
    json.dumps(boot)  # everything the interface receives is plain JSON


# --------------------------------------------------------------------------- statistics -> figure flow
def test_full_flow_and_dirty_flag(api):
    assert api.dispatch("project.state", {})["dirty"] is False
    table, rid = with_figure(api)
    rec = ok(api, "stats.recommend", table=table)
    assert rec["analysis"]
    detail = ok(api, "figure.get", name="Figure 1")
    assert detail["svg"].startswith("<svg") and "<script" not in detail["svg"]
    assert detail["results"][0]["id"] == rid and detail["results"][0]["p_value"] is not None
    assert api.dirty is True
    pre = ok(api, "figure.preflight", name="Figure 1")
    assert pre["summary"]["fail"] == 0 and pre["checks"]


def test_restyle_allowlist_and_undo_redo(api):
    with_figure(api)
    before = ok(api, "figure.get", name="Figure 1")["spec"]
    assert "Unknown style option" in err(api, "figure.restyle", {"name": "Figure 1", "changes": {"data": {}}})["message"]
    assert api._history_state()["can_undo"] is True  # only the create
    depth = len(api._undo)
    ok(api, "figure.restyle", name="Figure 1", changes={"palette": "Okabe-Ito", "title": "Diameter"})
    assert len(api._undo) == depth + 1
    after = ok(api, "figure.get", name="Figure 1")["spec"]
    assert after["style"]["palette"] == "Okabe-Ito" and after["data"] == before["data"]
    ok(api, "history.undo")
    assert ok(api, "figure.get", name="Figure 1")["spec"]["style"].get("palette") == before["style"].get("palette")
    ok(api, "history.redo")
    assert ok(api, "figure.get", name="Figure 1")["spec"]["style"]["palette"] == "Okabe-Ito"
    ok(api, "history.undo")
    ok(api, "history.undo")  # undo the create
    assert "Figure 1" not in api.project.figures
    assert err(api, "history.undo")["message"] == "Nothing to undo."


def test_failed_update_leaves_history_unchanged(api):
    with_figure(api)
    depth = len(api._undo)
    e = err(api, "figure.update", {"name": "Figure 1", "spec": {"plot_type": "no_such_plot"}})
    assert e["kind"] == "user"
    assert len(api._undo) == depth


def test_variants_are_proposals_until_accepted(api):
    with_figure(api)
    spec_before = ok(api, "figure.get", name="Figure 1")["spec"]
    out = ok(api, "figure.variants", name="Figure 1", count=6)
    assert len(out["variants"]) == 6 and all(v["svg"].startswith("<svg") for v in out["variants"])
    assert ok(api, "figure.get", name="Figure 1")["spec"] == spec_before  # nothing applied yet
    assert "expired" in err(api, "figure.accept_proposal", {"token": "nope"})["message"]
    assert "Unknown proposal" in err(api, "figure.accept_proposal", {"token": out["token"], "index": 6})["message"]
    ok(api, "figure.accept_proposal", token=out["token"], index=2)
    applied = ok(api, "figure.get", name="Figure 1")["spec"]
    assert applied["style"]["palette"] == out["variants"][2]["spec"]["style"]["palette"]
    assert applied["annotations"] == spec_before["annotations"] and applied["data"] == spec_before["data"]
    ok(api, "figure.accept_proposal", token=out["token"], index=0, as_new="Figure 1 alt")
    assert "Figure 1 alt" in api.project.figures
    assert "Ask for 1 to 8" in err(api, "figure.variants", {"name": "Figure 1", "count": 9})["message"]


def test_replacing_a_table_needs_confirmation_and_marks_results_stale(api):
    text = "A\tB\n1\t4\n2\t5\n3\t6\n"
    ok(api, "data.paste", text=text, name="T", kind="column")
    rid = ok(api, "stats.run", table="T", analysis="ttest_unpaired", params={})["result"]["id"]
    assert "Confirm to replace" in err(api, "data.paste", {"text": text, "name": "T", "kind": "column"})["message"]
    ok(api, "data.paste", text="A\tB\n1\t9\n2\t8\n3\t7\n", name="T", kind="column", confirm_replace=True)
    state = ok(api, "project.state")
    assert next(r for r in state["results"] if r["id"] == rid)["stale"] is True
    assert rid in api.project.results  # results are append-only: kept, flagged, never deleted


@pytest.mark.parametrize(("text", "kind"), [
    ("Control\tDrug A\n1.2\t2.5\n1.4\t2.7\n1.1\t2.4\n", "column"),
    ("Dose\tResponse\n1\t5\n2\t9\n4\t14\n8\t20\n", "xy"),
])
def test_paste_without_a_type_detects_it(api, text, kind):
    """The interface's default "Detect automatically" sends kind=None (PR #1 review)."""
    out = ok(api, "data.paste", text=text, name="Auto", kind=None)["table"]
    assert out["kind"] == kind and out["detected_kind"] == kind
    assert ok(api, "data.paste", text=text, name="Explicit", kind="column")["table"].get("detected_kind") is None


def test_import_without_a_type_detects_it(api, dialogs, tmp_path):
    csv = tmp_path / "dose response.csv"
    csv.write_text("Dose,Response\n1,5\n2,9\n4,14\n8,20\n", encoding="utf-8")
    dialogs.open = str(csv)
    out = ok(api, "data.import", kind=None)["table"]
    assert out["kind"] == "xy" and out["detected_kind"] == "xy"
    bad = tmp_path / "broken.xlsx"
    bad.write_bytes(b"not a workbook")
    dialogs.open = str(bad)
    assert "Choose a table type" in err(api, "data.import", {"kind": None})["message"]


def test_previews_follow_figure_and_table_changes(api):
    """A cached composition or figure preview is re-rendered once its inputs change (PR #1 review)."""
    with_figure(api)
    ok(api, "compose.create", name="Fig. 1", figures=["Figure 1"])
    before = ok(api, "compose.get", name="Fig. 1")["svg"]
    assert ok(api, "compose.get", name="Fig. 1")["svg"] == before  # cached while nothing changes
    ok(api, "figure.restyle", name="Figure 1", changes={"title": "Changed title"})
    after_restyle = ok(api, "compose.get", name="Fig. 1")["svg"]
    assert after_restyle != before
    spec = ok(api, "figure.get", name="Figure 1")["spec"]
    ok(api, "figure.update", name="Figure 1", spec={**spec, "title": "Edited again"})
    assert ok(api, "compose.get", name="Fig. 1")["svg"] != after_restyle

    ok(api, "data.paste", text="A\tB\n1\t4\n2\t5\n3\t6\n", name="T", kind="column")
    ok(api, "figure.create", name="From T", table="T", plot_type="bar")
    old = ok(api, "figure.get", name="From T")["svg"]
    assert ok(api, "figure.get", name="From T")["svg"] == old
    ok(api, "data.paste", text="A\tB\n10\t40\n20\t50\n30\t60\n", name="T", kind="column", confirm_replace=True)
    assert ok(api, "figure.get", name="From T")["svg"] != old


def test_reference_integrity_guards(api):
    table, _ = with_figure(api)
    assert "Delete those figures first" in err(api, "data.delete", {"name": table})["message"]
    ok(api, "compose.create", name="Fig. 1", figures=["Figure 1"])
    assert "Remove it there first" in err(api, "figure.delete", {"name": "Figure 1"})["message"]
    ok(api, "figure.rename", name="Figure 1", new_name="Diameter")
    assert ok(api, "compose.get", name="Fig. 1")["spec"]["panels"][0]["figure"] == "Diameter"
    assert "Choose a preset" in err(api, "style.apply_all", {})["message"]


# --------------------------------------------------------------------------- files
def test_save_and_open_with_spaces_and_unicode(api, dialogs, tmp_path):
    with_figure(api)
    target = tmp_path / "Mes données ü" / "Étude 1 ✓.tplot"
    target.parent.mkdir()
    dialogs.save = str(target)
    saved = ok(api, "project.save_as")
    assert Path(saved["path"]) == target.resolve() and target.is_file() and api.dirty is False
    ok(api, "project.new")
    assert not api.project.figures
    reopened = ok(api, "project.open", recent_index=0)
    assert [f["name"] for f in reopened["figures"]] == ["Figure 1"]
    assert api.project.name == "Étude 1 ✓"  # an untitled project takes its file's name on first save
    assert ok(api, "app.bootstrap")["recent"][0]["name"] == "Étude 1 ✓"
    assert "no longer in the list" in err(api, "project.open", {"recent_index": 5})["message"]


def test_a_named_project_keeps_its_name_when_saved(api, dialogs, tmp_path):
    ok(api, "project.rename", name="Zeta potential screen")
    dialogs.save = str(tmp_path / "zp-2026-12.tplot")
    ok(api, "project.save_as")
    assert api.project.name == "Zeta potential screen"


def test_cancelled_dialogs_change_nothing(api, dialogs):
    with_figure(api)
    assert ok(api, "project.save_as") is None and api.project_path is None
    assert ok(api, "project.open") is None and "Figure 1" in api.project.figures
    assert ok(api, "export.figure", name="Figure 1") is None


def test_only_project_files_open(api, tmp_path):
    bogus = tmp_path / "notes.txt"
    bogus.write_text("x", encoding="utf-8")
    with pytest.raises(A.UserError):
        api.open_path_from_os(str(bogus))
    broken = tmp_path / "broken.tplot"
    broken.write_bytes(b"not a zip")
    with pytest.raises((A.UserError, A.ProjectError)):
        api.open_path_from_os(str(broken))


def test_export_and_manuscript_package(api, dialogs, tmp_path):
    with_figure(api)
    out_dir = tmp_path / "exports with space"
    out_dir.mkdir()
    dialogs.folder = str(out_dir)
    out = ok(api, "export.figure", name="Figure 1", formats=["svg", "pdf", "tiff"], dpi=300)
    names = {Path(f["path"]).suffix for f in out["files"]}
    assert {".svg", ".pdf", ".tif"} <= names or {".svg", ".pdf", ".tiff"} <= names
    assert all(Path(f["path"]).resolve().is_relative_to(out_dir.resolve()) for f in out["files"])
    pkg = ok(api, "export.package", dpi=300)
    folder = Path(pkg["folder"])
    assert folder.parent == out_dir.resolve()
    for extra in pkg["extras"]:
        assert (folder / extra).is_file()
    prov = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert prov["results"] and prov["audit_log"]


def test_package_file_names_never_collide(api, dialogs, tmp_path):
    """Names that sanitise to the same stem, or differ only in case, keep separate files (PR #1 review)."""
    with_figure(api)
    ok(api, "figure.duplicate", name="Figure 1", new_name="Figure_1")
    ok(api, "figure.duplicate", name="Figure 1", new_name="figure 1")
    dialogs.folder = str(tmp_path)
    pkg = ok(api, "export.package", dpi=150)
    svgs = sorted(p.name.lower() for p in (Path(pkg["folder"]) / "figures").glob("*.svg"))
    assert len(svgs) == len(set(svgs)) == 3
    assert A.unique_stems(["Figure A", "Figure_A", "figure a", "Figure_A_2"]) == {
        "Figure A": "Figure_A", "Figure_A": "Figure_A_2", "figure a": "figure_a_3", "Figure_A_2": "Figure_A_2_2"}


# --------------------------------------------------------------------------- autosave / recovery
def test_autosave_and_recovery(tmp_path, dialogs):
    paths = AppPaths.under(tmp_path / "home")
    first = DesktopAPI(paths, dialogs, autosave=False)
    assert first.autosave_now() is False  # nothing unsaved
    with_figure(first)
    first.shutdown()  # a normal close keeps unsaved work as a recovery file
    second = DesktopAPI(paths, dialogs, autosave=False)
    assert ok(second, "app.bootstrap")["recovery"] is not None
    state = ok(second, "app.recover")
    assert [f["name"] for f in state["figures"]] == ["Figure 1"] and second.dirty is True
    ok(second, "app.discard_recovery")
    assert DesktopAPI(paths, dialogs, autosave=False)._recovery is None


# --------------------------------------------------------------------------- settings / AI boundaries
def test_preferences_are_validated(api):
    assert ok(api, "app.set_pref", key="theme", value="dark")["theme"] == "dark"
    assert err(api, "app.set_pref", {"key": "theme", "value": "neon"})["kind"] == "user"
    assert "Unknown preference" in err(api, "app.set_pref", {"key": "recent", "value": []})["message"]


def test_ai_settings_never_expose_keys(api):
    assert "Unknown AI setting" in err(api, "ai.configure", {"changes": {"api_key": "x"}})["message"]
    assert err(api, "ai.set_key", {"provider": "mock", "key": "x"})["kind"] == "user"
    if sys.platform != "win32":
        return
    key = "sk-test-0123456789abcdef"
    status = ok(api, "ai.set_key", provider="openai", key=key)
    assert status["keys"]["openai"] is True
    assert key not in json.dumps(status) and key not in json.dumps(ok(api, "app.bootstrap"))
    assert key.encode() not in api.paths.secrets_file.read_bytes()  # DPAPI-encrypted at rest
    assert api._redact(f"error with {key} inside") == "error with *** inside"
    ok(api, "ai.set_key", provider="openai", key="")
    assert ok(api, "ai.status")["keys"]["openai"] is False


def test_ai_is_off_by_default_and_describe_refuses(api):
    with_figure(api)
    assert ok(api, "ai.status")["settings"]["enabled"] is False
    assert "AI is turned off" in err(api, "ai.describe", {"text": "make it blue", "figure": "Figure 1"})["message"]


def test_outside_prompt_shares_no_values(api):
    table, _ = with_figure(api)
    out = ok(api, "ai.outside_prompt", instruction="cleaner look", figure="Figure 1")
    frame = api.project.tables[table].data
    numbers = [str(v) for v in frame.select_dtypes("number").to_numpy().ravel().tolist() if len(str(v)) >= 5]
    assert numbers and not any(n in out["prompt"] for n in numbers[:20])
    assert "No data values" in out["shares"]


def test_pasted_answers_are_validated_previews(api):
    with_figure(api)
    before = ok(api, "figure.get", name="Figure 1")["spec"]
    bad = ok(api, "ai.import_answer", text="this is not JSON at all", figure="Figure 1")
    assert bad["ok"] is False and bad["errors"]
    assert ok(api, "figure.get", name="Figure 1")["spec"] == before


def test_power_calculator_is_a_planning_tool(api):
    out = ok(api, "stats.power", design="unpaired", effect_size=0.8, power=0.8)
    assert "26 subjects per group" in out["interpretation"]  # noncentral t; G*Power gives 26 for d = 0.8
    anova = ok(api, "stats.power", design="anova", effect_size=0.25, power=0.8, k_groups=4)
    assert "45 subjects per group" in anova["interpretation"]  # G*Power: total 180 for f = 0.25, k = 4
    assert "leave the one to solve for empty" in err(api, "stats.power", {"design": "paired", "effect_size": 0.5})["message"]
    assert not api.project.results and api.dirty is False  # nothing stored
