"""The desktop application's command surface.

The interface sends ``call(method, params)``. :meth:`DesktopAPI.dispatch` accepts only
the method names registered with :func:`rpc` below, checks that ``params`` is a JSON
object with identifier keys, and returns ``{"ok": true, "result": ...}`` or
``{"ok": false, "error": {"message": ..., "kind": "user" | "internal"}}``.

Design rules (see DECISIONS.md D-032 to D-040):

* **No file paths from the interface.** Files are read or written only at locations the
  user picked in a native dialog that the backend itself opened, or in the app's own
  folders. The interface refers to recent projects by index.
* **Statistics only from the engine.** Analyses run through ``TorusSession`` (the same
  validated layer the MCP server uses); figures reference results by ID only.
* **AI output is a proposal.** AI and pasted-chatbot answers are validated, sanitised
  and rendered as a preview; nothing changes until the user accepts it.
* **Undo/redo** covers figure and composition edits (the design layer). Data and
  statistics are append-only: results are never edited, and replacing a table marks the
  results computed on it as stale.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import threading
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import SecretStr, ValidationError

from .. import __version__
from ..data.project import Project, ProjectError
from ..mcp_server.session import _DOMAIN_ERRORS, SessionError, TorusSession, safe_stem
from ..plot.render import figure_warnings, render_figure
from ..spec import CompositionSpec, FigureSpec, plot_types_for
from ..spec.figure import PLOT_TYPES
from . import APP_NAME
from . import preflight as _preflight
from . import variants as _variants
from .paths import AppPaths
from .recipes import RECIPES
from .secrets import SecretStore, SecretStoreError
from .svg import figure_svg

log = logging.getLogger("torusplot.desktop")

TABLE_FILETYPES = ("Data files (*.csv;*.tsv;*.txt;*.xlsx;*.xls)", "All files (*.*)")
PROJECT_FILETYPES = ("TorusPlot project (*.tplot)",)
DEFAULT_PROJECT_NAME = "Untitled project"
IMAGE_FILETYPES = ("Images (*.png;*.jpg;*.jpeg;*.tif;*.tiff)",)
MAX_IMAGE_BYTES = 40 * 1024 * 1024
MAX_HISTORY = 100
MAX_RECENT = 10
AUTOSAVE_SECONDS = 20.0
_IDENT = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_METHOD = re.compile(r"^[a-z]+\.[a-z_]+$")
THEMES = ("system", "light", "dark")


class Dialogs(Protocol):
    def open_file(self, title: str, filetypes: tuple[str, ...], directory: str | None) -> str | None: ...
    def save_file(self, title: str, default_name: str, filetypes: tuple[str, ...],
                  directory: str | None) -> str | None: ...
    def choose_folder(self, title: str, directory: str | None) -> str | None: ...


class UserError(ValueError):
    """An anticipated problem with a message for the user."""


# --------------------------------------------------------------------------- registry
_RPC: dict[str, tuple[Callable[..., Any], bool]] = {}


def rpc(name: str, *, mutates: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    if not _METHOD.match(name):
        raise ValueError(f"bad rpc name {name}")

    def register(func: Callable[..., Any]) -> Callable[..., Any]:
        _RPC[name] = (func, mutates)
        return func

    return register


def rpc_methods() -> list[str]:
    return sorted(_RPC)


def unique_stems(names: list[str]) -> dict[str, str]:
    """A distinct file-name stem per name. Names that ``safe_stem`` maps to the same stem, or to
    stems that differ only in case (one file on Windows), get ``_2``, ``_3``... in order."""
    used: set[str] = set()
    out: dict[str, str] = {}
    for name in names:
        base = stem = safe_stem(name)
        n = 2
        while stem.lower() in used:
            stem = f"{base}_{n}"
            n += 1
        used.add(stem.lower())
        out[name] = stem
    return out


# --------------------------------------------------------------------------- session
class DesktopSession(TorusSession):
    """``TorusSession`` whose previews are in-memory, sanitised SVG (no files written)."""

    def __init__(self, output_dir: Path, project: Project | None = None) -> None:
        super().__init__(output_dir=output_dir, project=project)
        self._svgs: dict[str, dict[str, Any]] = {}
        self._counter = 0

    def next_prefix(self, base: str = "f") -> str:
        self._counter += 1
        return f"{base}{self._counter}"

    def _preview(self, name: str, fig: Any, warnings: list[str]) -> dict[str, Any]:
        out = figure_svg(fig, self.next_prefix())
        self.invalidate_figures([name])
        self._svgs[name] = out
        w, h = fig.get_size_inches()
        return {"svg": out["svg"], "size_pt": [round(w * 72, 2), round(h * 72, 2)]}

    def invalidate_figures(self, names: list[str]) -> None:
        """Drop the cached previews of these figures and of every composition that shows one of
        them as a panel, so the next preview renders the current specs and data."""
        targets = set(names)
        for name in targets:
            self._svgs.pop(name, None)
        for cname in list(self.project.compositions):
            try:
                panels = self._composition(cname).panels
            except Exception:  # noqa: BLE001 - an unreadable composition is simply re-rendered
                self._svgs.pop(cname, None)
                continue
            if any(p.figure in targets for p in panels):
                self._svgs.pop(cname, None)

    def load_table(self, name: str, **kwargs: Any) -> dict[str, Any]:
        """Replacing a table also invalidates the previews of the figures drawn from it."""
        out = super().load_table(name=name, **kwargs)
        if out.get("replaced"):
            self.invalidate_figures([f for f in self.project.figures if self._figure(f).data.table == name])
        return out

    def reset(self, project: Project) -> None:
        self.project = project
        self._previews.clear()
        self._svgs.clear()
        self._default_labels.clear()
        self._stale_results.clear()


# --------------------------------------------------------------------------- settings
class Settings:
    DEFAULTS: dict[str, Any] = {
        "theme": "system",
        "guided": True,
        "onboarded": False,
        "recent": [],
        "last_export_dir": None,
        "ai": {"enabled": False, "provider": "mock", "ollama_host": "http://localhost:11434",
               "ollama_text_model": "", "ollama_vision_model": "", "gemini_model": "",
               "anthropic_model": "", "openai_model": "", "openai_base_url": "https://api.openai.com/v1"},
    }

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = json.loads(json.dumps(self.DEFAULTS))
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for key, value in loaded.items():
                    if key in self.DEFAULTS:
                        if isinstance(self.DEFAULTS[key], dict) and isinstance(value, dict):
                            self.data[key].update({k: v for k, v in value.items() if k in self.DEFAULTS[key]})
                        else:
                            self.data[key] = value
        except (OSError, ValueError):
            pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            log.warning("settings not saved: %s", exc)

    def recent(self) -> list[dict[str, Any]]:
        out = []
        for item in self.data.get("recent", []):
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                out.append(item)
        return out[:MAX_RECENT]

    def touch_recent(self, path: Path, name: str) -> None:
        entry = {"path": str(path), "name": name, "opened": _now()}
        items = [r for r in self.recent() if os.path.normcase(r["path"]) != os.path.normcase(str(path))]
        self.data["recent"] = [entry, *items][:MAX_RECENT]
        self.save()


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- the API
class DesktopAPI:
    def __init__(self, paths: AppPaths, dialogs: Dialogs | None = None, *, autosave: bool = True) -> None:
        self.paths = paths.ensure()
        self.dialogs = dialogs
        self.settings = Settings(paths.settings_file)
        self.secrets = SecretStore(paths.secrets_file)
        self.session = DesktopSession(output_dir=paths.exports_dir, project=Project(DEFAULT_PROJECT_NAME))
        self.project_path: Path | None = None
        self.dirty = False
        self._lock = threading.RLock()
        self._undo: list[dict[str, Any]] = []
        self._redo: list[dict[str, Any]] = []
        self._pending: dict[str, dict[str, Any]] = {}  # AI / variant proposals awaiting accept
        self._exported_dirs: list[Path] = []
        self._autosave_stop = threading.Event()
        self._autosave_thread: threading.Thread | None = None
        self._recovery = self._find_recovery()
        if autosave:
            self.start_autosave()

    # ------------------------------------------------------------------ dispatch
    def dispatch(self, method: Any, params: Any = None) -> dict[str, Any]:
        if not isinstance(method, str) or not _METHOD.match(method) or method not in _RPC:
            return self._error(f"Unknown command '{method}'.", "user")
        if params is None:
            params = {}
        if not isinstance(params, dict) or not all(isinstance(k, str) and _IDENT.match(k) for k in params):
            return self._error("Invalid command parameters.", "user")
        func, mutates = _RPC[method]
        with self._lock:
            try:
                result = func(self, **params)
                if mutates:
                    self.dirty = True
                return {"ok": True, "result": result, "dirty": self.dirty, "history": self._history_state()}
            except TypeError as exc:
                if "argument" in str(exc) and func.__name__ in str(exc):
                    return self._error(f"Invalid parameters for '{method}': {exc}", "user")
                return self._internal(method, exc)
            except (UserError, SessionError, ProjectError, SecretStoreError, _variants.VariantError) as exc:
                return self._error(str(exc), "user")
            except ValidationError as exc:
                from ..mcp_server.session import validation_message

                return self._error(validation_message(exc), "user")
            except _DOMAIN_ERRORS as exc:
                return self._error(str(exc), "user")
            except Exception as exc:  # noqa: BLE001 - never let the interface see a traceback
                return self._internal(method, exc)

    def _error(self, message: str, kind: str) -> dict[str, Any]:
        return {"ok": False, "error": {"message": message, "kind": kind}}

    def _internal(self, method: str, exc: Exception) -> dict[str, Any]:
        ref = uuid.uuid4().hex[:8]
        text = "".join(traceback.format_exception(exc))
        log.error("internal error %s in %s\n%s", ref, method, self._redact(text))
        return self._error(f"Something went wrong ({type(exc).__name__}). Reference {ref} is in the log file.",
                           "internal")

    def _redact(self, text: str) -> str:
        secrets = list(self.secrets.load().values())
        for s in secrets:
            if s:
                text = text.replace(s, "***")
        return text

    # ------------------------------------------------------------------ helpers
    @property
    def project(self) -> Project:
        return self.session.project

    def _need_dialogs(self) -> Dialogs:
        if self.dialogs is None:
            raise UserError("File dialogs are not available in this mode.")
        return self.dialogs

    def _snapshot(self) -> dict[str, Any]:
        def dump(items: dict[str, Any]) -> dict[str, Any]:
            return {k: (v.model_dump(mode="json") if hasattr(v, "model_dump") else v) for k, v in items.items()}

        return {"figures": dump(self.project.figures), "compositions": dump(self.project.compositions)}

    def _push_history(self, label: str) -> None:
        snap = self._snapshot()
        snap["label"] = label
        self._undo.append(snap)
        del self._undo[:-MAX_HISTORY]
        self._redo.clear()

    def _restore(self, snap: dict[str, Any]) -> None:
        self.project.figures = {k: FigureSpec.model_validate(v) for k, v in snap["figures"].items()}
        self.project.compositions = {k: CompositionSpec.model_validate(v) for k, v in snap["compositions"].items()}
        self.session._svgs.clear()

    def _history_state(self) -> dict[str, Any]:
        return {
            "can_undo": bool(self._undo),
            "can_redo": bool(self._redo),
            "undo_label": self._undo[-1].get("label") if self._undo else None,
            "redo_label": self._redo[-1].get("label") if self._redo else None,
        }

    def _log(self, message: str) -> None:
        self.project.log.append(f"{_now()} {message}")

    def _render_kind(self, name: str) -> tuple[str, Any, Any, list[str]]:
        kind, spec = self.session._figure_or_composition(name)
        warnings: list[str] = []
        fig = self.session._render(kind, spec, warnings)
        return kind, spec, fig, warnings

    def _svg_for(self, name: str, *, force: bool = False) -> dict[str, Any]:
        if not force and name in self.session._svgs:
            return self.session._svgs[name]
        kind, _spec, fig, warnings = self._render_kind(name)
        out = figure_svg(fig, self.session.next_prefix())
        out["warnings"] = warnings + [w for w in figure_warnings(fig) if w not in warnings]
        self.session._svgs[name] = out
        return out

    def _result_brief(self, rid: str) -> dict[str, Any]:
        data = self.session.get_result(rid)
        return {
            "id": rid,
            "test_name": data.get("test_name"),
            "summary": data.get("summary"),
            "interpretation": data.get("interpretation"),
            "p_value": data.get("p_value"),
            "statistic": data.get("statistic"),
            "statistic_name": data.get("statistic_name"),
            "df": data.get("df"),
            "df2": data.get("df2"),
            "significant": data.get("significant"),
            "effect_sizes": data.get("effect_sizes", [])[:3],
            "comparisons": [
                {k: c.get(k) for k in ("id", "group_a", "group_b", "p_adjusted", "p_value", "significant",
                                       "estimate", "ci_low", "ci_high")}
                for c in data.get("comparisons", [])
            ],
            "assumptions": data.get("assumptions", []),
            "methods_text": data.get("methods_text"),
            "warnings": data.get("warnings", []),
            "stale": rid in self.session._stale_results,
        }

    # ================================================================== app
    @rpc("app.bootstrap")
    def app_bootstrap(self) -> dict[str, Any]:
        log.info("interface connected (bootstrap)")
        styles = self.session.list_styles()
        return {
            "app_name": APP_NAME,
            "version": __version__,
            "prefs": {k: self.settings.data[k] for k in ("theme", "guided", "onboarded")},
            "documents": str(self.paths.documents),
            "portable": self.paths.portable,
            "recent": [{"index": i, "name": r.get("name"), "path": r["path"], "opened": r.get("opened"),
                        "exists": Path(r["path"]).is_file()} for i, r in enumerate(self.settings.recent())],
            "recovery": self._recovery_info(),
            "styles": styles,
            "recipes": [{k: v for k, v in r.items() if k != "steps"} | {"steps": r["steps"]} for r in RECIPES],
            "ai": self._ai_public(),
            "methods": rpc_methods(),
        }

    @rpc("app.set_pref")
    def app_set_pref(self, key: str, value: Any) -> dict[str, Any]:
        if key == "theme":
            if value not in THEMES:
                raise UserError(f"theme must be one of {THEMES}.")
        elif key in ("guided", "onboarded"):
            value = bool(value)
        else:
            raise UserError(f"Unknown preference '{key}'.")
        self.settings.data[key] = value
        self.settings.save()
        return {k: self.settings.data[k] for k in ("theme", "guided", "onboarded")}

    @rpc("app.log")
    def app_log(self, level: str, message: str) -> bool:
        text = str(message)[:2000]
        (log.error if level == "error" else log.info)("ui: %s", self._redact(text))
        return True

    # ================================================================== project
    def _state(self) -> dict[str, Any]:
        state = self.session.list_state()
        state.pop("output_dir", None)
        state.pop("samples", None)
        state["path"] = str(self.project_path) if self.project_path else None
        state["dirty"] = self.dirty
        state["log"] = self.project.log[-200:]
        for t in state["tables"]:
            t["approximate"] = bool(getattr(self.project.tables.get(t["name"]), "approximate", False))
            t["kind_label"] = getattr(self.project.tables.get(t["name"]), "kind_label", t["kind"])
        for f in state["figures"]:
            f["label"] = PLOT_TYPES.get(f["plot_type"], {}).get("label", f["plot_type"])
        return state

    @rpc("project.state")
    def project_state(self) -> dict[str, Any]:
        return self._state()

    @rpc("project.new")
    def project_new(self, name: str = DEFAULT_PROJECT_NAME) -> dict[str, Any]:
        name = (name or DEFAULT_PROJECT_NAME).strip()[:120] or DEFAULT_PROJECT_NAME
        self.session.reset(Project(name))
        self.project_path = None
        self.dirty = False
        self._undo.clear()
        self._redo.clear()
        self._pending.clear()
        self._log(f"new project '{name}'")
        return self._state()

    @rpc("project.rename", mutates=True)
    def project_rename(self, name: str) -> dict[str, Any]:
        name = str(name).strip()[:120]
        if not name:
            raise UserError("The project needs a name.")
        self.project.name = name
        return self._state()

    def _open_path(self, path: Path) -> dict[str, Any]:
        if path.suffix.lower() != ".tplot" or not path.is_file():
            raise UserError(f"Not a TorusPlot project file: {path.name}")
        try:
            project = Project.load(path)
        except ProjectError:
            raise
        except Exception as exc:  # noqa: BLE001 - damaged archive
            raise UserError(f"'{path.name}' is not a readable TorusPlot project ({exc}).") from exc
        if project.name.strip() in ("", DEFAULT_PROJECT_NAME):
            project.name = path.stem[:120]  # show the file's name, not "Untitled project"
        self.session.reset(project)
        self.project_path = path.resolve()
        self.dirty = False
        self._undo.clear()
        self._redo.clear()
        self._pending.clear()
        self.settings.touch_recent(self.project_path, project.name)
        self._log(f"opened {path.name}")
        return self._state()

    @rpc("project.open")
    def project_open(self, recent_index: int | None = None) -> dict[str, Any] | None:
        if recent_index is not None:
            recent = self.settings.recent()
            if not isinstance(recent_index, int) or not 0 <= recent_index < len(recent):
                raise UserError("That recent project is no longer in the list.")
            return self._open_path(Path(recent[recent_index]["path"]))
        chosen = self._need_dialogs().open_file("Open project", PROJECT_FILETYPES, str(self.paths.projects_dir))
        if not chosen:
            return None
        return self._open_path(Path(chosen))

    def open_path_from_os(self, path: str) -> dict[str, Any]:
        """Used at start-up when Windows opens a .tplot file with the app (not callable from the UI)."""
        with self._lock:
            return self._open_path(Path(path))

    def _write_project(self, path: Path) -> dict[str, Any]:
        if path.suffix.lower() != ".tplot":
            path = path.with_suffix(".tplot")
        if self.project.name.strip() in ("", DEFAULT_PROJECT_NAME):
            self.project.name = path.stem[:120]  # first save names an untitled project after its file
        try:
            written = self.project.save(path)
        except OSError as exc:
            raise UserError(f"The project could not be saved to '{path}': {exc}") from exc
        self.project_path = written.resolve()
        self.dirty = False
        self.settings.touch_recent(self.project_path, self.project.name)
        self._clear_autosave()
        return {"path": str(self.project_path), "size_bytes": written.stat().st_size, "state": self._state()}

    @rpc("project.save")
    def project_save(self) -> dict[str, Any] | None:
        if self.project_path is None:
            return self.project_save_as()
        return self._write_project(self.project_path)

    @rpc("project.save_as")
    def project_save_as(self) -> dict[str, Any] | None:
        self.paths.projects_dir.mkdir(parents=True, exist_ok=True)
        default = safe_stem(self.project.name, "project") + ".tplot"
        chosen = self._need_dialogs().save_file("Save project", default, PROJECT_FILETYPES,
                                                str(self.paths.projects_dir))
        if not chosen:
            return None
        return self._write_project(Path(chosen))

    # ------------------------------------------------------------------ autosave / recovery
    @property
    def _autosave_file(self) -> Path:
        return self.paths.autosave_dir / "autosave.tplot"

    @property
    def _autosave_meta(self) -> Path:
        return self.paths.autosave_dir / "autosave.json"

    def autosave_now(self) -> bool:
        with self._lock:
            if not self.dirty:
                return False
            try:
                self.project.save(self._autosave_file)
                meta = {"saved_at": _now(), "name": self.project.name,
                        "path": str(self.project_path) if self.project_path else None}
                self._autosave_meta.write_text(json.dumps(meta), encoding="utf-8")
                return True
            except Exception as exc:  # noqa: BLE001 - autosave must never crash the app
                log.warning("autosave failed: %s", exc)
                return False

    def start_autosave(self) -> None:
        def loop() -> None:
            while not self._autosave_stop.wait(AUTOSAVE_SECONDS):
                self.autosave_now()

        self._autosave_thread = threading.Thread(target=loop, name="torusplot-autosave", daemon=True)
        self._autosave_thread.start()

    def shutdown(self) -> None:
        self._autosave_stop.set()
        self.autosave_now()  # unsaved work survives a normal close as a recovery file

    def _clear_autosave(self) -> None:
        for p in (self._autosave_file, self._autosave_meta):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def _find_recovery(self) -> dict[str, Any] | None:
        if not self._autosave_file.is_file():
            return None
        try:
            meta = json.loads(self._autosave_meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        return {"saved_at": meta.get("saved_at"), "name": meta.get("name") or "Recovered project",
                "path": meta.get("path")}

    def _recovery_info(self) -> dict[str, Any] | None:
        return self._recovery

    @rpc("app.recover")
    def app_recover(self) -> dict[str, Any]:
        if not self._recovery or not self._autosave_file.is_file():
            raise UserError("There is no unsaved work to recover.")
        project = Project.load(self._autosave_file)
        self.session.reset(project)
        original = self._recovery.get("path")
        self.project_path = Path(original) if original else None
        self.dirty = True
        self._recovery = None
        self._undo.clear()
        self._redo.clear()
        self._log("recovered unsaved work from autosave")
        return self._state()

    @rpc("app.discard_recovery")
    def app_discard_recovery(self) -> bool:
        self._recovery = None
        self._clear_autosave()
        return True

    # ================================================================== data
    @rpc("data.load_sample", mutates=True)
    def data_load_sample(self, sample: str, name: str | None = None) -> dict[str, Any]:
        from ..data.samples import SAMPLES

        if sample not in SAMPLES:
            raise UserError(f"Unknown sample '{sample}'.")
        label = name or SAMPLES[sample].get("title") or sample.replace("_", " ").capitalize()
        label = self.project.unique_table_name(str(label)) if name is None else label
        out = self.session.load_table(name=label, sample=sample)
        self._log(f"loaded synthetic sample '{sample}' as table '{label}'")
        return {"table": out, "state": self._state()}

    @rpc("data.paste", mutates=True)
    def data_paste(self, text: str, name: str, kind: str | None = None, replicates: int | None = None,
                   confirm_replace: bool = False) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise UserError("Paste some cells first.")
        if len(text) > 20_000_000:
            raise UserError("The pasted text is too large (20 MB limit); import the file instead.")
        if name in self.project.tables and not confirm_replace:
            raise UserError(f"A table named '{name}' already exists. Confirm to replace it (its results become stale).")
        detected = not kind
        kind = kind or self._detect_kind(text=text)
        out = self.session.load_table(name=name, kind=kind, text=text, replicates=replicates)
        if detected:
            out["detected_kind"] = kind
        self._log(f"pasted table '{name}' ({out.get('kind')}{', type detected automatically' if detected else ''})")
        return {"table": out, "state": self._state()}

    @rpc("data.import", mutates=True)
    def data_import(self, kind: str | None = None, name: str | None = None) -> dict[str, Any] | None:
        chosen = self._need_dialogs().open_file("Import data table", TABLE_FILETYPES, str(self.paths.documents))
        if not chosen:
            return None
        path = Path(chosen)
        tname = name or self.project.unique_table_name(path.stem[:60] or "Table")
        detected = not kind
        kind = kind or self._detect_kind(path=str(path))
        out = self.session.load_table(name=tname, kind=kind, path=str(path))
        if detected:
            out["detected_kind"] = kind
        self._log(f"imported '{path.name}' as table '{tname}'"
                  f"{f' (type detected automatically: {kind})' if detected else ''}")
        return {"table": out, "state": self._state()}

    def _detect_kind(self, *, text: str | None = None, path: str | None = None) -> str:
        """The interface's "Detect automatically": suggest a table type from the parsed data
        (``guess_table_kind``); the user can re-import with an explicit type."""
        from ..data import guess_table_kind, parse_pasted_text
        from ..data.io import read_frame

        try:
            frame = parse_pasted_text(text) if text is not None else read_frame(
                TorusSession._readable_table_file(path))
        except (SessionError, UserError):
            raise
        except Exception as exc:  # noqa: BLE001 - unreadable data: ask for an explicit type
            raise UserError(f"The table type could not be detected ({type(exc).__name__}: {exc}). "
                            "Choose a table type and try again.") from exc
        return guess_table_kind(frame)

    @rpc("data.table")
    def data_table(self, name: str, offset: int = 0, limit: int = 500) -> dict[str, Any]:
        table = self.session._table(name)
        offset = max(0, int(offset))
        limit = max(1, min(int(limit), 5000))
        frame = table.data.iloc[offset: offset + limit]
        rows = []
        for record in frame.itertuples(index=False, name=None):
            rows.append([None if _missing(v) else (v.item() if hasattr(v, "item") else v) for v in record])
        return {
            "name": table.name,
            "kind": table.kind,
            "kind_label": table.kind_label,
            "columns": [str(c) for c in table.data.columns],
            "rows": rows,
            "total_rows": int(table.data.shape[0]),
            "offset": offset,
            "approximate": bool(table.approximate),
            "notes": table.notes,
            "summary": self.session._table_summary(table),
        }

    @rpc("data.delete", mutates=True)
    def data_delete(self, name: str) -> dict[str, Any]:
        self.session._table(name)
        users = [f for f, spec in self.project.figures.items() if self.session._figure(f).data.table == name]
        if users:
            raise UserError(f"Table '{name}' is used by figure(s) {users}. Delete those figures first.")
        del self.project.tables[name]
        self._log(f"deleted table '{name}' (its results are kept in the audit trail)")
        return self._state()

    # ================================================================== statistics
    @rpc("stats.analyses")
    def stats_analyses(self, table: str) -> dict[str, Any]:
        return self.session.list_analyses(table)

    @rpc("stats.recommend")
    def stats_recommend(self, table: str, paired: bool | None = None, control: str | None = None,
                        groups: list[str] | None = None, goal: str | None = None) -> dict[str, Any]:
        return self.session.recommend_test(table, paired=paired, control=control or None, groups=groups or None,
                                           goal=goal or None)

    @rpc("stats.run", mutates=True)
    def stats_run(self, table: str, analysis: str, params: dict[str, Any] | None = None,
                  allow_approximate: bool = False) -> dict[str, Any]:
        out = self.session.run_analysis(table, analysis, params=params or {}, allow_approximate=allow_approximate)
        return {"result": out, "state": self._state()}

    @rpc("stats.result")
    def stats_result(self, result_id: str) -> dict[str, Any]:
        return self.session.get_result(result_id)

    @rpc("stats.power")
    def stats_power(self, design: str = "unpaired", effect_size: float | None = None, n: float | None = None,
                    power: float | None = None, alpha: float = 0.05, k_groups: int = 3) -> dict[str, Any]:
        """Planning calculator (no data): leave exactly one of effect_size / n / power empty.

        Same engine functions as the browser app; nothing is stored in the project."""
        from ..mcp_server.session import jsonable
        from ..stats.power import power_anova, power_ttest

        if design not in ("unpaired", "paired", "one-sample", "anova"):
            raise UserError("Choose a design: unpaired, paired, one-sample or anova.")
        values = {"effect_size": effect_size, "n": n, "power": power}
        if sum(v is None for v in values.values()) != 1:
            raise UserError("Fill in two of effect size, n per group and power; leave the one to solve for empty.")
        if design == "anova":
            res = power_anova(k_groups=int(k_groups), alpha=float(alpha), **values)
        else:
            res = power_ttest(design=design, alpha=float(alpha), **values)
        return {"interpretation": res.interpretation, "warnings": res.warnings, "methods_text": res.methods_text,
                "parameters": jsonable([p.model_dump(mode="json") for p in res.parameters]),
                "solved": jsonable({k: v for k, v in res.extra.items() if not isinstance(v, list | dict)}),
                "test_name": res.test_name}

    @rpc("stats.report")
    def stats_report(self, figure: str | None = None, result_ids: list[str] | None = None) -> dict[str, Any]:
        return self.session.get_stats_report(figure=figure, result_ids=result_ids)

    # ================================================================== figures
    @rpc("figure.plot_types")
    def figure_plot_types(self, table: str) -> list[dict[str, Any]]:
        tbl = self.session._table(table)
        return [{"key": k, "label": PLOT_TYPES[k]["label"], "description": PLOT_TYPES[k]["description"]}
                for k in plot_types_for(tbl.kind)]

    def _figure_detail(self, name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = self.session._figure(name)
        if payload and payload.get("svg"):
            svg = {"svg": payload["svg"], "warnings": payload.get("warnings", [])}
        else:
            svg = self._svg_for(name)
        size = payload.get("size_mm") if payload else None
        if size is None:
            w, h = spec.layout.width_mm, spec.layout.height_mm
            size = [w, h] if w and h else None
        return {
            "name": name,
            "kind": "figure",
            "spec": spec.model_dump(mode="json", exclude_none=True),
            "svg": svg["svg"],
            "warnings": svg.get("warnings", []),
            "size_mm": size,
            "label": PLOT_TYPES.get(spec.plot_type, {}).get("label", spec.plot_type),
            "results": [self._result_brief(rid) for rid in spec.stat_result_ids()
                        if rid in self.project.results],
            "brackets": (payload or {}).get("brackets", []),
        }

    @rpc("figure.create", mutates=True)
    def figure_create(self, name: str, table: str, plot_type: str, annotate_result_id: str | None = None,
                      fit_result_ids: list[str] | None = None, data_result_id: str | None = None,
                      style_preset: str | None = None, palette: str | None = None) -> dict[str, Any]:
        if name in self.project.figures:
            raise UserError(f"A figure named '{name}' already exists.")
        self._push_history(f"Create {name}")
        payload = self.session.make_figure(
            name=name, table=table, plot_type=plot_type, annotate_result_id=annotate_result_id or None,
            fit_result_ids=fit_result_ids or None, data_result_id=data_result_id or None,
            style_preset=style_preset or None, palette=palette or None,
        )
        return {"figure": self._figure_detail(name, payload), "state": self._state()}

    @rpc("figure.get")
    def figure_get(self, name: str) -> dict[str, Any]:
        return self._figure_detail(name)

    @rpc("figure.update", mutates=True)
    def figure_update(self, name: str, spec: dict[str, Any], label: str = "Edit figure") -> dict[str, Any]:
        """Replace a figure's spec with an edited one (validated exactly like a new figure)."""
        self.session._figure(name)
        if not isinstance(spec, dict):
            raise UserError("spec must be an object.")
        self._push_history(f"{label} ({name})")
        try:
            payload = self.session.make_figure(name=name, spec={**spec, "name": name})
        except Exception:
            self._undo.pop()
            raise
        return {"figure": self._figure_detail(name, payload)}

    @rpc("figure.restyle", mutates=True)
    def figure_restyle(self, name: str, changes: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(changes, dict):
            raise UserError("changes must be an object.")
        allowed = {"style_preset", "palette", "colors", "font_family", "font_size", "width_mm", "height_mm",
                   "title", "x_label", "y_label", "y_min", "y_max", "y_scale", "x_scale", "error_bars", "points",
                   "legend_position", "style_overrides"}
        bad = sorted(set(changes) - allowed)
        if bad:
            raise UserError(f"Unknown style option(s): {bad}")
        self._push_history(f"Restyle {name}")
        try:
            payload = self.session.restyle_figure(name=name, **changes)
        except Exception:
            self._undo.pop()
            raise
        return {"figure": self._figure_detail(name, payload)}

    @rpc("figure.delete", mutates=True)
    def figure_delete(self, name: str) -> dict[str, Any]:
        self.session._figure(name)
        used = [c for c in self.project.compositions
                if any(p.figure == name for p in self.session._composition(c).panels)]
        if used:
            raise UserError(f"Figure '{name}' is a panel of composition(s) {used}. Remove it there first.")
        self._push_history(f"Delete {name}")
        del self.project.figures[name]
        self.session._svgs.pop(name, None)
        self._log(f"deleted figure '{name}'")
        return self._state()

    @rpc("figure.duplicate", mutates=True)
    def figure_duplicate(self, name: str, new_name: str | None = None) -> dict[str, Any]:
        spec = self.session._figure(name)
        target = new_name or _unique(f"{name} copy", set(self.project.figures) | set(self.project.compositions))
        if target in self.project.figures or target in self.project.compositions:
            raise UserError(f"'{target}' already exists.")
        self._push_history(f"Duplicate {name}")
        payload = self.session.make_figure(name=target, spec={**spec.model_dump(mode="json"), "name": target})
        return {"figure": self._figure_detail(target, payload), "state": self._state()}

    @rpc("figure.rename", mutates=True)
    def figure_rename(self, name: str, new_name: str) -> dict[str, Any]:
        spec = self.session._figure(name)
        new_name = str(new_name).strip()
        if not new_name or new_name in self.project.figures or new_name in self.project.compositions:
            raise UserError("Choose a new, unused name.")
        self._push_history(f"Rename {name}")
        self.session.make_figure(name=new_name, spec={**spec.model_dump(mode="json"), "name": new_name})
        del self.project.figures[name]
        for cname in list(self.project.compositions):
            c = self.session._composition(cname)
            if any(p.figure == name for p in c.panels):
                data = c.model_dump(mode="json")
                for p in data["panels"]:
                    if p["figure"] == name:
                        p["figure"] = new_name
                self.project.compositions[cname] = CompositionSpec.model_validate(data)
        self.session._svgs.clear()
        return self._state()

    # ---------------------------------------------------------------- variants
    @rpc("figure.variants")
    def figure_variants(self, name: str, count: int = 4) -> dict[str, Any]:
        source = self.session._figure(name)
        fig = render_figure(source, self.project)
        w, h = fig.get_size_inches()
        size = (w * 25.4, h * 25.4)
        items = []
        token = uuid.uuid4().hex[:10]
        for i, recipe in enumerate(_variants.recipes(int(count))):
            spec = _variants.make_variant(source, recipe, size, name)
            vfig = render_figure(spec, self.project)
            svg = figure_svg(vfig, self.session.next_prefix("v"))
            items.append({"index": i, "title": recipe["title"],
                          "description": f"{recipe['preset']} · {recipe['palette']} palette",
                          "spec": spec.model_dump(mode="json", exclude_none=True), "svg": svg["svg"]})
        self._pending[token] = {"kind": "variants", "figure": name,
                                "specs": [it["spec"] for it in items]}
        return {"token": token, "figure": name, "variants": items,
                "unchanged": ["data", "plot type", "error bars", "axis scales and limits", "statistics annotations"]}

    @rpc("figure.accept_proposal", mutates=True)
    def figure_accept_proposal(self, token: str, index: int = 0, as_new: str | None = None) -> dict[str, Any]:
        pending = self._pending.get(token)
        if not pending:
            raise UserError("This proposal has expired; generate it again.")
        specs = pending["specs"]
        if not isinstance(index, int) or not 0 <= index < len(specs):
            raise UserError("Unknown proposal option.")
        spec = dict(specs[index])
        target = as_new or pending.get("figure") or spec.get("name")
        if not target:
            raise UserError("Give the figure a name.")
        if as_new and (as_new in self.project.figures or as_new in self.project.compositions):
            raise UserError(f"'{as_new}' already exists.")
        if pending.get("figure") and not as_new:
            source = self.session._figure(pending["figure"])
            if pending["kind"] == "variants":
                _variants.assert_same_science(source, FigureSpec.model_validate({**spec, "name": source.name}))
        self._push_history(f"Apply {pending['kind']} to {target}")
        payload = self.session.make_figure(name=target, spec={**spec, "name": target})
        self._log(f"accepted {pending['kind']} proposal for figure '{target}'")
        return {"figure": self._figure_detail(target, payload), "state": self._state()}

    # ---------------------------------------------------------------- preflight
    @rpc("figure.preflight")
    def figure_preflight(self, name: str) -> dict[str, Any]:
        kind, spec, fig, warnings = self._render_kind(name)
        panels = [spec] if kind == "figure" else [self.session._figure(p.figure) for p in spec.panels]
        checks = _preflight.preflight(kind, spec, fig, panels, tables=self.project.tables,
                                      stale_results=self.session._stale_results, render_warnings=warnings)
        return {"name": name, "kind": kind, "checks": checks, "summary": _preflight.summary(checks)}

    # ================================================================== compositions
    def _composition_detail(self, name: str) -> dict[str, Any]:
        comp = self.session._composition(name)
        svg = self._svg_for(name)
        return {"name": name, "kind": "composition", "spec": comp.model_dump(mode="json", exclude_none=True),
                "svg": svg["svg"], "warnings": svg.get("warnings", []),
                "size_mm": [comp.width_mm, comp.height_mm]}

    @rpc("compose.create", mutates=True)
    def compose_create(self, name: str, figures: list[str], rows: int | None = None, cols: int | None = None,
                       width_mm: float = 183.0, height_mm: float | None = None, panel_labels: str = "A",
                       shared_legend: bool = False, style_preset: str | None = None) -> dict[str, Any]:
        if name in self.project.compositions or name in self.project.figures:
            raise UserError(f"'{name}' already exists.")
        self._push_history(f"Create {name}")
        self.session.compose_panels(name=name, figures=figures, rows=rows, cols=cols, width_mm=width_mm,
                                    height_mm=height_mm, panel_labels=panel_labels, shared_legend=shared_legend,
                                    style_preset=style_preset or None)
        self.session._svgs.pop(name, None)
        return {"composition": self._composition_detail(name), "state": self._state()}

    @rpc("compose.get")
    def compose_get(self, name: str) -> dict[str, Any]:
        return self._composition_detail(name)

    @rpc("compose.update", mutates=True)
    def compose_update(self, name: str, spec: dict[str, Any]) -> dict[str, Any]:
        self.session._composition(name)
        comp = CompositionSpec.model_validate({**spec, "name": name})
        missing = [p.figure for p in comp.panels if p.figure not in self.project.figures]
        if missing:
            raise UserError(f"Unknown figure(s) {missing}.")
        self._push_history(f"Edit {name}")
        previous = self.project.compositions[name]
        self.project.compositions[name] = comp
        try:
            self.session._svgs.pop(name, None)
            detail = self._composition_detail(name)
        except Exception:
            self.project.compositions[name] = previous
            self._undo.pop()
            raise
        return {"composition": detail}

    @rpc("compose.delete", mutates=True)
    def compose_delete(self, name: str) -> dict[str, Any]:
        self.session._composition(name)
        self._push_history(f"Delete {name}")
        del self.project.compositions[name]
        self.session._svgs.pop(name, None)
        return self._state()

    @rpc("style.apply_all", mutates=True)
    def style_apply_all(self, style_preset: str | None = None, palette: str | None = None,
                        font_family: str | None = None, figures: list[str] | None = None) -> dict[str, Any]:
        """Manuscript-wide style: apply one preset/palette/font to many figures (results untouched)."""
        names = figures or list(self.project.figures)
        changes = {k: v for k, v in (("style_preset", style_preset), ("palette", palette),
                                     ("font_family", font_family)) if v}
        if not changes:
            raise UserError("Choose a preset, palette or font to apply.")
        self._push_history(f"Apply manuscript style to {len(names)} figure(s)")
        for fname in names:
            self.session.restyle_figure(name=fname, **changes)
        self.session._svgs.clear()
        self._log(f"applied manuscript style {changes} to {names}")
        return self._state()

    # ================================================================== history
    @rpc("history.undo", mutates=True)
    def history_undo(self) -> dict[str, Any]:
        if not self._undo:
            raise UserError("Nothing to undo.")
        snap = self._undo.pop()
        current = self._snapshot()
        current["label"] = snap.get("label")
        self._redo.append(current)
        self._restore(snap)
        return {"label": snap.get("label"), "state": self._state()}

    @rpc("history.redo", mutates=True)
    def history_redo(self) -> dict[str, Any]:
        if not self._redo:
            raise UserError("Nothing to redo.")
        snap = self._redo.pop()
        current = self._snapshot()
        current["label"] = snap.get("label")
        self._undo.append(current)
        self._restore(snap)
        return {"label": snap.get("label"), "state": self._state()}

    # ================================================================== export
    def _choose_export_dir(self) -> Path | None:
        start = self.settings.data.get("last_export_dir") or str(self.paths.exports_dir)
        self.paths.exports_dir.mkdir(parents=True, exist_ok=True)
        chosen = self._need_dialogs().choose_folder("Choose an export folder", start)
        if not chosen:
            return None
        folder = Path(chosen).resolve()
        if not folder.is_dir():
            raise UserError(f"Not a folder: {folder}")
        self.settings.data["last_export_dir"] = str(folder)
        self.settings.save()
        return folder

    @rpc("export.figure")
    def export_figure(self, name: str, formats: list[str] | None = None, dpi: int = 300,
                      transparent: bool = False, with_stats_report: bool = True) -> dict[str, Any] | None:
        folder = self._choose_export_dir()
        if folder is None:
            return None
        self.session.output_dir = folder
        out = self.session.export_figure(name=name, formats=formats or ["svg", "pdf", "tiff"], dpi=int(dpi),
                                         transparent=bool(transparent), with_stats_report=bool(with_stats_report))
        self._exported_dirs.append(folder)
        self._log(f"exported '{name}' to {folder}")
        out["folder"] = str(folder)
        return out

    @rpc("export.package")
    def export_package(self, dpi: int = 600) -> dict[str, Any] | None:
        """Manuscript package: every figure and composition (SVG/PDF/TIFF), statistics report,
        methods, provenance log and the reusable specs, in one dated folder."""
        if not self.project.figures:
            raise UserError("Create at least one figure first.")
        parent = self._choose_export_dir()
        if parent is None:
            return None
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M")
        folder = parent / f"{safe_stem(self.project.name, 'manuscript')}_package_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        self.session.output_dir = folder
        files: list[dict[str, Any]] = []
        warnings: list[str] = []
        stems = unique_stems([*self.project.figures, *self.project.compositions])
        for name, stem in stems.items():
            out = self.session.export_figure(name=name, formats=["svg", "pdf", "tiff"], dpi=int(dpi),
                                             with_stats_report=False, filename=f"figures/{stem}")
            files += out["files"]
            warnings += [f"{name}: {w}" for w in out.get("warnings", [])]
        report = self.session.get_stats_report()
        (folder / "statistics_report.md").write_text(report["report"] or "No statistics.", encoding="utf-8")
        (folder / "methods.md").write_text(
            "# Methods (statistics)\n\n" + (report["methods_paragraph"] or "No analyses were run.") +
            "\n\n" + report["significance_legend"] + "\n", encoding="utf-8")
        specs = {"figures": {k: self.session._figure(k).model_dump(mode="json") for k in self.project.figures},
                 "compositions": {k: self.session._composition(k).model_dump(mode="json")
                                  for k in self.project.compositions}}
        (folder / "figure_specs.json").write_text(json.dumps(specs, indent=1), encoding="utf-8")
        provenance = {
            "app": f"{APP_NAME} {__version__}", "exported": _now(), "project": self.project.name,
            "project_file": str(self.project_path) if self.project_path else None,
            "tables": [{"name": t.name, "kind": t.kind, "rows": int(t.data.shape[0]),
                        "approximate": bool(t.approximate)} for t in self.project.tables.values()],
            "results": [{"id": rid, "test": self.session._result_obj(r).test_name,
                         "table": self.session._result_obj(r).table,
                         "stale": rid in self.session._stale_results} for rid, r in self.project.results.items()],
            "audit_log": self.project.log,
        }
        (folder / "provenance.json").write_text(json.dumps(provenance, indent=1), encoding="utf-8")
        self._exported_dirs.append(folder)
        self._log(f"exported manuscript package to {folder}")
        return {"folder": str(folder), "files": files, "warnings": warnings,
                "extras": ["statistics_report.md", "methods.md", "figure_specs.json", "provenance.json"]}

    @rpc("export.reveal")
    def export_reveal(self) -> bool:
        if not self._exported_dirs:
            raise UserError("Nothing has been exported in this session yet.")
        folder = self._exported_dirs[-1]
        if os.name == "nt":
            os.startfile(str(folder))  # noqa: S606 - a folder this session wrote, opened in Explorer
        return True

    # ================================================================== AI
    def _ai_settings(self) -> Any:
        from ..ai.settings import AISettings

        cfg = dict(self.settings.data["ai"])
        keys = self.secrets.load()
        values: dict[str, Any] = {k: v for k, v in cfg.items() if v not in ("", None)}
        for provider in ("gemini", "anthropic", "openai"):
            key = keys.get(provider) or os.environ.get(f"{provider.upper()}_API_KEY")
            if key:
                values[f"{provider}_api_key"] = SecretStr(key)
        return AISettings(**values)

    def _ai_public(self) -> dict[str, Any]:
        from ..ai.settings import PROVIDERS

        settings = self._ai_settings()
        public = settings.public_dict()
        return {"settings": public, "providers": list(PROVIDERS), "key_store": self.secrets.available,
                "keys": {p: settings.has_key(p) for p in ("gemini", "anthropic", "openai")}}

    def _provider(self) -> Any:
        from ..ai.providers.base import active_provider

        return active_provider(self._ai_settings())

    @rpc("ai.status")
    def ai_status(self) -> dict[str, Any]:
        return self._ai_public()

    @rpc("ai.configure")
    def ai_configure(self, changes: dict[str, Any]) -> dict[str, Any]:
        from ..ai.settings import AISettings

        if not isinstance(changes, dict):
            raise UserError("changes must be an object.")
        cfg = dict(self.settings.data["ai"])
        for key, value in changes.items():
            if key not in cfg:
                raise UserError(f"Unknown AI setting '{key}'.")
            cfg[key] = bool(value) if key == "enabled" else str(value or "")
        AISettings(**{k: v for k, v in cfg.items() if v not in ("", None)})  # validate
        self.settings.data["ai"] = cfg
        self.settings.save()
        return self._ai_public()

    @rpc("ai.set_key")
    def ai_set_key(self, provider: str, key: str | None) -> dict[str, Any]:
        if provider not in ("gemini", "anthropic", "openai"):
            raise UserError("Keys are only needed for gemini, anthropic and openai.")
        self.secrets.set(provider, (key or "").strip() or None)
        return self._ai_public()

    @rpc("ai.outside_prompt")
    def ai_outside_prompt(self, instruction: str = "", figure: str | None = None) -> dict[str, Any]:
        """The copy-paste prompt for any chatbot: table names and shapes only, never values."""
        from ..ai.outside import outside_prompt_template

        text = outside_prompt_template(self.project.tables)
        if figure:
            spec = self.session._figure(figure).model_dump(mode="json", exclude_none=True)
            text += ("\n\n## My current figure\n\nEdit this figure spec (keep `data` and every `stat_result_id` "
                     "unchanged):\n\n```json\n" + json.dumps(spec, indent=1) + "\n```\n")
        if instruction.strip():
            text += f"\n\n## What I want\n\n{instruction.strip()}\n"
        return {"prompt": text, "shares": "Table names, column/group names and sizes; the figure spec if you chose "
                "a figure. No data values and no statistics results."}

    def _proposal_from_outcome(self, outcome: Any, figure: str | None, source: str) -> dict[str, Any]:
        if outcome.spec is None:
            return {"ok": False, "errors": outcome.errors, "warnings": outcome.warnings}
        spec = outcome.spec
        if figure:
            base = self.session._figure(figure)
            data = spec.model_dump(mode="json")
            # Edits of an existing figure may not rebind data or invent statistics links.
            data["data"] = base.data.model_dump(mode="json")
            spec = FigureSpec.model_validate({**data, "name": figure})
            unknown = [rid for rid in spec.stat_result_ids() if rid not in self.project.results]
            if unknown:
                return {"ok": False, "errors": [f"The answer referenced unknown result IDs {unknown}."],
                        "warnings": outcome.warnings}
        self.session._check_spec_text(spec)
        self.session._check_spec_references(spec)
        fig = render_figure(spec, self.project)
        svg = figure_svg(fig, self.session.next_prefix("p"))
        token = uuid.uuid4().hex[:10]
        self._pending[token] = {"kind": source, "figure": figure, "specs": [spec.model_dump(mode="json")]}
        return {"ok": True, "token": token, "svg": svg["svg"], "warnings": outcome.warnings,
                "spec": spec.model_dump(mode="json", exclude_none=True), "attempts": outcome.attempts}

    @rpc("ai.import_answer")
    def ai_import_answer(self, text: str, figure: str | None = None, table: str | None = None) -> dict[str, Any]:
        """Validate an answer pasted from an outside chatbot (JSON); returns a preview, applies nothing."""
        from ..ai.outside import import_outside_instructions

        current = table or (self.session._figure(figure).data.table if figure else None)
        outcome = import_outside_instructions(text, self.project.tables, self.project.results,
                                              current_table=current, provider=self._provider())
        return self._proposal_from_outcome(outcome, figure, "pasted answer")

    @rpc("ai.describe")
    def ai_describe(self, text: str, figure: str | None = None, table: str | None = None) -> dict[str, Any]:
        """Natural-language figure request through the configured provider (opt-in)."""
        from ..ai.describe import describe_to_spec
        from ..ai.providers.base import ProviderError

        provider = self._provider()
        if provider is None:
            raise UserError("AI is turned off. Turn on a provider in Settings, or use 'Copy prompt' to ask any "
                            "chatbot and paste its answer.")
        base = self.session._figure(figure) if figure else None
        current = table or (base.data.table if base else next(iter(self.project.tables), None))
        if not current:
            raise UserError("Load a data table first.")
        try:
            outcome = describe_to_spec(text, self.project.tables, self.project.results, current_table=current,
                                       provider=provider, base_spec=base)
        except ProviderError as exc:
            raise UserError(f"The AI provider could not answer: {self._redact(str(exc))}") from exc
        self._log(f"AI request ({self.settings.data['ai'].get('provider')}): {text[:200]!r}")
        return self._proposal_from_outcome(outcome, figure, "AI proposal")

    @rpc("ai.match_reference")
    def ai_match_reference(self, figure: str) -> dict[str, Any] | None:
        """Match the STYLE of a reference image (palette, spines, grid, proportions) - never its data."""
        from ..ai.match import extract_style, style_to_spec

        base = self.session._figure(figure)
        chosen = self._need_dialogs().open_file("Choose a reference figure image", IMAGE_FILETYPES,
                                                str(self.paths.documents))
        if not chosen:
            return None
        path = Path(chosen)
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise UserError("The image is larger than 40 MB.")
        image = path.read_bytes()
        provider = self._provider()
        vision = provider if provider is not None and getattr(provider, "supports_vision", False) else None
        extraction = extract_style(image, provider=vision)
        spec = style_to_spec(extraction, base.data.table, self.project.tables, base_spec=base)
        spec = FigureSpec.model_validate({**spec.model_dump(mode="json"), "name": figure})
        _variants.assert_same_science(base, spec)
        fig = render_figure(spec, self.project)
        svg = figure_svg(fig, self.session.next_prefix("m"))
        token = uuid.uuid4().hex[:10]
        self._pending[token] = {"kind": "reference style", "figure": figure, "specs": [spec.model_dump(mode="json")]}
        import base64

        from ..ai.match import to_png_bytes

        thumb = base64.b64encode(to_png_bytes(image)).decode("ascii") if len(image) < 8_000_000 else None
        return {"token": token, "svg": svg["svg"], "extraction": extraction.model_dump(mode="json"),
                "reference_png": thumb, "spec": spec.model_dump(mode="json", exclude_none=True)}


def _missing(value: Any) -> bool:
    try:
        return value is None or (isinstance(value, float) and value != value)
    except Exception:  # noqa: BLE001
        return False


def _unique(base: str, taken: set[str]) -> str:
    name, i = base, 2
    while name in taken:
        name = f"{base} {i}"
        i += 1
    return name
