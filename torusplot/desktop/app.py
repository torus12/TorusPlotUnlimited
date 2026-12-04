"""Start the TorusPlot Studio window.

``python -m torusplot.desktop`` (from source, after ``npm run build`` in ``desktop/ui``) or
the packaged ``TorusPlot.exe``. Optional argument: a ``.tplot`` file to open.

Start-up order keeps the first paint fast: the native window and the interface's splash
appear first, while the scientific stack (NumPy, SciPy, matplotlib) is imported on a
background thread. Bridge calls wait for it (with a timeout) before dispatching.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from . import APP_NAME
from .paths import AppPaths

log = logging.getLogger("torusplot.desktop")
READY_TIMEOUT_S = 180.0
SMOKE_TIMEOUT_S = 120.0
STARTUP_WATCHDOG_S = 45.0


def web_root() -> Path:
    """Folder holding the built interface (index.html)."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent.parent))
    frozen = base / "torusplot" / "desktop" / "web"
    if frozen.is_dir():
        return frozen
    return Path(__file__).resolve().parent / "web"


def setup_logging(paths: AppPaths) -> Path:
    paths.log_dir.mkdir(parents=True, exist_ok=True)
    logfile = paths.log_dir / "torusplot.log"
    handler = RotatingFileHandler(logfile, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    # pywebview logs through its own logger with a console handler; keep its messages in the file.
    logging.getLogger("pywebview").addHandler(handler)
    if getattr(sys, "frozen", False) or sys.stdout is None or sys.stderr is None:
        # A windowed EXE (or pythonw) has no console: send stray prints to the log instead of crashing.
        stream = open(paths.log_dir / "console.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = stream
        sys.stderr = stream
    return logfile


def start_crash_diagnostics(paths: AppPaths) -> Any:
    """Native crashes (e.g. inside the .NET or WebView2 layers) and a hung start-up leave the
    Python stack of every thread in logs/crash.log instead of disappearing silently."""
    import faulthandler

    crash = open(paths.log_dir / "crash.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    faulthandler.enable(file=crash, all_threads=True)
    faulthandler.dump_traceback_later(STARTUP_WATCHDOG_S, repeat=False, file=crash, exit=False)
    return crash


def _work_area_logical() -> tuple[int, int] | None:
    """Primary monitor work area (excluding the taskbar) in DPI-independent pixels."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        rect = wintypes.RECT()
        if not user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):  # SPI_GETWORKAREA
            return None
        w, h = rect.right - rect.left, rect.bottom - rect.top
        aware = 0
        try:
            aware = user32.GetAwarenessFromDpiAwarenessContext(user32.GetThreadDpiAwarenessContext())
        except (AttributeError, OSError):
            pass
        if aware:  # the process sees physical pixels: convert to logical ones
            scale = ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100 or 1.0
            w, h = int(w / scale), int(h / scale)
        return w, h
    except Exception:  # noqa: BLE001 - geometry is cosmetic
        return None


def initial_geometry() -> dict[str, Any]:
    """Window size that fits the screen: 1440 x 900 when there is room, otherwise maximised."""
    area = _work_area_logical()
    if area is None:
        return {"width": 1280, "height": 800, "min_size": (960, 600), "maximized": False}
    aw, ah = area
    width, height = min(1440, aw - 40), min(900, ah - 40)
    return {"width": max(width, 800), "height": max(height, 560), "min_size": (min(960, aw), min(600, ah)),
            "maximized": aw < 1280 or ah < 760}


class WebviewDialogs:
    """Native Windows file dialogs through pywebview (always opened by the backend)."""

    def __init__(self) -> None:
        self.window: Any = None

    def _dialog(self, kind: Any, **kwargs: Any) -> str | None:
        if self.window is None:
            return None
        kwargs = {k: v for k, v in kwargs.items() if v}
        result = self.window.create_file_dialog(kind, **kwargs)
        if not result:
            return None
        return result[0] if isinstance(result, list | tuple) else str(result)

    def open_file(self, title: str, filetypes: tuple[str, ...], directory: str | None) -> str | None:
        import webview

        return self._dialog(webview.FileDialog.OPEN, directory=_existing(directory), file_types=filetypes,
                            allow_multiple=False)

    def save_file(self, title: str, default_name: str, filetypes: tuple[str, ...],
                  directory: str | None) -> str | None:
        import webview

        return self._dialog(webview.FileDialog.SAVE, directory=_existing(directory), save_filename=default_name,
                            file_types=filetypes)

    def choose_folder(self, title: str, directory: str | None) -> str | None:
        import webview

        return self._dialog(webview.FileDialog.FOLDER, directory=_existing(directory))


def _existing(directory: str | None) -> str | None:
    if not directory:
        return None
    path = Path(directory)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return str(path) if path.is_dir() else None


class Bridge:
    """The only object exposed to JavaScript. Its single public method is ``call``.

    pywebview exposes public attributes of this object to the page, so everything else is
    private (underscore) on purpose.
    """

    def __init__(self, paths: AppPaths, dialogs: WebviewDialogs, open_file: str | None) -> None:
        self._paths = paths
        self._dialogs = dialogs
        self._open_file = open_file
        self._api: Any = None
        self._ready = threading.Event()
        self._booted = threading.Event()  # the interface has loaded and reached the engine
        self._failure: str | None = None
        threading.Thread(target=self._load, name="torusplot-engine", daemon=True).start()

    def _load(self) -> None:
        try:
            # Not setdefault: PyInstaller's matplotlib run-time hook points MPLCONFIGDIR at a throw-away
            # temp folder, which rebuilt the font cache (1-2 s) on every start. Keep it with the app data.
            os.environ["MPLCONFIGDIR"] = str(self._paths.local / "matplotlib")
            import matplotlib

            matplotlib.use("Agg")
            from .api import DesktopAPI

            self._api = DesktopAPI(self._paths, self._dialogs)
            if self._open_file:
                try:
                    self._api.open_path_from_os(self._open_file)
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not open %s: %s", self._open_file, exc)
        except Exception as exc:  # noqa: BLE001
            log.exception("engine failed to start")
            self._failure = f"The statistics engine could not start ({type(exc).__name__}: {exc})."
        finally:
            self._ready.set()

    def call(self, method: str, params: Any = None) -> dict[str, Any]:
        if not self._ready.wait(READY_TIMEOUT_S):
            return {"ok": False, "error": {"message": "The engine is still starting. Try again.", "kind": "internal"}}
        if self._failure or self._api is None:
            return {"ok": False, "error": {"message": self._failure or "Engine unavailable.", "kind": "internal"}}
        envelope = self._api.dispatch(method, params)
        if method == "app.bootstrap" and envelope.get("ok"):
            self._booted.set()
        return envelope

    def _shutdown(self) -> None:
        if self._api is not None:
            self._api.shutdown()

    def _is_dirty(self) -> bool:
        return bool(self._api is not None and self._api.dirty)


WEBVIEW2_URL = "https://developer.microsoft.com/microsoft-edge/webview2/"
DOTNET_462 = 394802  # .NET Framework 4.6.2 release number


def dotnet_release() -> int | None:
    """The .NET Framework 4.x release number (pywebview's WinForms host needs 4.6.2+)."""
    if os.name != "nt":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full") as k:
            return int(winreg.QueryValueEx(k, "Release")[0])
    except OSError:
        return None


def runtime_problem() -> str | None:
    """Why the interface cannot be shown on this PC, or None.

    Without WebView2 (or with .NET Framework older than 4.6.2) pywebview silently falls back to
    the retired Internet Explorer engine, which cannot run the interface; say so instead.
    """
    if os.name != "nt" or os.environ.get("TORUSPLOT_SKIP_RUNTIME_CHECK") == "1":
        return None
    from .selftest import webview2_version

    release = dotnet_release()
    if release is None or release < DOTNET_462:
        return ("TorusPlot Studio needs the Microsoft .NET Framework 4.6.2 or later, which is part of "
                "Windows 10 (1809+) and Windows 11. Install the latest Windows updates and try again.")
    if webview2_version() is None:
        return ("TorusPlot Studio displays its interface with the Microsoft Edge WebView2 Runtime, which was "
                "not found on this PC.\n\nWindows 11 includes it. On Windows 10, install the free "
                f"\"Evergreen\" WebView2 Runtime from Microsoft:\n{WEBVIEW2_URL}\n\nThen start TorusPlot Studio again.")
    return None


def show_error(title: str, text: str) -> None:
    """A native message box (the app has no console window)."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10 | 0x10000)  # MB_ICONERROR | MB_SETFOREGROUND
    else:
        print(f"{title}: {text}", file=sys.stderr)


def _log_uncaught() -> None:
    """Uncaught errors on any thread go to the log file (a windowed app has no console)."""

    def hook(exc_type: Any, exc: BaseException, tb: Any) -> None:
        log.critical("uncaught error", exc_info=(exc_type, exc, tb))

    sys.excepthook = hook
    threading.excepthook = lambda args: log.critical(
        "uncaught error in thread %s", getattr(args.thread, "name", "?"),
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback))  # type: ignore[arg-type]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in argv:
        from .selftest import run as self_test

        i = argv.index("--self-test")
        return self_test(argv[i + 1] if i + 1 < len(argv) else None)
    smoke = "--smoke-test" in argv
    smoke_report: str | None = None
    if smoke:
        # Opens the real window with a throwaway profile, waits until the interface has talked to the
        # engine, records start-up timings and closes again (run by tools/build_desktop.py).
        import tempfile

        i = argv.index("--smoke-test")
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        smoke_report = nxt if nxt and not nxt.startswith("--") else None
        # --smoke-profile DIR reuses one profile across runs, so later runs start "warm" (font cache,
        # WebView2 profile present) like a user's second start; the build runs it several times.
        j = argv.index("--smoke-profile") if "--smoke-profile" in argv else -1
        profile = argv[j + 1] if 0 <= j < len(argv) - 1 else tempfile.mkdtemp(prefix="torusplot-smoke-")
        paths = AppPaths.under(profile).ensure()
    else:
        paths = AppPaths.default().ensure()
    t_start = time.perf_counter()
    logfile = setup_logging(paths)
    _log_uncaught()
    log.info("starting %s (frozen=%s, portable=%s)", APP_NAME, getattr(sys, "frozen", False), paths.portable)
    crash_log = start_crash_diagnostics(paths)

    problem = runtime_problem()
    if problem:
        log.error("cannot start: %s", problem.replace("\n", " "))
        if not smoke:
            show_error(APP_NAME, problem)
        return 3

    import webview

    index = web_root() / "index.html"
    if not index.is_file():
        msg = f"The interface is missing ({index}). Build it with: cd desktop/ui && npm run build"
        log.error(msg)
        print(msg, file=sys.stderr)
        return 2

    open_file = next((a for a in argv if a.lower().endswith(".tplot") and Path(a).is_file()), None)
    debug = os.environ.get("TORUSPLOT_DEBUG") == "1"
    webview.settings["ALLOW_DOWNLOADS"] = False
    webview.settings["SHOW_DEFAULT_MENUS"] = debug
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True

    if os.name == "nt":
        # Start the .NET runtime (pythonnet) and load the WinForms/WebView2 assemblies on this thread
        # BEFORE the engine thread starts importing NumPy/Matplotlib. Doing both at once can deadlock
        # (.NET start-up calls back into Python while the other thread loads native extensions); on
        # warm starts that hung about 4 launches in 10 at "starting the window" (DECISIONS.md D-049).
        t_net = time.perf_counter()
        from webview.platforms import winforms  # noqa: F401

        log.info(".NET and WinForms ready in %.2f s", time.perf_counter() - t_net)
    dialogs = WebviewDialogs()
    bridge = Bridge(paths, dialogs, open_file)
    geometry = initial_geometry()
    log.info("window geometry %s", geometry)
    window = webview.create_window(
        APP_NAME, url=index.as_uri(), js_api=bridge, background_color="#101218", text_select=False, **geometry,
    )
    dialogs.window = window
    marks: dict[str, float] = {}

    def on_closing() -> bool:
        if not smoke and bridge._is_dirty():
            keep = window.create_confirmation_dialog(
                "Close TorusPlot Studio?",
                "This project has unsaved changes. They are kept as a recovery copy that TorusPlot offers the "
                "next time it starts, but are not saved to your project file. Close anyway?",
            )
            if not keep:
                return False
        bridge._shutdown()
        return True

    window.events.closing += on_closing

    def on_shown() -> None:
        marks["window_shown_s"] = round(time.perf_counter() - t_start, 2)
        log.info("window shown")

    def on_loaded() -> None:
        import faulthandler

        faulthandler.cancel_dump_traceback_later()  # start-up finished: no watchdog dump
        marks["page_loaded_s"] = round(time.perf_counter() - t_start, 2)
        log.info("window loaded")

    window.events.shown += on_shown
    window.events.loaded += on_loaded
    storage = paths.local / "webview"
    storage.mkdir(parents=True, exist_ok=True)
    icon = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])) / "desktop" / "assets" / "TorusPlot.ico"

    def smoke_driver() -> None:
        ok = bridge._booted.wait(SMOKE_TIMEOUT_S)
        marks["interface_connected_s"] = round(time.perf_counter() - t_start, 2)
        marks["passed"] = bool(ok and not bridge._failure)
        time.sleep(1.0)  # let the first render settle
        window.destroy()

    log.info("starting the window (WebView2)")
    try:
        webview.start(smoke_driver if smoke else None, gui="edgechromium", debug=debug, private_mode=False,
                      storage_path=str(storage), icon=str(icon) if icon.is_file() else None)
    except Exception as exc:  # noqa: BLE001 - report, then make sure the process really ends
        log.critical("the window could not be opened", exc_info=True)
        if smoke and smoke_report:
            Path(smoke_report).write_text(json.dumps({"passed": False, "error": repr(exc), **marks}), encoding="utf-8")
        else:
            show_error(APP_NAME, "TorusPlot Studio could not open its window.\n\n"
                       f"{type(exc).__name__}: {exc}\n\nDetails are in the log file:\n{logfile}")
        logging.shutdown()
        crash_log.flush()
        os._exit(4)  # the .NET runtime may hold the process open after a failed start
    log.info("closed; log at %s", logfile)
    crash_log.flush()
    if smoke:
        marks.setdefault("passed", False)
        report = {"app": APP_NAME, "frozen": bool(getattr(sys, "frozen", False)), **marks,
                  "log": str(logfile)}
        text = json.dumps(report, indent=1)
        if smoke_report:
            Path(smoke_report).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0 if report["passed"] else 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
