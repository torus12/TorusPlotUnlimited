# -*- mode: python ; coding: utf-8 -*-
# PyInstaller recipe for TorusPlot Studio (Windows x64, one-folder, windowed).
# Build with:  python tools/build_desktop.py   (it also builds the interface, the version
# resource, the installer and the portable zip, and runs the frozen self-test).

import os
from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
VERSION_FILE = os.environ.get("TORUSPLOT_VERSION_FILE")


def rel(*parts):
    return os.path.join(ROOT, *parts)


datas = [
    (rel("torusplot", "desktop", "web", "index.html"), "torusplot/desktop/web"),
    (rel("torusplot", "plot", "fonts"), "torusplot/plot/fonts"),
    (rel("torusplot", "plot", "styles"), "torusplot/plot/styles"),
    (rel("torusplot", "ai", "recorded"), "torusplot/ai/recorded"),
    (rel("desktop", "assets", "TorusPlot.ico"), "desktop/assets"),
]

# Analyses are registered by importing their modules (importlib), so collect the whole
# package. The MCP stdio server needs the optional MCP SDK and is not part of the desktop app.
hiddenimports = collect_submodules(
    "torusplot", filter=lambda name: not name.startswith(("torusplot.mcp_server.server", "torusplot.mcp_server.__main__", "torusplot.cli"))
) + [
    "openpyxl",                 # Excel import (imported lazily)
    "statannotations.Annotator",  # optional bracket engine (imported lazily)
    "skimage.color", "skimage.metrics", "skimage.measure",  # reference-style matching, CVD checks
    # Matplotlib picks the file writer by format at save time (importlib), so PyInstaller
    # cannot see them: SVG (previews + export), PDF, PS/EPS; Agg covers PNG and TIFF.
    "matplotlib.backends.backend_svg", "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_ps", "matplotlib.backends.backend_agg",
]

excludes = [
    # Streamlit web app and its stack: not part of the desktop app.
    "streamlit", "altair", "pyarrow", "pydeck", "tornado", "watchdog", "blinker", "gitpython", "git",
    # Development and validation tools.
    "pytest", "hypothesis", "IPython", "jedi", "lifelines", "pingouin", "mcp", "uvicorn", "starlette",
    # GUI toolkits pywebview does not use on Windows.
    "tkinter", "_tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy", "gi", "cefpython3",
    "webview.platforms.qt", "webview.platforms.gtk", "webview.platforms.cocoa", "webview.platforms.android",
    "webview.platforms.cef",
    # Pulled in only by optional code paths the app never uses; leaving them out keeps the
    # redistributed set small and license-reviewed (tools/bundle_licenses.py checks the result):
    # pywebview's SSL server mode (cryptography), seaborn's appdirs (tries pywin32, falls back
    # to ctypes), statsmodels.print_version (pygments), and packaging helpers (setuptools).
    # logging's NT event-log handler and numpy.testing's memory probe (win32evtlog, win32pdh) are
    # never used either; leaving them out keeps pywin32 out of the app entirely.
    "cryptography", "win32com", "pythoncom", "pywintypes", "win32api", "win32con",
    "win32evtlog", "win32evtlogutil", "win32pdh",
    "pygments", "setuptools", "pkg_resources", "_distutils_hack",
]

a = Analysis(
    [rel("desktop", "launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
# pywebview's Android bridge is not needed on Windows. Keep every runtimes/win-* folder: pywebview
# adds all three to PATH when it loads and fails if one is missing (found by the window smoke test).
_PRUNE = ("pywebview-android.jar",)


def _keep(entry):
    dest = entry[0].replace("\\", "/").lower()
    return not (dest.startswith("webview/lib/") and any(p in dest for p in _PRUNE))


a.datas = [d for d in a.datas if _keep(d)]
a.binaries = [b for b in a.binaries if _keep(b)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TorusPlot",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=rel("desktop", "assets", "TorusPlot.ico"),
    version=VERSION_FILE,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="TorusPlot",
)
