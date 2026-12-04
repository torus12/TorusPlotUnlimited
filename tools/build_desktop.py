#!/usr/bin/env python
"""Build the Windows desktop deliverables of TorusPlot Studio.

    python tools/build_desktop.py                # everything
    python tools/build_desktop.py --skip-ui      # reuse torusplot/desktop/web/index.html
    python tools/build_desktop.py --no-installer # one-folder build + portable zip only

Steps (each one fails loudly):

1. Interface: ``npm ci`` (first time) and ``npm run build`` in desktop/ui -> one
   self-contained ``torusplot/desktop/web/index.html``.
2. Windows version resource for TorusPlot.exe.
3. PyInstaller one-folder, windowed build (desktop/TorusPlot.spec) -> dist/desktop/TorusPlot/.
4. Licence files copied next to the EXE, and the bundle audit (tools/bundle_licenses.py): every
   distribution inside the app must have passed the license gate; their license texts are
   copied to TorusPlot/licenses/.
5. The frozen EXE runs its own headless self-test (``--self-test``) and opens its real window once
   (``--smoke-test``: WebView2 page loaded and connected to the engine); the build stops if either fails.
6. Portable zip (with ``portable.txt``: settings and autosave stay inside the folder).
7. Inno Setup installer (if ISCC.exe is found).
8. SHA-256 checksums of the deliverables -> dist/desktop/SHA256SUMS.txt.

Nothing is signed: Authenticode signing needs a code-signing certificate (see
docs/desktop/RELEASE.md). Run on Windows x64 with the project's .venv active.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "desktop" / "ui"
DIST = ROOT / "dist" / "desktop"
BUILD = ROOT / "build" / "desktop"
APP_DIR = DIST / "TorusPlot"
PUBLISHER = "Torus Washington LLC"

PORTABLE_NOTE = """TorusPlot Studio - portable mode

This file switches TorusPlot Studio to portable mode: settings, autosave files, logs and
new projects are kept in the "data" folder next to TorusPlot.exe instead of in your
Windows profile. Delete this file to use the normal per-user locations.

Requirements: Windows 10 (1809 or later) or Windows 11, 64-bit, with the Microsoft Edge
WebView2 runtime (included in Windows 11). No Python or other software is needed.

API keys saved in Settings are encrypted for the current Windows account (DPAPI) and
cannot be read on another PC or by another user; enter them again there.

This build is not code-signed; Windows SmartScreen may ask you to confirm the first start.
"""


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def run(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    log(" ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True, shell=False)


def version() -> str:
    sys.path.insert(0, str(ROOT))
    from torusplot import __version__

    return __version__


def build_ui() -> None:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        raise SystemExit("npm was not found; install Node.js LTS or pass --skip-ui.")
    if not (UI / "node_modules").is_dir():
        run([npm, "ci"], cwd=UI)
    run([npm, "run", "build"], cwd=UI)


def version_file(ver: str) -> Path:
    parts = [int(p) for p in ver.split(".")[:3]] + [0]
    while len(parts) < 4:
        parts.insert(-1, 0)
    t = tuple(parts[:4])
    text = f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={t}, prodvers={t}, mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', '{PUBLISHER}'),
      StringStruct('FileDescription', 'TorusPlot Studio'),
      StringStruct('FileVersion', '{ver}'),
      StringStruct('InternalName', 'TorusPlot'),
      StringStruct('LegalCopyright', 'Copyright (c) 2026 {PUBLISHER}'),
      StringStruct('OriginalFilename', 'TorusPlot.exe'),
      StringStruct('ProductName', 'TorusPlot Studio'),
      StringStruct('ProductVersion', '{ver}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / "version_info.txt"
    path.write_text(text, encoding="utf-8")
    return path


def pyinstaller(vfile: Path) -> None:
    env = dict(os.environ, TORUSPLOT_VERSION_FILE=str(vfile))
    run([sys.executable, "-m", "PyInstaller", str(ROOT / "desktop" / "TorusPlot.spec"), "--noconfirm", "--clean",
         "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller")], env=env)
    shutil.copy2(ROOT / "LICENSE", APP_DIR / "LICENSE.txt")
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", APP_DIR / "THIRD_PARTY_NOTICES.md")


def bundle_audit() -> dict:
    """Every distribution inside the frozen app must have passed the license gate; ship their texts."""
    sys.path.insert(0, str(ROOT / "tools"))
    from bundle_licenses import run as audit

    report = audit(APP_DIR, BUILD / "pyinstaller" / "TorusPlot" / "Analysis-00.toc")
    log(f"bundle audit: {len(report['distributions'])} distributions, licenses copied to {APP_DIR / 'licenses'}")
    if report["problems"]:
        for p in report["problems"]:
            log(f"  PROBLEM {p}")
        raise SystemExit("Bundle license audit FAILED; see dist/desktop/TorusPlot/licenses/bundle-inventory.json")
    return report


def self_test() -> dict:
    exe = APP_DIR / "TorusPlot.exe"
    report = BUILD / "selftest.json"
    report.unlink(missing_ok=True)
    t0 = time.perf_counter()
    # Windowed EXE: start it and wait; it exits by itself after the test.
    proc = subprocess.run([str(exe), "--self-test", str(report)], timeout=600)
    wall = time.perf_counter() - t0
    if not report.is_file():
        raise SystemExit(f"Self-test wrote no report (exit code {proc.returncode}).")
    data = json.loads(report.read_text(encoding="utf-8"))
    data["wall_seconds"] = round(wall, 2)
    for s in data["steps"]:
        log(f"  {'PASS' if s['ok'] else 'FAIL'} {s['step']} ({s.get('seconds', 0)} s) {s.get('detail') or s.get('error') or ''}")
    for line in data.get("logged_errors") or []:
        log(f"  logged: {line}")
    if proc.returncode != 0 or not data["passed"]:
        raise SystemExit("Frozen self-test FAILED; see " + str(report))
    log(f"self-test passed in {wall:.1f} s (wall clock, includes start-up)")
    report.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def smoke_test(runs: int = 8) -> dict:
    """Open the real WebView2 window several times and wait each time for the interface to reach the engine.

    The first run starts cold (new profile); the others reuse that profile, like a user's later starts.
    A start-up race that only shows on warm starts (D-049: about 4 hangs in 10) is caught here: any run
    that does not connect within its time limit fails the build.
    """
    exe = APP_DIR / "TorusPlot.exe"
    profile = BUILD / "smoke-profile"
    shutil.rmtree(profile, ignore_errors=True)
    results = []
    for i in range(1, runs + 1):
        report = BUILD / f"smoketest-{i}.json"
        report.unlink(missing_ok=True)
        try:
            proc = subprocess.run([str(exe), "--smoke-test", str(report), "--smoke-profile", str(profile)],
                                  timeout=180 if i == 1 else 90)
        except subprocess.TimeoutExpired:
            raise SystemExit(f"Window smoke test FAILED: launch {i} of {runs} hung (no exit within the time limit; "
                             f"see {profile / 'local' / 'logs'}).") from None
        if not report.is_file():
            raise SystemExit(f"Window smoke test wrote no report on launch {i} (exit code {proc.returncode}).")
        data = json.loads(report.read_text(encoding="utf-8"))
        if proc.returncode != 0 or not data.get("passed"):
            raise SystemExit(f"Window smoke test FAILED on launch {i}: {data}")
        results.append(data)
    warm = sorted(r["interface_connected_s"] for r in results[1:]) or [results[0]["interface_connected_s"]]
    summary = {"runs": runs, "passed": True, "cold": results[0], "warm_connected_s_median": warm[len(warm) // 2],
               "warm_connected_s_max": warm[-1]}
    (BUILD / "smoketest.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"window smoke test: {runs} launches passed; cold start: shown {results[0].get('window_shown_s')} s, "
        f"connected {results[0].get('interface_connected_s')} s; warm starts: connected median "
        f"{summary['warm_connected_s_median']} s, max {summary['warm_connected_s_max']} s")
    return summary


def portable_zip(ver: str) -> Path:
    out = DIST / f"TorusPlot-Portable-{ver}-x64.zip"
    out.unlink(missing_ok=True)
    top = "TorusPlot Studio"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(APP_DIR.rglob("*")):
            if path.is_file():
                z.write(path, f"{top}/{path.relative_to(APP_DIR).as_posix()}")
        z.writestr(f"{top}/portable.txt", PORTABLE_NOTE)
    return out


def find_iscc() -> Path | None:
    candidates = [os.environ.get("ISCC"), shutil.which("ISCC"), shutil.which("iscc"),
                  Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
                  Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Inno Setup 6" / "ISCC.exe",
                  Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Inno Setup 6" / "ISCC.exe"]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return None


def installer(ver: str) -> Path | None:
    iscc = find_iscc()
    if not iscc:
        log("Inno Setup (ISCC.exe) not found: installer skipped. Install Inno Setup 6 or set ISCC.")
        return None
    script = ROOT / "desktop" / "installer" / "TorusPlot.iss"
    run([str(iscc), "/Q", f"/DAppVersion={ver}", f"/DSourceDir={APP_DIR}", f"/DOutputDir={DIST}", str(script)])
    out = DIST / f"TorusPlot-Setup-{ver}-x64.exe"
    if not out.is_file():
        raise SystemExit(f"ISCC finished but {out.name} is missing.")
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-ui", action="store_true", help="reuse the built interface")
    ap.add_argument("--no-installer", action="store_true", help="skip the Inno Setup installer")
    ap.add_argument("--skip-selftest", action="store_true", help="do not run the frozen self-test (not recommended)")
    args = ap.parse_args(argv)
    if os.name != "nt":
        raise SystemExit("The desktop build targets Windows x64; run it on Windows.")
    ver = version()
    log(f"TorusPlot Studio {ver}")
    t0 = time.perf_counter()
    if not args.skip_ui:
        build_ui()
    if not (ROOT / "torusplot" / "desktop" / "web" / "index.html").is_file():
        raise SystemExit("torusplot/desktop/web/index.html is missing; build the interface first.")
    pyinstaller(version_file(ver))
    audit = bundle_audit()
    test = None if args.skip_selftest else self_test()
    smoke = None if args.skip_selftest else smoke_test()
    deliverables = [APP_DIR / "TorusPlot.exe", portable_zip(ver)]
    if not args.no_installer:
        setup = installer(ver)
        if setup:
            deliverables.append(setup)
    lines = []
    for d in deliverables:
        digest = sha256(d)
        lines.append(f"{digest}  {d.relative_to(DIST).as_posix()}")
        log(f"{d.name}: {d.stat().st_size / 1e6:.1f} MB  sha256 {digest}")
    (DIST / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    folder_mb = sum(p.stat().st_size for p in APP_DIR.rglob("*") if p.is_file()) / 1e6
    summary = {"version": ver, "app_folder_mb": round(folder_mb, 1), "build_seconds": round(time.perf_counter() - t0, 1),
               "deliverables": {d.name: {"bytes": d.stat().st_size, "sha256": sha256(d)} for d in deliverables},
               "bundled_distributions": audit["distributions"], "selftest": test,
               "window_smoke_test": smoke}
    (DIST / "build-summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    log(f"installed size {folder_mb:.0f} MB; done in {summary['build_seconds']} s -> {DIST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
