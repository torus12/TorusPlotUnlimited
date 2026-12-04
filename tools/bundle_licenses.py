#!/usr/bin/env python
"""Audit the frozen desktop app and ship the license texts it needs.

    python tools/bundle_licenses.py            # after PyInstaller; run by tools/build_desktop.py

The installer redistributes everything PyInstaller put into ``dist/desktop/TorusPlot``. This
step makes that redistribution explicit and checkable:

1. Every file PyInstaller collected (``Analysis-00.toc``: modules, extensions, DLLs, data) is
   traced back to where it came from: an installed Python distribution, the Python runtime,
   PyInstaller's bootloader / run-time hooks, or TorusPlot itself.
2. Every distribution found must have passed the license gate (``tools/check_licenses.py``,
   which includes ``requirements-desktop.txt`` and the reviewed ``build_tools``). Anything
   else - or any file that cannot be attributed - fails the build.
3. The license texts of every bundled distribution (from its ``*.dist-info``), the Python
   license, PyInstaller's license and the Microsoft WebView2 SDK notice are copied to
   ``TorusPlot/licenses/``, with an index (``licenses/README.txt``) and a machine-readable
   ``licenses/bundle-inventory.json``.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

PROJECT = "TorusPlot (this project)"
PYTHON = "Python runtime"
VCRT = "Microsoft Visual C++ runtime (redistributable)"
#: Files of the Visual C++ Redistributable that Microsoft lets applications ship next to the EXE
#: ("Distributable Code"). PyInstaller copies them from System32 when an extension needs them.
VC_REDIST = {"msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
             "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll",
             "vcomp140.dll"}
_LICENSE_FILE = re.compile(r"licen[sc]e|copying|notice|authors|copyright", re.IGNORECASE)

WEBVIEW2_SDK_NOTICE = """Microsoft WebView2 SDK (Microsoft.Web.WebView2.Core.dll, Microsoft.Web.WebView2.WinForms.dll,
WebView2Loader.dll) - shipped inside pywebview's "webview/lib" folder.

License: BSD-3-Clause, as published with the Microsoft.Web.WebView2 NuGet package
(https://www.nuget.org/packages/Microsoft.Web.WebView2 ; license page read on 2026-12-04 for
version 1.0.4370.26; the SDK has used this license form across releases).

Copyright (C) Microsoft Corporation. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted
provided that the following conditions are met:

   * Redistributions of source code must retain the above copyright notice, this list of
     conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above copyright notice, this list of
     conditions and the following disclaimer in the documentation and/or other materials provided
     with the distribution.
   * The name of Microsoft Corporation, or the names of its contributors may not be used to
     endorse or promote products derived from this software without specific prior written
     permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The Microsoft Edge WebView2 Runtime itself is NOT included in TorusPlot Studio. It is part of
Windows 11 and is installed separately on Windows 10 (see docs/desktop/WEBVIEW2.md).
"""

NATIVE_NOTES = """Native components inside bundled packages (reviewed; see THIRD_PARTY_NOTICES.md)

* NumPy and SciPy (numpy.libs, scipy.libs): OpenBLAS (BSD-3-Clause) with LAPACK
  (BSD-3-Clause-Open-MPI) and the GCC runtime library (GPL-3.0-or-later WITH GCC-exception-3.1;
  the GCC Runtime Library Exception permits distribution with programs under any license).
  On Windows x64 these wheels contain no LGPL component (no libquadmath). The full texts are in
  the numpy-*/ and scipy-*/ folders here (LICENSE.txt).
* Matplotlib: FreeType (FTL option), Agg and Qhull (permissive); Pillow: image codecs under
  permissive licenses. Texts in their folders here.
* Microsoft Visual C++ runtime DLLs (VCRUNTIME140*.dll, MSVCP140*.dll): redistributable files
  under Microsoft's Visual C++ Redistributable terms, shipped by Python and by the wheels above.
* Microsoft WebView2 SDK DLLs: BSD-3-Clause, see Microsoft-WebView2-SDK.txt.
* Fonts (torusplot/plot/fonts): Inter, Liberation Sans, Source Sans 3 under the SIL Open Font
  License 1.1; DejaVu (from Matplotlib) under the Bitstream Vera / DejaVu license. Texts are next
  to the font files.
"""


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def read_toc(path: Path) -> list[tuple[str, str, str]]:
    """PyInstaller writes its TOC files as Python literals; keep the (name, source, kind) entries."""
    data = ast.literal_eval(path.read_text(encoding="utf-8"))
    out: list[tuple[str, str, str]] = []

    def walk(node: object) -> None:
        if isinstance(node, tuple) and len(node) == 3 and all(isinstance(x, str) for x in node):
            out.append(node)  # type: ignore[arg-type]
        elif isinstance(node, list | tuple):
            for item in node:
                walk(item)

    walk(data)
    return out


def file_owners() -> dict[str, str]:
    """{absolute file path: distribution name} for every installed distribution."""
    owners: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        for f in dist.files or []:
            try:
                owners[_key(dist.locate_file(f))] = name
            except (OSError, ValueError):
                continue
    return owners


def attribute(entries: list[tuple[str, str, str]]) -> tuple[dict[str, list[str]], list[str]]:
    """Group collected files by origin. Returns ({origin: [dest names]}, unattributed)."""
    owners = file_owners()
    base = [_key(p) for p in {sys.base_prefix, sys.base_exec_prefix}]
    root = _key(ROOT)
    groups: dict[str, list[str]] = {}
    unknown: list[str] = []
    for dest, src, kind in entries:
        if not src or kind in ("OPTION", "EXTENSION_PLACEHOLDER"):
            continue
        k = _key(src)
        origin = owners.get(k)
        if origin is None:
            if any(k.startswith(b + os.sep) for b in base) and "site-packages" not in k:
                origin = PYTHON
            elif k.startswith(root + os.sep) and f"{os.sep}.venv{os.sep}" not in k:
                origin = PROJECT
            elif k.startswith(_key(os.environ.get("SystemRoot", r"C:\Windows")) + os.sep):
                origin = VCRT if Path(k).name in VC_REDIST else "Windows system file (not redistributed by choice)"
        if origin is None:
            unknown.append(f"{dest} <- {src} ({kind})")
            continue
        groups.setdefault(origin, []).append(dest)
    return groups, unknown


def copy_licenses(dists: list[str], target: Path) -> list[dict[str, str]]:
    target.mkdir(parents=True, exist_ok=True)
    index = []
    for name in sorted(dists, key=str.lower):
        dist = metadata.distribution(name)
        folder = target / f"{name}-{dist.version}"
        copied = 0
        for f in dist.files or []:
            path = str(f).replace("\\", "/")
            if ".dist-info/" in path and _LICENSE_FILE.search(path.split(".dist-info/", 1)[1]):
                src = Path(dist.locate_file(f))
                if src.is_file():
                    dest = folder / path.split(".dist-info/", 1)[1]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    copied += 1
        if not copied:
            folder.mkdir(parents=True, exist_ok=True)
            meta = dist.metadata
            (folder / "LICENSE-METADATA.txt").write_text(
                f"{name} {dist.version}\nThe package ships no separate license file. License stated in its metadata:\n\n"
                f"{meta.get('License-Expression') or meta.get('License') or ''}\n"
                + "\n".join(c for c in (meta.get_all('Classifier') or []) if "License" in c)
                + f"\n\nProject: {meta.get('Home-page') or ''}\n", encoding="utf-8")
        index.append({"name": name, "version": dist.version, "folder": folder.name, "files": str(copied)})
    return index


def npm_runtime_packages(ui: Path = ROOT / "desktop" / "ui") -> tuple[list[dict[str, str]], list[str]]:
    """The npm packages compiled into the interface file: the UI's dependencies and theirs."""
    found: dict[str, dict[str, str]] = {}
    problems: list[str] = []
    todo = list(json.loads((ui / "package.json").read_text(encoding="utf-8")).get("dependencies", {}))
    while todo:
        name = todo.pop()
        if name in found:
            continue
        pkg = ui / "node_modules" / name
        try:
            meta = json.loads((pkg / "package.json").read_text(encoding="utf-8"))
        except OSError:
            problems.append(f"npm package {name} is not installed (run npm ci in desktop/ui)")
            continue
        lic = [f for f in pkg.iterdir() if f.is_file() and _LICENSE_FILE.search(f.name)]
        found[name] = {"name": name, "version": meta.get("version", "?"), "license": str(meta.get("license", "")),
                       "files": [str(f) for f in lic]}
        if found[name]["license"] not in ("MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Apache-2.0", "0BSD"):
            problems.append(f"npm package {name}: license {found[name]['license']!r} is not on the allowlist")
        if not lic:
            problems.append(f"npm package {name} ships no license file")
        todo += list(meta.get("dependencies", {}))
    return list(found.values()), problems


def run(app_dir: Path, toc: Path) -> dict[str, object]:
    from check_licenses import check

    rows, _missing = check()
    passed = {_norm(r["key"]) for r in rows if r["ok"]}
    failed_gate = {_norm(r["key"]) for r in rows if not r["ok"]}
    groups, unknown = attribute(read_toc(toc))
    dists = sorted(g for g in groups if g not in (PROJECT, PYTHON, VCRT) and not g.startswith("Windows system"))
    problems = [f"{d}: in the app but not license-checked (add it to a requirements file and re-run the gate)"
                for d in dists if _norm(d) not in passed]
    problems += [f"{d}: in the app and FAILED the license gate" for d in dists if _norm(d) in failed_gate]
    problems += [f"unattributed file: {u}" for u in unknown]
    system = [g for g in groups if g.startswith("Windows system")]
    if system:
        problems.append(f"Windows system DLLs were collected ({groups[system[0]][:5]}); exclude them in the spec")

    lic = app_dir / "licenses"
    if lic.exists():
        shutil.rmtree(lic)
    index = copy_licenses(dists, lic)
    py_license = Path(sys.base_prefix) / "LICENSE.txt"
    if py_license.is_file():
        (lic / f"Python-{sys.version.split()[0]}").mkdir(parents=True, exist_ok=True)
        shutil.copy2(py_license, lic / f"Python-{sys.version.split()[0]}" / "LICENSE.txt")
    else:
        problems.append("the Python runtime's LICENSE.txt was not found")
    (lic / "Microsoft-WebView2-SDK.txt").write_text(WEBVIEW2_SDK_NOTICE, encoding="utf-8")
    npm, npm_problems = npm_runtime_packages()
    problems += npm_problems
    for pkg in npm:
        folder = lic / f"npm-{pkg['name'].replace('/', '-')}-{pkg['version']}"
        folder.mkdir(parents=True, exist_ok=True)
        for f in pkg["files"]:
            shutil.copy2(f, folder / Path(f).name)
    (lic / "NATIVE_COMPONENTS.txt").write_text(NATIVE_NOTES, encoding="utf-8")
    lines = ["TorusPlot Studio - third-party licenses", "",
             "TorusPlot Studio (c) 2026 Torus Washington LLC is distributed under its own license (LICENSE.txt).",
             "It includes the unmodified open-source components listed below; each folder holds the",
             "license texts shipped by that component. See also THIRD_PARTY_NOTICES.md and NATIVE_COMPONENTS.txt.",
             "", f"Python runtime {sys.version.split()[0]}: Python Software Foundation License (Python-*/LICENSE.txt)",
             "Microsoft WebView2 SDK: BSD-3-Clause (Microsoft-WebView2-SDK.txt)", "",
             "Compiled into the interface (torusplot/desktop/web/index.html):"]
    lines += [f"{p['name']} {p['version']} ({p['license']})  ->  npm-{p['name'].replace('/', '-')}-{p['version']}/"
              for p in npm]
    lines += ["Inter typeface (subset, OFL-1.1): see torusplot/plot/fonts/Inter/", "",
              "Python packages (all unmodified). The complete source code of each version is available",
              "from the Python Package Index at the address shown; this is also where the Source Code",
              "Form of MPL-2.0 components (certifi) can be obtained.", ""]
    lines += [f"{i['name']} {i['version']}  ->  {i['folder']}/   source: https://pypi.org/project/{i['name']}/{i['version']}/#files"
              for i in index]
    (lic / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {"distributions": {d: len(groups[d]) for d in dists}, "python_runtime_files": len(groups.get(PYTHON, [])),
              "project_files": len(groups.get(PROJECT, [])), "vc_runtime_files": sorted(groups.get(VCRT, [])),
              "npm": [{k: v for k, v in p.items() if k != "files"} for p in npm],
              "unattributed": unknown, "problems": problems}
    (lic / "bundle-inventory.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--app", default=str(ROOT / "dist" / "desktop" / "TorusPlot"))
    ap.add_argument("--toc", default=str(ROOT / "build" / "desktop" / "pyinstaller" / "TorusPlot" / "Analysis-00.toc"))
    args = ap.parse_args(argv)
    report = run(Path(args.app), Path(args.toc))
    for name, count in report["distributions"].items():
        print(f"  {name}: {count} file(s)")
    for p in report["problems"]:
        print(f"PROBLEM: {p}")
    print(f"{len(report['distributions'])} bundled distributions; {len(report['problems'])} problem(s).")
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
