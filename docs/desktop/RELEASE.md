# Building and releasing TorusPlot Studio for Windows

One command builds every deliverable on a Windows x64 PC:

```powershell
.venv\Scripts\python.exe tools\build_desktop.py
```

| Output (in `dist\desktop\`) | What it is |
|---|---|
| `TorusPlot-Setup-<version>-x64.exe` | The installer. Per-user by default (no administrator rights); offers an all-users install. Start-menu shortcut, optional desktop shortcut, `.tplot` file association, uninstaller. |
| `TorusPlot-Portable-<version>-x64.zip` | The same app as a folder: unzip anywhere (also a USB stick) and run `TorusPlot.exe`. Contains `portable.txt`, so settings, autosave and logs stay in a `data` folder beside the EXE. |
| `TorusPlot\` | The unpacked app (what Setup installs). `TorusPlot.exe` + `_internal\` + `licenses\` + `LICENSE.txt` + `THIRD_PARTY_NOTICES.md`. |
| `SHA256SUMS.txt`, `build-summary.json` | Checksums of the deliverables; sizes, bundled packages and the self-test report. |

## Prerequisites on the build PC

| Tool | Version used for 0.2.0 | Notes |
|---|---|---|
| Python | 3.11 x64 | The project's `.venv`: `pip install -r requirements-lock.txt`, then `pip install -r requirements-desktop-lock.txt` (exact versions of the verified build; ranges in `requirements-desktop.txt` / `requirements-desktop-build.txt`). |
| Node.js | LTS (npm) | Builds the interface (`desktop/ui`, `npm ci` then `npm run build`). `--skip-ui` reuses the committed build output. |
| Inno Setup | 6.x | `ISCC.exe` is found on PATH, in `%LOCALAPPDATA%\Programs\Inno Setup 6`, or in Program Files; or set `ISCC`. Without it the installer is skipped (zip still built). |

None of these are needed on the PCs where TorusPlot Studio is installed.

## What the build checks (it stops on any failure)

1. **Interface build** (TypeScript type check + Vite) into one self-contained
   `torusplot/desktop/web/index.html` (no network access at runtime; strict CSP).
2. **PyInstaller** one-folder, windowed build from `desktop/TorusPlot.spec` (no console window,
   icon and Windows version resource embedded, UPX off).
3. **Bundle license audit** (`tools/bundle_licenses.py`): every file PyInstaller collected is
   traced to its package; every package must have passed `tools/check_licenses.py`; the
   license texts are copied to `TorusPlot\licenses\`. Unknown files or unchecked packages fail
   the build.
4. **Frozen self-test**: `TorusPlot.exe --self-test report.json` runs the real packaged engine
   headless: imports, a statistics run with P-value check, figure render, design variants,
   preflight, SVG/PDF/TIFF/PNG export, composition, Excel import, the offline AI demo,
   reference-style matching, project save/reopen, the WebView2 bridge modules, .NET and the
   WebView2 runtime. Any failed step fails the build (the report lists logged tracebacks).
5. **Window smoke test**: `TorusPlot.exe --smoke-test report.json --smoke-profile DIR` opens the
   real window 8 times on one profile (1 cold, 7 warm starts) and waits each time until the
   interface has reached the engine. A launch that hangs or fails stops the build. The
   headless self-test cannot catch window start-up failures (D-043, D-049).
6. **Portable zip**, **installer** (Inno Setup, LZMA2), **SHA-256** checksums.

## Release checklist

1. Bump the version in `pyproject.toml`, `torusplot/__init__.py` and `desktop/ui/package.json`.
2. Run the test suite (`python -m pytest`) and the license gate (`python tools/check_licenses.py`).
3. Run `python tools/build_desktop.py` (about 6 minutes).
4. Install-test on a clean Windows 10 and Windows 11 PC (or VM): install, start, open a
   sample, export, close, reopen a `.tplot` by double-click, uninstall. See "Install tests"
   below for the scripted part.
5. Sign the EXE and the installer (below), then recompute and publish the SHA-256 checksums.
6. Publish `TorusPlot-Setup-*.exe`, the portable zip and `SHA256SUMS.txt`.

## Install tests (scripted, current user, no admin rights)

```powershell
.\dist\desktop\TorusPlot-Setup-0.2.0-x64.exe /VERYSILENT /SUPPRESSMSGBOXES /CURRENTUSER /NORESTART /LOG=setup.log
& "$env:LOCALAPPDATA\Programs\TorusPlot Studio\TorusPlot.exe" --self-test selftest.json
& "$env:LOCALAPPDATA\Programs\TorusPlot Studio\unins000.exe" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
```

Repeated real starts with the user's own profile (each must reach "interface connected"):

```powershell
.\tools\desktop_launch_stress.ps1 -Runs 15
```

Setup also accepts `/TASKS="desktopicon,associate"` and `/DIR="..."`. Upgrading = running a
newer Setup over the old one (same AppId): the app folder is replaced, settings, projects and
recovery files are kept.

## Where the app keeps data

| What | Installed | Portable |
|---|---|---|
| Settings, encrypted API keys | `%APPDATA%\TorusPlot\` | `<app>\data\config\` |
| Autosave / recovery, logs, WebView2 cache | `%LOCALAPPDATA%\TorusPlot\` | `<app>\data\local\` |
| Projects (default save location), exports | `Documents\TorusPlot\` | `<app>\data\Documents\` |

The uninstaller removes the program only; it never deletes projects, settings or recovery
files. `TORUSPLOT_HOME=<folder>` puts everything under one folder (testing).

## Code signing (not done for 0.2.0)

The 0.2.0 binaries are **not signed**. Windows SmartScreen shows "Windows protected your PC"
on first start (click *More info* -> *Run anyway*), and some managed PCs block unsigned
installers. To sign a release you need an Authenticode code-signing certificate (OV or EV,
issued to Torus Washington LLC) or a cloud signing service (e.g. Azure Trusted Signing). Then:

```powershell
signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a dist\desktop\TorusPlot\TorusPlot.exe
# rebuild the installer and zip from the signed folder (tools\build_desktop.py --skip-ui after
# signing would rebuild the EXE, so sign inside the build script or re-run ISCC by hand), then:
signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a dist\desktop\TorusPlot-Setup-0.2.0-x64.exe
```

Inno Setup can sign the installer and uninstaller itself with `SignTool=` in the `[Setup]`
section once a certificate is available. Never describe an unsigned build as signed.

## WebView2

See [WEBVIEW2.md](WEBVIEW2.md): the runtime ships with Windows 11 and most updated Windows 10
PCs; Setup warns when it is missing, and can bundle Microsoft's bootstrapper.
