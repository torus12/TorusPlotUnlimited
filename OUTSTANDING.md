# OUTSTANDING: TorusPlot Studio for Windows 0.2.0

Status of every item from the desktop master prompt that is not simply "done and tested".
Evidence for the tested items is in FINAL_REPORT.md (section "Desktop app 0.2.0").

Legend:
- **Implemented**: code exists.
- **Tested**: automated test or recorded run, evidence cited.
- **Unverified**: implemented but not exercised in the way that matters (for example on a second PC).
- **Missing**: not built.
- **Deferred**: consciously left for a later version.
- **Blocked**: needs something only the owner can provide or approve.

## Blocked (needs the owner)

| Item | Why blocked | What unblocks it |
|---|---|---|
| Code signing of `TorusPlot.exe`, `TorusPlot-Setup-*.exe` and the uninstaller | No code-signing certificate exists. The build is **unsigned**, so Windows SmartScreen shows "Windows protected your PC" (More info → Run anyway) until the file builds reputation. | Buy an OV/EV certificate or use Azure Trusted Signing; `docs/desktop/RELEASE.md` → "Code signing" has the exact `signtool` steps. |
| Bundling Microsoft's WebView2 bootstrapper in Setup | Downloading third-party executables needs the owner's approval; it was not downloaded. Setup detects a missing runtime and explains it instead (D-045). | Put `MicrosoftEdgeWebview2Setup.exe` (from Microsoft) in `desktop/installer/redist/`; the installer script picks it up automatically. |
| Hash-locked desktop requirements | `requirements-desktop-lock.txt` has exact versions but no `--hash` lines: generating hashes needs PyPI access, which was not used. | `uv pip compile requirements-desktop.txt requirements-desktop-build.txt -c requirements-lock.txt --generate-hashes --python-version 3.11 -o requirements-desktop-lock.txt` on a networked PC. |
| EULA | The LICENSE reserves rights; selling needs a lawyer-written EULA (it must allow reverse engineering for debugging LGPL/GPL-exception components where those licenses require it). | Counsel. See `docs/COMMERCIAL_RELEASE_CHECKLIST.md`. |
| Trademark clearance for "TorusPlot" and the logo | No search was done; nothing claims clearance. | Counsel / trademark search. |
| CI builds of the installer | CI runs tests, lint and the license gate on Windows and Linux (green for this branch), but has no job that builds and smoke-tests the installer. The installer was built and tested on this PC only. | Add a Windows build job (free on standard runners while the repository is public), or a self-hosted runner. |

## Unverified

| Item | Status |
|---|---|
| Install on a **second, clean PC** (no Python, no Node, no dev tools) | Not done: all install tests ran on the build PC (Windows 11 Pro 26200, x64), which has Python and the WebView2 runtime. The app bundles everything it needs, and nothing it loads came from the dev environment (the bundle audit traces every file), but a clean-VM test is still the proof. |
| **Windows 10** | Untested. Supported in principle (WebView2 Evergreen + .NET Framework 4.6.2+ are required and checked at start-up). |
| PC **without WebView2** or with old .NET | The detection paths and messages are implemented and unit-checked; the real "missing runtime" experience was not reproduced on a machine lacking it. |
| All-users (admin) install | Implemented in the installer (`/ALLUSERS` or the dialog); only the per-user install was tested. |
| High-contrast mode, screen readers | Keyboard navigation and focus rings are implemented; no screen-reader or high-contrast audit was done. |
| Very large tables (>100,000 rows) | Paging grid implemented; performance not measured above the sample sizes. |
| Real AI providers (Ollama, Gemini, Anthropic, OpenAI) | Unchanged from the browser app: only the offline demo/recorded answers were exercised. Keys are stored with DPAPI and never reach the interface or logs (tested). |

## Missing (parity gaps with the browser app; use the browser app meanwhile)

From `docs/desktop/PARITY.md`:

1. Exclude / restore flagged values from the Analyze view (outliers are flagged in both apps; excluding them is browser-only).
2. Digitize a published plot into an APPROXIMATE table (engine ready, no desktop screen).
3. Simulated colour-vision preview in Studio (desktop shows the CVD-safe badge and preflight check only).
4. "Test provider" button in AI settings; long-format table view.

## Deferred

| Item | Reason |
|---|---|
| Image panels (photos, micrographs) in Compose | Needs an image pipeline with provenance and size checks; not in 0.2.0. |
| ARM64 Windows build | Only x64 is built. On Windows on ARM the x64 build should run under emulation (untested). |
| macOS / Linux desktop builds | Windows was the requirement; the browser app still covers macOS and Linux. |
| Auto-update | Not built; users install a newer Setup over the old one (upgrade in place keeps settings, tested). |
| Retiring the Streamlit app | Kept as a fallback (D-046) until the parity gaps above are closed and the desktop app is confirmed on users' PCs. |
| Delete a result | Not a gap: by design results are append-only on the desktop (D-036). |

## Known caveats of the shipped build

- First start takes a few seconds (window visible after about 1.6 s, interface connected after about 5 s on the build PC); later starts are similar because nothing is cached between runs except WebView2's own profile.
- The installed app is about 225 MB because it carries its own Python, NumPy/SciPy/statsmodels, Matplotlib and scikit-image. The installer is about 71 MB.
- Antivirus products sometimes flag new unsigned PyInstaller apps; signing (above) is the fix.
