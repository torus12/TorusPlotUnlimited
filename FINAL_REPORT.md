# TorusPlot: Final Report

Build completed 2026-11-13; Windows desktop app (0.2.0) added 2026-12-04. Repository: https://github.com/torus12/TorusPlotUnlimited (branch `main`).
Copyright (c) 2026 Torus Washington LLC. All rights reserved.

## TL;DR

- **What it is:** a free-to-run, local scientific graphing and statistics app for Windows, macOS
  and Linux. Point-and-click workflow (Data -> Analyze -> Graph -> Style -> Compose -> Export), a
  statistics engine with 36 analyses plus power calculations, 18 plot types, 7 style presets,
  publication exports, and optional AI features. AI can change how a figure looks; it can never
  compute or change a statistic.
- **New in 0.2.0: TorusPlot Studio for Windows.** A self-contained desktop app (own window,
  icon, Start-menu entry, `.tplot` association, installer, uninstaller, portable zip). No
  Python needed on the target PC. Built, installed, upgraded, launched, uninstalled and
  re-installed on this PC with recorded evidence (section 0). **Unsigned**; not yet tried on a
  second, clean PC (OUTSTANDING.md).
- **Install on Windows:** run `TorusPlot-Setup-0.2.0-x64.exe` (section 0), or the browser
  fallback: double-click `run_torusplot.bat` (section 1).
- **Tests:** 0.2.0: 2,233 tests, no failures (dev environment), and green in GitHub CI on Windows and Linux. 0.1.0: **2,069 passed, 0 failed** in a brand-new environment built from the lock file. CI on GitHub
  (Windows + Linux, Python 3.11 + 3.12) runs tests, lint and the license gate on every push.
- **Audits:** two independent statistics reviews found 33 defects (none in the headline numbers
  checked against NIST and independent libraries; mostly edge cases, extreme scales,
  small-sample intervals and wording). All 33 are fixed and each has a permanent test. The
  independent licensing review found **no blockers**; its conditions are addressed or listed
  for counsel.
- **Before you sell it:** get a lawyer-written EULA (the current LICENSE reserves rights but does
  not grant customers a right to run it). See `docs/COMMERCIAL_RELEASE_CHECKLIST.md`.

---

## 0. Desktop app 0.2.0: TorusPlot Studio for Windows

### What it is

A Windows x64 program built from the same engine as the browser app. The shell is pywebview on
Microsoft's WebView2 (D-032). The interface is a React + TypeScript single-page app compiled into
one local file with a strict CSP. It reaches the engine only through an allowlist of 50 typed
commands (D-033).

The design synthesises the supplied visual assets (D-041):
- the gradient torus-orbit mark and app icon;
- Graphite/Porcelain dark and light themes;
- the Data → Analyze → Studio → AI Lab → Compose → Export flow, with a live artboard in mm;
- five Studio palettes;
- 14 research recipes on clearly labelled synthetic data.

What 0.2.0 adds beyond the browser app:
- **Studio editing:** undo/redo (100 steps) and click-to-edit on the artboard.
- **AI Lab:** deterministic design directions with locked science (D-035).
- **Export:** a preflight checklist and a manuscript package (all figures, report, methods,
  specs, provenance).
- **Projects:** autosave and crash recovery.
- **Settings:** DPAPI-encrypted AI keys.
- **App shell:** command palette and keyboard shortcuts.

The parity matrix is in `docs/desktop/PARITY.md`.

### Deliverables (built on this PC, `python tools/build_desktop.py`, build 11)

| File | Size | SHA-256 |
|---|---|---|
| `TorusPlot-Setup-0.2.0-x64.exe` (Inno Setup, per-user, no admin) | 71.1 MB | `10056d2d1b266c3b6232e6574bdaabd9a67032516c5163e1902f7378430c474c` |
| `TorusPlot-Portable-0.2.0-x64.zip` | 102.9 MB | `dfee3b424291cc871f8a41c712b24a19e39748a7f190d349affad1e90458d9f0` |
| `TorusPlot.exe` (inside both; version resource 0.2.0, Torus Washington LLC) | 28.0 MB | `1235daa83b6188969e2a94e6e89c13ff8fc8a32fec1ac0e9fe74a0f9d9ae1c4f` |

The files are in `dist\desktop\` (with `SHA256SUMS.txt` and `build-summary.json`) and are
not committed to git. The installed app takes about 220 MB: it carries Python 3.11.9 and 44
packages. **Not code-signed** (no certificate exists), so SmartScreen will warn.

### Gates every build must pass (the build stops otherwise)

1. **License gate:** 85 packages, including the desktop closure and the embedded PyInstaller
   files.
2. **Bundle audit:** every one of the frozen files is traced to its package, the Python
   runtime, the project or the VC++ runtime. License texts and PyPI source addresses ship in
   `licenses\` (D-044).
3. **Frozen self-test:** 20 steps, from statistics to export, Excel import, offline AI,
   style matching, the .NET/WebView2 bridge and runtime detection.
4. **Window smoke test:** 8 real launches on one profile, one cold and seven warm. Each must
   reach "interface connected". Build 11: window shown 1.18 s; connected 4.73 s cold and
   3.84 s warm (median).

### Install testing on this PC (Windows 11 Pro 26200, x64; scripted, silent, per-user)

| Test | Result |
|---|---|
| Upgrade over a broken earlier build (build 4) and over builds 8, 9, 10 | PASS: exit 0 in 16-18 s; the installed EXE hash equals the new build; no files from the old build remain; user data kept |
| Installed self-test (20 steps) | PASS, 19.9 s |
| Installed window smoke test | PASS: shown 1.18 s, connected 5.08 s |
| Normal start with the real profile | PASS: window 1.52 s, maximized 1920 x 1008; interface connected about 4 s after start; 581 MB private memory (app plus 6 WebView2 processes) |
| 15 consecutive warm starts with the real profile (`launch_stress.ps1`) | PASS 15/15, mean 4.63 s to connected |
| Double-click a `.tplot` (file association) | PASS: opens the project in Studio (screenshot `docs/images/desktop_studio.png`) |
| Start-menu shortcut, uninstall entry, `.tplot` → `TorusPlot.Project`, no desktop icon unless chosen | PASS |
| Silent uninstall | PASS: program folder, shortcuts, association and uninstall entry removed; `%APPDATA%\TorusPlot`, `%LOCALAPPDATA%\TorusPlot` and a project in Documents kept |
| Fresh install after uninstall | PASS. Left installed for you; the first start after install took 12.8 s while files were scanned, later starts about 4.7 s |
| Portable zip extracted to a path with spaces and Unicode (`Portable test ü ✓`) | PASS: self-test passed; window connected in 5.1 s; all data under `data\` next to the EXE; installed profile untouched |

### Problems the testing found and fixed (not hidden)

- **Build 4: the window never opened.** The windowed self-test passed, but pruning pywebview's
  `win-arm64` / `win-x86` folders breaks its import. The window smoke test was added, and the
  folders are restored (D-043). This is the "Cannot find win-arm64" dialog you saw.
- **Builds 8-9: hang at start on about 4 of 10 warm starts.** .NET start-up deadlocked with the
  engine's native imports. Fixed by starting .NET first. The smoke test now repeats warm starts
  so this class of bug fails the build (D-049). Before: 6/10 connected; after: 15/15, twice.
- **Font cache rebuilt on every start.** PyInstaller's Matplotlib hook uses a temp folder. The
  cache now lives in the app's data folder, about 1 s faster per start.
- **"Untitled project" shown for saved files.** An untitled project now takes its file's name.
- **Engine and policy fixes (D-048, D-044):**
  - Grubbs' G overflowed for values near 1e-211.
  - A palette named after a journal was renamed.
  - "Prism" appeared in two interface strings; removed, and a permanent test now guards this.
  - pywin32 is no longer bundled.
  - The dev server could reset rejected connections.

### Not done or not verified (full list: OUTSTANDING.md)

- **Signing:** unsigned build.
- **WebView2 bootstrapper:** not bundled (downloading it needs your approval).
- **Clean-machine testing:** no test on a second PC or a clean VM, on Windows 10, or on a PC
  without WebView2.
- **Desktop lock file:** has no hashes yet.
- **Parity gaps:** exclude/restore values, digitize, CVD preview, provider test.
- **Image panels:** deferred.
- **CI:** the branch `desktop-studio-0.2.0` is pushed (not merged into `main`). GitHub CI ran
  tests, lint and the license gate on it: all four jobs green at commit `d870029`. The
  first run failed because of a new pip-licenses release and a test that matched its own
  file; both fixed (D-050). CI does not build the installer (no Windows build job; the
  installer was built and tested on this PC only).

---

## 1. Browser app (fallback): install and run with Python

1. Install Python 3.11 or newer from https://www.python.org/downloads/windows/ (64-bit
   installer). On the first screen tick **"Add python.exe to PATH"**.
2. Download TorusPlot (GitHub -> green **Code** button -> **Download ZIP**), right-click ->
   **Extract All...**. For customers, ship the clean ZIP made by `python tools/build_release.py`.
3. Double-click **`run_torusplot.bat`**. The first start creates a private `.venv` folder and
   installs exact, hash-checked package versions from `requirements-lock.txt` (internet needed
   once, a few minutes). If Windows says "Windows protected your PC", click **More info ->
   Run anyway**.
4. The browser opens at `http://localhost:8501`. That page is the app, running on your computer.
5. Close the black window to stop it.

macOS / Linux: `./run_torusplot.sh`. Command line: `python cli.py --help`.
Optional extras: AI cloud SDK (`requirements-ai.txt`), MCP server (`requirements-mcp.txt`;
see `docs/MCP.md`).

**Not tested by a human on a real Windows PC.** The batch file is checked automatically (CRLF line
endings, balanced parentheses, plain ASCII, correct commands) and the full suite passes on GitHub's
Windows runners, but the double-click flow itself was not exercised (see Known limitations).

---

## 2. What was built

| Area | Contents |
|---|---|
| Data (`torusplot/data`) | Five table types (Column, XY, Grouped, Multiple variables, Contingency), paste-from-Excel parser (delimiter, header and decimal-comma detection), CSV/TSV/XLSX import, long <-> wide converters, `.tplot` project files (zip of CSV data + YAML specs + JSON results; byte-for-byte deterministic), explicit logged exclusions, approximate-data flag, 7 synthetic sample datasets |
| Statistics (`torusplot/stats`) | 36 registered analyses + power/sample size + `recommend_test`. Every analysis returns a typed `StatResult`: test, why chosen, assumptions checked with pass/check/fail, statistic, df, P, adjusted P, effect sizes with CIs, n per group, warnings, plain-English interpretation, methods sentence, primary citations |
| Figures (`torusplot/spec`, `torusplot/plot`) | Pydantic `FigureSpec` (layers, mappings, annotations by result ID, style, layout in mm) + JSON schema; 18 plot types; significance brackets drawn only from computed results (own engine; statannotations optional); 7 presets; Okabe-Ito / viridis-family / custom palettes; colour-blind simulation and check; multi-panel composer with panel letters, shared axes and legends |
| Export (`torusplot/export`) | SVG with editable text and named groups, PDF (embedded TrueType), TIFF (LZW, 300/600 dpi), PNG; statistics report (Markdown + CSV); methods paragraph |
| Desktop app (`torusplot/desktop`, `desktop/`, 0.2.0) | TorusPlot Studio for Windows: pywebview/WebView2 shell, React + TypeScript interface (`desktop/ui`), 50 allowlisted commands, sanitised SVG artboard, undo/redo, design variants with locked science, preflight, manuscript package, autosave/recovery, DPAPI key storage, 14 research recipes; PyInstaller + Inno Setup build with license gate, bundle audit, frozen self-test and repeated window smoke test (`tools/build_desktop.py`) |
| App (`app/`) | Streamlit UI (browser app, kept as fallback): 1 Data, 2 Analyze, 3 Graph, 4 Style, 5 Compose, 6 Export, AI Assistant, Settings; tooltips on every option; power calculator; original SVG logo and icon |
| AI (`torusplot/ai`) | Providers: mock (default), Ollama (free, local), Gemini, Anthropic, OpenAI (bring your own key). Describe-it (validated, max 3 retries), Match-this-figure (deterministic palette extraction + optional vision critique, max 3 loops, SSIM), Digitize (deterministic, output marked APPROXIMATE and blocked from statistics), Outside-AI import + generated prompt template |
| MCP server (`torusplot/mcp_server`) | 15 tools incl. the 8 required (`load_table`, `recommend_test`, `run_analysis`, `make_figure`, `restyle_figure`, `compose_panels`, `export_figure`, `get_stats_report`); `python -m torusplot.mcp_server` |
| Tooling | License gate, lock-file check, release builder, golden-image regeneration (explicit, logged), doc-image and screenshot generators, user-guide generator with drift check |
| Docs | README (beginner Windows install, screenshots made by the app), `docs/USER_GUIDE.md` (one real worked example per analysis, generated from engine output), `docs/STATS_METHODS.md` (method, implementation, validation and primary citation per test), `docs/MCP.md`, `docs/PROMPT_TEMPLATE_FOR_OUTSIDE_AI.md`, `THIRD_PARTY_NOTICES.md`, `docs/COMMERCIAL_RELEASE_CHECKLIST.md` |

---

## 3. Feature checklist against what a user of the leading commercial package expects

Done = available in the app and tested. Partial = available with a stated limitation. Missing = not built.

| Feature | Status | Notes |
|---|---|---|
| Column / XY / Grouped / Multiple-variables / Contingency tables; menu filtered by table type | Done | |
| Paste from Excel, CSV/XLSX import, replicate sub-columns | Done | |
| Descriptive statistics (mean, SD, SEM, median, IQR, 95% CI, CV, n) | Done | Also skewness, kurtosis, geometric mean |
| Normality: Shapiro-Wilk, D'Agostino-Pearson, KS (Lilliefors), Anderson-Darling; Q-Q plot | Done | |
| Variance: Levene, Brown-Forsythe, Bartlett, F test | Done | |
| t tests (unpaired, Welch, paired, one-sample), Mann-Whitney, Wilcoxon | Done | Exact P incl. small tied samples; Hodges-Lehmann CIs |
| One-way, Welch and Brown-Forsythe ANOVA; Kruskal-Wallis + Dunn; Friedman | Done | |
| Post-hoc: Tukey, Dunnett, Sidak, Bonferroni, Holm, Holm-Sidak, BH FDR, Games-Howell, Fisher LSD | Done | Dunnett computed deterministically (D-016) |
| Two- and three-way ANOVA (Type II/III), ANCOVA | Done | Least-squares means for comparisons |
| Repeated measures with Mauchly, Greenhouse-Geisser, Huynh-Feldt; mixed ANOVA; two-way RM | Done | |
| Effect sizes with 95% CIs (d, g, eta², partial eta², omega², rank-biserial r) | Done | Rank-biserial CI redesigned after the audit |
| Correlation (Pearson, Spearman), matrix; linear and multiple regression with CI/prediction bands, residuals | Done | Lack-of-fit and runs tests, VIF |
| Nonlinear regression: 4PL/3PL (log and linear X), EC50/IC50 CI, Michaelis-Menten, exponential, binding, user equation; R², AICc, extra-sum-of-squares F | Done | All 26 NIST nonlinear datasets from both starting points; profile-likelihood CIs; compare a parameter between data sets |
| Kaplan-Meier, log-rank, Gehan-Breslow-Wilcoxon, median survival, hazard ratio, trend test | Done | |
| Chi-square, Fisher exact (incl. r x c), OR, RR, risk difference, NNT, trend test | Done | |
| Outliers: Grubbs, ROUT (Q = 1%); flag only, explicit logged exclusion | Partial | ROUT implemented from the published description; equation-level check against the paper still open |
| Power and sample size (t tests, ANOVA) | Done | |
| SuperPlots / replicate-aware analysis | Done | |
| Bar+points (points by default), scatter, box, violin, beeswarm, estimation, before-after, XY, dose-response, survival, grouped/stacked bars, histogram, heat map, Q-Q, residuals | Done | 18 plot types, each with a golden-image test |
| Significance brackets tied to computed results | Done | Cannot be typed by hand or by AI |
| Journal-size presets in mm, editable-text SVG, PDF, TIFF 300/600, PNG | Done | |
| Multi-panel layouts with panel letters | Done | |
| Statistics report and methods paragraph | Done | |
| Project files that re-render identically | Done | Tested byte-for-byte |
| AI features (describe, match style, digitize, outside JSON, MCP) | Partial | Built and tested offline against fakes; no real provider was reachable from the build sandbox |
| Undo/redo | Done (desktop) | 100 steps for design changes; data and statistics are append-only (D-036) |
| Data transforms (log, normalise) in the app | Missing | Transform in the spreadsheet first |
| Cox regression, mixed models with random slopes, Bayesian methods, ROC/Bland-Altman | Missing | Listed in `docs/STATS_METHODS.md` |
| Native installer (.exe), own window and icon, file association | Done (0.2.0) | Inno Setup per-user installer + portable zip; unsigned (section 0) |

---

## 4. Test results

| Check | Result |
|---|---|
| Full test suite, 0.2.0 with the desktop app (development `.venv`, Python 3.11.9, 2026-12-04) | **2,233 collected; run exited 0 with no failures or errors** (76 of them in `tests/desktop`) |
| GitHub CI, branch `desktop-studio-0.2.0` at `d870029` (run 47413375139, 2026-12-04) | **all 4 jobs green**: Windows Python 3.11 and 3.12, 2,233 passed each; Linux Python 3.11 and 3.12, 2,232 passed + 1 skipped each; ruff, lock check and license gate pass on all four |
| Full test suite, 0.1.0, fresh Python 3.11 environment from `requirements-optional-lock.txt` | **2,069 passed, 0 failed** |
| Coverage, `torusplot/stats` | 98.0% (target 85%) |
| Coverage, `torusplot/spec` | 99.6% (target 85%) |
| `ruff check .` | clean |
| `tools/check_licenses.py` | pass (85 packages: runtime closure, both lock files, optional extras, desktop closure, embedded build-tool files, bundled-binary reviews) |
| Interface type check (`tsc --noEmit`) and build (`vite build`) | clean |
| Desktop build gates (bundle audit, 20-step frozen self-test, 8-launch window smoke test) | pass (section 0) |
| `tools/check_lock.py` | pass |
| App launched headless (Chromium); all 8 pages loaded with data and a figure | pass, 0 page errors |
| GitHub Actions CI (windows-latest + ubuntu-latest; Python 3.11 + 3.12) | green on all 4 jobs (run 43518709365) |

What the suite covers:

- Statistics are validated against NIST StRD certified values (11 ANOVA, 26 nonlinear, 2
  linear regression datasets).
- They are also checked against published worked examples and against scipy, statsmodels,
  lifelines and scikit-posthocs.
- Hypothesis property tests probe edge cases.
- The two audit files hold 67 permanent tests.
- The end-to-end test (Grouped table -> recommend -> two-way ANOVA + Tukey -> bar+points with
  brackets -> SVG/PDF/TIFF -> reload `.tplot` -> identical re-render) passes.

---

## 5. Final audit

### Statistics (two independent reviewers, no access to design reasoning)

- **Correct as built:** core numerics matched independent implementations and NIST throughout.
- **Defects found and fixed: 33** (17 in the models/regression/survival half, 16 in the
  tests/effect-size half). Main themes:
  1. Confidence intervals for rank-biserial r had poor coverage (as low as 18% in strong-effect
     cases). They were redesigned as score intervals with placement/jackknife variance; coverage
     was simulated.
  2. The Hedges' g interval was scaled incorrectly.
  3. Guards against "constant data" depended on the unit of measurement, and values above about
     1e150 overflowed. Everything now computes on internally rescaled data.
  4. Rounding noise in paired differences was treated as data.
  5. Tiny tied samples got normal-approximation P values below the attainable minimum. They now
     use an exact permutation P (up to 6 per group).
  6. The Friedman Wilcoxon post-hoc disagreed with the app's own Wilcoxon test.
  7. Bartlett's test failed on exactly equal variances; Levene's test failed on data with a
     large offset.
  8. Factorial comparisons without an interaction now use the model's least-squares means.
  9. The test recommender mistook "Exposure" for an experiment column and gave a long
     repeated-measures table a three-way ANOVA.
  10. A bare `e` in user equations is now a parameter, not Euler's number.
  11. The median-survival upper limit is now "not reached" where the definition says so.
  12. Many plain-English messages and tooltips were corrected.
- Every defect has a failing-then-passing test in `tests/audit/`.

### Licensing (independent reviewer)

**Verdict: clear with conditions; no blockers.**

- No copyleft or unlicensed runtime dependency.
- No copied code or assets from any reference project. Checks used token shingles, function-level
  comparison, string literals and asset hashes over about 3,900 reference files.
- Fonts are all OFL-1.1; logo and icon are original.

Conditions and what was done:

| Condition | Action |
|---|---|
| Versions could drift at install time | Hash-checked lock files; launchers and CI install from them |
| Gate did not see binaries inside wheels or other platforms | Gate now scans bundled libraries and license texts on each CI platform; reviews recorded |
| Deliverable not defined | `tools/build_release.py` (allowlist; no tests, fixtures, audit or design records) |
| Notices inaccurate | Regenerated from the lock files |
| Typed-in published datasets in tests | The two most sensitive replaced by constructed data (D-030); the rest test-only, cited, excluded from releases |
| No end-user licence | **Open, needs counsel** (EULA) |
| LGPL module inside a Windows dependency of the MCP SDK | MCP SDK made an optional extra (D-031) |
| Process wording "clean-room" overstated | Corrected to "ideas-only study + similarity audit"; `_reference/` deleted |

Full report: `docs/audit/LICENSE_AUDIT_REPORT.md`. Release checklist:
`docs/COMMERCIAL_RELEASE_CHECKLIST.md`.

---

## 6. Every fallback taken (details in DECISIONS.md)

| What | Fallback | Ref |
|---|---|---|
| No GitHub repo at start | Built locally; pushed once you supplied `TorusPlotUnlimited` | D-001 |
| NIST site blocked | ANOVA files from SciPy's bundled copies; nonlinear files from the lmfit source package (both BSD-3, byte-identical to NIST copies); Longley assembled from statsmodels | D-017 |
| ROUT paper unreachable | Implemented from the published description; behaviour verified by simulation | D-021 |
| Ollama / Hugging Face model cards unreachable | Model licenses read from vendors' GitHub repositories | D-009 |
| Liberation Sans upstream download blocked | Files from the Debian package of the same release; checksums recorded | D-013 |
| `OpenBMB/MatPlotAgent` unreachable | Studied the public `thunlp/MatPlotAgent` (no license file: ideas only) | D-008 |
| Inkscape/Graphite unavailable | SVG validated with an XML parser, xmllint and structural checks | D-015 |
| scipy Dunnett non-deterministic | Own deterministic integration; scipy as cross-check | D-016 |
| lifelines / scikit-posthocs | Own implementations at runtime; the libraries are test-only cross-checks | D-020, D-029 |
| statannotations limited to seaborn plot types | Own bracket engine by default; statannotations optional | D-012 |
| Machine-level matplotlib settings leaked into goldens | Rendering isolated from system config; goldens regenerated (logged) | D-024 |
| MCP SDK pulls an LGPL module on Windows | MCP is an optional extra | D-031 |
| Usage limit stopped two fix agents mid-way | Work resumed from the saved state; all fixes completed and verified | n/a |
| WebView2 bootstrapper needs a download the owner must approve | Setup and app detect a missing runtime and explain it; bootstrapper bundled automatically once the file is supplied | D-045 |
| Hash generation for the desktop lock needs PyPI access | Exact pins without hashes (`requirements-desktop-lock.txt`); `licenses\bundle-inventory.json` records what shipped | OUTSTANDING.md |
| No CI job builds the installer | Built and install-tested on this PC only | OUTSTANDING.md |
| No code-signing certificate | Unsigned build, stated everywhere; signing steps in `docs/desktop/RELEASE.md` | D-043 |

---

## 7. Known limitations

- **Desktop app 0.2.0:** see OUTSTANDING.md (unsigned; untested on a second/clean PC and on
  Windows 10; four parity gaps with the browser app; image panels deferred).
- **Browser app not tried on a real Windows PC** by a person (CI Windows runners only). Please do one
  double-click test of `run_torusplot.bat` on your machine.
- **AI providers were never called for real**; only fakes. Expect some prompt tuning once you
  connect Ollama or a key. The MCP server was not tested with a real Claude Desktop / Claude
  Code client.
- **ROUT**: equation-level comparison with Motulsky & Brown (2006) still to do; simulated
  behaviour matches what the paper reports.
- **Exact rank-test P values with ties** only up to 6 values per group / 6 non-zero differences;
  above that the corrected normal approximation is used (never below the attainable minimum).
- Digitizer validated on clean synthetic images only.
- Published-example values were typed from memory and accepted only when the code reproduced
  them; a person with the printed sources should spot-check citations (`tests/fixtures/SOURCES.md`).
- Undo/redo only in the desktop app; no in-app data transforms; no Cox regression, random-slope mixed models or
  Bayesian methods.
- macOS is untested (add `macos-latest` to CI if you support it).

---

## 8. Top 5 next improvements

1. **Commercial readiness:** EULA (counsel), trademark search for "TorusPlot", and code-signing
   the desktop installer (steps in `docs/desktop/RELEASE.md`); then install it on a clean Windows 10
   and Windows 11 PC and close the four desktop parity gaps (`docs/desktop/PARITY.md`).
2. **Real-world AI validation:** connect Ollama (`qwen2.5:7b`, `granite3.2-vision`) and one cloud
   key, record real responses into the mock library, tune prompts, and measure match quality on
   a set of published-style figures.
3. **Usability pass with real users:** undo/redo, in-app transforms (log, normalise to control),
   drag-to-reorder groups, and saved personal style presets.
4. **Statistics breadth:** Cox proportional-hazards regression, linear mixed models for nested
   and longitudinal data, ROC and Bland-Altman, equivalence tests (TOST).
5. **Verification against printed sources:** confirm ROUT against the paper and check every
   published-example citation; add macOS to CI.

---

*This report describes engineering work and is not legal advice.*
