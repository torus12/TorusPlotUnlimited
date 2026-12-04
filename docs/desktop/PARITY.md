# Feature parity: TorusPlot Studio (desktop) vs the Streamlit browser app

Both front ends drive the **same engine** (`torusplot.mcp_server.session.TorusSession`,
`torusplot.stats`, `torusplot.plot`, `torusplot.export`), so statistics, figures and exports are
identical. The Streamlit app stays available as a fallback (DECISIONS.md D-046) until desktop
parity is confirmed on users' PCs.

Status: **Yes** = implemented and exercised (test or recorded manual check), **Partial**,
**No** = not in the desktop app yet (use the browser app), **Desktop only**.

| Area | Feature | Browser app | Desktop | Evidence / note |
|---|---|---|---|---|
| Data | Paste cells from Excel or another program, table type detection | Yes | Yes | `test_api.py::test_replacing_a_table...` |
| Data | Import CSV / TSV / XLSX | Yes | Yes | frozen self-test step "import Excel file" |
| Data | Synthetic samples (14) | Yes | Yes, plus 14 guided recipes | `examples/README.md` |
| Data | Exclude / restore flagged values (with audit log) | Yes | **No** | Outlier tests flag values in both; excluding them is browser-only for now |
| Data | Long-format view of a table | Yes | **No** | |
| Data | Digitize a published plot into an APPROXIMATE table | Yes | **No** | Engine ready (`torusplot.ai.digitize`); desktop UI not built |
| Data | Read-only data grid with paging | basic | Yes | |
| Analyze | Test recommendation with assumption checks, alternatives | Yes | Yes | self-test "recommend test" |
| Analyze | All registered analyses with parameters | Yes | Yes | same registry (`stats.analyses`) |
| Analyze | Confirm before running a non-recommended method or on approximate data | Partial (approximate data) | Yes | D-036 |
| Analyze | Result view: statistic, P, effect sizes with CI, comparisons, ANOVA table, assumptions, methods text, citations | Yes | Yes | |
| Analyze | Power and sample size (t tests, one-way ANOVA) | Yes | Yes | `test_api.py::test_power_calculator...` |
| Analyze | Delete a result | Yes | **No (by design)** | Desktop results are append-only (D-036); replacing data marks them STALE |
| Figures | All plot types for each table kind | Yes | Yes | same `plot_types_for` |
| Figures | Statistics brackets / summary text from results | Yes | Yes | Studio > Statistics tab |
| Figures | Presets, palettes, per-group colours, fonts, sizes in mm | Yes | Yes | Studio > Design tab |
| Figures | Click a mark to edit it (artboard selection) | No | **Desktop only** | D-034 |
| Figures | Undo / redo (100 steps) | No | **Desktop only** | `test_api.py::test_restyle_allowlist_and_undo_redo` |
| Figures | Colour-blind simulation preview | Yes | **Partial** | Desktop shows the CVD-safe badge and preflight check, not simulated images |
| AI | Describe a figure in words (provider or offline demo) | Yes | Yes | self-test "offline AI demo" |
| AI | Match the style of a reference image | Yes | Yes | self-test "reference style matching" |
| AI | Copy prompt for any chatbot / paste its answer | Yes | Yes | `test_api.py::test_outside_prompt...`, `test_pasted_answers...` |
| AI | 4-8 deterministic design directions with locked science | No | **Desktop only** | D-035, `test_variants.py` |
| AI | Before/after proposal preview, apply as one undo step | No | **Desktop only** | |
| AI | "Test the provider" button in Settings | Yes | **No** | Errors are reported on first use instead |
| AI | Keys stored encrypted (DPAPI) | session only | Yes | D-038 |
| Compose | Multi-panel layout, letters, sizes, shared legend/axes | Yes | Yes | self-test "compose figure panels" |
| Compose | Drag figures into grid cells, swap cells | No | **Desktop only** | |
| Compose | Image panels (photos, micrographs) | No | No | deferred |
| Export | SVG (editable text) / PDF / TIFF / PNG at 300-1200 dpi | Yes | Yes | self-test "export" |
| Export | Statistics report + methods paragraph | Yes | Yes | |
| Export | Preflight checklist | No | **Desktop only** | D-039 |
| Export | Manuscript package (all figures, report, methods, specs, provenance) | No | **Desktop only** | `test_api.py::test_export_and_manuscript_package` |
| Project | Save / open `.tplot`, recent projects | Yes | Yes | `test_save_and_open_with_spaces_and_unicode` |
| Project | Autosave and crash recovery | No | **Desktop only** | `test_autosave_and_recovery` |
| Project | Open a `.tplot` by double-click (file association) | No | **Desktop only** | install test |
| Shell | Command palette, keyboard shortcuts, light/dark themes, resizable panels | No | **Desktop only** | |
| Install | Python + launcher (needs internet on first start) | Yes | — | |
| Install | Windows installer / portable zip, no Python needed | — | Yes | install tests in FINAL_REPORT.md |

## Gaps to close before retiring the browser app

1. Exclude / restore flagged values from the Analyze view (engine: `Table.exclude`).
2. Digitize an image into an APPROXIMATE table (engine: `torusplot.ai.digitize`).
3. Simulated colour-vision preview in Studio (engine: `torusplot.plot.colorblind`).
4. "Test provider" in AI settings; long-format table view.
