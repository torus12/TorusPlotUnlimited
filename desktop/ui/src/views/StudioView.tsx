/* eslint-disable @typescript-eslint/no-explicit-any */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FigureCanvas, sectionFor } from "../components/FigureCanvas";
import { Icon } from "../components/Icon";
import { NewFigureDialog } from "../components/NewFigure";
import { ResultView, type FullResult } from "../components/ResultView";
import { Badge, CommitInput, Field, Section, Seg, Switch, Swatches, fmtP } from "../components/ui";
import { useApp } from "../store";
import type { FigureDetail } from "../types";

const FONTS = ["Inter", "Liberation Sans", "Source Sans 3", "DejaVu Sans"];
const SIZES = [
  { label: "Single column", w: 89, h: 70 },
  { label: "1.5 column", w: 120, h: 90 },
  { label: "Double column", w: 183, h: 110 },
  { label: "Slide 16:9", w: 254, h: 143 },
];
const CATEGORICAL = ["bar", "scatter", "box", "violin", "box_violin", "beeswarm", "superplot", "estimation", "paired", "grouped_bar", "stacked_bar"];


export function slugOf(name: string): string {
  return name.replace(/[^A-Za-z0-9_\-]+/g, "_").replace(/^_+|_+$/g, "");
}

/** The colour each group is actually drawn with, read from the rendered (sanitised) SVG. */
function groupColors(svg: string, groups: string[]): Record<string, string> {
  const out: Record<string, string> = {};
  if (!groups.length) return out;
  const doc = new DOMParser().parseFromString(svg, "image/svg+xml");
  for (const g of groups) {
    const slug = slugOf(g);
    for (const kind of ["bar", "box", "violin", "points", "line", "curve", "km-curve", "hist", "density"]) {
      const el = doc.querySelector(`[data-gid="${kind}-${CSS.escape(slug)}"]`);
      if (!el) continue;
      const styled = [el, ...Array.from(el.querySelectorAll("[style]"))];
      for (const e of styled) {
        const st = e.getAttribute("style") ?? "";
        const m = /(?:^|;)\s*fill:\s*(#[0-9a-fA-F]{6})/.exec(st) ?? /(?:^|;)\s*stroke:\s*(#[0-9a-fA-F]{6})/.exec(st);
        if (m) { out[g] = m[1]; break; }
      }
      if (out[g]) break;
    }
  }
  return out;
}

function useFigureOps() {
  const { figure, setFigure, run } = useApp();
  const restyle = useCallback(async (changes: Record<string, unknown>) => {
    if (!figure) return;
    const r = await run<{ figure: FigureDetail }>("figure.restyle", { name: figure.name, changes }, { label: "Rendering" });
    if (r) setFigure(r.figure);
  }, [figure, run, setFigure]);
  const update = useCallback(async (mutate: (spec: any) => void, label: string) => {
    if (!figure) return;
    const spec = JSON.parse(JSON.stringify(figure.spec));
    mutate(spec);
    const r = await run<{ figure: FigureDetail }>("figure.update", { name: figure.name, spec, label }, { label: "Rendering" });
    if (r) setFigure(r.figure);
  }, [figure, run, setFigure]);
  return { restyle, update };
}

function Slider({ label, value, min, max, step, onCommit, fmt }: {
  label: string; value: number; min: number; max: number; step: number; onCommit: (v: number) => void; fmt?: (v: number) => string;
}) {
  const [v, setV] = useState(value);
  useEffect(() => setV(value), [value]);
  return (
    <div className="field">
      <label>{label}<span className="grow" /><span className="muted">{fmt ? fmt(v) : v}</span></label>
      <input type="range" min={min} max={max} step={step} value={v} style={{ accentColor: "var(--focus)" }}
        onChange={(e) => setV(Number(e.target.value))}
        onPointerUp={() => v !== value && onCommit(v)} onKeyUp={() => v !== value && onCommit(v)} />
    </div>
  );
}

function ColorPick({ value, onCommit }: { value: string; onCommit: (v: string) => void }) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const fn = () => onCommit(el.value);
    el.addEventListener("change", fn);
    return () => el.removeEventListener("change", fn);
  }, [onCommit]);
  return <input ref={ref} type="color" className="color-input" defaultValue={value} key={value} />;
}

function Inspector({ groups }: { groups: string[] }) {
  const app = useApp();
  const { figure, boot, selection, state, toast, setSelection } = app;
  const { restyle, update } = useFigureOps();
  const [tab, setTab] = useState<"design" | "stats" | "layers">("design");
  useEffect(() => {
    if (selection.section === "stats") setTab("stats");
    else if (selection.section) setTab("design");
  }, [selection]);

  const layers = useMemo(() => {
    if (!figure) return [];
    const seen = new Set<string>();
    const out: { gid: string; label: string; section: string }[] = [];
    for (const m of figure.svg.matchAll(/data-gid="([^"]+)"/g)) {
      const gid = m[1];
      const sec = sectionFor(gid);
      if (!sec || seen.has(gid) || /^(xtick|ytick|matplotlib)/.test(gid)) continue;
      seen.add(gid);
      out.push({ gid, label: sec.label, section: sec.section });
    }
    return out;
  }, [figure]);

  if (!figure || !boot) return <div className="panel-body"><div className="note" style={{ padding: 12 }}>Select a figure to edit it.</div></div>;
  const spec = figure.spec;
  const style = spec.style ?? {};
  const presetInfo = boot.styles.presets.find((p) => p.name === style.preset);
  const curPalette = typeof style.palette === "string" ? style.palette : presetInfo?.palette;
  const w = spec.layout?.width_mm ?? figure.size_mm?.[0] ?? presetInfo?.width_mm;
  const h = spec.layout?.height_mm ?? figure.size_mm?.[1] ?? presetInfo?.height_mm;
  const flash = (id: string) => (selection.section === id ? selection.gid ?? id : undefined);
  const categorical = CATEGORICAL.includes(spec.plot_type);
  const ann: any[] = spec.annotations ?? [];
  const tableResults = (state?.results ?? []).filter((r) => r.table === spec.data?.table);
  const attached = new Set(ann.map((a) => a.stat_result_id));
  const drawn = groupColors(figure.svg, groups);

  return (
    <>
      <div className="insp-tabs">
        <button className={tab === "design" ? "on" : ""} onClick={() => setTab("design")}>Design</button>
        <button className={tab === "stats" ? "on" : ""} onClick={() => setTab("stats")}>Statistics{figure.results.length ? ` (${figure.results.length})` : ""}</button>
        <button className={tab === "layers" ? "on" : ""} onClick={() => setTab("layers")}>Layers</button>
      </div>
      <div className="panel-body" style={{ padding: "4px 8px 20px" }}>
        {tab === "design" && (
          <>
            <div className="lock-note"><Icon name="info" /><span>Design changes never alter data or results. Every edit can be undone (Ctrl+Z).</span></div>
            <Section id="size" title="Figure" flash={flash("size")}>
              <Field label="Style preset" hint={presetInfo?.description}>
                <select className="select" value={style.preset} onChange={(e) => restyle({ style_preset: e.target.value })}>
                  {boot.styles.presets.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
                </select>
              </Field>
              <div className="grid2">
                <Field label="Width"><CommitInput value={w} unit="mm" type="number" onCommit={(v) => v && restyle({ width_mm: Number(v) })} /></Field>
                <Field label="Height"><CommitInput value={h} unit="mm" type="number" onCommit={(v) => v && restyle({ height_mm: Number(v) })} /></Field>
              </div>
              <div className="chips" style={{ marginBottom: 10 }}>
                {SIZES.map((s) => (
                  <button key={s.label} className={`chip ${w === s.w && h === s.h ? "on" : ""}`}
                    onClick={() => restyle({ width_mm: s.w, height_mm: s.h })}>{s.label}</button>
                ))}
              </div>
              <div className="grid2">
                <Field label="Font">
                  <select className="select" value={style.font_family ?? presetInfo?.font_family ?? ""} onChange={(e) => restyle({ font_family: e.target.value })}>
                    {FONTS.map((f) => <option key={f} value={f}>{f}</option>)}
                  </select>
                </Field>
                <Field label="Base size"><CommitInput value={style.font_size ?? presetInfo?.font_size} unit="pt" type="number" onCommit={(v) => v && restyle({ font_size: Number(v) })} /></Field>
              </div>
            </Section>

            <Section id="labels" title="Text" flash={flash("labels")}>
              <Field label="Title"><CommitInput value={spec.title ?? ""} placeholder="No title (recommended for journals)" onCommit={(v) => restyle({ title: v })} /></Field>
              <Field label="X-axis title"><CommitInput value={spec.axes?.x?.label ?? ""} placeholder="Automatic" onCommit={(v) => restyle({ x_label: v })} /></Field>
              <Field label="Y-axis title" hint="Include units, e.g. “Diameter (nm)”."><CommitInput value={spec.axes?.y?.label ?? ""} placeholder="Automatic" onCommit={(v) => restyle({ y_label: v })} /></Field>
            </Section>

            <Section id="colors" title="Colour" flash={flash("colors")}>
              <div style={{ display: "grid", gap: 2, maxHeight: 220, overflow: "auto", marginBottom: 8 }}>
                {boot.styles.palettes.map((p) => (
                  <div key={p.name} className={`palette-row ${curPalette === p.name ? "on" : ""}`} onClick={() => restyle({ palette: p.name })}>
                    <Swatches colors={p.colors} n={6} />
                    <span className="pn">{p.name}</span>
                    {p.name === "Okabe-Ito" && <span className="badge info" title="Distinguishable with common colour-vision deficiencies">CVD-safe</span>}
                  </div>
                ))}
              </div>
              {groups.length > 0 && (
                <>
                  <div className="label" style={{ margin: "6px 0" }}>Per-group colours</div>
                  {groups.map((g) => {
                    const custom = style.colors?.[g];
                    const hot = !!selection.group && selection.group === slugOf(g);
                    return (
                      <div key={g} className="layer" style={hot ? { background: "var(--accent-soft)" } : undefined}>
                        <ColorPick value={custom ?? drawn[g] ?? "#888888"} onCommit={(c) => restyle({ colors: { [g]: c } })} />
                        <span className="ln">{g}</span>
                        {custom
                          ? <button className="btn ghost sm" onClick={() => update((s) => { delete s.style.colors[g]; }, `Reset colour of ${g}`)}>Reset</button>
                          : <span className="xs muted">palette</span>}
                      </div>
                    );
                  })}
                </>
              )}
            </Section>

            <Section id="series" title="Data marks" flash={flash("series")}>
              {(categorical || ["xy", "dose_response"].includes(spec.plot_type)) && spec.plot_type !== "stacked_bar" && (
                <div className="grid2">
                  {spec.plot_type !== "paired" && (
                    <Field label="Error bars">
                      <select className="select" defaultValue="" onChange={(e) => e.target.value && restyle({ error_bars: e.target.value })}>
                        <option value="" disabled>Change…</option>
                        {boot.styles.error_bars.map((x) => <option key={x} value={x}>{({ sem: "Mean ± SEM", sd: "Mean ± SD", ci95: "95% CI", range: "Range", iqr: "Median + IQR", none: "None" } as Record<string, string>)[x] ?? x}</option>)}
                      </select>
                    </Field>
                  )}
                  <Field label="Points">
                    <select className="select" defaultValue="" onChange={(e) => e.target.value && restyle({ points: e.target.value })}>
                      <option value="" disabled>Change…</option>
                      {boot.styles.points.map((x) => <option key={x} value={x}>{({ jitter: "Jittered", beeswarm: "Beeswarm", plain: "Aligned", none: "Hidden" } as Record<string, string>)[x] ?? x}</option>)}
                    </select>
                  </Field>
                </div>
              )}
              {["bar", "grouped_bar", "stacked_bar"].includes(spec.plot_type) && (
                <>
                  <Slider label="Bar width" value={style.bar_width ?? 0.6} min={0.2} max={1} step={0.05} onCommit={(v) => restyle({ style_overrides: { bar_width: v } })} />
                  <Slider label="Bar opacity" value={style.bar_alpha ?? 0.85} min={0.1} max={1} step={0.05} onCommit={(v) => restyle({ style_overrides: { bar_alpha: v } })} />
                  <Switch label="Outlined (hollow) bars" checked={style.bar_fill === false} onChange={(v) => restyle({ style_overrides: { bar_fill: !v } })} />
                </>
              )}
              <Slider label="Point size" value={style.point_size ?? 4} min={1} max={12} step={0.5} onCommit={(v) => restyle({ style_overrides: { point_size: v } })} fmt={(v) => `${v} pt`} />
              <Slider label="Point opacity" value={style.point_alpha ?? 0.8} min={0.1} max={1} step={0.05} onCommit={(v) => restyle({ style_overrides: { point_alpha: v } })} />
              <Field label="Point colour">
                <Seg value={style.point_color_mode ?? "group"} onChange={(v) => restyle({ style_overrides: { point_color_mode: v } })}
                  options={[{ value: "group", label: "Group" }, { value: "dark", label: "Darker" }, { value: "black", label: "Black" }, { value: "white", label: "White" }]} />
              </Field>
              <Slider label="Line width" value={style.line_width ?? 1} min={0.25} max={4} step={0.25} onCommit={(v) => restyle({ style_overrides: { line_width: v } })} fmt={(v) => `${v} pt`} />
            </Section>

            <Section id="axes" title="Axes" flash={flash("axes")}>
              <div className="grid2">
                <Field label="Y scale">
                  <select className="select" value={spec.axes?.y?.scale ?? "auto"} onChange={(e) => restyle({ y_scale: e.target.value })}>
                    {boot.styles.axis_scales.map((x) => <option key={x} value={x}>{x}</option>)}
                  </select>
                </Field>
                {!categorical && (
                  <Field label="X scale">
                    <select className="select" value={spec.axes?.x?.scale ?? "auto"} onChange={(e) => restyle({ x_scale: e.target.value })}>
                      {boot.styles.axis_scales.map((x) => <option key={x} value={x}>{x}</option>)}
                    </select>
                  </Field>
                )}
              </div>
              <div className="grid2">
                <Field label="Y minimum"><CommitInput value={spec.axes?.y?.min} type="number" placeholder="auto" onCommit={(v) =>
                  v === "" ? update((s) => { delete s.axes.y.min; }, "Automatic Y minimum") : restyle({ y_min: Number(v) })} /></Field>
                <Field label="Y maximum"><CommitInput value={spec.axes?.y?.max} type="number" placeholder="auto" onCommit={(v) =>
                  v === "" ? update((s) => { delete s.axes.y.max; }, "Automatic Y maximum") : restyle({ y_max: Number(v) })} /></Field>
              </div>
              {categorical && spec.axes?.y?.min != null && spec.axes.y.min > 0 && ["bar", "grouped_bar", "stacked_bar"].includes(spec.plot_type) && (
                <div className="check-row"><Badge level="warn" /><span className="xs">Bars that do not start at zero exaggerate differences. Preflight will flag this.</span></div>
              )}
              <Field label="Visible spines">
                <div className="chips">
                  {(["left", "bottom", "top", "right"] as const).map((sp) => {
                    const cur: string[] = style.spines ?? ["left", "bottom"];
                    const on = cur.includes(sp);
                    return <button key={sp} className={`chip ${on ? "on" : ""}`} onClick={() =>
                      restyle({ style_overrides: { spines: on ? cur.filter((x) => x !== sp) : [...cur, sp] } })}>{sp}</button>;
                  })}
                </div>
              </Field>
              <Field label="Tick direction">
                <Seg value={style.tick_direction ?? "out"} onChange={(v) => restyle({ style_overrides: { tick_direction: v } })}
                  options={[{ value: "out", label: "Out" }, { value: "in", label: "In" }, { value: "inout", label: "Cross" }]} />
              </Field>
              <Switch label="Grid lines" checked={!!style.grid} onChange={(v) => restyle({ style_overrides: { grid: v } })} />
              <Switch label="Line at zero" checked={!!spec.axes?.zero_line} onChange={(v) => update((s) => { s.axes.zero_line = v; }, v ? "Show zero line" : "Hide zero line")} />
              {categorical && <Switch label="Horizontal layout" checked={spec.layout?.orientation === "horizontal"}
                onChange={(v) => update((s) => { s.layout = { ...(s.layout ?? {}), orientation: v ? "horizontal" : "vertical" }; }, "Change orientation")} />}
            </Section>

            <Section id="legend" title="Legend" flash={flash("legend")} defaultOpen={false}>
              <Field label="Show">
                <Seg value={spec.legend?.show == null ? "auto" : spec.legend.show ? "on" : "off"} onChange={(v) =>
                  update((s) => { s.legend = { ...(s.legend ?? {}), show: v === "auto" ? null : v === "on" }; if (s.legend.show == null) delete s.legend.show; }, "Legend visibility")}
                  options={[{ value: "auto", label: "Auto" }, { value: "on", label: "On" }, { value: "off", label: "Off" }]} />
              </Field>
              <Field label="Position">
                <select className="select" value={spec.legend?.position ?? "best"} onChange={(e) => restyle({ legend_position: e.target.value })}>
                  {boot.styles.legend_positions.map((x) => <option key={x} value={x}>{x}</option>)}
                </select>
              </Field>
              <Switch label="Frame" checked={!!spec.legend?.frame} onChange={(v) => update((s) => { s.legend = { ...(s.legend ?? {}), frame: v }; }, "Legend frame")} />
            </Section>
          </>
        )}

        {tab === "stats" && (
          <>
            <div className="lock-note"><Icon name="info" /><span>Annotations are drawn from engine results by ID. Stars and P values cannot be typed by hand.</span></div>
            {figure.results.length === 0 && <div className="note" style={{ padding: "6px 4px" }}>No statistics on this figure yet.</div>}
            {ann.map((a, i) => {
              const r = figure.results.find((x) => x.id === a.stat_result_id);
              return (
                <Section key={a.stat_result_id + i} id={`stats-${i}`} title={<>{r?.test_name ?? a.stat_result_id}{r?.stale && <Badge level="warn">STALE</Badge>}</>} flash={i === 0 ? flash("stats") : undefined}>
                  <div className="small" style={{ marginBottom: 8 }}>{r?.summary}</div>
                  {r && <div className="xs muted" style={{ marginBottom: 8 }}>P = {fmtP(r.p_value)} · {r.comparisons.length} comparisons</div>}
                  {a.kind === "brackets" && (
                    <>
                      <Field label="Label format">
                        <select className="select" value={a.format ?? "stars"} onChange={(e) => update((s) => { s.annotations[i].format = e.target.value; }, "Annotation format")}>
                          {boot.styles.annotation_formats.map((x) => <option key={x} value={x}>{({ stars: "Stars (* ** ***)", p: "P = 0.0123", p_short: "P < 0.05 style", stars_p: "Stars + P" } as Record<string, string>)[x] ?? x}</option>)}
                        </select>
                      </Field>
                      <Field label="Which comparisons">
                        <Seg value={Array.isArray(a.comparisons) ? "custom" : a.comparisons ?? "all"} onChange={(v) => v !== "custom" && update((s) => { s.annotations[i].comparisons = v; }, "Choose comparisons")}
                          options={[{ value: "all", label: "All" }, { value: "significant", label: "Significant only" }, ...(Array.isArray(a.comparisons) ? [{ value: "custom", label: "Custom" }] : [])]} />
                      </Field>
                      <Switch label="Show “ns” brackets" checked={a.show_ns !== false} onChange={(v) => update((s) => { s.annotations[i].show_ns = v; }, "Toggle ns")} />
                      <Field label="Star scale">
                        <Seg value={a.star_style ?? "four"} onChange={(v) => update((s) => { s.annotations[i].star_style = v; }, "Star scale")}
                          options={[{ value: "four", label: "**** (P<0.0001)" }, { value: "three", label: "*** max" }]} />
                      </Field>
                    </>
                  )}
                  {a.kind === "summary_text" && (
                    <Field label="Position">
                      <select className="select" value={a.position ?? "top left"} onChange={(e) => update((s) => { s.annotations[i].position = e.target.value; }, "Annotation position")}>
                        {["top left", "top right", "bottom left", "bottom right"].map((x) => <option key={x}>{x}</option>)}
                      </select>
                    </Field>
                  )}
                  <button className="btn ghost sm danger" onClick={() => update((s) => { s.annotations.splice(i, 1); }, "Remove statistics annotation")}>
                    <Icon name="trash" /> Remove from figure
                  </button>
                </Section>
              );
            })}
            {tableResults.filter((r) => !attached.has(r.id) && !r.stale).length > 0 && (
              <Section id="stats-add" title="Add statistics">
                {tableResults.filter((r) => !attached.has(r.id) && !r.stale).map((r) => (
                  <div key={r.id} className="layer">
                    <Icon name="result" />
                    <span className="ln">{r.test_name}<div className="xs muted">{r.summary}</div></span>
                    <button className="btn sm" onClick={async () => {
                      const brackets = categorical && r.comparisons > 0;
                      await update((s) => {
                        s.annotations = [...(s.annotations ?? []), brackets
                          ? { stat_result_id: r.id, kind: "brackets", comparisons: "all", format: "stars" }
                          : { stat_result_id: r.id, kind: "summary_text" }];
                      }, `Add ${r.test_name}`);
                    }}>Add</button>
                  </div>
                ))}
              </Section>
            )}
            {tableResults.length === 0 && (
              <button className="btn block mt" onClick={() => app.setMode("analyze")}><Icon name="analyze" /> Run an analysis on “{spec.data?.table}”</button>
            )}
          </>
        )}

        {tab === "layers" && (
          <>
            <div className="note" style={{ padding: "8px 4px 2px" }}>Elements of the rendered figure. Click one to select it on the canvas and jump to its settings.</div>
            {layers.map((l) => (
              <div key={l.gid} className="layer" style={{ cursor: "pointer", background: selection.gid === l.gid ? "var(--accent-soft)" : undefined }}
                onClick={() => { const s = sectionFor(l.gid); setSelection({ gid: l.gid, section: s?.section, group: s?.group }); }}>
                <Icon name={l.section === "stats" ? "result" : l.section === "labels" ? "design" : l.section === "axes" ? "figure" : "layers"} />
                <span className="ln">{l.label}</span>
                <span className="xs muted">{l.section}</span>
              </div>
            ))}
            <div className="divider" />
            <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
              <button className="btn sm" onClick={() => { navigator.clipboard?.writeText(JSON.stringify(spec, null, 1)); toast("Figure spec copied as JSON", "ok"); }}><Icon name="copy" /> Copy spec</button>
            </div>
          </>
        )}
      </div>
    </>
  );
}

function ResultStrip() {
  const { figure, run, state } = useApp();
  const [open, setOpen] = useState(true);
  const [tab, setTab] = useState(0);
  const [full, setFull] = useState<FullResult | null>(null);
  const results = figure?.results ?? [];
  const cur = results[Math.min(tab, results.length - 1)];
  useEffect(() => {
    if (!cur || !open) { setFull(null); return; }
    run<FullResult>("stats.result", { result_id: cur.id }, { quiet: true }).then((r) => setFull(r ?? null));
  }, [cur?.id, open, run, state]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!results.length) return null;
  return (
    <div className="result-strip" style={open ? undefined : { maxHeight: 37 }}>
      <div className="tabs">
        {results.map((r, i) => (
          <button key={r.id} className={i === tab && open ? "on" : ""} onClick={() => { setTab(i); setOpen(true); }}>
            {r.test_name} {r.stale ? <Badge level="warn">STALE</Badge> : <span className="muted xs">P {fmtP(r.p_value)}</span>}
          </button>
        ))}
        <span className="grow" />
        <button className="icon-btn sm" onClick={() => setOpen(!open)} title={open ? "Collapse" : "Expand"}><Icon name={open ? "down" : "up"} size={14} /></button>
      </div>
      {open && full && <div className="body"><ResultView result={full} stale={cur?.stale} compact /></div>}
    </div>
  );
}

export function StudioInspector() {
  const { figure, run } = useApp();
  const [groups, setGroups] = useState<string[]>([]);
  const table = figure?.spec?.data?.table;
  useEffect(() => {
    if (!table) { setGroups([]); return; }
    run<{ names: Record<string, any> }>("stats.analyses", { table }, { quiet: true }).then((a) => {
      const n = a?.names ?? {};
      setGroups(n.groups ?? n.series ?? n.column_levels ?? []);
    });
  }, [table, run]);
  return <Inspector groups={groups} />;
}

export function StudioView() {
  const app = useApp();
  const { figure, figureName, state, openFigure, selection, setSelection, setMode, table } = app;
  const [newFig, setNewFig] = useState(false);

  useEffect(() => {
    const fn = (e: KeyboardEvent) => { if (e.key === "Escape") setSelection({}); };
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, [setSelection]);

  if (!figure) {
    return (
      <div className="main">
        <div className="artboard" style={{ display: "grid", placeItems: "center" }}>
          <div className="empty-art">
            <Icon name="design" size={36} />
            <h3 style={{ marginTop: 10, color: "var(--text)" }}>{figureName ? "Rendering…" : state?.figures.length ? "Choose a figure" : "No figures yet"}</h3>
            {!figureName && state?.figures.length ? (
              <div style={{ display: "grid", gap: 6, marginTop: 10 }}>
                {state.figures.map((f) => <button key={f.name} className="btn" onClick={() => openFigure(f.name)}>{f.name} · {f.label}</button>)}
              </div>
            ) : !figureName ? (
              <>
                <p>Create a figure from a data table. Statistics can be attached from any result computed on it.</p>
                {state?.tables.length
                  ? <button className="btn primary" onClick={() => setNewFig(true)}><Icon name="plus" /> New figure from “{table}”</button>
                  : <button className="btn primary" onClick={() => setMode("data")}><Icon name="data" /> Add data first</button>}
              </>
            ) : <span className="spinner" />}
          </div>
        </div>
        {newFig && table && <NewFigureDialog table={table} onClose={() => setNewFig(false)} />}
      </div>
    );
  }

  const [wPt, hPt] = (() => {
    const m = /viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"/.exec(figure.svg);
    return m ? [Number(m[1]), Number(m[2])] : [252, 198];
  })();

  return (
    <div className="main">
      <FigureCanvas svg={figure.svg} widthPt={wPt} heightPt={hPt} interactive fitKey={figure.name}
        selectedGid={selection.gid}
        onSelect={(gid) => {
          if (!gid) { setSelection({}); return; }
          const s = sectionFor(gid);
          setSelection({ gid, section: s?.section, group: s?.group });
        }}
        toolbar={<>
          <select className="select" style={{ width: 180, height: 28 }} value={figure.name} onChange={(e) => openFigure(e.target.value)}>
            {state?.figures.map((f) => <option key={f.name} value={f.name}>{f.name}</option>)}
          </select>
          <span className="meta" style={{ marginLeft: 8 }}>{figure.label} · {figure.spec.data?.table}</span>
          {figure.warnings.length > 0 && <span className="badge warn" style={{ marginLeft: 8 }} title={figure.warnings.join("\n")}>{figure.warnings.length} warning{figure.warnings.length > 1 ? "s" : ""}</span>}
          <span className="sep" style={{ marginLeft: 8 }} />
          <button className="btn ghost sm" onClick={() => setNewFig(true)}><Icon name="plus" /> New</button>
          <button className="btn ghost sm" onClick={() => setMode("lab")}><Icon name="lab" /> Variants</button>
          <button className="btn ghost sm" onClick={() => setMode("export")}><Icon name="export" /> Export</button>
        </>}
        footer={<ResultStrip />}
      />
      {newFig && <NewFigureDialog table={figure.spec.data?.table ?? table ?? ""} onClose={() => setNewFig(false)} />}
    </div>
  );
}
