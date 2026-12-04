/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useState } from "react";
import { FigureCanvas, viewBoxSize } from "../components/FigureCanvas";
import { Icon } from "../components/Icon";
import { CommitInput, Field, Section, Seg, Switch } from "../components/ui";
import { useApp } from "../store";
import type { CompositionDetail, ProjectState } from "../types";

const WIDTHS = [{ label: "Single (89 mm)", w: 89 }, { label: "1.5 (120 mm)", w: 120 }, { label: "Double (183 mm)", w: 183 }];
const LETTERS = ["A", "a", "(A)", "(a)", "1", "none"];

function letter(style: string, i: number): string {
  if (style === "none") return "";
  const n = style.includes("1") ? String(i + 1) : String.fromCharCode((style.includes("a") ? 97 : 65) + i);
  return style.startsWith("(") ? `(${n})` : n;
}

function NewComposition() {
  const { state, run, setState, openComposition, boot } = useApp();
  const [picked, setPicked] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [width, setWidth] = useState(183);
  const [labels, setLabels] = useState("A");
  const [shared, setShared] = useState(false);
  const [preset, setPreset] = useState("");
  const figures = state?.figures ?? [];
  const n = picked.length;
  const cols = n <= 1 ? 1 : n <= 4 ? 2 : 3;
  const rows = Math.max(1, Math.ceil(n / cols));

  const create = async () => {
    const taken = new Set([...(state?.figures ?? []).map((f) => f.name), ...(state?.compositions ?? []).map((c) => c.name)]);
    let nm = name.trim() || "Composition 1";
    let i = 1;
    while (taken.has(nm)) nm = `Composition ${++i}`;
    const r = await run<{ composition: CompositionDetail; state: ProjectState }>("compose.create", {
      name: nm, figures: picked, rows, cols, width_mm: width, panel_labels: labels, shared_legend: shared, style_preset: preset || null,
    }, { label: "Composing" });
    if (r) {
      setState(r.state);
      openComposition(r.composition.name);
    }
  };

  return (
    <div className="page narrow">
      <h1>Manuscript Composer</h1>
      <p className="lede">Arrange figures into a multi-panel figure with consistent lettering, spacing and style. Panels keep their own statistics and remain editable in Studio.</p>
      {figures.length === 0 ? <div className="card">Create at least one figure first.</div> : (
        <div className="two-col" style={{ gridTemplateColumns: "1fr 320px" }}>
          <div className="card">
            <h3>Panels, in reading order</h3>
            <div className="note">Click figures to add them; the order you click is the panel order.</div>
            <div style={{ display: "grid", gap: 5 }}>
              {figures.map((f) => {
                const idx = picked.indexOf(f.name);
                return (
                  <div key={f.name} className={`palette-row ${idx >= 0 ? "on" : ""}`}
                    onClick={() => setPicked(idx >= 0 ? picked.filter((x) => x !== f.name) : [...picked, f.name])}>
                    <span className="badge info" style={{ minWidth: 26, justifyContent: "center" }}>{idx >= 0 ? letter(labels === "none" ? "A" : labels, idx) : "·"}</span>
                    <span className="pn">{f.name}</span><span className="xs muted">{f.label}</span>
                  </div>
                );
              })}
            </div>
          </div>
          <div className="card">
            <Field label="Name"><input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="Composition 1" /></Field>
            <Field label="Width">
              <div className="chips">{WIDTHS.map((w) => <button key={w.w} className={`chip ${width === w.w ? "on" : ""}`} onClick={() => setWidth(w.w)}>{w.label}</button>)}</div>
            </Field>
            <Field label="Panel letters">
              <select className="select" value={labels} onChange={(e) => setLabels(e.target.value)}>{LETTERS.map((l) => <option key={l} value={l}>{l === "none" ? "None" : l}</option>)}</select>
            </Field>
            <Field label="Manuscript style (optional)" hint="Applies one preset to every panel inside this composition only.">
              <select className="select" value={preset} onChange={(e) => setPreset(e.target.value)}>
                <option value="">Keep each figure's style</option>
                {boot?.styles.presets.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
              </select>
            </Field>
            <Switch label="One shared legend" checked={shared} onChange={setShared} />
            <div className="note">{n ? `${rows} × ${cols} grid` : "Pick at least one figure."}</div>
            <button className="btn primary block" disabled={!n} onClick={create}><Icon name="compose" /> Compose</button>
          </div>
        </div>
      )}
    </div>
  );
}

export function ComposeView() {
  const app = useApp();
  const { composition, compositionName, openComposition, setComposition, state, run, setState, boot, toast, setMode } = app;
  const [creating, setCreating] = useState(false);
  const [drag, setDrag] = useState<string | null>(null);
  const [over, setOver] = useState<string | null>(null);

  useEffect(() => { if (compositionName) setCreating(false); }, [compositionName]);
  useEffect(() => {
    if (!compositionName && state?.compositions.length) openComposition(state.compositions[0].name);
  }, [compositionName, state, openComposition]);

  if (creating || !composition) {
    return (
      <div className="main" style={{ overflow: "auto" }}>
        {state?.compositions.length ? <div className="canvas-toolbar"><button className="btn ghost sm" onClick={() => setCreating(false)}>Back to {compositionName}</button></div> : null}
        <NewComposition />
      </div>
    );
  }

  const spec = composition.spec;
  const save = async (mut: (s: any) => void) => {
    const s = JSON.parse(JSON.stringify(spec));
    mut(s);
    const r = await run<{ composition: CompositionDetail }>("compose.update", { name: composition.name, spec: s }, { label: "Composing" });
    if (r) setComposition(r.composition);
  };
  const cellAt = (row: number, col: number) => spec.panels.findIndex((p: any) => p.row === row && p.col === col);
  const dropOn = (row: number, col: number, payload: string) => {
    save((s) => {
      const target = s.panels.findIndex((p: any) => p.row === row && p.col === col);
      if (payload.startsWith("cell:")) {
        const from = Number(payload.slice(5));
        const src = s.panels[from];
        if (target >= 0) { s.panels[target].row = src.row; s.panels[target].col = src.col; }
        src.row = row; src.col = col;
      } else {
        const fig = payload.slice(4);
        if (target >= 0) s.panels[target].figure = fig;
        else s.panels.push({ figure: fig, row, col, rowspan: 1, colspan: 1 });
      }
      s.panels.sort((a: any, b: any) => a.row - b.row || a.col - b.col);
    });
  };
  const [wPt, hPt] = viewBoxSize(composition.svg);

  const sideBar = (
    <div className="panel right" style={{ width: 300, borderLeft: "1px solid var(--border)", overflow: "auto" }}>
      <div className="panel-body" style={{ padding: "6px 8px 20px" }}>
        <Section id="grid" title="Layout">
          <div className="grid2">
            <Field label="Rows"><CommitInput type="number" value={spec.rows} onCommit={(v) => Number(v) >= 1 && save((s) => { s.rows = Number(v); s.panels = s.panels.filter((p: any) => p.row < s.rows); })} /></Field>
            <Field label="Columns"><CommitInput type="number" value={spec.cols} onCommit={(v) => Number(v) >= 1 && save((s) => { s.cols = Number(v); s.panels = s.panels.filter((p: any) => p.col < s.cols); })} /></Field>
          </div>
          <div className="compose-grid" style={{ gridTemplateColumns: `repeat(${spec.cols}, 1fr)` }}>
            {Array.from({ length: spec.rows * spec.cols }).map((_, k) => {
              const row = Math.floor(k / spec.cols), col = k % spec.cols;
              const idx = cellAt(row, col);
              const p = idx >= 0 ? spec.panels[idx] : null;
              const key = `${row}-${col}`;
              return (
                <div key={key} className={`cell ${p ? "filled" : ""} ${over === key ? "drop" : ""}`}
                  draggable={!!p} onDragStart={(e) => { e.dataTransfer.setData("text/plain", `cell:${idx}`); setDrag(`cell:${idx}`); }}
                  onDragOver={(e) => { e.preventDefault(); setOver(key); }} onDragLeave={() => setOver(null)}
                  onDrop={(e) => { e.preventDefault(); setOver(null); const d = e.dataTransfer.getData("text/plain") || drag; if (d) dropOn(row, col, d); setDrag(null); }}>
                  {p && <span className="letter">{p.label ?? letter(spec.panel_labels, idx)}</span>}
                  {p ? <><Icon name="figure" /><span style={{ textAlign: "center" }}>{p.figure}</span>
                    <button className="icon-btn sm" title="Remove panel" onClick={() => save((s) => { s.panels.splice(idx, 1); })}><Icon name="close" size={12} /></button></>
                    : <span>Drop a figure</span>}
                </div>
              );
            })}
          </div>
          <div className="note mt">Drag figures below into a cell; drag cells to swap panels.</div>
          {(state?.figures ?? []).map((f) => (
            <div key={f.name} className="drag-fig" draggable onDragStart={(e) => { e.dataTransfer.setData("text/plain", `fig:${f.name}`); setDrag(`fig:${f.name}`); }}>
              <Icon name="figure" /> {f.name}
            </div>
          ))}
        </Section>
        <Section id="size" title="Size & lettering">
          <div className="chips" style={{ marginBottom: 8 }}>{WIDTHS.map((w) => <button key={w.w} className={`chip ${spec.width_mm === w.w ? "on" : ""}`} onClick={() => save((s) => { s.width_mm = w.w; })}>{w.label}</button>)}</div>
          <div className="grid2">
            <Field label="Width"><CommitInput type="number" unit="mm" value={spec.width_mm} onCommit={(v) => v && save((s) => { s.width_mm = Number(v); })} /></Field>
            <Field label="Height"><CommitInput type="number" unit="mm" value={spec.height_mm} onCommit={(v) => v && save((s) => { s.height_mm = Number(v); })} /></Field>
          </div>
          <div className="grid2">
            <Field label="Column gap"><CommitInput type="number" unit="mm" value={spec.wspace_mm} onCommit={(v) => v !== "" && save((s) => { s.wspace_mm = Number(v); })} /></Field>
            <Field label="Row gap"><CommitInput type="number" unit="mm" value={spec.hspace_mm} onCommit={(v) => v !== "" && save((s) => { s.hspace_mm = Number(v); })} /></Field>
          </div>
          <Field label="Panel letters">
            <select className="select" value={spec.panel_labels} onChange={(e) => save((s) => { s.panel_labels = e.target.value; })}>{LETTERS.map((l) => <option key={l} value={l}>{l === "none" ? "None" : l}</option>)}</select>
          </Field>
          <Field label="Letter weight">
            <Seg value={spec.panel_label_weight ?? "bold"} onChange={(v) => save((s) => { s.panel_label_weight = v; })} options={[{ value: "bold", label: "Bold" }, { value: "normal", label: "Regular" }]} />
          </Field>
          <Switch label="One shared legend" checked={!!spec.shared_legend} onChange={(v) => save((s) => { s.shared_legend = v; })} />
          {spec.shared_legend && (
            <Field label="Legend position">
              <Seg value={spec.legend_position ?? "bottom"} onChange={(v) => save((s) => { s.legend_position = v; })} options={[{ value: "bottom", label: "Bottom" }, { value: "top", label: "Top" }, { value: "right", label: "Right" }]} />
            </Field>
          )}
          <Field label="Shared axes">
            <div className="grid2">
              <select className="select" value={spec.share_y ?? "none"} onChange={(e) => save((s) => { s.share_y = e.target.value; })}>
                {["none", "row", "col", "all"].map((x) => <option key={x} value={x}>Y: {x}</option>)}
              </select>
              <select className="select" value={spec.share_x ?? "none"} onChange={(e) => save((s) => { s.share_x = e.target.value; })}>
                {["none", "row", "col", "all"].map((x) => <option key={x} value={x}>X: {x}</option>)}
              </select>
            </div>
          </Field>
        </Section>
        <Section id="style" title="Manuscript style">
          <Field label="Preset for every panel" hint="Applies inside this composition only.">
            <select className="select" value={spec.style_preset ?? ""} onChange={(e) => save((s) => { s.style_preset = e.target.value || null; if (!s.style_preset) delete s.style_preset; })}>
              <option value="">Keep each figure's style</option>
              {boot?.styles.presets.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
            </select>
          </Field>
          <div className="note">To make the panel figures themselves consistent (palette, font), apply a style to every figure in the project:</div>
          <div className="row">
            <select className="select grow" id="applyPalette" defaultValue="">
              <option value="" disabled>Palette…</option>
              {boot?.styles.palettes.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
            </select>
            <button className="btn sm" onClick={async () => {
              const el = document.getElementById("applyPalette") as HTMLSelectElement;
              if (!el.value) return;
              const figs = Array.from(new Set(spec.panels.map((p: any) => p.figure)));
              const s = await run<ProjectState>("style.apply_all", { palette: el.value, figures: figs }, { label: "Restyling panels" });
              if (s) { setState(s); openComposition(composition.name); toast(`Applied ${el.value} to ${figs.length} figures — Ctrl+Z to undo`, "ok"); }
            }}>Apply to panels</button>
          </div>
        </Section>
      </div>
    </div>
  );

  return (
    <div className="main" style={{ flexDirection: "row" }}>
      <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column" }}>
        <FigureCanvas svg={composition.svg} widthPt={wPt} heightPt={hPt} fitKey={composition.name}
          toolbar={<>
            <select className="select" style={{ width: 180, height: 28 }} value={composition.name} onChange={(e) => openComposition(e.target.value)}>
              {state?.compositions.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
            </select>
            <span className="meta" style={{ marginLeft: 8 }}>{spec.panels.length} panels · {spec.rows}×{spec.cols}</span>
            {composition.warnings.length > 0 && <span className="badge warn" style={{ marginLeft: 8 }} title={composition.warnings.join("\n")}>{composition.warnings.length} warnings</span>}
            <span className="sep" style={{ marginLeft: 8 }} />
            <button className="btn ghost sm" onClick={() => setCreating(true)}><Icon name="plus" /> New</button>
            <button className="btn ghost sm" onClick={() => setMode("export")}><Icon name="export" /> Export</button>
          </>} />
      </div>
      {sideBar}
    </div>
  );
}
