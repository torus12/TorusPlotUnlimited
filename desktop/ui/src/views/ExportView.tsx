/* eslint-disable @typescript-eslint/no-explicit-any */
import { useCallback, useEffect, useState } from "react";
import { basename } from "../actions";
import { SvgThumb } from "../components/FigureCanvas";
import { Icon } from "../components/Icon";
import { Badge, Field, Seg, Switch } from "../components/ui";
import { useApp } from "../store";
import type { PreflightCheck } from "../types";

interface Preflight { name: string; kind: string; checks: PreflightCheck[]; summary: Record<string, number> }
interface ExportOut {
  folder: string; files: { format: string; path: string; size_bytes: number }[]; warnings: string[];
  svg_check?: { ok: boolean; editable_text_elements: number; problems: string[] };
  stats_report?: { format: string; path: string }[]; stats_report_note?: string; extras?: string[];
}

const FORMATS = [
  { id: "svg", label: "SVG", note: "Editable vector" },
  { id: "pdf", label: "PDF", note: "Vector, journals" },
  { id: "tiff", label: "TIFF", note: "Raster, LZW" },
  { id: "png", label: "PNG", note: "Slides, web" },
];

function kb(n: number) {
  return n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;
}

export function ExportView() {
  const app = useApp();
  const { state, figureName, compositionName, run, toast, setMode, openFigure, figure, composition, openComposition } = app;
  const targets = [...(state?.figures ?? []).map((f) => ({ name: f.name, kind: "figure" })), ...(state?.compositions ?? []).map((c) => ({ name: c.name, kind: "composition" }))];
  const [target, setTarget] = useState<string>(figureName ?? compositionName ?? targets[0]?.name ?? "");
  const [pf, setPf] = useState<Preflight | null>(null);
  const [formats, setFormats] = useState<string[]>(["svg", "pdf", "tiff"]);
  const [dpi, setDpi] = useState("600");
  const [transparent, setTransparent] = useState(false);
  const [report, setReport] = useState(true);
  const [out, setOut] = useState<ExportOut | null>(null);
  const [pkg, setPkg] = useState<ExportOut | null>(null);

  useEffect(() => {
    if (!target && targets.length) setTarget(targets[0].name);
  }, [targets, target]);

  const kind = targets.find((t) => t.name === target)?.kind ?? "figure";
  const preview = kind === "figure" ? (figure?.name === target ? figure.svg : null) : (composition?.name === target ? composition.svg : null);
  useEffect(() => {
    if (!target) return;
    if (kind === "figure" && figure?.name !== target) openFigure(target);
    if (kind === "composition" && composition?.name !== target) openComposition(target);
  }, [target, kind]); // eslint-disable-line react-hooks/exhaustive-deps

  const check = useCallback(async () => {
    if (!target) return;
    const r = await run<Preflight>("figure.preflight", { name: target }, { label: "Preflight" });
    setPf(r ?? null);
  }, [target, run]);
  useEffect(() => { setOut(null); check(); }, [check, state]);

  if (!targets.length) {
    return (
      <div className="main"><div className="page narrow">
        <h1>Export</h1>
        <p className="lede">Create a figure first; then preflight checks it against journal requirements before you export.</p>
        <button className="btn primary" onClick={() => setMode(state?.tables.length ? "analyze" : "data")}>Get started</button>
      </div></div>
    );
  }

  const blocking = (pf?.summary.fail ?? 0) > 0;
  const exportNow = async () => {
    const r = await run<ExportOut | null>("export.figure", { name: target, formats, dpi: Number(dpi), transparent, with_stats_report: report }, { label: "Exporting" });
    if (r) { setOut(r); toast(`Exported ${r.files.length} files`, "ok"); }
  };
  const exportPackage = async () => {
    const r = await run<ExportOut | null>("export.package", { dpi: Number(dpi) }, { label: "Building manuscript package" });
    if (r) { setPkg(r); toast("Manuscript package ready", "ok"); }
  };
  const copyReport = async () => {
    const r = await run<{ report: string; methods_paragraph: string }>("stats.report", kind === "figure" ? { figure: target } : {});
    if (r) {
      await navigator.clipboard?.writeText(r.report || "No statistics.");
      toast("Statistics report copied (Markdown)", "ok");
    }
  };

  return (
    <div className="main">
      <div className="workbench" style={{ gridTemplateColumns: "1fr 360px" }}>
        <div className="content">
          <div className="row" style={{ marginBottom: 12 }}>
            <h1 style={{ margin: 0, fontSize: 20 }}>Preflight</h1>
            <select className="select" style={{ width: 240 }} value={target} onChange={(e) => setTarget(e.target.value)}>
              {targets.map((t) => <option key={t.name} value={t.name}>{t.kind === "composition" ? "▦ " : ""}{t.name}</option>)}
            </select>
            <span className="grow" />
            {pf && (["fail", "warn", "info", "pass"] as const).map((l) => pf.summary[l] ? <Badge key={l} level={l}>{pf.summary[l]} {l === "pass" ? "passed" : l === "warn" ? "to check" : l}</Badge> : null)}
            <button className="btn sm" onClick={check}><Icon name="refresh" /> Re-check</button>
          </div>
          <div className="two-col" style={{ gridTemplateColumns: "minmax(280px, 1fr) minmax(260px, 420px)" }}>
            <div className="card">
              {!pf && <span className="spinner" />}
              {pf?.checks.map((c) => (
                <div key={c.id} className="check-row" style={{ padding: "7px 0", borderBottom: "1px solid var(--border)" }}>
                  <Badge level={c.level} />
                  <div><b>{c.title}</b><div className="small muted selectable" style={{ marginTop: 2 }}>{c.detail}</div></div>
                </div>
              ))}
              {pf && (
                <div className="note mt">
                  Preflight measures the rendered figure itself: physical size, smallest text, overlapping or clipped labels,
                  stale or approximate results, axis truncation, units and colour accessibility.
                </div>
              )}
            </div>
            <div className="card tight" style={{ background: "#fff", minHeight: 220 }}>
              {preview ? <SvgThumb svg={preview} /> : <span className="spinner" />}
            </div>
          </div>
          {pkg && (
            <div className="card mt">
              <h3><Icon name="check2" /> Manuscript package</h3>
              <div className="small selectable" style={{ wordBreak: "break-all" }}>{pkg.folder}</div>
              <ul className="files">{[...pkg.files.map((f) => `figures/${basename(f.path)}`), ...(pkg.extras ?? [])].map((f) => <li key={f}>{f}</li>)}</ul>
              {pkg.warnings.length > 0 && pkg.warnings.map((w, i) => <div key={i} className="check-row"><Badge level="warn" /><span className="small">{w}</span></div>)}
              <button className="btn sm" onClick={() => run("export.reveal")}><Icon name="folder" /> Show in Explorer</button>
            </div>
          )}
        </div>

        <div className="side" style={{ borderLeft: "1px solid var(--border)", borderRight: 0 }}>
          <h3>Export “{target}”</h3>
          <Field label="Formats">
            <div className="formats">
              {FORMATS.map((f) => (
                <div key={f.id} className={`fmt ${formats.includes(f.id) ? "on" : ""}`}
                  onClick={() => setFormats(formats.includes(f.id) ? formats.filter((x) => x !== f.id) : [...formats, f.id])}>
                  <b>{f.label}</b><span>{f.note}</span>
                </div>
              ))}
            </div>
          </Field>
          <Field label="Raster resolution" hint="TIFF/PNG only. Journals usually ask for 300 dpi (photos) to 600–1200 dpi (line art).">
            <Seg value={dpi} onChange={setDpi} options={[{ value: "300", label: "300" }, { value: "600", label: "600" }, { value: "1200", label: "1200 dpi" }]} />
          </Field>
          <Switch label="Transparent background" checked={transparent} onChange={setTransparent} />
          <Switch label="Statistics report alongside" checked={report} onChange={setReport} />
          {blocking && <div className="banner" style={{ marginTop: 8 }}><Icon name="warn" /><div className="grow small">Preflight found problems. You can still export, but fix them first for a submission.</div></div>}
          <button className="btn primary block lg mt" disabled={!formats.length} onClick={exportNow}><Icon name="export" /> Export to folder…</button>
          {out && (
            <div className="card tight mt">
              <div className="small"><b>Exported to</b> <span className="selectable" style={{ wordBreak: "break-all" }}>{out.folder}</span></div>
              <ul className="files">
                {out.files.map((f) => <li key={f.path}>{basename(f.path)} · {kb(f.size_bytes)}</li>)}
                {(out.stats_report ?? []).map((f) => <li key={f.path}>{basename(f.path)}</li>)}
              </ul>
              {out.svg_check && <div className="xs muted">SVG: {out.svg_check.ok ? `valid, ${out.svg_check.editable_text_elements} editable text elements` : out.svg_check.problems.join("; ")}</div>}
              {out.stats_report_note && <div className="xs muted">{out.stats_report_note}</div>}
              {out.warnings.map((w, i) => <div key={i} className="check-row"><Badge level="warn" /><span className="xs">{w}</span></div>)}
              <button className="btn sm mt" onClick={() => run("export.reveal")}><Icon name="folder" /> Show in Explorer</button>
            </div>
          )}

          <div className="divider" />
          <h3>Manuscript package</h3>
          <div className="note">Every figure and composition as SVG, PDF and TIFF, plus the statistics report, methods paragraph, reusable figure specs and a provenance record — one dated folder.</div>
          <button className="btn block" onClick={exportPackage}><Icon name="file" /> Export package…</button>
          <button className="btn ghost block mt" onClick={copyReport}><Icon name="copy" /> Copy statistics report</button>
        </div>
      </div>
    </div>
  );
}
