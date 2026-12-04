import { useEffect, useState } from "react";
import { useActions } from "../actions";
import { useApp } from "../store";
import { Icon } from "./Icon";
import { Field, Modal } from "./ui";

interface PlotType { key: string; label: string; description: string }

const DATA_DRIVEN: Record<string, string[]> = {
  survival: ["survival"],
  heatmap: ["correlation_matrix"],
  residuals: ["linear_regression", "multiple_regression", "nonlinear_regression"],
};
const FIT_TYPES = ["xy", "dose_response"];
const FIT_ANALYSES = ["linear_regression", "nonlinear_regression"];

/** How a result is attached to a new figure: brackets/summary, fitted curve, or as the plotted data. */
export function resultRole(plotType: string, analysis: string | undefined): "annotate" | "fit" | "data" | null {
  if (!analysis) return null;
  if (DATA_DRIVEN[plotType]?.includes(analysis)) return "data";
  if (FIT_TYPES.includes(plotType) && FIT_ANALYSES.includes(analysis)) return "fit";
  if (DATA_DRIVEN[plotType]) return null;
  return "annotate";
}

export function NewFigureDialog({ table, resultId, onClose, preferType }: {
  table: string; resultId?: string | null; onClose: () => void; preferType?: string;
}) {
  const { run, state, boot, recipe } = useApp();
  const act = useActions();
  const [types, setTypes] = useState<PlotType[]>([]);
  const [ptype, setPtype] = useState<string>("");
  const [preset, setPreset] = useState("Torus Signature");
  const [rid, setRid] = useState<string>(resultId ?? "");
  const results = (state?.results ?? []).filter((r) => r.table === table && !r.stale);
  const analysis = results.find((r) => r.id === rid)?.analysis;

  useEffect(() => {
    run<PlotType[]>("figure.plot_types", { table }, { quiet: true }).then((t) => {
      if (!t) return;
      const want = preferType ?? (recipe && recipe.plot_type) ?? "";
      const pref = t.find((x) => x.key === want);
      setTypes(pref ? [pref, ...t.filter((x) => x !== pref)] : t);
      setPtype(pref ? want : t[0]?.key ?? "");
    });
  }, [table, run, preferType, recipe]);

  const role = resultRole(ptype, analysis);
  const create = async () => {
    const params: Record<string, unknown> = { table, plot_type: ptype, style_preset: preset };
    if (rid && role === "annotate") params.annotate_result_id = rid;
    if (rid && role === "fit") params.fit_result_ids = [rid];
    if (rid && role === "data") params.data_result_id = rid;
    const made = await act.createFigure(params as never);
    if (made) onClose();
  };

  return (
    <Modal title="New figure" wide onClose={onClose}
      footer={<>
        <span className="muted small grow">From table “{table}”</span>
        <button className="btn ghost" onClick={onClose}>Cancel</button>
        <button className="btn primary" disabled={!ptype} onClick={create}><Icon name="plus" /> Create figure</button>
      </>}>
      <div className="two-col" style={{ gridTemplateColumns: "1fr 260px" }}>
        <div>
          <div className="label" style={{ marginBottom: 6 }}>Chart type</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, maxHeight: 360, overflow: "auto" }}>
            {types.map((t) => (
              <div key={t.key} className={`palette-row ${ptype === t.key ? "on" : ""}`} onClick={() => setPtype(t.key)}
                style={{ alignItems: "flex-start", flexDirection: "column", gap: 2, padding: "8px 10px" }}>
                <b className="small">{t.label}</b>
                <span className="xs muted" style={{ lineHeight: 1.35 }}>{t.description}</span>
              </div>
            ))}
          </div>
        </div>
        <div>
          <Field label="Style preset">
            <select className="select" value={preset} onChange={(e) => setPreset(e.target.value)}>
              {boot?.styles.presets.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
            </select>
          </Field>
          <Field label="Statistics" hint={
            !rid ? "No statistics on the figure. You can add them later in Studio." :
              role === "annotate" ? "Comparison brackets or a summary line are drawn from this result — never typed by hand." :
                role === "fit" ? "The fitted curve from this result is drawn over the data." :
                  role === "data" ? "This chart is drawn from the result itself." :
                    "This result cannot be shown on this chart type."}>
            <select className="select" value={rid} onChange={(e) => setRid(e.target.value)}>
              <option value="">None</option>
              {results.map((r) => <option key={r.id} value={r.id}>{r.test_name} ({r.id})</option>)}
            </select>
          </Field>
          {results.length === 0 && <div className="note">Run an analysis on this table first to annotate the figure with it.</div>}
        </div>
      </div>
    </Modal>
  );
}
