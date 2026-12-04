import { useEffect, useState } from "react";
import { useActions } from "../actions";
import { Icon } from "../components/Icon";
import { NewFigureDialog } from "../components/NewFigure";
import { Field } from "../components/ui";
import { useApp } from "../store";
import type { ProjectState } from "../types";

interface TableData {
  name: string; kind: string; kind_label: string; columns: string[]; rows: unknown[][]; total_rows: number;
  offset: number; approximate: boolean; notes: string | null; summary: string;
}

const KINDS = [
  { value: "", label: "Detect automatically" },
  { value: "column", label: "Column — each column is a group" },
  { value: "grouped", label: "Grouped — rows × column groups" },
  { value: "xy", label: "XY — X then Y columns" },
  { value: "multiple_variables", label: "Multiple variables — one row per subject" },
  { value: "contingency", label: "Contingency — counts" },
];

function AddData({ onDone }: { onDone: (name: string) => void }) {
  const { run, setState, boot, state, confirm } = useApp();
  const act = useActions();
  const [text, setText] = useState("");
  const [name, setName] = useState("");
  const [kind, setKind] = useState("");
  const [reps, setReps] = useState("");

  const paste = async () => {
    const tname = name.trim() || `Table ${(state?.tables.length ?? 0) + 1}`;
    let replace = false;
    if (state?.tables.some((t) => t.name === tname)) {
      replace = await confirm({ title: `Replace “${tname}”?`, body: "Results computed from the old table are kept but marked STALE, and figures that use them will warn you before export.", confirm: "Replace table", danger: true });
      if (!replace) return;
    }
    const r = await run<{ table: { name: string }; state: ProjectState }>("data.paste", {
      text, name: tname, kind: kind || null, replicates: reps ? Number(reps) : null, confirm_replace: replace,
    }, { label: "Reading table", success: `Added table “${tname}”` });
    if (r) {
      setState(r.state);
      setText("");
      setName("");
      onDone(r.table.name);
    }
  };
  const importFile = async () => {
    const r = await run<{ table: { name: string }; state: ProjectState } | null>("data.import", { kind: kind || null }, { label: "Importing" });
    if (r) {
      setState(r.state);
      onDone(r.table.name);
    }
  };
  const samples = boot?.recipes ?? [];

  return (
    <div className="page narrow">
      <h1>Add data</h1>
      <p className="lede">Paste cells from Excel, another graphing program or a CSV, import a file, or start from a synthetic sample. Data stays on this computer.</p>
      <div className="two-col" style={{ gridTemplateColumns: "1fr 330px" }}>
        <div className="card">
          <h3><Icon name="paste" /> Paste cells</h3>
          <textarea className="textarea code" style={{ minHeight: 220 }} value={text} onChange={(e) => setText(e.target.value)}
            placeholder={"Control\tDrug A\tDrug B\n12.1\t15.3\t18.9\n11.4\t16.0\t19.4\n…\n\nThe first row is used as column headers."} />
          <div className="grid3 mt">
            <Field label="Table name"><input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder={`Table ${(state?.tables.length ?? 0) + 1}`} /></Field>
            <Field label="Table type">
              <select className="select" value={kind} onChange={(e) => setKind(e.target.value)}>
                {KINDS.map((k) => <option key={k.value} value={k.value}>{k.label}</option>)}
              </select>
            </Field>
            <Field label="Replicates side by side" hint="XY / grouped only">
              <input className="input" type="number" min={1} value={reps} onChange={(e) => setReps(e.target.value)} placeholder="auto" />
            </Field>
          </div>
          <div className="row">
            <button className="btn primary" disabled={!text.trim()} onClick={paste}><Icon name="check" /> Add table</button>
            <button className="btn" onClick={importFile}><Icon name="folder" /> Import CSV / Excel…</button>
          </div>
        </div>
        <div className="card">
          <h3><Icon name="recipe" /> Synthetic samples</h3>
          <div className="note">Generated data for learning — labelled SYNTHETIC everywhere it appears.</div>
          <div style={{ display: "grid", gap: 4, maxHeight: 330, overflow: "auto" }}>
            {samples.map((r) => (
              <div key={r.id} className="palette-row" onClick={async () => { const n = await act.loadSample(r.sample); if (n) onDone(n); }}>
                <Icon name="table" />
                <span className="pn">{r.title}</span>
                <span className="xs muted">{r.area}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

export function DataView() {
  const { table, setTable, state, run, setMode, recipe } = useApp();
  const [data, setData] = useState<TableData | null>(null);
  const [adding, setAdding] = useState(false);
  const [newFig, setNewFig] = useState(false);
  const [offset, setOffset] = useState(0);

  useEffect(() => { setOffset(0); }, [table]);
  useEffect(() => {
    if (!table || adding) { setData(null); return; }
    run<TableData>("data.table", { name: table, offset, limit: 500 }, { quiet: true }).then((d) => setData(d ?? null));
  }, [table, offset, adding, run, state]);

  if (adding || !table || !state?.tables.length) {
    return (
      <div className="main" style={{ overflow: "auto" }}>
        {state?.tables.length ? (
          <div className="canvas-toolbar"><button className="btn ghost sm" onClick={() => setAdding(false)}><Icon name="chevronRight" /> Back to {table}</button></div>
        ) : null}
        <AddData onDone={(n) => { setTable(n); setAdding(false); }} />
      </div>
    );
  }

  const synthetic = data?.notes?.startsWith("SYNTHETIC");
  return (
    <div className="main">
      <div className="canvas-toolbar">
        <Icon name="table" />
        <span className="title">{table}</span>
        {data && <span className="meta">{data.kind_label} table · {data.total_rows} rows × {data.columns.length} columns</span>}
        {synthetic && <span className="synthetic" style={{ marginLeft: 8 }}>SYNTHETIC</span>}
        {data?.approximate && <span className="badge warn" style={{ marginLeft: 8 }}>APPROXIMATE (digitised)</span>}
        <span className="grow" />
        <button className="btn sm" onClick={() => setAdding(true)}><Icon name="plus" /> Add data</button>
        <button className="btn sm" onClick={() => setNewFig(true)}><Icon name="figure" /> New figure</button>
        <button className="btn sm primary" onClick={() => setMode("analyze")}><Icon name="analyze" /> Analyze</button>
      </div>
      <div className="page" style={{ padding: "14px 18px" }}>
        {recipe && recipe.sample && data && synthetic && (
          <div className="rec-card" style={{ marginTop: 0 }}>
            <div className="rt">Recipe: {recipe.title}</div>
            <div className="small">{recipe.design}</div>
          </div>
        )}
        {data?.notes && <p className="small muted" style={{ marginTop: 0, maxWidth: 900, lineHeight: 1.5 }}>{data.notes}</p>}
        {data && (
          <div className="table-wrap selectable" style={{ maxHeight: "calc(100vh - 230px)" }}>
            <table className="grid">
              <thead>
                <tr><th className="idx" style={{ left: 0, zIndex: 2 }}>#</th>{data.columns.map((c, i) => <th key={i}>{c}</th>)}</tr>
              </thead>
              <tbody>
                {data.rows.map((row, i) => (
                  <tr key={i}>
                    <td className="idx">{data.offset + i + 1}</td>
                    {row.map((v, j) => (
                      <td key={j} className={v == null ? "na" : typeof v === "number" ? "" : "txt"}>
                        {v == null ? "—" : typeof v === "number" ? String(Number(v.toPrecision(8))) : String(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && data.total_rows > 500 && (
          <div className="row mt">
            <button className="btn sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 500))}>Previous 500</button>
            <span className="small muted">Rows {offset + 1}–{Math.min(data.total_rows, offset + 500)} of {data.total_rows}</span>
            <button className="btn sm" disabled={offset + 500 >= data.total_rows} onClick={() => setOffset(offset + 500)}>Next 500</button>
          </div>
        )}
        <p className="xs muted mt">Tables are read-only here so every result stays traceable to the data it was computed from. To correct values, paste the corrected table under the same name: earlier results are kept and marked stale.</p>
      </div>
      {newFig && <NewFigureDialog table={table} onClose={() => setNewFig(false)} />}
    </div>
  );
}
