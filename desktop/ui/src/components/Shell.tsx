import { useCallback, useEffect, useRef, useState } from "react";
import mark from "../assets/icon.svg";
import { basename, useActions } from "../actions";
import { useApp } from "../store";
import type { Mode, ProjectState } from "../types";
import { Icon } from "./Icon";
import { ContextMenu, Field, Modal, type MenuItem } from "./ui";

export const MODES: { id: Mode; label: string; icon: string; step?: number; key: string }[] = [
  { id: "data", label: "Data", icon: "data", step: 1, key: "1" },
  { id: "analyze", label: "Analyze", icon: "analyze", step: 2, key: "2" },
  { id: "studio", label: "Studio", icon: "design", step: 3, key: "3" },
  { id: "lab", label: "AI Lab", icon: "lab", key: "4" },
  { id: "compose", label: "Compose", icon: "compose", step: 4, key: "5" },
  { id: "export", label: "Export", icon: "export", step: 5, key: "6" },
];

function stepDone(mode: Mode, s: ProjectState | null): boolean {
  if (!s) return false;
  switch (mode) {
    case "data": return s.tables.length > 0;
    case "analyze": return s.results.length > 0;
    case "studio": return s.figures.length > 0;
    case "compose": return s.compositions.length > 0;
    default: return false;
  }
}

export function TopBar() {
  const app = useApp();
  const act = useActions();
  const { mode, setMode, state, dirty, history, prefs, resolvedTheme, setPref } = app;
  const [renaming, setRenaming] = useState(false);
  const [name, setName] = useState("");

  return (
    <header className="topbar">
      <div className="brand" onClick={() => setMode("home")} style={{ cursor: "pointer" }} title="Home">
        <img src={mark} alt="" />
        <div className="name">TorusPlot <span>Studio</span></div>
      </div>
      <div className="project-chip" onClick={() => { setName(state?.project ?? ""); setRenaming(true); }}
        title={state?.path ? `${state.path} — click to rename` : "Not saved yet — click to rename"}>
        <Icon name="file" size={14} />
        <span className="pname">{state?.project ?? "…"}</span>
        {dirty && <span className="dot-dirty" title="Unsaved changes" />}
      </div>

      <nav className="modes" aria-label="Workspace modes">
        {MODES.map((m) => (
          <button key={m.id} className={`mode-tab ${m.id === "lab" ? "mt-lab" : ""} ${mode === m.id ? "active" : ""}`}
            onClick={() => setMode(m.id)} title={`${m.label} (Ctrl+${m.key})`}>
            {prefs.guided && m.step
              ? <span className={`step ${stepDone(m.id, state) && mode !== m.id ? "done" : ""}`}>
                  {stepDone(m.id, state) && mode !== m.id ? "✓" : m.step}
                </span>
              : <span className={m.id === "lab" ? "sparkle" : ""}><Icon name={m.icon} size={15} /></span>}
            {m.label}
          </button>
        ))}
      </nav>

      <div className="top-actions">
        <button className="icon-btn" onClick={act.undo} disabled={!history.can_undo}
          title={history.undo_label ? `Undo ${history.undo_label} (Ctrl+Z)` : "Undo (Ctrl+Z)"}><Icon name="undo" /></button>
        <button className="icon-btn" onClick={act.redo} disabled={!history.can_redo}
          title={history.redo_label ? `Redo ${history.redo_label} (Ctrl+Y)` : "Redo (Ctrl+Y)"}><Icon name="redo" /></button>
        <span className="sep" />
        <button className="icon-btn" onClick={() => act.save()} title="Save (Ctrl+S)"><Icon name="save" /></button>
        <button className="icon-btn" onClick={() => app.setPalette(true)} title="Command palette (Ctrl+K)"><Icon name="search" /></button>
        <button className="icon-btn" onClick={() => setPref("theme", resolvedTheme === "dark" ? "light" : "dark")}
          title="Switch light / dark"><Icon name={resolvedTheme === "dark" ? "sun" : "moon"} /></button>
        <button className="icon-btn" onClick={() => app.setSettingsOpen(true)} title="Settings (Ctrl+,)"><Icon name="settings" /></button>
      </div>

      {renaming && (
        <Modal title="Project" onClose={() => setRenaming(false)}
          footer={<>
            <button className="btn ghost" onClick={() => setRenaming(false)}>Cancel</button>
            <button className="btn primary" onClick={async () => {
              const s = await app.run<ProjectState>("project.rename", { name });
              if (s) app.setState(s);
              setRenaming(false);
            }}>Rename</button>
          </>}>
          <Field label="Project name">
            <input className="input" autoFocus value={name} onChange={(e) => setName(e.target.value)}
              onKeyDown={async (e) => {
                if (e.key === "Enter") {
                  const s = await app.run<ProjectState>("project.rename", { name });
                  if (s) app.setState(s);
                  setRenaming(false);
                }
              }} />
          </Field>
          <div className="note">
            {state?.path ? <>Saved as <span className="selectable">{state.path}</span></> : "This project has not been saved yet. Ctrl+S saves it to Documents\\TorusPlot."}
          </div>
        </Modal>
      )}
    </header>
  );
}

export function StatusBar() {
  const { busy, busyLabel, state, boot, history } = useApp();
  const ai = boot?.ai.settings;
  return (
    <footer className="statusbar">
      <span><span className={`status-dot ${busy ? "busy" : ""}`} />{busy ? (busyLabel ?? "Working") + "…" : "Ready"}</span>
      <span>{state ? `${state.tables.length} tables · ${state.results.length} results · ${state.figures.length} figures` : ""}</span>
      {history.undo_label && <span>Last edit: {history.undo_label}</span>}
      <span className="sp" />
      <span title="Statistics run locally; nothing leaves this computer unless you turn on an AI provider.">
        {ai?.enabled ? `AI: ${ai.provider}` : "Offline · AI off"}
      </span>
      <span>{state?.path ? basename(state.path) : "Unsaved project"}</span>
      <span>v{boot?.version}{boot?.portable ? " · portable" : ""}</span>
    </footer>
  );
}

/** Drag handle that resizes a side panel; widths persist between sessions. */
export function useResizable(key: string, initial: number, min: number, max: number) {
  const [w, setW] = useState(() => {
    try {
      const v = Number(localStorage.getItem(`tp.${key}`));
      return v >= min && v <= max ? v : initial;
    } catch { return initial; }
  });
  const onDown = useCallback((e: React.MouseEvent, dir: 1 | -1) => {
    e.preventDefault();
    const startX = e.clientX;
    const start = w;
    const target = e.currentTarget as HTMLElement;
    target.classList.add("dragging");
    let last = start;
    const move = (ev: MouseEvent) => {
      last = Math.max(min, Math.min(max, start + dir * (ev.clientX - startX)));
      setW(last);
    };
    const up = () => {
      target.classList.remove("dragging");
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      try { localStorage.setItem(`tp.${key}`, String(last)); } catch { /* storage unavailable */ }
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  }, [w, key, min, max]);
  return [w, onDown] as const;
}

export function Explorer() {
  const app = useApp();
  const act = useActions();
  const { state, table, setTable, figureName, openFigure, compositionName, openComposition, setMode, mode, resultId,
    setResultId, run, setState, confirm, toast } = app;
  const [menu, setMenu] = useState<{ x: number; y: number; items: MenuItem[] } | null>(null);
  const [closed, setClosed] = useState<Record<string, boolean>>({});
  const [rename, setRename] = useState<{ name: string; value: string } | null>(null);
  const filterRef = useRef<HTMLInputElement>(null);
  const [filter, setFilter] = useState("");

  useEffect(() => {
    const fn = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "f") {
        e.preventDefault();
        filterRef.current?.focus();
      }
    };
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, []);

  if (!state) return null;
  const f = filter.trim().toLowerCase();
  const match = (s: string) => !f || s.toLowerCase().includes(f);

  const ctx = (e: React.MouseEvent, items: MenuItem[]) => {
    e.preventDefault();
    setMenu({ x: e.clientX, y: e.clientY, items });
  };

  const delTable = async (name: string) => {
    if (!(await confirm({ title: `Delete table “${name}”?`, body: "Results computed from it stay in the audit trail. Figures that use it must be deleted first. Undo does not restore data tables.", confirm: "Delete table", danger: true }))) return;
    const s = await run<ProjectState>("data.delete", { name });
    if (s) setState(s);
  };
  const delFigure = async (name: string) => {
    if (!(await confirm({ title: `Delete “${name}”?`, body: "You can undo this with Ctrl+Z.", confirm: "Delete figure", danger: true }))) return;
    const s = await run<ProjectState>("figure.delete", { name });
    if (s) { setState(s); toast(`Deleted ${name} — Ctrl+Z to undo`); }
  };
  const dupFigure = async (name: string) => {
    const r = await run<{ figure: { name: string }; state: ProjectState }>("figure.duplicate", { name });
    if (r) { setState(r.state); openFigure(r.figure.name, "studio"); }
  };
  const delComp = async (name: string) => {
    if (!(await confirm({ title: `Delete “${name}”?`, body: "The panels' figures are kept. You can undo this with Ctrl+Z.", confirm: "Delete composition", danger: true }))) return;
    const s = await run<ProjectState>("compose.delete", { name });
    if (s) setState(s);
  };

  const Head = ({ id, title, count, onAdd, addTitle }: { id: string; title: string; count: number; onAdd?: () => void; addTitle?: string }) => (
    <div className="tree-head" onClick={() => setClosed({ ...closed, [id]: !closed[id] })}>
      <span style={{ transform: closed[id] ? "rotate(-90deg)" : "none", display: "inline-flex", transition: "transform .15s" }}>
        <Icon name="chevron" size={14} />
      </span>
      {title}
      <span className="count">{count}</span>
      {onAdd && <button className="icon-btn sm" title={addTitle} onClick={(e) => { e.stopPropagation(); onAdd(); }}><Icon name="plus" size={14} /></button>}
    </div>
  );

  return (
    <>
      <div className="panel-head">
        <span className="panel-title">Project</span>
        <div className="row" style={{ gap: 0 }}>
          <button className="icon-btn sm" title="New project (Ctrl+N)" onClick={act.newProject}><Icon name="plus" size={14} /></button>
          <button className="icon-btn sm" title="Open project (Ctrl+O)" onClick={() => act.openProject()}><Icon name="folder" size={14} /></button>
        </div>
      </div>
      <div style={{ padding: "0 10px 6px" }}>
        <input ref={filterRef} className="input" placeholder="Filter  (Ctrl+Shift+F)" value={filter}
          onChange={(e) => setFilter(e.target.value)} style={{ height: 28 }} />
      </div>
      <div className="panel-body">
        <div className="tree-section">
          <Head id="tables" title="Data tables" count={state.tables.length} onAdd={() => setMode("data")} addTitle="Add data" />
          {!closed.tables && (state.tables.length === 0
            ? <div className="tree-empty">No data yet — paste, import or load a sample.</div>
            : state.tables.filter((t) => match(t.name)).map((t) => (
              <div key={t.name} className={`tree-item ${table === t.name && mode === "data" ? "active" : ""}`}
                onClick={() => { setTable(t.name); setMode("data"); }}
                onContextMenu={(e) => ctx(e, [
                  { label: "Open table", icon: "table", onClick: () => { setTable(t.name); setMode("data"); } },
                  { label: "Analyze…", icon: "analyze", onClick: () => { setTable(t.name); setMode("analyze"); } },
                  { divider: true, label: "" },
                  { label: "Delete table", icon: "trash", danger: true, onClick: () => delTable(t.name) },
                ])} title={t.summary}>
                <Icon name="table" />
                <span className="t">{t.name}</span>
                {t.approximate && <span className="badge warn" title="Values were digitised from an image">≈</span>}
                <span className="sub">{t.kind_label.split(" ")[0]}</span>
              </div>
            )))}
        </div>

        <div className="tree-section">
          <Head id="results" title="Results" count={state.results.length} onAdd={state.tables.length ? () => setMode("analyze") : undefined} addTitle="Run an analysis" />
          {!closed.results && (state.results.length === 0
            ? <div className="tree-empty">Analyses you run appear here.</div>
            : state.results.filter((r) => match(r.test_name + r.table)).map((r) => (
              <div key={r.id} className={`tree-item ${resultId === r.id && mode === "analyze" ? "active" : ""}`}
                onClick={() => { setResultId(r.id); setTable(r.table); setMode("analyze"); }}
                onContextMenu={(e) => ctx(e, [
                  { label: "View result", icon: "result", onClick: () => { setResultId(r.id); setMode("analyze"); } },
                  { label: "Copy ID", icon: "copy", onClick: () => navigator.clipboard?.writeText(r.id) },
                ])} title={r.summary}>
                <Icon name="result" />
                <span className="t">{r.test_name}</span>
                {r.stale ? <span className="badge warn" title="The data changed after this analysis ran">STALE</span>
                  : r.significant === true ? <span className="badge pass" title="Significant at the chosen alpha">SIG</span> : null}
              </div>
            )))}
        </div>

        <div className="tree-section">
          <Head id="figures" title="Figures" count={state.figures.length} onAdd={state.tables.length ? () => setMode("analyze") : undefined} addTitle="New figure" />
          {!closed.figures && (state.figures.length === 0
            ? <div className="tree-empty">Create a figure from a table or a result.</div>
            : state.figures.filter((x) => match(x.name)).map((x) => (
              <div key={x.name} className={`tree-item ${figureName === x.name && (mode === "studio" || mode === "lab" || mode === "export") ? "active" : ""}`}
                onClick={() => openFigure(x.name, mode === "lab" || mode === "export" ? mode : "studio")}
                onDoubleClick={() => setRename({ name: x.name, value: x.name })}
                onContextMenu={(e) => ctx(e, [
                  { label: "Open in Studio", icon: "design", onClick: () => openFigure(x.name, "studio") },
                  { label: "Design variants (AI Lab)", icon: "lab", onClick: () => openFigure(x.name, "lab") },
                  { label: "Preflight & export", icon: "export", onClick: () => openFigure(x.name, "export") },
                  { divider: true, label: "" },
                  { label: "Duplicate", icon: "copy", onClick: () => dupFigure(x.name) },
                  { label: "Rename…", icon: "design", onClick: () => setRename({ name: x.name, value: x.name }) },
                  { divider: true, label: "" },
                  { label: "Delete", icon: "trash", danger: true, onClick: () => delFigure(x.name) },
                ])} title={x.summary}>
                <Icon name="figure" />
                <span className="t">{x.name}</span>
                <span className="sub">{x.stat_result_ids.length ? "stats" : ""}</span>
              </div>
            )))}
        </div>

        <div className="tree-section">
          <Head id="comps" title="Compositions" count={state.compositions.length} onAdd={state.figures.length ? () => setMode("compose") : undefined} addTitle="New multi-panel figure" />
          {!closed.comps && (state.compositions.length === 0
            ? <div className="tree-empty">Arrange figures into a multi-panel layout.</div>
            : state.compositions.filter((c) => match(c.name)).map((c) => (
              <div key={c.name} className={`tree-item ${compositionName === c.name && mode === "compose" ? "active" : ""}`}
                onClick={() => { openComposition(c.name); setMode("compose"); }}
                onContextMenu={(e) => ctx(e, [
                  { label: "Open", icon: "compose", onClick: () => { openComposition(c.name); setMode("compose"); } },
                  { label: "Preflight & export", icon: "export", onClick: () => { openComposition(c.name); setMode("export"); } },
                  { divider: true, label: "" },
                  { label: "Delete", icon: "trash", danger: true, onClick: () => delComp(c.name) },
                ])} title={c.summary}>
                <Icon name="compose" />
                <span className="t">{c.name}</span>
                <span className="sub">{c.rows}×{c.cols}</span>
              </div>
            )))}
        </div>
      </div>

      {menu && <ContextMenu {...menu} onClose={() => setMenu(null)} />}
      {rename && (
        <Modal title="Rename figure" onClose={() => setRename(null)}
          footer={<>
            <button className="btn ghost" onClick={() => setRename(null)}>Cancel</button>
            <button className="btn primary" onClick={async () => {
              const s = await run<ProjectState>("figure.rename", { name: rename.name, new_name: rename.value });
              if (s) {
                setState(s);
                if (figureName === rename.name) openFigure(rename.value);
              }
              setRename(null);
            }}>Rename</button>
          </>}>
          <Field label="New name">
            <input className="input" autoFocus value={rename.value} onChange={(e) => setRename({ ...rename, value: e.target.value })} />
          </Field>
          <div className="note">Compositions that use this figure are updated too.</div>
        </Modal>
      )}
    </>
  );
}
