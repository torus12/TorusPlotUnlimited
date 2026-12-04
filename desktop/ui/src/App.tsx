import { useEffect } from "react";
import { useActions } from "./actions";
import { CommandPalette, ConfirmDialog, SettingsDialog, Splash, Toasts, Welcome } from "./components/Overlays";
import { Explorer, MODES, StatusBar, TopBar, useResizable } from "./components/Shell";
import { useApp } from "./store";
import { AnalyzeView } from "./views/AnalyzeView";
import { ComposeView } from "./views/ComposeView";
import { DataView } from "./views/DataView";
import { ExportView } from "./views/ExportView";
import { Home } from "./views/Home";
import { LabView } from "./views/LabView";
import { StudioInspector, StudioView } from "./views/StudioView";

function useShortcuts() {
  const app = useApp();
  const act = useActions();
  useEffect(() => {
    const fn = (e: KeyboardEvent) => {
      if (!e.ctrlKey || e.altKey) return;
      const t = e.target as HTMLElement;
      const typing = t.closest("input, textarea, select, [contenteditable]") !== null;
      const k = e.key.toLowerCase();
      if (k === "k") { e.preventDefault(); app.setPalette(!app.palette); return; }
      if (k === "s") { e.preventDefault(); act.save(e.shiftKey); return; }
      if (k === "o") { e.preventDefault(); act.openProject(); return; }
      if (k === "n") { e.preventDefault(); act.newProject(); return; }
      if (k === ",") { e.preventDefault(); app.setSettingsOpen(true); return; }
      if (k === "e") { e.preventDefault(); app.setMode("export"); return; }
      const m = MODES.find((x) => x.key === e.key);
      if (m) { e.preventDefault(); app.setMode(m.id); return; }
      if (typing) return; // let text fields keep their own undo
      if (k === "z" && !e.shiftKey) { e.preventDefault(); act.undo(); return; }
      if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); act.redo(); }
    };
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, [app, act]);
}

export function App() {
  const app = useApp();
  const { boot, bootError, mode } = app;
  const [left, onLeft] = useResizable("left", 250, 190, 420);
  const [right, onRight] = useResizable("right", 316, 260, 520);
  useShortcuts();

  if (!boot || bootError) return <Splash error={bootError} />;

  const showRight = mode === "studio";
  let view;
  switch (mode) {
    case "home": view = <Home />; break;
    case "data": view = <DataView />; break;
    case "analyze": view = <AnalyzeView />; break;
    case "studio": view = <StudioView />; break;
    case "lab": view = <LabView />; break;
    case "compose": view = <ComposeView />; break;
    case "export": view = <ExportView />; break;
  }

  return (
    <div className="app">
      <TopBar />
      <div className={`workspace ${showRight ? "" : "no-right"}`}
        style={{ ["--left" as string]: `${left}px`, ["--right" as string]: `${right}px` }}>
        <aside className="panel left" aria-label="Project explorer">
          <Explorer />
          <div className="resizer" onMouseDown={(e) => onLeft(e, 1)} />
        </aside>
        <main className="main" style={{ minWidth: 0 }}>{view}</main>
        {showRight && (
          <aside className="panel right" aria-label="Inspector">
            <div className="resizer" onMouseDown={(e) => onRight(e, -1)} />
            <StudioInspector />
          </aside>
        )}
      </div>
      <StatusBar />
      <Toasts />
      <ConfirmDialog />
      <CommandPalette />
      <SettingsDialog />
      <Welcome />
    </div>
  );
}
