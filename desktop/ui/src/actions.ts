import { useCallback, useMemo } from "react";
import { useApp } from "./store";
import type { FigureDetail, Mode, ProjectState, Recipe } from "./types";

export function basename(p: string | null | undefined): string {
  if (!p) return "";
  return p.split(/[\\/]/).pop() ?? p;
}

/** Project-level commands shared by the top bar, home page, command palette and shortcuts. */
export function useActions() {
  const app = useApp();
  const {
    run, setState, openFigure, openComposition, figureName, compositionName, confirm, dirty, setMode, setTable,
    toast, setRecipe, setResultId,
  } = app;

  const afterLoad = useCallback((s: ProjectState) => {
    setState(s);
    setTable(s.tables[0]?.name ?? null);
    setResultId(null);
    openComposition(null);
    if (s.figures.length) {
      openFigure(s.figures[0].name, "studio");
    } else {
      openFigure(null);
      setMode(s.tables.length ? "data" : "home");
    }
  }, [setState, setTable, setResultId, openComposition, openFigure, setMode]);

  const guard = useCallback(async () => {
    if (!dirty) return true;
    return confirm({
      title: "Discard unsaved changes?",
      body: "This project has changes that are not saved. An autosave copy is kept until you save, but continuing will close the project.",
      confirm: "Discard changes",
      danger: true,
    });
  }, [dirty, confirm]);

  const reloadOpen = useCallback(async () => {
    if (figureName) await openFigure(figureName);
    if (compositionName) await openComposition(compositionName);
  }, [figureName, compositionName, openFigure, openComposition]);

  const newProject = useCallback(async () => {
    if (!(await guard())) return;
    const s = await run<ProjectState>("project.new", { name: "Untitled project" });
    if (s) {
      afterLoad(s);
      setMode("home");
      setRecipe(null);
    }
  }, [guard, run, afterLoad, setMode, setRecipe]);

  const openProject = useCallback(async (recentIndex?: number) => {
    if (!(await guard())) return;
    const s = await run<ProjectState | null>("project.open", recentIndex != null ? { recent_index: recentIndex } : {},
      { label: "Opening project" });
    if (s) {
      afterLoad(s);
      toast(`Opened ${s.project}`, "ok");
    }
  }, [guard, run, afterLoad, toast]);

  const save = useCallback(async (as = false) => {
    const r = await run<{ path: string; state: ProjectState } | null>(as ? "project.save_as" : "project.save", {},
      { label: "Saving" });
    if (r) {
      setState(r.state);
      toast(`Saved ${basename(r.path)}`, "ok");
    }
    return !!r;
  }, [run, setState, toast]);

  const undo = useCallback(async () => {
    const r = await run<{ label: string; state: ProjectState }>("history.undo", {}, { quiet: true });
    if (r) {
      setState(r.state);
      await reloadOpen();
      toast(`Undid: ${r.label}`);
    }
  }, [run, setState, reloadOpen, toast]);

  const redo = useCallback(async () => {
    const r = await run<{ label: string; state: ProjectState }>("history.redo", {}, { quiet: true });
    if (r) {
      setState(r.state);
      await reloadOpen();
      toast(`Redid: ${r.label}`);
    }
  }, [run, setState, reloadOpen, toast]);

  const loadSample = useCallback(async (sample: string, next: Mode = "data") => {
    const r = await run<{ table: { name: string }; state: ProjectState }>("data.load_sample", { sample },
      { label: "Loading sample" });
    if (r) {
      setState(r.state);
      setTable(r.table.name);
      setMode(next);
      return r.table.name;
    }
    return null;
  }, [run, setState, setTable, setMode]);

  const startRecipe = useCallback(async (recipe: Recipe) => {
    const name = await loadSample(recipe.sample, "analyze");
    if (name) {
      setRecipe(recipe);
      toast(`Loaded synthetic data for “${recipe.title}”. Review the recommendation, then run it.`, "info");
    }
  }, [loadSample, setRecipe, toast]);

  const createFigure = useCallback(async (params: {
    table: string; plot_type: string; name?: string; annotate_result_id?: string | null;
    fit_result_ids?: string[] | null; data_result_id?: string | null; style_preset?: string | null;
  }) => {
    const taken = new Set([...(app.state?.figures ?? []).map((f) => f.name), ...(app.state?.compositions ?? []).map((c) => c.name)]);
    let name = params.name ?? "Figure 1";
    let i = 1;
    while (taken.has(name)) name = `Figure ${++i}`;
    const r = await run<{ figure: FigureDetail; state: ProjectState }>("figure.create", { ...params, name },
      { label: "Drawing figure" });
    if (r) {
      setState(r.state);
      await openFigure(r.figure.name, "studio");
      toast(`Created ${r.figure.name}`, "ok");
      return r.figure.name;
    }
    return null;
  }, [app.state, run, setState, openFigure, toast]);

  return useMemo(() => ({ newProject, openProject, save, undo, redo, loadSample, startRecipe, createFigure, reloadOpen, guard }),
    [newProject, openProject, save, undo, redo, loadSample, startRecipe, createFigure, reloadOpen, guard]);
}
