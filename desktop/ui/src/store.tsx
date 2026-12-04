import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiError, call, onEnvelope, type HistoryState } from "./api";
import type {
  Bootstrap, CompositionDetail, FigureDetail, Mode, Prefs, ProjectState, Recipe, ResultBrief, Theme,
} from "./types";

export interface Toast {
  id: number;
  kind: "ok" | "error" | "info";
  text: string;
}

export interface ConfirmRequest {
  title: string;
  body: string;
  confirm: string;
  danger?: boolean;
  resolve: (ok: boolean) => void;
}

export interface Selection {
  gid?: string;
  section?: string;
  group?: string;
}

interface AppValue {
  boot: Bootstrap | null;
  bootError: string | null;
  state: ProjectState | null;
  mode: Mode;
  setMode: (m: Mode) => void;
  table: string | null;
  setTable: (t: string | null) => void;
  figureName: string | null;
  figure: FigureDetail | null;
  openFigure: (name: string | null, mode?: Mode) => Promise<void>;
  setFigure: (f: FigureDetail | null) => void;
  compositionName: string | null;
  composition: CompositionDetail | null;
  openComposition: (name: string | null) => Promise<void>;
  setComposition: (c: CompositionDetail | null) => void;
  resultId: string | null;
  setResultId: (id: string | null) => void;
  history: HistoryState;
  dirty: boolean;
  busy: boolean;
  busyLabel: string | null;
  toasts: Toast[];
  toast: (text: string, kind?: Toast["kind"]) => void;
  confirm: (req: Omit<ConfirmRequest, "resolve">) => Promise<boolean>;
  confirmReq: ConfirmRequest | null;
  run: <T>(method: string, params?: Record<string, unknown>, opts?: RunOpts) => Promise<T | undefined>;
  refresh: () => Promise<void>;
  setState: (s: ProjectState) => void;
  prefs: Prefs;
  setPref: (key: keyof Prefs, value: unknown) => Promise<void>;
  resolvedTheme: "light" | "dark";
  selection: Selection;
  setSelection: (s: Selection) => void;
  palette: boolean;
  setPalette: (open: boolean) => void;
  settingsOpen: boolean;
  setSettingsOpen: (open: boolean) => void;
  setBoot: (b: Bootstrap) => void;
  linkedResults: ResultBrief[];
  recipe: Recipe | null;
  setRecipe: (r: Recipe | null) => void;
}

interface RunOpts {
  label?: string;
  quiet?: boolean;
  success?: string;
}

const Ctx = createContext<AppValue | null>(null);

export function useApp(): AppValue {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside provider");
  return v;
}

function systemDark(): boolean {
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? true;
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [boot, setBoot] = useState<Bootstrap | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [state, setState] = useState<ProjectState | null>(null);
  const [mode, setModeRaw] = useState<Mode>("home");
  const [table, setTable] = useState<string | null>(null);
  const [figureName, setFigureName] = useState<string | null>(null);
  const [figure, setFigure] = useState<FigureDetail | null>(null);
  const [compositionName, setCompositionName] = useState<string | null>(null);
  const [composition, setComposition] = useState<CompositionDetail | null>(null);
  const [resultId, setResultId] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryState>({ can_undo: false, can_redo: false, undo_label: null, redo_label: null });
  const [dirty, setDirty] = useState(false);
  const [busyCount, setBusyCount] = useState(0);
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [prefs, setPrefs] = useState<Prefs>({ theme: "system", guided: true, onboarded: false });
  const [selection, setSelection] = useState<Selection>({});
  const [palette, setPalette] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sysDark, setSysDark] = useState(systemDark());
  const [recipe, setRecipe] = useState<Recipe | null>(null);
  const toastId = useRef(0);

  useEffect(() => onEnvelope((env) => {
    if (env.history) setHistory(env.history);
    if (typeof env.dirty === "boolean") setDirty(env.dirty);
  }), []);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    const fn = () => setSysDark(mq.matches);
    mq?.addEventListener?.("change", fn);
    return () => mq?.removeEventListener?.("change", fn);
  }, []);

  const resolvedTheme: "light" | "dark" = prefs.theme === "system" ? (sysDark ? "dark" : "light") : prefs.theme;
  useEffect(() => {
    document.documentElement.dataset.theme = resolvedTheme;
  }, [resolvedTheme]);

  const toast = useCallback((text: string, kind: Toast["kind"] = "info") => {
    const id = ++toastId.current;
    setToasts((t) => [...t.slice(-3), { id, kind, text }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), kind === "error" ? 9000 : 4200);
  }, []);

  const confirm = useCallback((req: Omit<ConfirmRequest, "resolve">) => new Promise<boolean>((resolve) => {
    setConfirmReq({ ...req, resolve: (ok) => { setConfirmReq(null); resolve(ok); } });
  }), []);

  const run = useCallback(async <T,>(method: string, params: Record<string, unknown> = {}, opts: RunOpts = {}) => {
    setBusyCount((n) => n + 1);
    if (opts.label) setBusyLabel(opts.label);
    try {
      const out = await call<T>(method, params);
      if (opts.success) toast(opts.success, "ok");
      return out;
    } catch (e) {
      const err = e as ApiError;
      if (!opts.quiet) toast(err.message ?? String(e), "error");
      if (err.kind === "internal") call("app.log", { level: "error", message: `${method}: ${err.message}` }).catch(() => {});
      return undefined;
    } finally {
      setBusyCount((n) => Math.max(0, n - 1));
      setBusyLabel(null);
    }
  }, [toast]);

  const refresh = useCallback(async () => {
    const s = await run<ProjectState>("project.state", {}, { quiet: true });
    if (s) setState(s);
  }, [run]);

  const openFigure = useCallback(async (name: string | null, nextMode?: Mode) => {
    setFigureName(name);
    setSelection({});
    if (!name) {
      setFigure(null);
      return;
    }
    const f = await run<FigureDetail>("figure.get", { name }, { label: "Rendering" });
    if (f) setFigure(f);
    if (nextMode) setModeRaw(nextMode);
  }, [run]);

  const openComposition = useCallback(async (name: string | null) => {
    setCompositionName(name);
    if (!name) {
      setComposition(null);
      return;
    }
    const c = await run<CompositionDetail>("compose.get", { name }, { label: "Rendering" });
    if (c) setComposition(c);
  }, [run]);

  const setPref = useCallback(async (key: keyof Prefs, value: unknown) => {
    const p = await run<Prefs>("app.set_pref", { key, value }, { quiet: true });
    if (p) setPrefs(p);
    else setPrefs((old) => ({ ...old, [key]: value }));
  }, [run]);

  // Boot: wait for the engine, then load everything the shell needs.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const b = await call<Bootstrap>("app.bootstrap");
        if (cancelled) return;
        setBoot(b);
        setPrefs(b.prefs);
        const s = await call<ProjectState>("project.state");
        if (cancelled) return;
        setState(s);
        if (s.tables.length) {
          setTable(s.tables[0].name);
          setModeRaw(s.figures.length ? "studio" : "data");
          if (s.figures.length) openFigure(s.figures[0].name);
        }
      } catch (e) {
        setBootError((e as Error).message ?? String(e));
      }
    })();
    return () => { cancelled = true; };
  }, [openFigure]);

  // Keep selections valid when the project changes.
  useEffect(() => {
    if (!state) return;
    if (table && !state.tables.some((t) => t.name === table)) setTable(state.tables[0]?.name ?? null);
    if (!table && state.tables.length) setTable(state.tables[0].name);
    if (figureName && !state.figures.some((f) => f.name === figureName)) {
      setFigureName(null);
      setFigure(null);
    }
    if (compositionName && !state.compositions.some((c) => c.name === compositionName)) {
      setCompositionName(null);
      setComposition(null);
    }
  }, [state, table, figureName, compositionName]);

  const setMode = useCallback((m: Mode) => setModeRaw(m), []);

  const value = useMemo<AppValue>(() => ({
    boot, bootError, state, mode, setMode, table, setTable, figureName, figure, openFigure, setFigure,
    compositionName, composition, openComposition, setComposition, resultId, setResultId, history, dirty,
    busy: busyCount > 0, busyLabel, toasts, toast, confirm, confirmReq, run, refresh, setState, prefs, setPref,
    resolvedTheme, selection, setSelection, palette, setPalette, settingsOpen, setSettingsOpen, setBoot,
    linkedResults: figure?.results ?? [], recipe, setRecipe,
  }), [boot, bootError, state, mode, setMode, table, figureName, figure, openFigure, compositionName, composition,
    openComposition, resultId, history, dirty, busyCount, busyLabel, toasts, toast, confirm, confirmReq, run, refresh,
    prefs, setPref, resolvedTheme, selection, palette, settingsOpen, recipe]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export type Theme_ = Theme;
