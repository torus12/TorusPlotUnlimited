// Shapes returned by torusplot/desktop/api.py (only the fields the interface reads).
/* eslint-disable @typescript-eslint/no-explicit-any */

export type Mode = "home" | "data" | "analyze" | "studio" | "lab" | "compose" | "export";
export type Theme = "system" | "light" | "dark";

export interface Prefs {
  theme: Theme;
  guided: boolean;
  onboarded: boolean;
}

export interface Recipe {
  id: string;
  title: string;
  area: string;
  sample: string;
  plot_type: string;
  summary: string;
  design: string;
  steps: string[];
  analysis?: { key: string; params: Record<string, unknown> };
  paired?: boolean;
}

export interface Preset {
  name: string;
  description: string;
  width_mm: number;
  height_mm: number;
  font_family: string;
  font_size: number;
  palette: string;
}

export interface Styles {
  presets: Preset[];
  palettes: { name: string; colors: string[]; note?: string }[];
  plot_types: { key: string; label: string; description: string; tables: string[] }[];
  error_bars: string[];
  points: string[];
  annotation_formats: string[];
  axis_scales: string[];
  legend_positions: string[];
  panel_labels: string[];
}

export interface AIPublic {
  settings: Record<string, any>;
  providers: string[];
  key_store: boolean;
  keys: Record<string, boolean>;
}

export interface Bootstrap {
  app_name: string;
  version: string;
  prefs: Prefs;
  documents: string;
  portable: boolean;
  recent: { index: number; name: string; path: string; opened: string; exists: boolean }[];
  recovery: { saved_at: string; name: string; path: string | null } | null;
  styles: Styles;
  recipes: Recipe[];
  ai: AIPublic;
  methods: string[];
}

export interface TableSummary {
  name: string;
  kind: string;
  kind_label: string;
  rows: number;
  columns: number;
  summary: string;
  approximate: boolean;
}

export interface ResultSummary {
  id: string;
  analysis: string;
  test_name: string;
  table: string;
  summary: string;
  significant: boolean | null;
  comparisons: number;
  stale: boolean;
}

export interface FigureSummary {
  name: string;
  plot_type: string;
  table: string;
  stat_result_ids: string[];
  summary: string;
  label: string;
}

export interface CompositionSummary {
  name: string;
  rows: number;
  cols: number;
  panels: string[];
  summary: string;
}

export interface ProjectState {
  project: string;
  tables: TableSummary[];
  results: ResultSummary[];
  figures: FigureSummary[];
  compositions: CompositionSummary[];
  path: string | null;
  dirty: boolean;
  log: string[];
}

export interface ResultBrief {
  id: string;
  test_name: string;
  summary: string;
  interpretation: string | null;
  p_value: number | null;
  statistic: number | null;
  statistic_name: string | null;
  df: number | null;
  df2: number | null;
  significant: boolean | null;
  effect_sizes: any[];
  comparisons: any[];
  assumptions: { name: string; status: string; detail: string; target?: string }[];
  methods_text: string | null;
  warnings: string[];
  stale: boolean;
}

export interface FigureDetail {
  name: string;
  kind: "figure";
  spec: any;
  svg: string;
  warnings: string[];
  size_mm: [number, number] | null;
  label: string;
  results: ResultBrief[];
}

export interface CompositionDetail {
  name: string;
  kind: "composition";
  spec: any;
  svg: string;
  warnings: string[];
  size_mm: [number, number];
}

export interface ParamSpec {
  name: string;
  label: string;
  kind: string;
  default: any;
  choices: any[];
  optional: boolean;
  help: string;
}

export interface AnalysisInfo {
  key: string;
  label: string;
  category: string;
  description: string;
  params: ParamSpec[];
}

export interface PreflightCheck {
  id: string;
  level: "pass" | "info" | "warn" | "fail";
  title: string;
  detail: string;
}
