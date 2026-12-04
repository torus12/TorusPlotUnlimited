/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useMemo, useState } from "react";
import { Icon } from "../components/Icon";
import { NewFigureDialog } from "../components/NewFigure";
import { PowerDialog } from "../components/PowerDialog";
import { ResultView, type FullResult } from "../components/ResultView";
import { Badge, Field, Seg, Switch } from "../components/ui";
import { useApp } from "../store";
import type { AnalysisInfo, ParamSpec, ProjectState } from "../types";

interface AnalysesResp { table: string; kind: string; names: Record<string, any>; analyses: AnalysisInfo[] }
interface Recommendation {
  analysis: string | null; label: string; params: Record<string, any>; reason: string; steps: string[];
  checks: { name: string; target?: string; status: string; detail: string }[];
  alternatives: { analysis: string; label: string; when: string; params: Record<string, any> }[];
  cautions: string[]; design: Record<string, any>;
}

const GOALS: Record<string, { value: string; label: string }[]> = {
  xy: [{ value: "", label: "Let TorusPlot decide" }, { value: "dose_response", label: "Dose–response / curve fit" }, { value: "relationship", label: "Relationship (regression / correlation)" }],
  multiple_variables: [
    { value: "", label: "Let TorusPlot decide" }, { value: "compare", label: "Compare groups" }, { value: "nested", label: "Nested replicates (cells within animals)" },
    { value: "survival", label: "Survival / time to event" }, { value: "regression", label: "Regression" }, { value: "ancova", label: "ANCOVA (adjust for a covariate)" },
  ],
};

function namesFor(kind: string, names: Record<string, any>): string[] {
  if (kind === "groups" || kind === "group") return names.groups ?? names.series ?? names.column_levels ?? [];
  if (kind === "columns" || kind === "column") return [...(names.numeric_columns ?? []), ...(names.categorical_columns ?? [])];
  return [];
}

function ParamInput({ p, value, onChange, names }: { p: ParamSpec; value: any; onChange: (v: any) => void; names: Record<string, any> }) {
  const options = p.choices?.length ? p.choices : namesFor(p.kind, names);
  if (p.kind === "bool") return <Switch label={p.label} checked={value ?? !!p.default} onChange={onChange} hint={p.help} />;
  let input;
  if (p.kind === "groups" || p.kind === "columns") {
    const sel: string[] = value ?? [];
    input = (
      <div className="chips">
        {options.map((o: string) => (
          <button key={o} className={`chip ${sel.includes(o) ? "on" : ""}`}
            onClick={() => onChange(sel.includes(o) ? sel.filter((x) => x !== o) : [...sel, o])}>{o}</button>
        ))}
        {options.length === 0 && <span className="xs muted">No names available</span>}
      </div>
    );
  } else if (options.length) {
    input = (
      <select className="select" value={value ?? ""} onChange={(e) => onChange(e.target.value || null)}>
        {(p.optional || p.default == null) && <option value="">{p.default != null ? `Default (${p.default})` : "Automatic"}</option>}
        {options.map((o: any) => <option key={String(o)} value={String(o)}>{String(o)}</option>)}
      </select>
    );
  } else if (p.kind === "float" || p.kind === "int") {
    input = <input className="input" type="number" step={p.kind === "int" ? 1 : "any"} value={value ?? ""} placeholder={p.default != null ? String(p.default) : "automatic"}
      onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} />;
  } else {
    input = <input className="input" value={value ?? ""} placeholder={p.default != null ? String(p.default) : ""} onChange={(e) => onChange(e.target.value || null)} />;
  }
  return <Field label={p.label} hint={p.help}>{input}</Field>;
}

export function AnalyzeView() {
  const app = useApp();
  const { table, setTable, state, run, setState, resultId, setResultId, recipe, setRecipe, confirm, toast, setMode } = app;
  const [info, setInfo] = useState<AnalysesResp | null>(null);
  const [rec, setRec] = useState<Recommendation | null>(null);
  const [paired, setPaired] = useState<"no" | "yes" | "unsure">("unsure");
  const [control, setControl] = useState("");
  const [goal, setGoal] = useState("");
  const [analysis, setAnalysis] = useState("");
  const [params, setParams] = useState<Record<string, any>>({});
  const [result, setResult] = useState<FullResult | null>(null);
  const [newFig, setNewFig] = useState(false);
  const [powerOpen, setPowerOpen] = useState(false);
  const tbl = state?.tables.find((t) => t.name === table);

  useEffect(() => {
    if (!table) return;
    setRec(null);
    setInfo(null);
    run<AnalysesResp>("stats.analyses", { table }, { quiet: true }).then((a) => setInfo(a ?? null));
  }, [table, run]);

  // Recipes pre-fill the design questions; the recommendation still has to be reviewed and confirmed.
  useEffect(() => {
    if (recipe && tbl && tbl.summary && info) {
      if (recipe.paired) setPaired("yes");
      recommend(recipe.paired ? "yes" : paired);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recipe, info]);

  useEffect(() => {
    if (!resultId) { setResult(null); return; }
    run<FullResult>("stats.result", { result_id: resultId }, { quiet: true }).then((r) => setResult(r ?? null));
  }, [resultId, run, state]);

  const byCategory = useMemo(() => {
    const m = new Map<string, AnalysisInfo[]>();
    for (const a of info?.analyses ?? []) m.set(a.category, [...(m.get(a.category) ?? []), a]);
    return [...m.entries()];
  }, [info]);
  const current = info?.analyses.find((a) => a.key === analysis);

  async function recommend(p = paired) {
    if (!table) return;
    const r = await run<Recommendation>("stats.recommend", {
      table, paired: p === "unsure" ? null : p === "yes", control: control || null, goal: goal || null,
    }, { label: "Checking the design" });
    if (r) {
      setRec(r);
      if (r.analysis) {
        setAnalysis(r.analysis);
        setParams(r.params ?? {});
      }
    }
  }

  const runIt = async () => {
    if (!table || !analysis) return;
    let allowApprox = false;
    if (tbl?.approximate) {
      allowApprox = await confirm({
        title: "Run on approximate (digitised) data?",
        body: "These values were read off an image. The result will be labelled APPROXIMATE everywhere it appears and cannot be presented as an exact re-analysis.",
        confirm: "Run anyway",
      });
      if (!allowApprox) return;
    }
    if (rec?.analysis && rec.analysis !== analysis) {
      const ok = await confirm({
        title: "Use a different test than recommended?",
        body: `The engine recommended “${rec.label}” for this design. You chose “${current?.label ?? analysis}”. Your choice is recorded in the project's audit log and methods text.`,
        confirm: "Use my choice",
      });
      if (!ok) return;
    }
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== null && v !== "" && !(Array.isArray(v) && v.length === 0)));
    const r = await run<{ result: FullResult; state: ProjectState }>("stats.run", { table, analysis, params: clean, allow_approximate: allowApprox },
      { label: "Running analysis" });
    if (r) {
      setState(r.state);
      setResultId(r.result.id);
      setResult(r.result);
      toast(`${r.result.test_name}: ${r.result.summary ?? "done"}`, "ok");
    }
  };

  if (!state?.tables.length) {
    return (
      <div className="main"><div className="page narrow">
        <h1>Analyze</h1>
        <p className="lede">Add a data table first — then TorusPlot recommends a test from your design and checks its assumptions.</p>
        <div className="row" style={{ gap: 8 }}>
          <button className="btn primary" onClick={() => setMode("data")}><Icon name="data" /> Add data</button>
          <button className="btn" onClick={() => setPowerOpen(true)}><Icon name="analyze" /> Plan sample size (power)</button>
        </div>
      </div>
      {powerOpen && <PowerDialog onClose={() => setPowerOpen(false)} />}
      </div>
    );
  }

  const groupNames: string[] = info?.names?.groups ?? [];
  const resultStale = !!state.results.find((r) => r.id === resultId)?.stale;

  return (
    <div className="main">
      <div className="workbench">
        <div className="side">
          <Field label="Data table">
            <select className="select" value={table ?? ""} onChange={(e) => { setTable(e.target.value); setRecipe(null); }}>
              {state.tables.map((t) => <option key={t.name} value={t.name}>{t.name}</option>)}
            </select>
          </Field>
          {tbl && <div className="note">{tbl.summary}</div>}

          <div className="section-head" style={{ padding: "10px 0 6px" }}><Icon name="wand" /> Recommend a test</div>
          {(info?.kind === "column" || info?.kind === "grouped") && (
            <Field label="Are the measurements paired?" hint="Paired = the same subject, animal or batch is measured in every group (before/after, matched samples).">
              <Seg value={paired} onChange={setPaired} options={[{ value: "no", label: "Independent" }, { value: "yes", label: "Paired" }, { value: "unsure", label: "Not sure" }]} />
            </Field>
          )}
          {info?.kind === "column" && groupNames.length >= 3 && (
            <Field label="Control group (optional)" hint="Compares every group with the control (Dunnett) instead of all pairs.">
              <select className="select" value={control} onChange={(e) => setControl(e.target.value)}>
                <option value="">No control — compare all pairs</option>
                {groupNames.map((g) => <option key={g} value={g}>{g}</option>)}
              </select>
            </Field>
          )}
          {GOALS[info?.kind ?? ""] && (
            <Field label="What do you want to know?">
              <select className="select" value={goal} onChange={(e) => setGoal(e.target.value)}>
                {GOALS[info!.kind].map((g) => <option key={g.value} value={g.value}>{g.label}</option>)}
              </select>
            </Field>
          )}
          <button className="btn block" onClick={() => recommend()}><Icon name="wand" /> Recommend</button>

          {rec && (
            <div className="rec-card">
              <div className="rt">{rec.analysis ? rec.label : "No single test fits"}</div>
              <div className="small selectable" style={{ lineHeight: 1.45 }}>{rec.reason}</div>
              {rec.steps?.length > 0 && <ol>{rec.steps.map((s, i) => <li key={i}>{s}</li>)}</ol>}
              {rec.checks?.slice(0, 6).map((c, i) => (
                <div key={i} className="check-row"><Badge level={c.status === "pass" ? "pass" : c.status === "fail" ? "fail" : c.status === "warn" ? "warn" : "info"} />
                  <span className="xs">{c.name}{c.target ? ` · ${c.target}` : ""}</span></div>
              ))}
              {rec.cautions?.map((c, i) => <div key={i} className="check-row"><Badge level="warn" /><span className="xs">{c}</span></div>)}
              {rec.alternatives?.length > 0 && (
                <div className="xs mt">
                  <div className="muted" style={{ marginBottom: 4 }}>Alternatives</div>
                  {rec.alternatives.map((a) => (
                    <div key={a.analysis} className="row" style={{ marginBottom: 3 }}>
                      <button className="chip" onClick={() => { setAnalysis(a.analysis); setParams(a.params ?? {}); }}>{a.label}</button>
                      <span className="muted">{a.when}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          <div className="section-head" style={{ padding: "12px 0 6px" }}><Icon name="analyze" /> Analysis</div>
          <Field label="Method">
            <select className="select" value={analysis} onChange={(e) => { setAnalysis(e.target.value); setParams({}); }}>
              <option value="">Choose an analysis…</option>
              {byCategory.map(([cat, items]) => (
                <optgroup key={cat} label={cat}>
                  {items.map((a) => <option key={a.key} value={a.key}>{a.label}{rec?.analysis === a.key ? "  ★ recommended" : ""}</option>)}
                </optgroup>
              ))}
            </select>
          </Field>
          {current && <div className="note">{current.description}</div>}
          {current?.params.map((p) => (
            <ParamInput key={p.name} p={p} names={info?.names ?? {}} value={params[p.name]}
              onChange={(v) => setParams({ ...params, [p.name]: v })} />
          ))}
          <button className="btn primary block lg" disabled={!analysis} onClick={runIt}><Icon name="play" /> Run analysis</button>
          <div className="note mt">Outlier tests only flag values; nothing is removed from your data. Results are never edited after they are computed.</div>
          <button className="btn block mt" onClick={() => setPowerOpen(true)}><Icon name="analyze" /> Power and sample size…</button>
        </div>

        <div className="content">
          {result && result.table === table ? (
            <>
              <div className="row" style={{ justifyContent: "flex-end", gap: 6, marginBottom: 4 }}>
                <button className="btn sm" onClick={() => setNewFig(true)} disabled={resultStale}><Icon name="figure" /> Make a figure with this result</button>
              </div>
              <ResultView result={result} stale={resultStale} />
            </>
          ) : (
            <div className="empty-art" style={{ margin: "12vh auto" }}>
              <Icon name="analyze" size={36} />
              <h3 style={{ marginTop: 10 }}>Choose how to analyse “{table}”</h3>
              <p>Answer the design questions and press <b>Recommend</b>. TorusPlot checks normality and equal variance, explains its choice, and pre-selects the test — you confirm it by running.</p>
            </div>
          )}
        </div>
      </div>
      {powerOpen && <PowerDialog onClose={() => setPowerOpen(false)} />}
      {newFig && table && <NewFigureDialog table={result?.table ?? table} resultId={result?.id} onClose={() => setNewFig(false)} />}
    </div>
  );
}
