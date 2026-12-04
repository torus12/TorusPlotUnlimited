/* eslint-disable @typescript-eslint/no-explicit-any */
import { useState } from "react";
import { useApp } from "../store";
import { Icon } from "./Icon";
import { Badge, fmtNum, fmtP } from "./ui";

export type FullResult = Record<string, any>;

function Table({ rows, cols }: { rows: any[]; cols: { key: string; label: string; p?: boolean; num?: boolean }[] }) {
  return (
    <div className="table-wrap" style={{ border: 0, background: "transparent" }}>
      <table className="plain selectable">
        <thead><tr>{cols.map((c) => <th key={c.key}>{c.label}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c.key} className={c.num || c.p ? "num" : ""}>
                  {c.p ? fmtP(r[c.key]) : typeof r[c.key] === "boolean" ? (r[c.key] ? "Yes" : "No") : fmtNum(r[c.key], 5)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ResultView({ result, stale, compact }: { result: FullResult; stale?: boolean; compact?: boolean }) {
  const { toast } = useApp();
  const [showAll, setShowAll] = useState(false);
  const es = (result.effect_sizes ?? [])[0];
  const comps: any[] = result.comparisons ?? [];
  const copy = (text: string, what: string) => {
    navigator.clipboard?.writeText(text).then(() => toast(`${what} copied`, "ok"), () => toast("Copy failed", "error"));
  };
  const statText = result.statistic != null
    ? `${result.statistic_name ?? "Statistic"}${result.df != null ? `(${fmtNum(result.df, 3)}${result.df2 != null ? `, ${fmtNum(result.df2, 3)}` : ""})` : ""} = ${fmtNum(result.statistic)}`
    : null;

  return (
    <div>
      <div className="row" style={{ alignItems: "center", marginBottom: 6 }}>
        <h2 style={{ margin: 0 }}>{result.test_name}</h2>
        <span className="muted xs selectable">{result.id}</span>
        {stale && <Badge level="warn">STALE</Badge>}
        {result.approximate_data && <Badge level="warn">APPROXIMATE DATA</Badge>}
        <span className="grow" />
      </div>
      {stale && (
        <div className="banner" style={{ marginTop: 6 }}>
          <Icon name="warn" />
          <div className="grow">The table changed after this analysis ran. Run it again before you use these numbers.</div>
        </div>
      )}
      {result.interpretation && (
        <div className={`interp selectable ${result.significant ? "sig" : ""}`}>{result.interpretation}</div>
      )}
      <div className="metrics">
        {statText && <div className="metric"><div className="k">Test statistic</div><div className="v selectable" style={{ fontSize: 15 }}>{statText}</div></div>}
        {result.p_value != null && <div className="metric"><div className="k">P value</div><div className="v selectable">{fmtP(result.p_value)}</div></div>}
        {result.n_total != null && <div className="metric"><div className="k">Total n</div><div className="v">{result.n_total}</div></div>}
        {es && <div className="metric"><div className="k">{es.name}{es.magnitude ? ` (${es.magnitude})` : ""}</div>
          <div className="v selectable" style={{ fontSize: 15 }}>{fmtNum(es.value, 3)}{es.ci_low != null ? <span className="xs muted"> [{fmtNum(es.ci_low, 3)}, {fmtNum(es.ci_high, 3)}]</span> : null}</div></div>}
        {result.alpha != null && <div className="metric"><div className="k">Alpha · tails</div><div className="v" style={{ fontSize: 15 }}>{result.alpha} · {result.alternative ?? "two-sided"}</div></div>}
      </div>

      {comps.length > 0 && (
        <>
          <h3 className="mt">Comparisons {result.correction ? <span className="muted small">— {result.correction}</span> : null}</h3>
          <Table rows={showAll || compact ? comps : comps.slice(0, 12)} cols={[
            { key: "group_a", label: "A" }, { key: "group_b", label: "B" },
            { key: "estimate", label: "Difference", num: true }, { key: "ci_low", label: "CI low", num: true },
            { key: "ci_high", label: "CI high", num: true }, { key: "p_adjusted", label: "Adjusted P", p: true },
            { key: "significant", label: "Significant" },
          ]} />
          {!compact && comps.length > 12 && !showAll && <button className="btn ghost sm" onClick={() => setShowAll(true)}>Show all {comps.length}</button>}
        </>
      )}

      {!compact && result.anova_table?.length > 0 && (
        <>
          <h3 className="mt">ANOVA table</h3>
          <Table rows={result.anova_table} cols={[
            { key: "source", label: "Source" }, { key: "ss", label: "SS", num: true }, { key: "df", label: "DF", num: true },
            { key: "ms", label: "MS", num: true }, { key: "f", label: "F", num: true }, { key: "p", label: "P", p: true },
          ]} />
        </>
      )}

      {!compact && result.parameters?.length > 0 && !result.descriptives?.length && (
        <>
          <h3 className="mt">Parameters</h3>
          <Table rows={result.parameters} cols={[
            { key: "name", label: "Parameter" }, { key: "value", label: "Estimate", num: true }, { key: "se", label: "SE", num: true },
            { key: "ci_low", label: "CI low", num: true }, { key: "ci_high", label: "CI high", num: true },
          ]} />
        </>
      )}

      {!compact && result.descriptives?.length > 0 && (
        <>
          <h3 className="mt">Descriptive statistics</h3>
          <Table rows={result.descriptives} cols={[
            { key: "group", label: "Group" }, { key: "n", label: "n", num: true }, { key: "mean", label: "Mean", num: true },
            { key: "sd", label: "SD", num: true }, { key: "sem", label: "SEM", num: true }, { key: "median", label: "Median", num: true },
            { key: "ci_low", label: "95% CI low", num: true }, { key: "ci_high", label: "95% CI high", num: true },
          ]} />
        </>
      )}

      {result.assumptions?.length > 0 && (
        <>
          <h3 className="mt">Assumptions</h3>
          {result.assumptions.map((a: any, i: number) => (
            <div key={i} className="check-row">
              <Badge level={a.status === "pass" ? "pass" : a.status === "fail" ? "fail" : a.status === "warn" ? "warn" : "info"} />
              <div><b>{a.name}</b>{a.target ? <span className="muted"> · {a.target}</span> : null} — <span className="selectable">{a.detail}</span></div>
            </div>
          ))}
        </>
      )}

      {result.warnings?.length > 0 && (
        <>
          <h3 className="mt">Warnings</h3>
          {result.warnings.map((w: string, i: number) => (
            <div key={i} className="check-row"><Badge level="warn" /><div className="selectable">{w}</div></div>
          ))}
        </>
      )}

      {result.methods_text && (
        <>
          <div className="row mt" style={{ alignItems: "center" }}>
            <h3 style={{ margin: 0 }}>Methods text</h3>
            <span className="grow" />
            <button className="btn ghost sm" onClick={() => copy(result.methods_text, "Methods text")}><Icon name="copy" /> Copy</button>
          </div>
          <div className="methods selectable mt">{result.methods_text}</div>
        </>
      )}
      {!compact && result.why_chosen && <p className="small muted mt" style={{ lineHeight: 1.5 }}><b>Why this test:</b> {result.why_chosen}</p>}
      {!compact && result.citations?.length > 0 && (
        <p className="xs muted" style={{ lineHeight: 1.5 }}>References: {result.citations.map((c: any) => typeof c === "string" ? c : c.text ?? c.citation ?? JSON.stringify(c)).join("; ")}</p>
      )}
    </div>
  );
}
