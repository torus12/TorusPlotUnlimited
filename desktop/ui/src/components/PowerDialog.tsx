import { useState } from "react";
import { Icon } from "./Icon";
import { Badge, Field, Modal, Seg, fmtNum } from "./ui";
import { useApp } from "../store";

type Design = "unpaired" | "paired" | "one-sample" | "anova";
type Solve = "n" | "power" | "effect_size";

interface PowerResult {
  interpretation: string; warnings: string[]; methods_text: string; test_name: string;
  parameters: { name: string; value: number | null }[];
}

const DESIGNS: { value: Design; label: string }[] = [
  { value: "unpaired", label: "Two independent groups" },
  { value: "paired", label: "Paired" },
  { value: "one-sample", label: "One group vs value" },
  { value: "anova", label: "3+ groups (ANOVA)" },
];

/** Sample size / power planning with the engine's noncentral t and F calculations (no data needed). */
export function PowerDialog({ onClose }: { onClose: () => void }) {
  const { run } = useApp();
  const [design, setDesign] = useState<Design>("unpaired");
  const [solve, setSolve] = useState<Solve>("n");
  const [effect, setEffect] = useState("0.8");
  const [n, setN] = useState("10");
  const [power, setPower] = useState("0.8");
  const [alpha, setAlpha] = useState("0.05");
  const [k, setK] = useState("3");
  const [out, setOut] = useState<PowerResult | null>(null);
  const anova = design === "anova";
  const esLabel = anova ? "Effect size (Cohen's f)" : "Effect size (Cohen's d)";
  const esHint = anova ? "f: 0.10 small · 0.25 medium · 0.40 large" : "d = expected difference ÷ SD: 0.2 small · 0.5 medium · 0.8 large";
  const nLabel = design === "paired" ? "Number of pairs" : design === "one-sample" ? "Number of values" : "n per group";

  const num = (s: string) => (s.trim() === "" ? null : Number(s));
  const calc = async () => {
    const params: Record<string, unknown> = {
      design, alpha: num(alpha) ?? 0.05,
      effect_size: solve === "effect_size" ? null : num(effect),
      n: solve === "n" ? null : num(n),
      power: solve === "power" ? null : num(power),
    };
    if (anova) params.k_groups = Math.round(num(k) ?? 3);
    const r = await run<PowerResult>("stats.power", params, { label: "Calculating" });
    if (r) setOut(r);
  };

  const input = (value: string, set: (v: string) => void, disabled: boolean, aria: string) => (
    <input className="input" inputMode="decimal" value={disabled ? "" : value} placeholder={disabled ? "solved" : ""}
      disabled={disabled} aria-label={aria} onChange={(e) => { set(e.target.value); setOut(null); }}
      onKeyDown={(e) => { if (e.key === "Enter") calc(); }} />
  );

  return (
    <Modal title="Power and sample size" icon={<Icon name="analyze" />} onClose={onClose} wide
      footer={<>
        <button className="btn" onClick={onClose}>Close</button>
        <button className="btn primary" onClick={calc}><Icon name="play" /> Calculate</button>
      </>}>
      <p className="small muted" style={{ marginTop: 0 }}>
        Plan an experiment before collecting data. Uses the same noncentral t / F calculations as the rest of the
        engine. Nothing is added to your project.
      </p>
      <Field label="Design"><Seg value={design} onChange={(v) => { setDesign(v); setOut(null); }} options={DESIGNS} /></Field>
      <Field label="Solve for">
        <Seg value={solve} onChange={(v) => { setSolve(v); setOut(null); }} options={[
          { value: "n", label: "Sample size" }, { value: "power", label: "Power" }, { value: "effect_size", label: "Detectable effect" }]} />
      </Field>
      <div className="grid2">
        <Field label={esLabel} hint={esHint}>{input(effect, setEffect, solve === "effect_size", esLabel)}</Field>
        <Field label={nLabel}>{input(n, setN, solve === "n", nLabel)}</Field>
        <Field label="Power" hint="Chance of detecting the effect if it is real; 0.8 is the usual target.">{input(power, setPower, solve === "power", "Power")}</Field>
        <Field label="Alpha (two-sided)">{input(alpha, setAlpha, false, "Alpha")}</Field>
        {anova && <Field label="Number of groups">{input(k, setK, false, "Number of groups")}</Field>}
      </div>
      {out && (
        <div className="rec-card selectable" style={{ marginTop: 12 }}>
          <div className="rt">{out.test_name}</div>
          <div className="small" style={{ lineHeight: 1.5 }}>{out.interpretation}</div>
          <table className="plain mt"><tbody>
            {out.parameters.map((p) => <tr key={p.name}><td>{p.name}</td><td className="num">{fmtNum(p.value, 4)}</td></tr>)}
          </tbody></table>
          {out.warnings.map((w, i) => <div key={i} className="check-row"><Badge level="warn" /><span className="xs">{w}</span></div>)}
          <div className="xs muted mt">{out.methods_text}</div>
        </div>
      )}
    </Modal>
  );
}
