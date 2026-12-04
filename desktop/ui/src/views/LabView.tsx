/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useState } from "react";
import { SvgThumb } from "../components/FigureCanvas";
import { Icon } from "../components/Icon";
import { Field, Seg } from "../components/ui";
import { useApp } from "../store";
import type { FigureDetail, ProjectState } from "../types";

interface Variant { index: number; title: string; description: string; svg: string }
interface VariantsResp { token: string; figure: string; variants: Variant[]; unchanged: string[] }
interface Proposal {
  source: string; token: string; svg: string; warnings: string[]; spec: any; reference_png?: string | null; extraction?: any;
}

export function LabView() {
  const app = useApp();
  const { figure, figureName, state, run, setState, setFigure, openFigure, toast, boot, setSettingsOpen, setMode, table } = app;
  const [count, setCount] = useState("6");
  const [variants, setVariants] = useState<VariantsResp | null>(null);
  const [proposal, setProposal] = useState<Proposal | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [request, setRequest] = useState("");
  const [instruction, setInstruction] = useState("");
  const [answer, setAnswer] = useState("");
  const [shares, setShares] = useState<string | null>(null);
  const [newFromText, setNewFromText] = useState(false);
  const ai = boot?.ai.settings;

  useEffect(() => { setVariants(null); setProposal(null); setErrors([]); }, [figureName]);

  const uniqueName = (base: string) => {
    const taken = new Set([...(state?.figures ?? []).map((f) => f.name), ...(state?.compositions ?? []).map((c) => c.name)]);
    let n = base, i = 2;
    while (taken.has(n)) n = `${base} ${i++}`;
    return n;
  };

  const accept = async (token: string, index: number, asNew: string | null) => {
    const r = await run<{ figure: FigureDetail; state: ProjectState }>("figure.accept_proposal", { token, index, as_new: asNew },
      { label: "Applying" });
    if (r) {
      setState(r.state);
      if (asNew) {
        await openFigure(r.figure.name);
        toast(`Saved as new figure “${r.figure.name}”`, "ok");
      } else {
        setFigure(r.figure);
        toast("Applied. Ctrl+Z restores the previous design.", "ok");
      }
      setProposal(null);
    }
  };

  const generate = async () => {
    if (!figure) return;
    setProposal(null);
    const r = await run<VariantsResp>("figure.variants", { name: figure.name, count: Number(count) }, { label: "Designing variants" });
    if (r) setVariants(r);
  };

  const describe = async () => {
    setErrors([]);
    const r = await run<any>("ai.describe", { text: request, figure: newFromText ? null : figure?.name ?? null, table: newFromText ? table : null },
      { label: "Asking AI" });
    if (!r) return;
    if (!r.ok) { setErrors(r.errors ?? ["The AI answer could not be used."]); return; }
    setProposal({ source: "AI proposal", ...r });
  };

  const copyPrompt = async () => {
    const r = await run<{ prompt: string; shares: string }>("ai.outside_prompt", { instruction, figure: figure?.name ?? null });
    if (!r) return;
    try {
      await navigator.clipboard.writeText(r.prompt);
      setShares(r.shares);
      toast("Prompt copied. Paste it into any chatbot, then paste its answer below.", "ok");
    } catch {
      toast("Could not access the clipboard.", "error");
    }
  };

  const importAnswer = async () => {
    setErrors([]);
    const r = await run<any>("ai.import_answer", { text: answer, figure: figure?.name ?? null }, { label: "Checking the answer" });
    if (!r) return;
    if (!r.ok) { setErrors(r.errors ?? ["The answer could not be used."]); return; }
    setProposal({ source: "Chatbot answer", ...r });
  };

  const matchRef = async () => {
    if (!figure) return;
    const r = await run<any>("ai.match_reference", { figure: figure.name }, { label: "Reading the reference style" });
    if (r) setProposal({ source: "Reference style", warnings: [], ...r });
  };

  if (!figure) {
    return (
      <div className="main"><div className="page narrow">
        <div className="ai-head"><div className="ai-orb"><Icon name="lab" /></div><h1 style={{ margin: 0 }}>AI Figure Lab</h1></div>
        <p className="lede">Open a figure to explore design directions. The Lab changes presentation only — data, statistics, error-bar definitions and axis limits stay locked.</p>
        {state?.figures.length
          ? <div className="row" style={{ flexWrap: "wrap" }}>{state.figures.map((f) => <button key={f.name} className="btn" onClick={() => openFigure(f.name)}>{f.name}</button>)}</div>
          : <button className="btn primary" onClick={() => setMode(state?.tables.length ? "analyze" : "data")}>Create a figure first</button>}
      </div></div>
    );
  }

  return (
    <div className="main">
      <div className="lab">
        <div className="side">
          <div className="ai-head"><div className="ai-orb"><Icon name="lab" /></div><b style={{ fontSize: 15 }}>AI Figure Lab</b></div>
          <Field label="Figure">
            <select className="select" value={figure.name} onChange={(e) => openFigure(e.target.value)}>
              {state?.figures.map((f) => <option key={f.name} value={f.name}>{f.name}</option>)}
            </select>
          </Field>

          <div className="section-head" style={{ padding: "10px 0 4px" }}><Icon name="grid" /> Design directions</div>
          <div className="note">Curated looks (editorial, accessible, monochrome, presentation…) rendered from your figure. Runs offline; no AI needed.</div>
          <div className="row">
            <Seg value={count} onChange={setCount} options={[{ value: "4", label: "4" }, { value: "6", label: "6" }, { value: "8", label: "8" }]} />
            <button className="btn primary grow" onClick={generate}><Icon name="wand" /> Generate</button>
          </div>

          <div className="divider" />
          <div className="section-head" style={{ padding: "2px 0 4px" }}><Icon name="chat" /> Describe a change</div>
          <textarea className="textarea" value={request} onChange={(e) => setRequest(e.target.value)}
            placeholder={"e.g. “box plot with all points, Okabe-Ito colours, no top/right axis lines, wider than tall”"} />
          <label className="switch" style={{ fontSize: 12 }}><span>Create a new figure from “{table}” instead</span>
            <input type="checkbox" checked={newFromText} onChange={(e) => setNewFromText(e.target.checked)} /><span className="track" /></label>
          {ai?.enabled
            ? <button className="btn ai block" disabled={!request.trim()} onClick={describe}><Icon name="lab" /> Ask {ai.provider === "mock" ? "offline demo" : ai.provider}</button>
            : <button className="btn block" onClick={() => setSettingsOpen(true)}><Icon name="settings" /> Turn on an AI provider…</button>}
          <div className="note">{ai?.enabled && ai.provider !== "mock" && ai.provider !== "ollama"
            ? "Sent to the provider: your request, table and group names, sizes, and this figure's spec. Not sent: data values or results."
            : "Runs on this computer."}</div>

          <div className="divider" />
          <div className="section-head" style={{ padding: "2px 0 4px" }}><Icon name="copy" /> Ask any chatbot</div>
          <div className="note">No account needed here: copy a prompt into ChatGPT, Claude, Gemini or any assistant, then paste its answer back. TorusPlot validates it before anything changes.</div>
          <textarea className="textarea" style={{ minHeight: 60 }} value={instruction} onChange={(e) => setInstruction(e.target.value)} placeholder="What should change? (optional)" />
          <button className="btn block" onClick={copyPrompt}><Icon name="copy" /> Copy prompt</button>
          {shares && <div className="note">Shared in the prompt: {shares}</div>}
          <textarea className="textarea code mt" style={{ minHeight: 70 }} value={answer} onChange={(e) => setAnswer(e.target.value)} placeholder="Paste the chatbot's answer (JSON) here" />
          <button className="btn block" disabled={!answer.trim()} onClick={importAnswer}><Icon name="check" /> Check answer</button>

          <div className="divider" />
          <div className="section-head" style={{ padding: "2px 0 4px" }}><Icon name="image" /> Match a reference</div>
          <div className="note">Pick an image of a figure whose look you like. Only its style (palette, axes, grid, proportions) is borrowed — never its data.</div>
          <button className="btn block" onClick={matchRef}><Icon name="image" /> Choose reference image…</button>
        </div>

        <div className="content">
          <div className="invariants">
            <span className="small muted" style={{ marginRight: 4 }}>Locked:</span>
            {(variants?.unchanged ?? ["data", "plot type", "error bars", "axis scales and limits", "statistics annotations"]).map((u) => (
              <span key={u} className="badge info"><Icon name="check" size={11} />{u}</span>
            ))}
          </div>

          {errors.length > 0 && (
            <div className="card tight" style={{ borderColor: "var(--fail)", marginBottom: 14 }}>
              <b>The answer was not applied</b>
              {errors.map((e, i) => <div key={i} className="small selectable" style={{ marginTop: 4 }}>{e}</div>)}
            </div>
          )}

          {proposal && (
            <div style={{ marginBottom: 22 }}>
              <div className="row" style={{ marginBottom: 10 }}>
                <span className="badge ai">{proposal.source.toUpperCase()}</span>
                <b>Preview — nothing has changed yet</b>
                <span className="grow" />
                <button className="btn ghost sm" onClick={() => setProposal(null)}>Discard</button>
                <button className="btn sm" onClick={() => accept(proposal.token, 0, uniqueName(`${figure.name} (${proposal.source})`))}>Save as new figure</button>
                <button className="btn primary sm" onClick={() => accept(proposal.token, 0, newFromText && proposal.source === "AI proposal" ? uniqueName("Figure") : null)}>
                  {newFromText && proposal.source === "AI proposal" ? "Create figure" : "Apply to figure"}
                </button>
              </div>
              <div className="compare">
                <div className="variant current">
                  <div className="thumb">
                    {proposal.reference_png
                      ? <img alt="Reference" src={`data:image/png;base64,${proposal.reference_png}`} style={{ maxWidth: "100%", maxHeight: "100%" }} />
                      : <SvgThumb svg={figure.svg} />}
                  </div>
                  <div className="vb"><span className="vt">{proposal.reference_png ? "Reference image" : "Current"}</span></div>
                </div>
                <div className="variant">
                  <div className="thumb"><SvgThumb svg={proposal.svg} /></div>
                  <div className="vb"><span className="vt">Proposed</span></div>
                </div>
              </div>
              {proposal.warnings?.length > 0 && proposal.warnings.map((w, i) => <div key={i} className="check-row"><span className="badge warn">NOTE</span><span className="small">{w}</span></div>)}
            </div>
          )}

          {variants ? (
            <div className="variants">
              <div className="variant current">
                <div className="thumb"><SvgThumb svg={figure.svg} /></div>
                <div className="vb"><div><div className="vt">Current design</div><div className="vd">{figure.spec.style?.preset}</div></div></div>
              </div>
              {variants.variants.map((v) => (
                <div key={v.index} className="variant">
                  <div className="thumb"><SvgThumb svg={v.svg} /></div>
                  <div className="vb">
                    <div className="grow"><div className="vt">{v.title}</div><div className="vd">{v.description}</div></div>
                    <button className="icon-btn sm" title="Save as a new figure" onClick={() => accept(variants.token, v.index, uniqueName(`${figure.name} ${v.title}`))}><Icon name="copy" size={14} /></button>
                    <button className="btn sm primary" onClick={() => accept(variants.token, v.index, null)}>Apply</button>
                  </div>
                </div>
              ))}
            </div>
          ) : !proposal && (
            <div className="empty-art" style={{ margin: "10vh auto" }}>
              <div className="ai-orb" style={{ width: 46, height: 46, margin: "0 auto", borderRadius: 14 }}><Icon name="lab" size={22} /></div>
              <h3 style={{ marginTop: 12, color: "var(--text)" }}>Explore “{figure.name}”</h3>
              <p>Generate design directions, describe a change in words, or borrow the look of a figure you admire. Every result is a preview you can apply, save as a new figure, or discard.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
