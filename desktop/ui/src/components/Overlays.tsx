import { useEffect, useMemo, useRef, useState } from "react";
import mark from "../assets/icon.svg";
import { useActions } from "../actions";
import { useApp } from "../store";
import type { AIPublic, Mode } from "../types";
import { Icon } from "./Icon";
import { MODES } from "./Shell";
import { Field, Modal, Seg, Switch } from "./ui";

export function Splash({ error }: { error?: string | null }) {
  return (
    <div className="splash">
      <div className="inner">
        <img src={mark} alt="" />
        <div className="wm">TorusPlot <span>Studio</span></div>
        <div className="sub">{error ? "The statistics engine could not start." : "Science, beautifully expressed."}</div>
        {error
          ? <div style={{ marginTop: 18, maxWidth: 520, color: "#F49A94", lineHeight: 1.5 }} className="selectable">
              {error}
              <div style={{ marginTop: 14 }}><button className="btn" onClick={() => location.reload()}>Try again</button></div>
            </div>
          : <div className="bar"><i /></div>}
      </div>
    </div>
  );
}

export function Toasts() {
  const { toasts } = useApp();
  return (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`}>
          <Icon name={t.kind === "error" ? "warn" : t.kind === "ok" ? "check2" : "info"} />
          <div className="selectable">{t.text}</div>
        </div>
      ))}
    </div>
  );
}

export function ConfirmDialog() {
  const { confirmReq } = useApp();
  if (!confirmReq) return null;
  return (
    <Modal title={confirmReq.title} onClose={() => confirmReq.resolve(false)}
      footer={<>
        <button className="btn ghost" onClick={() => confirmReq.resolve(false)}>Cancel</button>
        <button className={`btn ${confirmReq.danger ? "danger" : "primary"}`} autoFocus onClick={() => confirmReq.resolve(true)}>
          {confirmReq.confirm}
        </button>
      </>}>
      <p style={{ margin: 0, color: "var(--text-2)", whiteSpace: "pre-wrap" }}>{confirmReq.body}</p>
    </Modal>
  );
}

interface Cmd { id: string; label: string; group: string; icon: string; run: () => void; keys?: string }

export function CommandPalette() {
  const app = useApp();
  const act = useActions();
  const { palette, setPalette, setMode, state, boot, openFigure, openComposition, setPref, setSettingsOpen, setTable } = app;
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const listRef = useRef<HTMLDivElement>(null);

  const cmds = useMemo<Cmd[]>(() => {
    const out: Cmd[] = [
      ...MODES.map((m) => ({ id: `mode-${m.id}`, label: `Go to ${m.label}`, group: "Navigate", icon: m.icon, keys: `Ctrl+${m.key}`, run: () => setMode(m.id as Mode) })),
      { id: "home", label: "Go to Home", group: "Navigate", icon: "recipe", run: () => setMode("home") },
      { id: "new", label: "New project", group: "Project", icon: "plus", keys: "Ctrl+N", run: act.newProject },
      { id: "open", label: "Open project…", group: "Project", icon: "folder", keys: "Ctrl+O", run: () => act.openProject() },
      { id: "save", label: "Save project", group: "Project", icon: "save", keys: "Ctrl+S", run: () => act.save() },
      { id: "saveas", label: "Save project as…", group: "Project", icon: "save", keys: "Ctrl+Shift+S", run: () => act.save(true) },
      { id: "undo", label: "Undo", group: "Edit", icon: "undo", keys: "Ctrl+Z", run: act.undo },
      { id: "redo", label: "Redo", group: "Edit", icon: "redo", keys: "Ctrl+Y", run: act.redo },
      { id: "theme-dark", label: "Theme: Graphite (dark)", group: "Appearance", icon: "moon", run: () => setPref("theme", "dark") },
      { id: "theme-light", label: "Theme: Porcelain (light)", group: "Appearance", icon: "sun", run: () => setPref("theme", "light") },
      { id: "theme-system", label: "Theme: follow Windows", group: "Appearance", icon: "settings", run: () => setPref("theme", "system") },
      { id: "settings", label: "Settings & AI providers", group: "App", icon: "settings", keys: "Ctrl+,", run: () => setSettingsOpen(true) },
    ];
    for (const r of boot?.recipes ?? []) {
      out.push({ id: `recipe-${r.id}`, label: `Recipe: ${r.title}`, group: "Recipes (synthetic data)", icon: "recipe", run: () => act.startRecipe(r) });
    }
    for (const t of state?.tables ?? []) {
      out.push({ id: `table-${t.name}`, label: `Table: ${t.name}`, group: "Open", icon: "table", run: () => { setTable(t.name); setMode("data"); } });
    }
    for (const f of state?.figures ?? []) {
      out.push({ id: `fig-${f.name}`, label: `Figure: ${f.name}`, group: "Open", icon: "figure", run: () => openFigure(f.name, "studio") });
    }
    for (const c of state?.compositions ?? []) {
      out.push({ id: `comp-${c.name}`, label: `Composition: ${c.name}`, group: "Open", icon: "compose", run: () => { openComposition(c.name); setMode("compose"); } });
    }
    return out;
  }, [act, boot, state, setMode, setPref, setSettingsOpen, openFigure, openComposition, setTable]);

  const filtered = useMemo(() => {
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    return cmds.filter((c) => terms.every((t) => (c.label + " " + c.group).toLowerCase().includes(t))).slice(0, 60);
  }, [cmds, q]);

  useEffect(() => { setSel(0); }, [q, palette]);
  useEffect(() => { if (!palette) setQ(""); }, [palette]);
  useEffect(() => {
    listRef.current?.querySelector(".cmd.on")?.scrollIntoView({ block: "nearest" });
  }, [sel]);

  if (!palette) return null;
  const exec = (c: Cmd | undefined) => {
    if (!c) return;
    setPalette(false);
    c.run();
  };
  return (
    <div className="overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) setPalette(false); }}>
      <div className="palette-box" role="dialog" aria-label="Command palette">
        <input autoFocus placeholder="Type a command, figure, table or recipe…" value={q} onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") setPalette(false);
            else if (e.key === "ArrowDown") { e.preventDefault(); setSel((s) => Math.min(filtered.length - 1, s + 1)); }
            else if (e.key === "ArrowUp") { e.preventDefault(); setSel((s) => Math.max(0, s - 1)); }
            else if (e.key === "Enter") exec(filtered[sel]);
          }} />
        <div className="palette-list" ref={listRef}>
          {filtered.length === 0 && <div className="muted" style={{ padding: 12 }}>No matching command.</div>}
          {filtered.map((c, i) => (
            <div key={c.id} className={`cmd ${i === sel ? "on" : ""}`} onMouseEnter={() => setSel(i)} onClick={() => exec(c)}>
              <Icon name={c.icon} />
              <span>{c.label}</span>
              <span className="cg">{c.keys ? <span className="kbd">{c.keys}</span> : c.group}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

const MODEL_FIELDS: Record<string, { key: string; label: string; placeholder: string }[]> = {
  ollama: [
    { key: "ollama_host", label: "Ollama address", placeholder: "http://localhost:11434" },
    { key: "ollama_text_model", label: "Text model", placeholder: "e.g. llama3.1" },
    { key: "ollama_vision_model", label: "Vision model (optional)", placeholder: "e.g. llava" },
  ],
  gemini: [{ key: "gemini_model", label: "Model", placeholder: "provider default" }],
  anthropic: [{ key: "anthropic_model", label: "Model", placeholder: "provider default" }],
  openai: [
    { key: "openai_model", label: "Model", placeholder: "provider default" },
    { key: "openai_base_url", label: "API base URL", placeholder: "https://api.openai.com/v1" },
  ],
};

export function SettingsDialog() {
  const app = useApp();
  const { settingsOpen, setSettingsOpen, prefs, setPref, boot, setBoot, run, toast } = app;
  const [tab, setTab] = useState<"general" | "ai" | "about">("general");
  const [ai, setAi] = useState<AIPublic | null>(boot?.ai ?? null);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [key, setKey] = useState("");

  useEffect(() => {
    if (settingsOpen) {
      run<AIPublic>("ai.status", {}, { quiet: true }).then((a) => { if (a) setAi(a); });
      setDraft({});
      setKey("");
    }
  }, [settingsOpen, run]);

  if (!settingsOpen || !boot) return null;
  const s = ai?.settings ?? {};
  const provider: string = s.provider ?? "mock";
  const configure = async (changes: Record<string, unknown>) => {
    const a = await run<AIPublic>("ai.configure", { changes });
    if (a) {
      setAi(a);
      setBoot({ ...boot, ai: a });
    }
  };
  const needsKey = ["gemini", "anthropic", "openai"].includes(provider);

  return (
    <Modal title="Settings" wide onClose={() => setSettingsOpen(false)}
      footer={<button className="btn primary" onClick={() => setSettingsOpen(false)}>Done</button>}>
      <div className="insp-tabs" style={{ padding: 0, marginBottom: 14 }}>
        {(["general", "ai", "about"] as const).map((t) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
            {t === "general" ? "General" : t === "ai" ? "AI assistance" : "About"}
          </button>
        ))}
      </div>

      {tab === "general" && (
        <>
          <Field label="Appearance">
            <Seg value={prefs.theme} onChange={(v) => setPref("theme", v)} options={[
              { value: "system", label: "Follow Windows" }, { value: "light", label: "Porcelain" }, { value: "dark", label: "Graphite" },
            ]} />
          </Field>
          <Switch label="Guided workflow (numbered steps and hints)" checked={prefs.guided} onChange={(v) => setPref("guided", v)} />
          <div className="divider" />
          <div className="note">
            Projects are saved in <span className="selectable">{boot.documents}</span>.
            Unsaved work is autosaved every 20 seconds and offered back after a crash.
            {boot.portable && " Portable mode: settings and autosave live next to the program."}
          </div>
        </>
      )}

      {tab === "ai" && (
        <>
          <div className="lock-note"><Icon name="info" />
            <div>
              AI is optional and off by default. It can propose figure designs and styles; it never computes
              statistics, changes data, or decides significance — those come only from the validated engine.
              Every AI proposal is a preview you accept or discard.
            </div>
          </div>
          <Switch label="Use an AI provider" checked={!!s.enabled} onChange={(v) => configure({ enabled: v })} />
          <Field label="Provider" hint={provider === "mock" ? "Offline demo: answers a few common requests (bar, box, violin, beeswarm, histogram, log axis…) from recorded examples, so you can try the workflow. Nothing leaves this computer. For real requests use Ollama (local) or a cloud provider." :
            provider === "ollama" ? "Ollama runs models on this computer; nothing is sent to the internet." :
              "A cloud provider. Your request text, table names, group/column names and sizes, and the current figure spec are sent. Data values are not sent."}>
            <select className="select" value={provider} onChange={(e) => configure({ provider: e.target.value })}>
              {(ai?.providers ?? []).map((p) => <option key={p} value={p}>{({ mock: "Offline demo", ollama: "Ollama (local)", gemini: "Google Gemini", anthropic: "Anthropic Claude", openai: "OpenAI-compatible" } as Record<string, string>)[p] ?? p}</option>)}
            </select>
          </Field>
          {(MODEL_FIELDS[provider] ?? []).map((f) => (
            <Field key={f.key} label={f.label}>
              <input className="input" placeholder={f.placeholder} value={draft[f.key] ?? String(s[f.key] ?? "")}
                onChange={(e) => setDraft({ ...draft, [f.key]: e.target.value })}
                onBlur={() => { if (draft[f.key] !== undefined && draft[f.key] !== String(s[f.key] ?? "")) configure({ [f.key]: draft[f.key] }); }} />
            </Field>
          ))}
          {needsKey && (
            <Field label={`${provider} API key`} hint={ai?.key_store
              ? "Stored encrypted for your Windows account (DPAPI). The key is never shown again, logged, or sent anywhere except the provider."
              : "Encrypted key storage is not available on this system; set the environment variable instead."}>
              <div className="row">
                <input className="input grow" type="password" autoComplete="off" spellCheck={false}
                  placeholder={ai?.keys?.[provider] ? "•••••••• (a key is stored)" : "Paste key"} value={key} onChange={(e) => setKey(e.target.value)} />
                <button className="btn" disabled={!key.trim() || !ai?.key_store} onClick={async () => {
                  const a = await run<AIPublic>("ai.set_key", { provider, key });
                  setKey("");
                  if (a) { setAi(a); setBoot({ ...boot, ai: a }); toast("Key stored securely", "ok"); }
                }}>Save key</button>
                {ai?.keys?.[provider] && <button className="btn ghost danger" onClick={async () => {
                  const a = await run<AIPublic>("ai.set_key", { provider, key: null });
                  if (a) { setAi(a); setBoot({ ...boot, ai: a }); toast("Key removed"); }
                }}>Remove</button>}
              </div>
            </Field>
          )}
          <div className="note">Prefer not to connect anything? AI Lab → “Ask any chatbot” copies a prompt you can paste into any assistant, then validates its answer here.</div>
        </>
      )}

      {tab === "about" && (
        <>
          <div className="row" style={{ gap: 14, alignItems: "center" }}>
            <img src={mark} alt="" style={{ width: 56, height: 56 }} />
            <div>
              <div style={{ fontWeight: 700, fontSize: 18 }}>{boot.app_name}</div>
              <div className="muted">Version {boot.version} · Windows desktop edition</div>
            </div>
          </div>
          <div className="divider" />
          <p className="small" style={{ lineHeight: 1.55 }}>
            Statistics are computed by TorusPlot's validated engine (SciPy, statsmodels, NumPy) and verified against
            reference software in its test suite. Figures are rendered by Matplotlib. The interface runs in Microsoft
            Edge WebView2. Third-party licences are listed in THIRD_PARTY_NOTICES.md, installed next to the program.
          </p>
          <p className="small muted">This build is not code-signed; Windows SmartScreen may warn on first run.</p>
        </>
      )}
    </Modal>
  );
}

export function Welcome() {
  const { prefs, setPref, boot } = useApp();
  if (!boot || prefs.onboarded) return null;
  const done = () => setPref("onboarded", true);
  return (
    <Modal title="Welcome to TorusPlot Studio" onClose={done} icon={<img src={mark} alt="" style={{ width: 28, height: 28 }} />}
      footer={<button className="btn primary" autoFocus onClick={done}>Get started</button>}>
      <div style={{ display: "grid", gap: 12, padding: "4px 0 6px" }}>
        {[
          ["data", "Your data stays here", "Everything runs on this computer. Projects are single .tplot files you can share."],
          ["analyze", "Statistics you can defend", "The engine recommends a test from your design, checks assumptions, and writes the methods text. You confirm every choice."],
          ["lab", "Design with AI, safely", "Explore styles, variants and journal looks. AI only proposes designs — it never touches results or significance."],
          ["recipe", "Start from a recipe", "Fourteen research recipes with clearly labelled synthetic data show each workflow end to end."],
        ].map(([icon, t, d]) => (
          <div key={t} className="row" style={{ alignItems: "flex-start", gap: 12 }}>
            <div className="ai-orb" style={{ background: "var(--surface-3)", color: "var(--text)" }}><Icon name={icon} /></div>
            <div><div style={{ fontWeight: 700 }}>{t}</div><div className="small muted" style={{ lineHeight: 1.45 }}>{d}</div></div>
          </div>
        ))}
      </div>
    </Modal>
  );
}
