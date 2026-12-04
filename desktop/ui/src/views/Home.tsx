import mark from "../assets/icon.svg";
import { basename, useActions } from "../actions";
import { Icon } from "../components/Icon";
import { useApp } from "../store";
import type { ProjectState } from "../types";

const AREA_ORDER = ["Characterisation", "Formulation", "Materials", "Assays", "Biology", "In vivo", "Clinical"];

export function Home() {
  const app = useApp();
  const act = useActions();
  const { boot, state, setMode, run, setState, setBoot, toast } = app;
  if (!boot) return null;

  const recipes = [...boot.recipes].sort((a, b) => {
    const ia = AREA_ORDER.indexOf(a.area), ib = AREA_ORDER.indexOf(b.area);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });

  const recover = async () => {
    const s = await run<ProjectState>("app.recover", {}, { label: "Recovering" });
    if (s) {
      setState(s);
      setBoot({ ...boot, recovery: null });
      toast("Recovered your unsaved work. Save it to keep it.", "ok");
      if (s.figures.length) app.openFigure(s.figures[0].name, "studio");
      else setMode(s.tables.length ? "data" : "home");
    }
  };
  const discard = async () => {
    const ok = await app.confirm({ title: "Discard recovered work?", body: "The autosaved copy will be deleted. This cannot be undone.", confirm: "Discard", danger: true });
    if (!ok) return;
    await run("app.discard_recovery");
    setBoot({ ...boot, recovery: null });
  };

  const hasWork = !!state && (state.tables.length > 0 || state.figures.length > 0);

  return (
    <div className="page">
      <div className="narrow page" style={{ padding: 0, overflow: "visible" }}>
        {boot.recovery && (
          <div className="banner">
            <Icon name="warn" />
            <div className="grow">
              <b>Unsaved work from {boot.recovery.saved_at ? new Date(boot.recovery.saved_at).toLocaleString() : "a previous session"}</b> — “{boot.recovery.name}” was not saved when TorusPlot last closed.
            </div>
            <button className="btn sm ghost" onClick={discard}>Discard</button>
            <button className="btn sm primary" onClick={recover}>Recover</button>
          </div>
        )}

        <div className="hero">
          <div className="hero-main">
            <img src={mark} alt="" style={{ width: 44, height: 44 }} />
            <h1>Science, beautifully expressed.</h1>
            <p>
              Bring your measurements, let the engine choose and check the right test, then design a figure that is ready
              for the journal. AI helps with design, never with your results.
            </p>
            <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
              {hasWork
                ? <button className="btn primary lg" onClick={() => setMode(state!.figures.length ? "studio" : "data")}>Continue “{state!.project}”</button>
                : <button className="btn primary lg" onClick={() => setMode("data")}><Icon name="plus" /> Start with your data</button>}
              <button className="btn lg" onClick={() => act.openProject()}><Icon name="folder" /> Open project</button>
            </div>
          </div>
          <div className="quick">
            <div className="quick-item" onClick={() => setMode("data")}>
              <div className="qi"><Icon name="paste" /></div>
              <div><div className="qt">Paste from Excel or a lab app</div><div className="qs">Columns become groups; the table type is detected.</div></div>
            </div>
            <div className="quick-item" onClick={async () => { setMode("data"); }}>
              <div className="qi"><Icon name="table" /></div>
              <div><div className="qt">Import CSV or Excel</div><div className="qs">Column, grouped, XY, survival and contingency tables.</div></div>
            </div>
            <div className="quick-item" onClick={() => setMode("lab")}>
              <div className="qi" style={{ background: "var(--brand-gradient)", color: "#fff" }}><Icon name="lab" /></div>
              <div><div className="qt">AI Figure Lab</div><div className="qs">Eight design directions from one figure — data and statistics locked.</div></div>
            </div>
            <div className="quick-item" onClick={() => app.setPalette(true)}>
              <div className="qi"><Icon name="keyboard" /></div>
              <div><div className="qt">Command palette</div><div className="qs">Everything by keyboard: <span className="kbd">Ctrl</span> <span className="kbd">K</span></div></div>
            </div>
          </div>
        </div>

        {boot.recent.length > 0 && (
          <>
            <h2>Recent projects</h2>
            <div className="cards" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))" }}>
              {boot.recent.slice(0, 6).map((r) => (
                <div key={r.index} className={`card tight recipe ${r.exists ? "" : "muted"}`} onClick={() => r.exists && act.openProject(r.index)}
                  title={r.path}>
                  <div className="row"><Icon name="file" /><span className="title" style={{ fontSize: 13 }}>{r.name || basename(r.path)}</span></div>
                  <div className="sum">{r.exists ? basename(r.path) : "File moved or deleted"} · {r.opened ? new Date(r.opened).toLocaleDateString() : ""}</div>
                </div>
              ))}
            </div>
          </>
        )}

        <h2>Research recipes</h2>
        <p className="lede">
          Each recipe loads a <b>synthetic</b> data set (clearly labelled, never real measurements) and walks through
          a defensible analysis and a publication figure. Use them to learn the workflow, then replace the data with yours.
        </p>
        <div className="cards">
          {recipes.map((r) => (
            <div key={r.id} className="card recipe" onClick={() => act.startRecipe(r)} title={r.design}>
              <div className="area">{r.area}</div>
              <div className="title">{r.title}</div>
              <div className="sum">{r.summary}</div>
              <span className="synthetic">SYNTHETIC DATA</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
