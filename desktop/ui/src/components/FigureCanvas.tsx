import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { Icon } from "./Icon";

const PX_PER_PT = 96 / 72;
const PX_PER_MM = 96 / 25.4;

/** Which inspector section a rendered element belongs to (from its semantic data-gid). */
export function sectionFor(gid: string): { section: string; group?: string; label: string } | null {
  const m = /^([a-z]+(?:-[a-z]+)*?)(?:-(.+))?$/.exec(gid);
  if (!m) return null;
  if (/^(xtick|ytick|matplotlib\.axis)/.test(gid)) return { section: "axes", label: "Axis" };
  const kinds: [RegExp, string, string][] = [
    [/^title$/, "labels", "Title"],
    [/^x-label$/, "labels", "X-axis title"],
    [/^y-label$/, "labels", "Y-axis title"],
    [/^text-/, "labels", "Text"],
    [/^legend$/, "legend", "Legend"],
    [/^(axes|zero-line|reference-line|effect-axes)/, "axes", "Axes"],
    [/^(bracket|bracket-label|stat-summary)-/, "stats", "Statistics annotation"],
    [/^(errorbar|band|km-ci)-/, "series", "Error bars"],
    [/^(bar|points|raw-points|box|violin|mean|mean-line|line|curve|km-curve|censor|hist|density|qq-points|qq-line|replicate-mean|pair-line|value-label|n-label|effect)-/, "colors", "Series"],
    [/^(heatmap|residuals)$/, "colors", "Data"],
    [/^panel-letter-/, "panel", "Panel label"],
    [/^shared-legend$/, "legend", "Shared legend"],
  ];
  for (const [re, section, label] of kinds) {
    if (re.test(gid)) {
      const dash = gid.indexOf("-");
      let group: string | undefined;
      if (section === "colors" || section === "series") {
        const prefix = /^(raw-points|qq-points|qq-line|km-curve|km-ci|mean-line|replicate-mean|pair-line|value-label|n-label)-/.exec(gid);
        group = prefix ? gid.slice(prefix[0].length) : gid.slice(dash + 1);
      }
      return { section, group, label: group ? `${label}: ${group.replace(/_/g, " ")}` : label };
    }
  }
  return null;
}

function semanticAncestor(el: Element | null, root: Element): Element | null {
  while (el && el !== root) {
    const gid = el.getAttribute("data-gid");
    if (gid && sectionFor(gid)) return el;
    el = el.parentElement;
  }
  return null;
}

interface Box { left: number; top: number; width: number; height: number; label: string }

export function FigureCanvas({
  svg, widthPt, heightPt, interactive = false, selectedGid, onSelect, toolbar, footer, fitKey,
}: {
  svg: string; widthPt: number; heightPt: number; interactive?: boolean; selectedGid?: string;
  onSelect?: (gid: string | null) => void; toolbar?: ReactNode; footer?: ReactNode; fitKey?: string;
}) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const paperRef = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState<number | "fit">("fit");
  const [fitScale, setFitScale] = useState(1);
  const [hover, setHover] = useState<Box | null>(null);
  const [sel, setSel] = useState<Box | null>(null);

  const baseW = widthPt * PX_PER_PT;
  const baseH = heightPt * PX_PER_PT;

  const computeFit = useCallback(() => {
    const el = scrollRef.current;
    if (!el || !baseW || !baseH) return;
    const availW = el.clientWidth - 110;
    const availH = el.clientHeight - 100;
    setFitScale(Math.max(0.1, Math.min(4, availW / baseW, availH / baseH)));
  }, [baseW, baseH]);

  useLayoutEffect(() => { computeFit(); }, [computeFit]);
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => computeFit());
    ro.observe(el);
    return () => ro.disconnect();
  }, [computeFit]);
  useEffect(() => { setZoom("fit"); }, [fitKey]);

  const scale = zoom === "fit" ? fitScale : zoom;
  const w = baseW * scale;
  const h = baseH * scale;

  const boxOf = useCallback((gid: string): Box | null => {
    const paper = paperRef.current;
    if (!paper) return null;
    const els = paper.querySelectorAll(`[data-gid="${CSS.escape(gid)}"]`);
    if (!els.length) return null;
    const pr = paper.getBoundingClientRect();
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
    els.forEach((e) => {
      const rr = (e as SVGGraphicsElement).getBoundingClientRect();
      if (rr.width === 0 && rr.height === 0) return;
      l = Math.min(l, rr.left); t = Math.min(t, rr.top); r = Math.max(r, rr.right); b = Math.max(b, rr.bottom);
    });
    if (!Number.isFinite(l)) return null;
    const pad = 3;
    return { left: l - pr.left - pad, top: t - pr.top - pad, width: r - l + 2 * pad, height: b - t + 2 * pad,
      label: sectionFor(gid)?.label ?? gid };
  }, []);

  useLayoutEffect(() => {
    setSel(selectedGid ? boxOf(selectedGid) : null);
  }, [selectedGid, svg, scale, boxOf]);

  const onMove = (e: React.MouseEvent) => {
    if (!interactive || !paperRef.current) return;
    const svgEl = paperRef.current.querySelector("svg");
    if (!svgEl) return;
    const el = semanticAncestor(e.target as Element, svgEl);
    const gid = el?.getAttribute("data-gid");
    if (!gid || gid === selectedGid) { setHover(null); return; }
    if (hover?.label === (sectionFor(gid)?.label ?? gid)) return;
    setHover(boxOf(gid));
  };
  const onClick = (e: React.MouseEvent) => {
    if (!interactive || !paperRef.current) return;
    const svgEl = paperRef.current.querySelector("svg");
    if (!svgEl) return;
    const el = semanticAncestor(e.target as Element, svgEl);
    onSelect?.(el?.getAttribute("data-gid") ?? null);
  };

  // Rulers in millimetres (physical size at 100 %).
  const wMm = widthPt / 72 * 25.4;
  const hMm = heightPt / 72 * 25.4;
  const pxPerMm = PX_PER_MM * scale;
  const step = pxPerMm * 10 < 26 ? 20 : 10;
  const xt: number[] = [];
  for (let v = 0; v <= wMm + 0.01; v += step / 2) xt.push(v);
  const yt: number[] = [];
  for (let v = 0; v <= hMm + 0.01; v += step / 2) yt.push(v);

  const zoomTo = (z: number) => setZoom(Math.max(0.1, Math.min(6, Math.round(z * 100) / 100)));
  const onWheel = (e: React.WheelEvent) => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    zoomTo(scale * (e.deltaY < 0 ? 1.1 : 1 / 1.1));
  };

  return (
    <>
      <div className="canvas-toolbar">
        {toolbar}
        <span className="grow" />
        <button className="icon-btn" title="Zoom out" onClick={() => zoomTo(scale / 1.25)}><Icon name="zoomOut" /></button>
        <button className="btn ghost sm" style={{ minWidth: 58 }} title="Actual size (1 mm on paper = 1 mm on a 96-dpi screen)" onClick={() => zoomTo(1)}>
          {Math.round(scale * 100)}%
        </button>
        <button className="icon-btn" title="Zoom in" onClick={() => zoomTo(scale * 1.25)}><Icon name="zoomIn" /></button>
        <button className={`icon-btn ${zoom === "fit" ? "on" : ""}`} title="Fit to window" onClick={() => setZoom("fit")}><Icon name="fit" /></button>
      </div>
      <div className="artboard" ref={scrollRef} onWheel={onWheel} onClick={(e) => { if (e.target === e.currentTarget) onSelect?.(null); }}>
        <div className="artboard-inner" onClick={(e) => { if (e.target === e.currentTarget) onSelect?.(null); }}>
          <div className="paper-wrap" style={{ width: w, height: h }}>
            <div className="ruler-x">
              {xt.map((v) => {
                const major = Math.abs(v % step) < 0.01;
                return (
                  <span key={`x${v}`}>
                    <i style={{ left: v * pxPerMm, height: major ? 7 : 4 }} />
                    {major && <b style={{ left: v * pxPerMm }}>{Math.round(v)}</b>}
                  </span>
                );
              })}
            </div>
            <div className="ruler-y">
              {yt.map((v) => {
                const major = Math.abs(v % step) < 0.01;
                return (
                  <span key={`y${v}`}>
                    <i style={{ top: v * pxPerMm, width: major ? 7 : 4 }} />
                    {major && <b style={{ top: v * pxPerMm }}>{Math.round(v)}</b>}
                  </span>
                );
              })}
            </div>
            <div ref={paperRef} className={`paper ${interactive ? "interactive" : ""}`} style={{ width: w, height: h }}
              onMouseMove={onMove} onMouseLeave={() => setHover(null)} onClick={onClick}
              // The SVG comes from the engine and is sanitised server-side (allow-listed tags and attributes only).
              dangerouslySetInnerHTML={{ __html: svg }} />
            {hover && <div className="hover-box" style={{ left: hover.left, top: hover.top, width: hover.width, height: hover.height }} />}
            {sel && (
              <div className="sel-box" style={{ left: sel.left, top: sel.top, width: sel.width, height: sel.height }}>
                <span className="sel-label">{sel.label}</span>
              </div>
            )}
            <div className="size-tag">{wMm.toFixed(0)} × {hMm.toFixed(0)} mm</div>
          </div>
        </div>
      </div>
      {footer}
    </>
  );
}

export function SvgThumb({ svg }: { svg: string }) {
  // Sanitised engine SVG, scaled to its container.
  return <div style={{ width: "100%", height: "100%", display: "grid", placeItems: "center" }} dangerouslySetInnerHTML={{ __html: svg }} />;
}

export function viewBoxSize(svg: string): [number, number] {
  const m = /viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"/.exec(svg);
  return m ? [Number(m[1]), Number(m[2])] : [400, 300];
}
