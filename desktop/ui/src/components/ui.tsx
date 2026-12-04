import { useEffect, useRef, useState, type ReactNode } from "react";
import { Icon } from "./Icon";

export function Modal({ title, children, footer, onClose, wide, icon }: {
  title: string; children: ReactNode; footer?: ReactNode; onClose: () => void; wide?: boolean; icon?: ReactNode;
}) {
  useEffect(() => {
    const fn = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, [onClose]);
  return (
    <div className="overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className={`modal ${wide ? "wide" : ""}`} role="dialog" aria-modal="true" aria-label={title}>
        <div className="modal-head">
          {icon}
          <h3>{title}</h3>
          <button className="icon-btn" onClick={onClose} aria-label="Close"><Icon name="close" /></button>
        </div>
        <div className="modal-body">{children}</div>
        {footer && <div className="modal-foot">{footer}</div>}
      </div>
    </div>
  );
}

export function Field({ label, hint, children }: { label?: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="field">
      {label && <label>{label}</label>}
      {children}
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}

/** Text/number input that commits on Enter or blur (not on every keystroke). */
export function CommitInput({ value, onCommit, placeholder, type = "text", unit, ariaLabel, step }: {
  value: string | number | null | undefined; onCommit: (v: string) => void; placeholder?: string; type?: string;
  unit?: string; ariaLabel?: string; step?: string;
}) {
  const [v, setV] = useState(value == null ? "" : String(value));
  const last = useRef(v);
  useEffect(() => {
    const nv = value == null ? "" : String(value);
    setV(nv);
    last.current = nv;
  }, [value]);
  const commit = () => {
    if (v !== last.current) {
      last.current = v;
      onCommit(v);
    }
  };
  const input = (
    <input className="input" value={v} type={type} placeholder={placeholder} aria-label={ariaLabel} step={step}
      onChange={(e) => setV(e.target.value)} onBlur={commit}
      onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); if (e.key === "Escape") setV(last.current); }} />
  );
  return unit ? <div className="unit">{input}<span>{unit}</span></div> : input;
}

export function Switch({ label, checked, onChange, hint }: { label: ReactNode; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="switch" title={hint}>
      <span>{label}</span>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="track" />
    </label>
  );
}

export function Seg<T extends string>({ value, options, onChange }: {
  value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void;
}) {
  return (
    <div className="seg" role="radiogroup">
      {options.map((o) => (
        <button key={o.value} className={o.value === value ? "on" : ""} role="radio" aria-checked={o.value === value}
          onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Section({ id, title, children, defaultOpen = true, flash, right }: {
  id: string; title: ReactNode; children: ReactNode; defaultOpen?: boolean; flash?: boolean | string; right?: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (flash) {
      setOpen(true);
      ref.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [flash]);
  return (
    <div className={`section ${flash ? "flash" : ""}`} ref={ref} data-section={id}>
      <div className={`section-head ${open ? "" : "closed"}`} onClick={() => setOpen(!open)}>
        {title}{right && <span onClick={(e) => e.stopPropagation()} style={{ marginLeft: "auto" }}>{right}</span>}
        <span className="chev" style={right ? { marginLeft: 6 } : undefined}><Icon name="chevron" size={14} /></span>
      </div>
      {open && <div className="section-body">{children}</div>}
    </div>
  );
}

export interface MenuItem { label: string; icon?: string; onClick?: () => void; danger?: boolean; divider?: boolean }

export function ContextMenu({ x, y, items, onClose }: { x: number; y: number; items: MenuItem[]; onClose: () => void }) {
  useEffect(() => {
    const close = () => onClose();
    window.addEventListener("mousedown", close);
    window.addEventListener("blur", close);
    window.addEventListener("keydown", close);
    return () => {
      window.removeEventListener("mousedown", close);
      window.removeEventListener("blur", close);
      window.removeEventListener("keydown", close);
    };
  }, [onClose]);
  const left = Math.min(x, window.innerWidth - 200);
  const top = Math.min(y, window.innerHeight - items.length * 34 - 10);
  return (
    <div className="ctx-menu" style={{ left, top }} onMouseDown={(e) => e.stopPropagation()} role="menu">
      {items.map((it, i) => it.divider ? <hr key={i} /> : (
        <button key={i} className={it.danger ? "danger" : ""} role="menuitem" onClick={() => { onClose(); it.onClick?.(); }}>
          {it.icon && <Icon name={it.icon} />}{it.label}
        </button>
      ))}
    </div>
  );
}

export function Badge({ level, children }: { level: string; children?: ReactNode }) {
  const text = children ?? ({ pass: "PASS", warn: "CHECK", fail: "FAIL", info: "INFO" } as Record<string, string>)[level] ?? level;
  return <span className={`badge ${level}`}>{text}</span>;
}

export function Swatches({ colors, n = 5 }: { colors: string[]; n?: number }) {
  return <span className="swatches">{colors.slice(0, n).map((c, i) => <i key={i} style={{ background: c }} />)}</span>;
}

export function fmtP(p: number | null | undefined): string {
  if (p == null || Number.isNaN(p)) return "—";
  if (p < 0.0001) return "< 0.0001";
  if (p < 0.001) return p.toFixed(4);
  return p.toFixed(p < 0.01 ? 4 : 3);
}

export function fmtNum(v: unknown, digits = 4): string {
  if (v == null || v === "") return "—";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
    return String(Number(v.toPrecision(digits)));
  }
  return String(v);
}
