// Original line icons (1.6 px stroke, 16 px grid) drawn for TorusPlot Studio.
const P: Record<string, string> = {
  data: "M2.5 3.5h11v9h-11zM2.5 6.5h11M2.5 9.5h11M6.5 3.5v9",
  analyze: "M2.5 13.5h11M4 11V8M7 11V4.5M10 11V6.5M13 11V9",
  design: "M3 13l2.6-.6 7-7a1.4 1.4 0 0 0-2-2l-7 7L3 13zM9.3 4.6l2 2",
  lab: "M8 2.2l1.2 3.1 3.1 1.2-3.1 1.2L8 10.8 6.8 7.7 3.7 6.5l3.1-1.2L8 2.2zM12.5 10.5l.6 1.4 1.4.6-1.4.6-.6 1.4-.6-1.4-1.4-.6 1.4-.6z",
  compose: "M2.5 2.5h5v5h-5zM8.5 2.5h5v3h-5zM8.5 6.5h5v7h-5zM2.5 8.5h5v5h-5z",
  export: "M8 10V2.8M5 5.5l3-3 3 3M3 9.5v3.5h10V9.5",
  settings: "M8 5.6a2.4 2.4 0 1 0 0 4.8 2.4 2.4 0 0 0 0-4.8zM8 1.8v1.6M8 12.6v1.6M3.6 3.6l1.1 1.1M11.3 11.3l1.1 1.1M1.8 8h1.6M12.6 8h1.6M3.6 12.4l1.1-1.1M11.3 4.7l1.1-1.1",
  undo: "M5.5 4L2.5 7l3 3M2.8 7H10a3.5 3.5 0 0 1 0 7H7",
  redo: "M10.5 4l3 3-3 3M13.2 7H6a3.5 3.5 0 0 0 0 7h3",
  search: "M7 2.8a4.2 4.2 0 1 0 0 8.4 4.2 4.2 0 0 0 0-8.4zM10.2 10.2L13.5 13.5",
  plus: "M8 3v10M3 8h10",
  folder: "M2 4.5V12a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V6a1 1 0 0 0-1-1H8L6.5 3.5H3a1 1 0 0 0-1 1z",
  save: "M3 2.5h8l2.5 2.5V13a.5.5 0 0 1-.5.5H3a.5.5 0 0 1-.5-.5V3a.5.5 0 0 1 .5-.5zM5 2.5v3.5h5V2.5M5 13.5V9.5h6v4",
  sun: "M8 5.2a2.8 2.8 0 1 0 0 5.6 2.8 2.8 0 0 0 0-5.6zM8 1.5v1.3M8 13.2v1.3M1.5 8h1.3M13.2 8h1.3M3.4 3.4l.9.9M11.7 11.7l.9.9M3.4 12.6l.9-.9M11.7 4.3l.9-.9",
  moon: "M13 9.6A5.5 5.5 0 0 1 6.4 3a5.5 5.5 0 1 0 6.6 6.6z",
  chevron: "M4.5 6l3.5 3.5L11.5 6",
  chevronRight: "M6 4.5L9.5 8 6 11.5",
  close: "M4 4l8 8M12 4l-8 8",
  check: "M3.2 8.4l3 3 6.6-6.8",
  warn: "M8 2.5l6 10.5H2L8 2.5zM8 6.5v3M8 11.2v.3",
  info: "M8 2.2a5.8 5.8 0 1 0 0 11.6A5.8 5.8 0 0 0 8 2.2zM8 7.2v3.8M8 5v.3",
  image: "M2.5 3.5h11v9h-11zM2.5 10.5l3-3 2.5 2.5 2-2 3 3M10 6a.8.8 0 1 0 0 .1",
  copy: "M5.5 5.5h7v8h-7zM3.5 10.5v-8h7",
  trash: "M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 9h5.8l.6-9",
  eye: "M1.8 8s2.3-4.3 6.2-4.3S14.2 8 14.2 8s-2.3 4.3-6.2 4.3S1.8 8 1.8 8zM8 6.2a1.8 1.8 0 1 0 0 3.6 1.8 1.8 0 0 0 0-3.6z",
  eyeOff: "M2.5 2.5l11 11M6.4 4A6.4 6.4 0 0 1 8 3.7C11.9 3.7 14.2 8 14.2 8a10 10 0 0 1-1.7 2.2M4.2 5.4A10 10 0 0 0 1.8 8s2.3 4.3 6.2 4.3a6 6 0 0 0 2.4-.5",
  up: "M8 12.5v-9M4.5 7L8 3.5 11.5 7",
  down: "M8 3.5v9M4.5 9L8 12.5 11.5 9",
  play: "M5 3.2v9.6L12.6 8z",
  refresh: "M13 8a5 5 0 1 1-1.5-3.6M13 2.8v2.7h-2.7",
  zoomIn: "M7 2.8a4.2 4.2 0 1 0 0 8.4 4.2 4.2 0 0 0 0-8.4zM10.2 10.2l3.3 3.3M5 7h4M7 5v4",
  zoomOut: "M7 2.8a4.2 4.2 0 1 0 0 8.4 4.2 4.2 0 0 0 0-8.4zM10.2 10.2l3.3 3.3M5 7h4",
  fit: "M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10",
  layers: "M8 2.5l5.5 3-5.5 3-5.5-3 5.5-3zM2.5 8.5l5.5 3 5.5-3M2.5 11l5.5 3 5.5-3",
  table: "M2.5 3.5h11v9h-11zM2.5 6.5h11M6.5 6.5v6",
  figure: "M2.5 2.5v11h11M5 11V8M8 11V5M11 11V7",
  result: "M3.5 2.5h9v11h-9zM5.5 5.5h5M5.5 8h5M5.5 10.5h3",
  recipe: "M4 2.5h7.5v11H4a1.5 1.5 0 0 1 0-3h7.5M4 10.5V2.5",
  paste: "M5.5 2.5h5v2h-5zM4 3.5H3v10h10v-10h-1",
  file: "M4 1.8h5.2L12.5 5v9.2H4zM9 1.8V5h3.5",
  more: "M4 8h.1M8 8h.1M12 8h.1",
  wand: "M3 13l7.2-7.2M9.2 3.2l.5 1.3 1.3.5-1.3.5-.5 1.3-.5-1.3-1.3-.5 1.3-.5zM12.8 6.8l.3.8.8.3-.8.3-.3.8-.3-.8-.8-.3.8-.3z",
  check2: "M8 2.2a5.8 5.8 0 1 0 0 11.6A5.8 5.8 0 0 0 8 2.2zM5.6 8.2l1.7 1.7 3.2-3.4",
  grid: "M2.5 2.5h4.5v4.5H2.5zM9 2.5h4.5v4.5H9zM2.5 9h4.5v4.5H2.5zM9 9h4.5v4.5H9z",
  chat: "M2.5 3.5h11v7.5H7l-3 2.5V11H2.5z",
  link: "M6.8 9.2l2.4-2.4M5.6 7.2L4.3 8.5a2.2 2.2 0 0 0 3.1 3.1l1.3-1.3M10.4 8.8l1.3-1.3a2.2 2.2 0 0 0-3.1-3.1L7.3 5.7",
  keyboard: "M1.8 4.5h12.4v7H1.8zM4 6.8h.1M6.2 6.8h.1M8.4 6.8h.1M10.6 6.8h.1M12 6.8h.1M4.5 9.3h7",
};

export function Icon({ name, size = 16, className = "" }: { name: string; size?: number; className?: string }) {
  const d = P[name] ?? P.info;
  return (
    <svg className={`icon ${className}`} width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor"
      strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={d} />
    </svg>
  );
}
