// Bridge to the TorusPlot engine.
//
// In the desktop app, pywebview exposes exactly one method, window.pywebview.api.call(method,
// params), which dispatches to an allowlist of handlers in torusplot/desktop/api.py. During UI
// development the same envelope is served by tools/desktop_dev_server.py at POST /rpc (loopback
// only, with a per-run token passed in the page URL).

export interface HistoryState {
  can_undo: boolean;
  can_redo: boolean;
  undo_label: string | null;
  redo_label: string | null;
}

export interface Envelope<T> {
  ok: boolean;
  result?: T;
  dirty?: boolean;
  history?: HistoryState;
  error?: { message: string; kind: "user" | "internal" };
}

export class ApiError extends Error {
  kind: "user" | "internal";
  constructor(message: string, kind: "user" | "internal") {
    super(message);
    this.kind = kind;
  }
}

declare global {
  interface Window {
    pywebview?: { api: { call: (method: string, params: unknown) => Promise<Envelope<unknown>> } };
  }
}

let bridgeReady: Promise<"desktop" | "dev"> | null = null;

function waitForBridge(): Promise<"desktop" | "dev"> {
  if (bridgeReady) return bridgeReady;
  bridgeReady = new Promise((resolve) => {
    if (window.pywebview?.api?.call) return resolve("desktop");
    const devToken = new URLSearchParams(location.search).get("token");
    let settled = false;
    const done = (mode: "desktop" | "dev") => {
      if (!settled) {
        settled = true;
        resolve(mode);
      }
    };
    window.addEventListener("pywebviewready", () => done("desktop"), { once: true });
    if (location.protocol.startsWith("http") && devToken) setTimeout(() => done("dev"), 50);
    // pywebview injects its bridge shortly after load; poll as a fallback to the event.
    const t = setInterval(() => {
      if (window.pywebview?.api?.call) {
        clearInterval(t);
        done("desktop");
      }
    }, 50);
  });
  return bridgeReady;
}

type Listener = (env: Envelope<unknown>) => void;
const listeners = new Set<Listener>();
export function onEnvelope(fn: Listener): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export async function call<T = unknown>(method: string, params: Record<string, unknown> = {}): Promise<T> {
  const mode = await waitForBridge();
  let env: Envelope<T>;
  if (mode === "desktop") {
    env = (await window.pywebview!.api.call(method, params)) as Envelope<T>;
  } else {
    const token = new URLSearchParams(location.search).get("token") ?? "";
    const res = await fetch("/rpc", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-TorusPlot-Token": token },
      body: JSON.stringify({ method, params }),
    });
    env = (await res.json()) as Envelope<T>;
  }
  listeners.forEach((fn) => fn(env as Envelope<unknown>));
  if (!env || !env.ok) {
    throw new ApiError(env?.error?.message ?? "No answer from the engine.", env?.error?.kind ?? "internal");
  }
  return env.result as T;
}
