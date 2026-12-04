import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// One self-contained index.html (scripts, styles, fonts and icons inlined) that the desktop
// window loads from disk: no web server and no network access are needed at run time.
export default defineConfig({
  base: "./",
  plugins: [react(), viteSingleFile({ removeViteModuleLoader: true })],
  build: {
    outDir: "../../torusplot/desktop/web",
    emptyOutDir: true,
    assetsInlineLimit: 100_000_000,
    cssCodeSplit: false,
    target: "es2022",
    reportCompressedSize: false,
  },
  server: { port: 5173, strictPort: true, proxy: { "/rpc": "http://127.0.0.1:8766" } },
});
