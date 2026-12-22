import { defineConfig } from "vite";

// The API (pipeline/server.py). It also serves the snapshots of the built viewer (/scans), because a
// build must not copy them (they are big), and new ones appear while it runs.
const api = `http://127.0.0.1:${process.env.SPACEDIFF_API_PORT ?? 8000}`;
const port = Number(process.env.SPACEDIFF_VIEWER_PORT ?? 5173);

export default defineConfig({
  server: { port, proxy: { "/api": { target: api, xfwd: true } } }, // npm run dev: for working on the viewer
  // what pipeline/start.py runs; xfwd tells the API who is asking (a phone may not delete snapshots)
  preview: { port, proxy: { "/api": { target: api, xfwd: true }, "/scans": api } },
  // Spark bundles its WASM sorter, so the main chunk is ~3 MB. That's expected.
  build: {
    copyPublicDir: false,
    chunkSizeWarningLimit: 4000,
    // two pages: the 3D viewer, and the phone capture page
    rollupOptions: { input: { main: "index.html", capture: "capture.html" } },
  },
});
