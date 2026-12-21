import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    // Search API (pipeline/server.py) runs on :8000
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  // Spark bundles its WASM sorter, so the main chunk is ~3 MB. That's expected.
  build: {
    chunkSizeWarningLimit: 4000,
    // two pages: the 3D viewer, and the phone capture page
    rollupOptions: { input: { main: "index.html", capture: "capture.html" } },
  },
});
