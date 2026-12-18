import { defineConfig } from "vite";

export default defineConfig({
  server: { port: 5173 },
  // Spark bundles its WASM sorter, so the main chunk is ~3 MB. That's expected.
  build: { chunkSizeWarningLimit: 4000 },
});
