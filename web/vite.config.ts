import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: Vite serves the UI; the collab server (3002) and the recognizer (via
// the collab server's /api proxy) sit behind these proxies, so the browser
// only ever talks to one origin.
const COLLAB = process.env.COLLAB_URL ?? "http://localhost:3002";

export default defineConfig({
  // GitHub Pages serves the demo from /<repo>/; set BASE_PATH=/mathLab/ there.
  base: process.env.BASE_PATH ?? "/",
  plugins: [react()],
  define: { "process.env.IS_PREACT": JSON.stringify("false") },
  // mathjax-full ships CommonJS; pre-bundle the deep imports so they become ESM.
  optimizeDeps: {
    exclude: ["onnxruntime-web", "onnxruntime-web/wasm"], // it locates its .wasm files relative to its own module
    include: [
      "mathjax-full/js/mathjax.js",
      "mathjax-full/js/input/tex.js",
      "mathjax-full/js/output/svg.js",
      "mathjax-full/js/adaptors/liteAdaptor.js",
      "mathjax-full/js/handlers/html.js",
      "mathjax-full/js/input/tex/AllPackages.js",
    ],
  },
  build: { chunkSizeWarningLimit: 4000, commonjsOptions: { include: [/mathjax-full/, /node_modules/] } },
  server: {
    host: true,
    port: 5173,
    proxy: {
      "/socket.io": { target: COLLAB, ws: true },
      "/api": { target: COLLAB },
    },
  },
});
