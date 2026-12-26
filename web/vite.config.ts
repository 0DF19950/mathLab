import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: Vite serves the UI; the collab server (3002) and the recognizer (via
// the collab server's /api proxy) sit behind these proxies, so the browser
// only ever talks to one origin.
const COLLAB = process.env.COLLAB_URL ?? "http://localhost:3002";

export default defineConfig({
  plugins: [react()],
  define: { "process.env.IS_PREACT": JSON.stringify("false") },
  server: {
    host: true,
    port: 5173,
    proxy: {
      "/socket.io": { target: COLLAB, ws: true },
      "/api": { target: COLLAB },
    },
  },
  build: { chunkSizeWarningLimit: 4000 },
});
