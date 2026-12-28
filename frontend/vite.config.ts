import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
  },
  build: {
    outDir: "../src/thuyet_minh/static/dist",
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8787",
        changeOrigin: true,
      },
      "/manifest.json": {
        target: "http://127.0.0.1:8787",
        changeOrigin: true,
      },
      "/catalog": {
        target: "http://127.0.0.1:8787",
        changeOrigin: true,
      },
      "/stream": {
        target: "http://127.0.0.1:8787",
        changeOrigin: true,
      },
      "/library": {
        target: "http://127.0.0.1:8787",
        changeOrigin: true,
      },
      "/media": {
        target: "http://127.0.0.1:8787",
        changeOrigin: true,
      },
      "/stories": {
        target: "http://127.0.0.1:8787",
        changeOrigin: true,
      },
    },
  },
});
