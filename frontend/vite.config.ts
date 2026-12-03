import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5180,
    proxy: { "/api": { target: "http://127.0.0.1:8710", ws: true } },
  },
  build: { chunkSizeWarningLimit: 6000 },
});
