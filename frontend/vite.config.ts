import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig(({ mode }) => {
  const { BACKEND_PROXY_TARGET } = loadEnv(mode, ".", "BACKEND_PROXY_TARGET");
  const proxy = { "/api": BACKEND_PROXY_TARGET || "http://127.0.0.1:8000" };
  return {
    plugins: [react(), tailwindcss()],
    server: { port: 5173, fs: { allow: [".", "../eval/suites"] }, proxy },
    preview: { proxy },
  };
});
