import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

const frontendRoot = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(frontendRoot, "..");
const scenarioFile = path.join(repoRoot, "shared", "scenario.json");

function sendScenario(
  _request: { method?: string },
  response: { setHeader: (name: string, value: string) => void; end: (body: Buffer) => void },
  next: () => void,
) {
  if (_request.method && _request.method !== "GET" && _request.method !== "HEAD") {
    next();
    return;
  }
  response.setHeader("Content-Type", "application/json");
  response.end(readFileSync(scenarioFile));
}

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    {
      name: "airportvision-scenario",
      configureServer(server) {
        server.middlewares.use("/scenario.json", sendScenario);
      },
      configurePreviewServer(server) {
        server.middlewares.use("/scenario.json", sendScenario);
      },
      generateBundle() {
        this.emitFile({
          type: "asset",
          fileName: "scenario.json",
          source: readFileSync(scenarioFile),
        });
      },
    },
  ],
  server: {
    host: "127.0.0.1",
    port: 5173,
    fs: { allow: [repoRoot] },
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
