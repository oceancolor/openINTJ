/**
 * Playwright 共享 fixture：启动 Electron 主进程并把第一个 BrowserWindow 给 test。
 *
 * 关键设计：
 *  - 每个 test 都拿到独立的 ElectronApplication + Page；teardown 自动关闭。
 *  - 默认 env：mock LLM/embed + 关持久化 + 关 Dormant，让 boot 快且零依赖。
 *  - 单个 test 可通过 `test.use({ extraEnv: { OPENINTJ_DORMANT: "1" } })` 覆盖。
 */
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { type ElectronApplication, type Page, _electron, test as base } from "@playwright/test";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const MAIN_ENTRY = path.resolve(__dirname, "..", "out", "main", "index.js");

const DEFAULT_ENV: NodeJS.ProcessEnv = {
  LLM_PROVIDER: "mock",
  OPENINTJ_LLM_PROVIDER: "mock",
  // Prevent assemble from hanging on Ollama/Xenova before createWindow().
  EMBEDDING_PROVIDER: "mock",
  EMBED_PROVIDER: "mock",
  OPENINTJ_EMBEDDING_PROVIDER: "mock",
  OPENINTJ_DESKTOP_NO_PERSIST: "1",
  OPENINTJ_PLAYWRIGHT: "1",
  // 把 user agent / 任何 GUI auto-pop 关掉，避免 Electron 引导 chrome devtools / autofill
  ELECTRON_DISABLE_SECURITY_WARNINGS: "1",
};

export interface DesktopFixtures {
  extraEnv: NodeJS.ProcessEnv;
  electronApp: ElectronApplication;
  page: Page;
}

export const test = base.extend<DesktopFixtures>({
  // 默认空 env 增量；具体 spec 可以 `test.use({ extraEnv: { OPENINTJ_DORMANT: "1" } })`
  extraEnv: [{}, { option: true }],

  electronApp: async ({ extraEnv }, use) => {
    // Windows + Electron 33：保持参数最小；Linux CI/xvfb 需要 --no-sandbox。
    // _electron.launch.env 期望 Record<string,string>，process.env 含 undefined 值要先过滤。
    const workspace = mkdtempSync(path.join(tmpdir(), "openintj-e2e-ws-"));
    const mergedEnv: Record<string, string> = {
      OPENINTJ_WORKSPACE_DIR: workspace,
    };
    for (const src of [process.env, DEFAULT_ENV, extraEnv]) {
      for (const [k, v] of Object.entries(src)) {
        if (typeof v === "string") mergedEnv[k] = v;
      }
    }
    // Strip sticky real-provider overrides from the runner shell that would defeat DEFAULT_ENV.
    for (const k of [
      "LLM_PROVIDER",
      "EMBEDDING_PROVIDER",
      "EMBED_PROVIDER",
      "OPENINTJ_LLM_PROVIDER",
    ]) {
      if (!extraEnv[k] && DEFAULT_ENV[k]) mergedEnv[k] = DEFAULT_ENV[k] as string;
    }
    const launchArgs =
      process.platform === "linux" ? ["--no-sandbox", "--disable-gpu", MAIN_ENTRY] : [MAIN_ENTRY];
    const app = await _electron.launch({
      args: launchArgs,
      env: mergedEnv,
      timeout: 60_000,
    });
    app.process().stderr?.on("data", (chunk: Buffer) => {
      const text = chunk.toString();
      if (text.trim()) console.error(`[electron stderr] ${text}`);
    });
    await use(app);
    await app.close().catch(() => undefined);
  },

  page: async ({ electronApp }, use) => {
    const win = await electronApp.firstWindow({ timeout: 60_000 });
    // 等待 React 挂载完成（以左侧自研工作区工作台为准）
    await win.waitForLoadState("domcontentloaded");
    await win.waitForSelector('[data-testid="workspace-workbench"]', { timeout: 30_000 });
    await use(win);
  },
});

export { expect } from "@playwright/test";
