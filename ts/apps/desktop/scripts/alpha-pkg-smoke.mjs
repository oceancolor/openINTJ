/**
 * Alpha installer smoke against a packaged OpenINTJ.exe
 *
 *   node --import tsx scripts/alpha-pkg-smoke.mjs
 *   OPENINTJ_PKG_EXE=E:\...\OpenINTJ.exe node --import tsx scripts/alpha-pkg-smoke.mjs
 */
import { mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { _electron as electron } from "@playwright/test";

const exe =
  process.env.OPENINTJ_PKG_EXE?.trim() ||
  "E:\\forINTJwork\\alpha-pkg-smoke\\install\\OpenINTJ.exe";
const evidenceRoot = process.env.OPENINTJ_PKG_SMOKE_DIR?.trim() || "E:\\forINTJwork\\alpha-pkg-smoke";
const workspace = join(evidenceRoot, "workspace");
const evidenceDir = join(evidenceRoot, "evidence");
mkdirSync(workspace, { recursive: true });
mkdirSync(evidenceDir, { recursive: true });

const report = {
  startedAt: new Date().toISOString(),
  exe,
  exeExists: existsSync(exe),
  workspace,
};

const main = async () => {
  if (!existsSync(exe)) {
    report.ok = false;
    report.error = `missing exe: ${exe}`;
    writeFileSync(join(evidenceRoot, "pkg-smoke-report.json"), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));
    process.exit(1);
  }

  const app = await electron.launch({
    executablePath: exe,
    args: process.platform === "linux" ? ["--no-sandbox", "--disable-gpu"] : [],
    env: {
      ...Object.fromEntries(
        Object.entries(process.env).filter(([, v]) => typeof v === "string"),
      ),
      OPENINTJ_WORKSPACE_DIR: workspace,
      OPENINTJ_DESKTOP_NO_PERSIST: "1",
      LLM_PROVIDER: "mock",
      OPENINTJ_LLM_PROVIDER: "mock",
      EMBEDDING_PROVIDER: "mock",
      EMBED_PROVIDER: "mock",
      OPENINTJ_EMBEDDING_PROVIDER: "mock",
      OPENINTJ_PRODUCT_BEHAVIOR: "0",
      ELECTRON_DISABLE_SECURITY_WARNINGS: "1",
    },
    timeout: 90_000,
  });

  try {
    app.process().stderr?.on("data", (c) => {
      const t = c.toString().trim();
      if (t) console.error(`[pkg stderr] ${t}`);
    });
    const page = await app.firstWindow({ timeout: 90_000 });
    await page.waitForLoadState("domcontentloaded");
    await page.waitForSelector('[data-testid="workspace-workbench"]', { timeout: 60_000 });
    const title = await page.title();
    await page.screenshot({ path: join(evidenceDir, "01-launched.png"), fullPage: true });

    await page.getByLabel("对话模型").selectOption("mock").catch(() => undefined);
    const input = page.getByTestId("chat-panel").locator("textarea").first();
    await input.fill("Alpha 安装包冒烟：写 alpha-pkg-smoke.md");
    await page.getByRole("button", { name: "发送" }).click();
    await page.waitForTimeout(4000);
    await page.screenshot({ path: join(evidenceDir, "02-after-chat.png"), fullPage: true });

    report.title = title;
    report.windowOk = /OpenINTJ/i.test(title);
    report.workbenchOk = true;
    report.chatSent = true;
    report.ok = Boolean(report.windowOk && report.workbenchOk);
    report.endedAt = new Date().toISOString();
  } finally {
    writeFileSync(join(evidenceRoot, "pkg-smoke-report.json"), JSON.stringify(report, null, 2));
    await app.close().catch(() => undefined);
  }

  console.log(JSON.stringify(report, null, 2));
  process.exit(report.ok ? 0 : 1);
};

main().catch((err) => {
  report.ok = false;
  report.error = err instanceof Error ? err.stack : String(err);
  writeFileSync(join(evidenceRoot, "pkg-smoke-report.json"), JSON.stringify(report, null, 2));
  console.error(JSON.stringify(report, null, 2));
  process.exit(1);
});
